//! The metrics recorder: a background task that takes a sample of every scope
//! every `sample_interval` and hands the encoded samples to its host to store.
//!
//! It knows nothing of the database: its host ([`MetricsHost`], the doc store)
//! gathers the samples and writes them, as the TTL worker's target does for
//! expiry. The first sample is taken as soon as it starts, so a run's history
//! begins at its start. A sample that cannot be written is logged and lost:
//! metrics never fail anything else, and the next tick writes the next one.

use std::future::Future;
use std::sync::Weak;
use std::time::Duration;

use log::warn;
use tokio::sync::watch;
use tokio::task::JoinHandle;

use super::sample::{Sample, Scope};

/// What the recorder samples and where it writes.
pub trait MetricsHost: Send + Sync + 'static {
    /// One sample of every scope, taken at `at_ms`.
    fn collect(&self, at_ms: u64) -> impl Future<Output = Vec<(Scope, Sample)>> + Send;

    /// Store encoded samples, `(key, value)`.
    fn persist(&self, records: Vec<(Vec<u8>, Vec<u8>)>) -> impl Future<Output = Result<(), String>> + Send;
}

/// The running recorder. [`stop`](Self::stop) ends it; dropping the handle
/// ends it too, at its next tick.
pub struct MetricsRecorder {
    stop: watch::Sender<bool>,
    task: JoinHandle<()>,
}

impl MetricsRecorder {
    /// Start sampling `host` every `interval`. The task ends when the host is
    /// gone or the recorder is stopped.
    pub fn start<H: MetricsHost>(host: Weak<H>, interval: Duration) -> Self {
        let (stop, mut stopped) = watch::channel(false);
        let task = tokio::spawn(async move {
            let mut ticks = tokio::time::interval(interval);
            ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tokio::select! {
                    _ = ticks.tick() => {}
                    _ = stopped.changed() => return,
                }
                let Some(host) = host.upgrade() else { return };
                record_once(&*host).await;
            }
        });
        Self { stop, task }
    }

    /// Stop the recorder and wait for it to finish the sample it is taking.
    pub async fn stop(self) {
        let _ = self.stop.send(true);
        let _ = self.task.await;
    }
}

/// Take and store one sample of every scope.
pub async fn record_once<H: MetricsHost>(host: &H) {
    let at_ms = crate::support::now_ms();
    let records = host
        .collect(at_ms)
        .await
        .into_iter()
        .map(|(scope, sample)| (scope.key(sample.at_ms), sample.encode()))
        .collect();
    if let Err(e) = host.persist(records).await {
        warn!("metrics recorder: could not store a sample: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parking_lot::Mutex;
    use std::sync::Arc;

    #[derive(Default)]
    struct Host {
        written: Mutex<Vec<(Vec<u8>, Vec<u8>)>>,
    }

    impl MetricsHost for Host {
        async fn collect(&self, at_ms: u64) -> Vec<(Scope, Sample)> {
            vec![(
                Scope::Engine,
                Sample {
                    at_ms,
                    started_at_ms: 1,
                    ..Sample::default()
                },
            )]
        }

        async fn persist(&self, records: Vec<(Vec<u8>, Vec<u8>)>) -> Result<(), String> {
            self.written.lock().extend(records);
            Ok(())
        }
    }

    #[tokio::test]
    async fn the_recorder_samples_at_once_then_every_interval_until_stopped() {
        let host = Arc::new(Host::default());
        let recorder = MetricsRecorder::start(Arc::downgrade(&host), Duration::from_millis(20));
        tokio::time::sleep(Duration::from_millis(110)).await;
        recorder.stop().await;
        let written = host.written.lock().clone();
        assert!(written.len() >= 3, "{} samples", written.len());
        let after = written.len();
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(host.written.lock().len(), after, "a stopped recorder writes nothing");
        let first = Sample::decode(&written[0].1).unwrap();
        assert_eq!(written[0].0, Scope::Engine.key(first.at_ms));
    }

    #[tokio::test]
    async fn the_recorder_ends_when_its_host_is_gone() {
        let host = Arc::new(Host::default());
        let recorder = MetricsRecorder::start(Arc::downgrade(&host), Duration::from_millis(10));
        drop(host);
        tokio::time::timeout(Duration::from_secs(5), recorder.task).await.unwrap().unwrap();
    }
}
