//! One stored sample of a scope's metrics, and where it is kept in the
//! `system_metrics` namespace.
//!
//! A sample holds every counter, gauge and operation histogram of one
//! [`Scope`] at one moment, as running totals since the process started. Two
//! samples of the same run subtract into what happened between them, which is
//! how [`series`](super::series) turns them into rates and percentiles.
//!
//! **Key:** `0x00 ‖ at_ms` for the engine, `0x01 ‖ store ‖ 0x00 ‖ at_ms` for a
//! store (`at_ms` big-endian, so a scope's samples sort by time and one range
//! read returns a window). Store names are ASCII letters, digits, `_` and `-`,
//! so the NUL ends the name. **Value:** a format byte, then the rkyv
//! [`Sample`]. Only non-zero values are stored, under their ids
//! ([`catalog`](super::catalog)), which keeps a sample to a few hundred bytes.

use rkyv::{Archive, Deserialize, Serialize};

use super::catalog::{Gauge, Operation};
use super::engine::EngineMetricsSnapshot;
use super::histogram::{BUCKETS, HistogramSnapshot};
use super::operations::{OperationSnapshot, OperationsSnapshot};

/// The format byte every stored sample starts with.
const FORMAT: u8 = 1;

/// Whose metrics a sample holds.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Scope {
    /// The whole engine: every namespace, system ones included.
    Engine,
    /// One user store, its companion namespaces included.
    Store(String),
}

impl Scope {
    /// The key prefix every sample of this scope starts with.
    pub fn key_prefix(&self) -> Vec<u8> {
        match self {
            Scope::Engine => vec![0x00],
            Scope::Store(name) => {
                let mut k = Vec::with_capacity(name.len() + 2);
                k.push(0x01);
                k.extend_from_slice(name.as_bytes());
                k.push(0x00);
                k
            }
        }
    }

    /// The key of this scope's sample taken at `at_ms`.
    pub fn key(&self, at_ms: u64) -> Vec<u8> {
        let mut k = self.key_prefix();
        k.extend_from_slice(&at_ms.to_be_bytes());
        k
    }
}

/// One scope's metrics at one moment.
#[derive(Debug, Clone, Default, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub struct Sample {
    /// When it was taken (Unix epoch milliseconds).
    pub at_ms: u64,
    /// When the process that took it started: samples with different values
    /// belong to different runs and do not subtract.
    pub started_at_ms: u64,
    /// Non-zero counters, `(id, total)`.
    pub counters: Vec<(u16, u64)>,
    /// Gauges read, `(id, value)`.
    pub gauges: Vec<(u16, u64)>,
    /// Operations that have run at least once.
    pub ops: Vec<OpSample>,
}

/// One operation's totals in a [`Sample`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub struct OpSample {
    /// The [`Operation`] id.
    pub op: u8,
    /// How many ran.
    pub count: u64,
    /// How many failed.
    pub errors: u64,
    /// Their total duration, in microseconds.
    pub sum_us: u64,
    /// Non-zero latency buckets, `(bucket, count)`.
    pub buckets: Vec<(u8, u64)>,
}

/// Why a stored sample could not be read.
#[derive(Debug, thiserror::Error)]
pub enum SampleError {
    /// The value is empty or starts with a format byte this build cannot read.
    #[error("unknown metrics sample format")]
    UnknownFormat,
    /// The body does not decode.
    #[error("metrics sample does not decode: {0}")]
    Corrupt(String),
}

impl Sample {
    /// A sample of `engine` counters, `extra` counters, `gauges` and `ops`.
    pub fn new(
        at_ms: u64,
        started_at_ms: u64,
        engine: &EngineMetricsSnapshot,
        extra: &[(u16, u64)],
        gauges: &[(Gauge, u64)],
        ops: &OperationsSnapshot,
    ) -> Self {
        let mut counters = Vec::new();
        engine.for_each(|id, v| {
            if v > 0 {
                counters.push((id, v));
            }
        });
        counters.extend(extra.iter().copied().filter(|(_, v)| *v > 0));
        let ops = ops
            .iter()
            .filter(|(_, s)| s.latency.count > 0 || s.errors > 0)
            .map(|(op, s)| OpSample {
                op: op.id(),
                count: s.latency.count,
                errors: s.errors,
                sum_us: s.latency.sum_us,
                buckets: s
                    .latency
                    .buckets
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| **n > 0)
                    .map(|(i, n)| (i as u8, *n))
                    .collect(),
            })
            .collect();
        Self {
            at_ms,
            started_at_ms,
            counters,
            gauges: gauges.iter().map(|(g, v)| (g.id(), *v)).collect(),
            ops,
        }
    }

    /// The stored bytes.
    pub fn encode(&self) -> Vec<u8> {
        let body = rkyv::to_bytes::<rkyv::rancor::Error>(self).expect("a metrics sample serialises");
        let mut out = Vec::with_capacity(body.len() + 1);
        out.push(FORMAT);
        out.extend_from_slice(&body);
        out
    }

    /// Read stored bytes back.
    pub fn decode(bytes: &[u8]) -> Result<Self, SampleError> {
        match bytes.split_first() {
            Some((&FORMAT, body)) => rkyv::from_bytes::<Self, rkyv::rancor::Error>(body).map_err(|e| SampleError::Corrupt(e.to_string())),
            _ => Err(SampleError::UnknownFormat),
        }
    }

    /// Counter `id`'s total (0 when not stored).
    pub fn counter(&self, id: u16) -> u64 {
        self.counters.iter().find(|(i, _)| *i == id).map_or(0, |(_, v)| *v)
    }

    /// Every operation's totals, as a snapshot (operations not stored, and
    /// ids this build does not know, are left at zero).
    pub fn operations(&self) -> OperationsSnapshot {
        let mut out = OperationsSnapshot::default();
        for s in &self.ops {
            let Some(op) = Operation::from_id(s.op) else { continue };
            let mut latency = HistogramSnapshot {
                count: s.count,
                sum_us: s.sum_us,
                ..HistogramSnapshot::default()
            };
            for &(b, n) in &s.buckets {
                if (b as usize) < BUCKETS {
                    latency.buckets[b as usize] = n;
                }
            }
            out.set(op, OperationSnapshot { latency, errors: s.errors });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::operations::OperationRegistry;

    #[test]
    fn a_sample_round_trips_and_keeps_only_what_is_non_zero() {
        let engine = EngineMetricsSnapshot {
            puts: 7,
            ..Default::default()
        };
        let reg = OperationRegistry::default();
        reg.start("s", Operation::Search).succeeded();
        let ops = reg.snapshot("s");
        let s = Sample::new(1_000, 10, &engine, &[(200, 0), (201, 3)], &[(Gauge::VectorQueueDepth, 0)], &ops);
        assert_eq!(s.counters, vec![(13, 7), (201, 3)]);
        assert_eq!(s.ops.len(), 1);
        let back = Sample::decode(&s.encode()).unwrap();
        assert_eq!(back, s);
        assert_eq!(back.operations(), ops);
        assert!(s.encode().len() < 200, "a small sample is small: {} bytes", s.encode().len());
        assert!(matches!(Sample::decode(&[9, 1, 2]), Err(SampleError::UnknownFormat)));
    }

    #[test]
    fn keys_sort_by_scope_then_time() {
        let a = Scope::Store("a".into());
        let ab = Scope::Store("ab".into());
        assert!(Scope::Engine.key(u64::MAX) < a.key(0));
        assert!(a.key(1) < a.key(2));
        // A store's samples are not inside a longer name's range.
        assert!(a.key(u64::MAX) < ab.key(0));
        assert!(!ab.key(5).starts_with(&a.key_prefix()));
    }
}
