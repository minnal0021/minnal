//! The doc store's metrics: timing its own operations, sampling the engine
//! and every store for the metrics recorder, and reading the stored history
//! back as rates and latencies.
//!
//! The metric definitions are in [`crate::metrics`]; this module only knows
//! where the doc store's values come from. A store's sample sums the engine
//! counters of its namespace and its vector companions, so it shows what the
//! store as a whole costs. The engine sample covers every namespace, system
//! ones included. The embed queue's depth is counted at each sample by reading
//! the queue's keys (never its values, the documents' texts), a page at a time.

use std::collections::HashMap;
use std::future::Future;
use std::time::Duration;

use serde::Serialize;

use super::{DocStore, DocStoreError};
use crate::metrics::catalog::{VECTOR_DENSE_CORRUPT_SKIPPED, VECTOR_SPARSE_CORRUPT_SKIPPED};
use crate::metrics::recorder::MetricsHost;
use crate::metrics::{EngineMetricsSnapshot, Gauge, Operation, OperationsSnapshot, Sample, Scope, Series, SeriesBuilder};

/// Expired samples the TTL worker deletes per pass.
pub(super) const METRICS_MAX_DELETES_PER_RUN: usize = 100_000;

/// The most points a history read returns: a wider window is read with a
/// wider step.
const MAX_POINTS: u64 = 360;

/// Samples read per page.
const READ_PAGE: usize = 256;

/// A scope's metrics history over a window, with what a reader needs to
/// place it in time.
#[derive(Debug, Clone, Serialize)]
pub struct MetricsHistory {
    /// When it was read (Unix epoch milliseconds).
    pub now_ms: u64,
    /// The window asked for, in milliseconds.
    pub window_ms: u64,
    /// How often samples are taken, in milliseconds.
    pub sample_interval_ms: u64,
    /// When this process started (Unix epoch milliseconds).
    pub started_at_ms: u64,
    /// The series.
    #[serde(flatten)]
    pub series: Series,
}

impl DocStore {
    /// Run `work`, one `op` on `store`, and record how long it took and
    /// whether it failed. A future dropped before it finishes (a client gone)
    /// counts as failed.
    pub(crate) async fn timed<T>(
        &self,
        store: &str,
        op: Operation,
        work: impl Future<Output = Result<T, DocStoreError>>,
    ) -> Result<T, DocStoreError> {
        let timer = self.operations.start(store, op);
        timer.finish(work.await)
    }

    /// When this process opened the store (Unix epoch milliseconds): the run
    /// every metrics sample it takes belongs to.
    pub fn started_at_ms(&self) -> u64 {
        self.started_at_ms
    }

    /// How the metrics history is recorded.
    pub fn metrics_config(&self) -> crate::metrics::MetricsConfig {
        self.metrics_config
    }

    /// `store`'s operation counts, errors and latency histograms since the
    /// process started.
    pub fn operation_metrics(&self, store: &str) -> OperationsSnapshot {
        self.operations.snapshot(store)
    }

    /// `scope`'s metrics over the last `window` (at most the retention), from
    /// the stored samples. `window` is read with a step that keeps it to a few
    /// hundred points.
    pub async fn metrics_history(&self, scope: Scope, window: Duration) -> Result<MetricsHistory, DocStoreError> {
        if let Scope::Store(name) = &scope
            && !self.schemas.contains(name)
        {
            return Err(DocStoreError::NotFound { namespace: name.clone() });
        }
        let interval_ms = self.metrics_config.sample_interval.as_millis() as u64;
        let window_ms = (window.as_millis() as u64).clamp(interval_ms, self.metrics_config.retention.as_millis() as u64);
        let step_ms = (window_ms / MAX_POINTS).div_ceil(interval_ms).max(1) * interval_ms;
        let now_ms = crate::support::now_ms();
        // One step before the window, so its first point has a sample to start from.
        let from_ms = now_ms.saturating_sub(window_ms + step_ms);
        let end = scope.key(now_ms + 1);
        let mut builder = SeriesBuilder::new(step_ms);
        let mut cursor = Some(scope.key(from_ms));
        while let Some(start) = cursor {
            let (page, next) = self.metrics_ns.scan(Some(start), Some(end.clone()), READ_PAGE).await?;
            for (_, value) in page {
                // A sample that does not decode (another build's format) is skipped.
                if let Ok(sample) = Sample::decode(&value) {
                    builder.push(sample);
                }
            }
            cursor = next;
        }
        Ok(MetricsHistory {
            now_ms,
            window_ms,
            sample_interval_ms: interval_ms,
            started_at_ms: self.started_at_ms,
            series: builder.finish(),
        })
    }
}

/// The store a namespace's engine counters count towards: the namespace
/// itself, or the store a vector companion belongs to.
fn owning_store(namespace: &str) -> &str {
    crate::namespace::VECTOR_COMPANION_SUFFIXES
        .iter()
        .find_map(|suffix| namespace.strip_suffix(suffix))
        .unwrap_or(namespace)
}

/// Field-index changes queued and not yet applied, by whichever applier.
fn field_index_pending(m: &EngineMetricsSnapshot) -> u64 {
    m.index_changes_queued
        .saturating_sub(m.index_changes_applied_by_worker + m.index_changes_applied_by_writers + m.index_changes_applied_by_barriers)
}

/// Counters kept outside the engine, for one store.
#[cfg(feature = "semantic-search")]
fn store_counters(store: &str) -> Vec<(u16, u64)> {
    let c = crate::metrics::vector_corruption::snapshot(store);
    vec![
        (VECTOR_SPARSE_CORRUPT_SKIPPED, c.sparse_corrupt_skipped),
        (VECTOR_DENSE_CORRUPT_SKIPPED, c.dense_corrupt_skipped),
    ]
}

#[cfg(not(feature = "semantic-search"))]
fn store_counters(_store: &str) -> Vec<(u16, u64)> {
    let _ = (VECTOR_SPARSE_CORRUPT_SKIPPED, VECTOR_DENSE_CORRUPT_SKIPPED);
    Vec::new()
}

impl DocStore {
    /// How many entries each store has in the embed queue (empty without
    /// semantic search, or if the queue cannot be read).
    async fn embed_queue_depths(&self) -> std::collections::BTreeMap<String, u64> {
        #[cfg(feature = "semantic-search")]
        match crate::semantic_search::vector_kv::queue_depths(&self.db).await {
            Ok(depths) => return depths,
            Err(e) => log::warn!("metrics recorder: could not count the embed queue: {e}"),
        }
        std::collections::BTreeMap::new()
    }
}

impl MetricsHost for DocStore {
    async fn collect(&self, at_ms: u64) -> Vec<(Scope, Sample)> {
        let started = self.started_at_ms;
        let stores: Vec<String> = self.schemas.states().into_iter().filter(|(_, s)| s.is_ready()).map(|(n, _)| n).collect();
        let engine = self.db.ops_metrics();
        let mut per_store: HashMap<&str, EngineMetricsSnapshot> = stores.iter().map(|s| (s.as_str(), EngineMetricsSnapshot::default())).collect();
        let by_namespace = self.db.ops_metrics_by_namespace();
        for (namespace, m) in &by_namespace {
            if let Some(sum) = per_store.get_mut(owning_store(namespace)) {
                sum.accumulate(m);
            }
        }
        let (ops_by_store, ops_total) = self.operations.snapshot_all();
        let ops_by_store: HashMap<String, OperationsSnapshot> = ops_by_store.into_iter().collect();
        let depths = self.embed_queue_depths().await;

        let mut out = Vec::with_capacity(stores.len() + 1);
        let mut engine_extra: HashMap<u16, u64> = HashMap::new();
        for store in &stores {
            let counters = store_counters(store);
            for &(id, v) in &counters {
                *engine_extra.entry(id).or_default() += v;
            }
            let m = &per_store[store.as_str()];
            let depth = depths.get(store).copied().unwrap_or(0);
            let gauges = [(Gauge::VectorQueueDepth, depth), (Gauge::FieldIndexPending, field_index_pending(m))];
            let ops = ops_by_store.get(store).cloned().unwrap_or_default();
            out.push((Scope::Store(store.clone()), Sample::new(at_ms, started, m, &counters, &gauges, &ops)));
        }
        let mut extra: Vec<(u16, u64)> = engine_extra.into_iter().collect();
        extra.sort_unstable();
        let gauges = [
            (Gauge::VectorQueueDepth, depths.values().sum()),
            (Gauge::FieldIndexPending, field_index_pending(&engine)),
            (Gauge::IndexOverlayBytes, self.db.index_overlay_stats().used_bytes),
            (Gauge::Stores, stores.len() as u64),
        ];
        out.push((Scope::Engine, Sample::new(at_ms, started, &engine, &extra, &gauges, &ops_total)));
        out
    }

    async fn persist(&self, records: Vec<(Vec<u8>, Vec<u8>)>) -> Result<(), String> {
        for (key, value) in records {
            self.metrics_ns.put_no_wal(key, value).await.map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_companion_counts_towards_its_store() {
        for suffix in crate::namespace::VECTOR_COMPANION_SUFFIXES {
            assert_eq!(owning_store(&format!("films{suffix}")), "films");
        }
        assert_eq!(owning_store("films"), "films");
    }
}
