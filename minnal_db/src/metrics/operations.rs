//! Per-store operation metrics: for each [`Operation`], how many ran, how many
//! failed and how long they took ([`LatencyHistogram`]), kept in memory since
//! the process started.
//!
//! The doc store times its own methods ([`OperationTimer`]), so an embedded
//! store and the REST server record the same thing, without HTTP or JSON
//! encoding in the figure. [`OperationRegistry`] holds every store's metrics;
//! a dropped store's totals are folded into a retired total first, so the
//! engine-wide sums never go down while the process runs, and a store
//! re-created under the same name starts again from zero.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use parking_lot::{Mutex, RwLock};

use super::catalog::Operation;
use super::histogram::{HistogramSnapshot, LatencyHistogram};

/// One operation's count, errors and latency.
#[derive(Debug, Default)]
struct OperationStats {
    latency: LatencyHistogram,
    errors: AtomicU64,
}

/// Every operation's metrics for one store.
#[derive(Debug, Default)]
pub struct StoreOperations {
    ops: [OperationStats; Operation::COUNT],
}

impl StoreOperations {
    /// Count one `op` that took `elapsed`, and whether it failed.
    pub fn record(&self, op: Operation, elapsed: std::time::Duration, failed: bool) {
        let stats = &self.ops[op.index()];
        stats.latency.record(elapsed);
        if failed {
            stats.errors.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Read every operation's metrics.
    pub fn snapshot(&self) -> OperationsSnapshot {
        OperationsSnapshot {
            ops: std::array::from_fn(|i| OperationSnapshot {
                latency: self.ops[i].latency.snapshot(),
                errors: self.ops[i].errors.load(Ordering::Relaxed),
            }),
        }
    }
}

/// A point-in-time copy of one operation's metrics.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OperationSnapshot {
    /// Its latency histogram; `latency.count` is how many ran.
    pub latency: HistogramSnapshot,
    /// How many failed.
    pub errors: u64,
}

/// A point-in-time copy of every operation's metrics for one scope.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OperationsSnapshot {
    ops: [OperationSnapshot; Operation::COUNT],
}

impl OperationsSnapshot {
    /// One operation's metrics.
    pub fn get(&self, op: Operation) -> &OperationSnapshot {
        &self.ops[op.index()]
    }

    /// Add `o` into `self`.
    pub fn accumulate(&mut self, o: &OperationsSnapshot) {
        for (a, b) in self.ops.iter_mut().zip(o.ops.iter()) {
            a.latency.accumulate(&b.latency);
            a.errors += b.errors;
        }
    }

    /// Every operation with its metrics, in id order.
    pub fn iter(&self) -> impl Iterator<Item = (Operation, &OperationSnapshot)> {
        Operation::ALL.into_iter().zip(self.ops.iter())
    }

    /// Set one operation's metrics (a sample being decoded).
    pub(crate) fn set(&mut self, op: Operation, snapshot: OperationSnapshot) {
        self.ops[op.index()] = snapshot;
    }
}

/// Every store's operation metrics, by store name.
#[derive(Debug, Default)]
pub struct OperationRegistry {
    stores: RwLock<HashMap<String, Arc<StoreOperations>>>,
    /// The final totals of every store dropped since the process started.
    retired: Mutex<OperationsSnapshot>,
}

impl OperationRegistry {
    /// `store`'s metrics, created on first use.
    pub fn store(&self, store: &str) -> Arc<StoreOperations> {
        if let Some(m) = self.stores.read().get(store) {
            return Arc::clone(m);
        }
        Arc::clone(self.stores.write().entry(store.to_owned()).or_default())
    }

    /// Start timing `op` on `store`. See [`OperationTimer`].
    pub fn start(&self, store: &str, op: Operation) -> OperationTimer {
        OperationTimer {
            store: self.store(store),
            op,
            started: Instant::now(),
            succeeded: false,
        }
    }

    /// Forget `store` (it was dropped), keeping its totals in the engine-wide sums.
    pub fn retire(&self, store: &str) {
        if let Some(m) = self.stores.write().remove(store) {
            self.retired.lock().accumulate(&m.snapshot());
        }
    }

    /// One store's metrics; all zero for a store that recorded nothing.
    pub fn snapshot(&self, store: &str) -> OperationsSnapshot {
        self.stores.read().get(store).map(|m| m.snapshot()).unwrap_or_default()
    }

    /// Every live store's metrics, and the engine-wide sum (live stores and
    /// the retired totals).
    pub fn snapshot_all(&self) -> (Vec<(String, OperationsSnapshot)>, OperationsSnapshot) {
        let stores: Vec<(String, Arc<StoreOperations>)> = self.stores.read().iter().map(|(n, m)| (n.clone(), Arc::clone(m))).collect();
        let mut total = self.retired.lock().clone();
        let per_store = stores
            .into_iter()
            .map(|(name, m)| {
                let s = m.snapshot();
                total.accumulate(&s);
                (name, s)
            })
            .collect();
        (per_store, total)
    }
}

/// Times one operation from its start until it is dropped, and records it.
///
/// Dropped without [`succeeded`](Self::succeeded) it counts as failed, so an
/// early return through `?` is counted as the error it is.
#[must_use = "an operation timer records when dropped"]
pub struct OperationTimer {
    store: Arc<StoreOperations>,
    op: Operation,
    started: Instant,
    succeeded: bool,
}

impl OperationTimer {
    /// Mark the operation as having succeeded.
    pub fn succeeded(mut self) {
        self.succeeded = true;
    }

    /// Mark the operation by `result`, and hand the result back.
    pub fn finish<T, E>(mut self, result: Result<T, E>) -> Result<T, E> {
        self.succeeded = result.is_ok();
        result
    }
}

impl Drop for OperationTimer {
    fn drop(&mut self) {
        self.store.record(self.op, self.started.elapsed(), !self.succeeded);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_operation_has_its_own_slot() {
        for (i, op) in Operation::ALL.into_iter().enumerate() {
            assert_eq!(op.index(), i);
        }
    }

    #[test]
    fn a_timer_counts_success_and_failure() {
        let r = OperationRegistry::default();
        r.start("a", Operation::Get).succeeded();
        drop(r.start("a", Operation::Get));
        let _ = r.start("a", Operation::Put).finish::<(), &str>(Err("no"));
        let s = r.snapshot("a");
        assert_eq!(s.get(Operation::Get).latency.count, 2);
        assert_eq!(s.get(Operation::Get).errors, 1);
        assert_eq!(s.get(Operation::Put).errors, 1);
        assert_eq!(s.get(Operation::Search).latency.count, 0);
    }

    #[test]
    fn a_retired_store_stays_in_the_engine_total_and_restarts_from_zero() {
        let r = OperationRegistry::default();
        r.start("a", Operation::Search).succeeded();
        r.start("b", Operation::Search).succeeded();
        r.retire("a");
        let (per_store, total) = r.snapshot_all();
        assert_eq!(per_store.len(), 1);
        assert_eq!(total.get(Operation::Search).latency.count, 2);
        assert_eq!(r.snapshot("a").get(Operation::Search).latency.count, 0);
    }
}
