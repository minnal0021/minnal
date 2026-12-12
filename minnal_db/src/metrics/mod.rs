//! The metrics subsystem: every runtime metric the database records, and the
//! stored history that turns them into rates and latencies.
//!
//! **What is recorded, and by whom.** Each part records into types defined
//! here, so the full list of metrics is in this folder:
//! - [`engine`]: the storage engine's counters (reads, writes, flushes,
//!   compaction, GC, both WALs, field-index changes), per namespace;
//! - [`operations`]: per store, the count, errors and latency of every
//!   [`Operation`] the doc store runs (get, put, delete, scan, query, search,
//!   filtered search, and the vector worker's embeds);
//! - `vector_corruption`: per store, the vector-index entries search skipped
//!   because they did not decode (with `semantic-search`);
//! - gauges ([`Gauge`]), read when a sample is taken: the embed queue's depth,
//!   field-index changes not yet applied, field-index buffer bytes, stores.
//!
//! All of them are running totals in memory since the process started, cheap
//! to record (`Relaxed` atomics) and lost at a restart.
//!
//! **The stored history.** With the doc store, the recorder ([`recorder`])
//! takes a [`Sample`] of the engine and of every user store every
//! `[metrics] sample_interval_secs` (default 10 s) and writes it to the TTL
//! namespace `system_metrics`, kept `retention_hours` (default 24 h). The
//! writes skip the WAL: history is best-effort, and a crash loses at most the
//! samples not yet flushed (the compaction worker flushes no-WAL memtables
//! every minute). [`series`] subtracts consecutive samples of one run into
//! per-second rates and latency percentiles. A restart starts a new run
//! (`started_at_ms` changes), which is also how uptime and restarts are read
//! back.
//!
//! Layering: this module is at the bottom. It imports nothing above
//! `support`, so the engine can record into it; the recorder reaches the
//! database only through its host.

// `operations`, `recorder`, `series` and `Sample` exist only with `doc-store`;
// keep the links above for the docs built with it, rather than let a build
// without it fail on them. The all-features doc build still checks them.
#![cfg_attr(not(feature = "doc-store"), allow(rustdoc::broken_intra_doc_links))]

pub mod catalog;
pub mod engine;
pub mod histogram;
#[cfg(feature = "doc-store")]
pub mod operations;
#[cfg(feature = "doc-store")]
pub mod recorder;
#[cfg(feature = "doc-store")]
pub mod sample;
#[cfg(feature = "doc-store")]
pub mod series;
#[cfg(feature = "semantic-search")]
pub mod vector_corruption;

use std::time::Duration;

pub use catalog::{Gauge, Operation};
pub use engine::{EngineMetrics, EngineMetricsSnapshot};
pub use histogram::{HistogramSnapshot, LatencyHistogram};
#[cfg(feature = "doc-store")]
pub use operations::{OperationRegistry, OperationTimer, OperationsSnapshot};
#[cfg(feature = "doc-store")]
pub use sample::{Sample, Scope};
#[cfg(feature = "doc-store")]
pub use series::{OperationSeries, OperationSummary, Run, Series, SeriesBuilder};

/// The TTL namespace the recorder writes its samples to.
pub const METRICS_NAMESPACE: &str = "system_metrics";

/// How the metrics history is recorded (`[metrics]` in the config file).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetricsConfig {
    /// How often a sample of every scope is taken.
    pub sample_interval: Duration,
    /// How long a sample is kept.
    pub retention: Duration,
}

impl Default for MetricsConfig {
    fn default() -> Self {
        Self {
            sample_interval: crate::defaults::metrics::SAMPLE_INTERVAL,
            retention: crate::defaults::metrics::RETENTION,
        }
    }
}
