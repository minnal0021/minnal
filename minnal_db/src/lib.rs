//! # MinnalDB
//!
//! An embedded Minnal-style key-value store for Rust applications.
//!
//! MinnalDB separates keys (stored in an LSM tree) from values (stored in a
//! value log), reducing write amplification for large values while keeping
//! lookups efficient.
//!
//! ## Quick start
//!
//! [`AsyncDb`] is the entry point. Opening a database starts its background
//! workers (compaction, value-log GC, write-ahead-log GC, field-index
//! checkpoints, TTL expiry); [`shutdown`](AsyncDb::shutdown) stops them and
//! flushes buffered writes.
//!
//! ```rust,no_run
//! use minnal_db::AsyncDb;
//!
//! #[tokio::main]
//! async fn main() -> Result<(), minnal_db::KVError> {
//!     let db = AsyncDb::open("/tmp/my_db").await?;
//!
//!     db.put(b"hello".to_vec(), b"world".to_vec()).await?;
//!
//!     if let Some(val) = db.get(b"hello".to_vec()).await? {
//!         println!("{}", String::from_utf8_lossy(&val));
//!     }
//!
//!     db.shutdown().await?;
//!     Ok(())
//! }
//! ```
//!
//! ## Atomic read-modify-write
//!
//! [`AsyncDb::merge`] reads a key, hands the stored value and your operand to a
//! closure, and writes the result back as one indivisible step — the thing
//! `get` + `put` cannot do safely, because a concurrent writer can land between
//! the two and have its update erased.
//!
//! ```rust,no_run
//! use minnal_db::AsyncDb;
//!
//! #[tokio::main]
//! async fn main() -> Result<(), minnal_db::KVError> {
//!     let db = AsyncDb::open("/tmp/my_db").await?;
//!
//!     // A counter, safe from any number of tasks.
//!     let total = db
//!         .merge(b"visits".to_vec(), 1u64.to_le_bytes().to_vec(), |existing, operand| {
//!             let current = existing.map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()));
//!             let step = u64::from_le_bytes(operand.try_into().unwrap());
//!             Ok(Some((current + step).to_le_bytes().to_vec()))
//!         })
//!         .await?;
//!     println!("{:?}", total);
//!
//!     db.shutdown().await?;
//!     Ok(())
//! }
//! ```
//!
//! The closure returns `Ok(Some(v))` to write, `Ok(None)` to delete the key, or
//! `Err` to abort without writing anything. It runs while a per-key lock is
//! held, so it must not call back into the database. The guarantee is per key:
//! this is not a transaction.

// minnal_db's storage engine relies on Unix positional I/O (`pread`/`pwrite`,
// via `std::os::unix::fs::FileExt`) and the server on POSIX signals. Windows is
// unsupported; fail early with a clear message rather than a cryptic
// `unresolved import std::os::unix` further down.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
compile_error!("minnal_db supports only Linux and macOS (its storage engine uses Unix pread/pwrite)");

pub mod config_file;
pub mod db;
pub mod defaults;
pub mod error;
pub mod metrics;
mod storage;
mod support;

// ── Folded layers ─────────────────────────────────────────────────────────────
// `field_index` is part of the base engine (field indexing is core). `semantic_search`
// and `doc_store` are opt-in via cargo features.
#[cfg(feature = "doc-store")]
pub mod doc_store;
pub mod field_index;
pub mod kv_store;
pub(crate) mod layout;
pub mod namespace;
#[cfg(feature = "doc-store")]
pub mod namespace_lifecycle;
#[cfg(feature = "semantic-search")]
pub mod semantic_search;
// Sits outside both optional layers: a store's schema carries these settings
// with or without semantic search compiled, and `semantic_search` runs on them
// without depending on `doc_store`.
#[cfg(feature = "doc-store")]
pub mod vector_index;

// Compiles every Rust example in QUICKSTART.md (`no_run`: they name fixed paths and
// some need the embedding service). The examples use both optional layers, so
// `cargo test --all-features` is what checks them.
#[cfg(all(doctest, feature = "doc-store", feature = "semantic-search"))]
#[doc = include_str!("../QUICKSTART.md")]
pub struct QuickstartExamples;

// ── Facade API (primary entry points) ─────────────────────────────────────────

/// The entry point: an open database, with its background workers running.
///
/// ```rust,no_run
/// # async fn run() -> minnal_db::error::Result<()> {
/// use minnal_db::AsyncDb;
/// let db = AsyncDb::open("/tmp/db").await?;
/// db.put(b"k".to_vec(), b"v".to_vec()).await?;
/// db.shutdown().await?;
/// # Ok(())
/// # }
/// ```
pub use db::facade::AsyncDb;

/// Scoped handle to a single namespace.
pub use db::facade::AsyncNamespace;

/// Not API: for this crate's benches (feature `bench-internals`).
#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub use db::facade::bench_internals;

/// What the typed methods (`put_typed`, `get_typed` and the rest) need of a key
/// or value type: every rkyv-derived type qualifies.
pub use db::facade::{RkyvDecode, RkyvEncode};

/// A prefix-batch scan's entries, packed into a few buffers
/// ([`AsyncNamespace::scan_prefixes_batch`]).
pub use kv_store::PrefixScan;

// ── Configuration ─────────────────────────────────────────────────────────────

/// Top-level database configuration.
pub use db::config::DbConfig;

/// Controls when the value-log GC is triggered.
pub use db::config::ThresholdConfig;

/// Hex encoding/decoding for raw key bytes.
///
/// Exposed because keys are arbitrary bytes and several surfaces carry them as
/// hex: scan cursors at the REST boundary, and the field-index gap record's
/// row-scoped repair worklist ([`db::indexing::manager::RepairMode`]). A caller
/// reading either needs the matching decoder.
pub use support::hex::{bytes_to_hex, hex_to_bytes};

/// The exclusive end of a prefix scan: pass a prefix as `scan`'s first cursor
/// and this as its `end`.
pub use support::prefix_upper_bound;

/// Intervals at which the background workers run.
pub use db::config::ScheduledTaskConfig;

/// Controls how many writes to batch before syncing.
pub use db::config::SyncConfig;

/// The config file: its parser and the one mapping to each part's configuration.
pub use config_file::ConfigFile;

// ── Types ─────────────────────────────────────────────────────────────────────

/// The unified error type returned by all operations.
pub use error::KVError;

/// The subsystem errors carried by [`KVError`]'s variants.
///
/// These are re-exported so those variants are actually usable: `LSMError`,
/// `ValueLogError` and `ShardedValueLogError` live inside the private `storage`
/// module, so without this a caller could match on `KVError::LsmError(_)` but
/// never name or inspect the value inside it. `WalError` is reachable via
/// `minnal_db::db::wal`, and is lifted here too so all four payloads are
/// namable from one place.
///
/// Re-exporting the types does not open the `storage` module itself.
pub use db::wal::WalError;
pub use storage::lsm::tree::LSMError;
pub use storage::value_log::ValueLogError;
pub use storage::value_log::sharded::ShardedValueLogError;

// ── Index types ───────────────────────────────────────────────────────────────

/// What an indexed field holds: one value of a type, or a list of them.
pub use crate::field_index::IndexFieldType;
/// Discriminant used when registering a field index.
pub use crate::field_index::IndexValueType;

/// A typed field value extracted from a document by an extractor closure.
pub use crate::field_index::IndexValue;

/// On-disk blob growth/waste metrics for one field index (logical vs. live
/// bytes + waste ratios), returned by [`AsyncDb::field_index_blob_stats`].
pub use crate::field_index::IndexBlobStats;
/// Field-index write-buffer use and limits ([`AsyncDb::index_overlay_stats`]).
pub use crate::field_index::IndexOverlayStats;

/// Unique identifier for a registered field within a namespace.
pub use crate::field_index::FieldId;
/// Metadata for a registered field: id, name, and value type.
pub use crate::field_index::FieldMeta;
/// Outcome of a targeted single-field reindex ([`AsyncDb::reindex_field`]).
pub use crate::field_index::FieldReindexOutcome;
/// What a field-index repair did ([`AsyncDb::repair_field_index`]).
pub use crate::field_index::FieldRepairOutcome;
/// A field-index query result: matching keys plus whether the indices that
/// produced them are known to be incomplete.
pub use crate::field_index::QueryOutcome;

/// Health of one field index, including any outstanding gap
/// ([`AsyncDb::index_health`]).
pub use db::indexing::manager::FieldIndexHealth;
/// Why a field index is incomplete, and what repair it needs.
pub use db::indexing::manager::{GapCause, GapRecord, RepairMode};
pub use kv_store::index_queue::FieldQueueProgress;

/// Extractor closure type: maps raw document bytes to an [`IndexValue`].
pub use kv_store::index_set::ExtractorFn;

/// Row-ID function type: derives a stable 128-bit row ID from raw key bytes.
///
/// Register one via [`AsyncDb::set_row_id_fn`] to replace the default dense row-ID
/// map with an explicit identifier (e.g. a UUID embedded in the key).
pub use kv_store::index_set::RowIdFn;

/// Inverse of [`RowIdFn`]: reconstructs the raw key bytes from a row ID.
///
/// Registering this alongside [`RowIdFn`] enables O(|hits|) query resolution
/// in [`AsyncDb::query_index_paginated`] with zero memory overhead — no in-memory map needed.
pub use kv_store::index_set::RowToKeyFn;

/// Namespace ID for the implicit default namespace.
pub use namespace::DEFAULT_NAMESPACE_ID;
/// A namespace's identity: a 64-bit id from the system catalog's counter, never reused.
pub use namespace::{BadNamespaceId, NamespaceId};
/// How [`AsyncDb::namespace_with`] creates a namespace: its bucket count and TTL.
pub use namespace::{NamespaceOptions, SMALL_NAMESPACE_BUCKETS};

/// Name and ID for the system-wide namespace (always present, never removable).
pub use namespace::{SYSTEM_NAMESPACE, SYSTEM_NAMESPACE_ID};

/// Name of the system catalog: the namespace that holds every other
/// namespace's record (always present, never removable; its id is
/// [`NamespaceId::CATALOG`]).
pub use namespace::CATALOG_NAMESPACE;

/// Snapshot statistics returned by [`AsyncDb::stats`].
pub use db::stats::Stats;

/// Per-GC-run statistics returned by [`AsyncDb::garbage_collect`].
pub use db::stats::GCStats;

/// The storage engine's runtime counters and their serializable snapshot,
/// returned by [`AsyncDb::ops_metrics`]. Every other metric is in [`metrics`].
pub use metrics::{EngineMetrics, EngineMetricsSnapshot};

pub use db::wal::segmented_log::LogPosition;
/// Snapshot of WAL state returned by [`AsyncDb::wal_metadata`].
pub use db::wal::vector_index_wal::{VectorIndexWalHolder, VectorIndexWalPosition, VectorIndexWalSegment, VectorIndexWalStats};
pub use db::wal::{WalMetadata, WalNamespaceProgress, WalSegmentState, WalStats};

/// Live LSM manifest snapshot returned by [`AsyncDb::lsm_manifests`].
pub use storage::lsm::manifest::LsmManifest;

/// Per-bucket entry inside a [`ManifestLevel`].
pub use storage::lsm::manifest::ManifestBucket;
/// Per-file entry inside a [`ManifestBucket`].
pub use storage::lsm::manifest::ManifestFile;
/// Per-level entry in an [`LsmManifest`].
pub use storage::lsm::manifest::ManifestLevel;
/// In-memory (non-SSTable) LSM statistics, returned by [`AsyncDb::lsm_runtime_stats`].
pub use storage::lsm::tree::LSMStats;

/// Per-bucket value-log metadata returned by [`AsyncDb::value_log_shard_stats`].
pub use storage::value_log::ValueLogMetadata;

/// Physical (on-disk) value-log shard footprint, returned by
/// [`AsyncDb::value_log_physical_stats`].
pub use storage::value_log::sharded::ShardPhysicalStats;

/// Per-page value-log garbage breakdown, returned by [`AsyncDb::value_log_segment_stats`].
pub use storage::value_log::SegmentStats;

// ── Document store (folded layer) ─────────────────────────────────────────────
//
// The full `doc_store` and `semantic_search` module trees are public modules
// above (`minnal_db::doc_store::…`, `minnal_db::semantic_search::…`). These
// re-export the most-used document-store types at the crate root for ergonomics.
// Engine diagnostic types (`KVError`, `Stats`, manifests, …) are intentionally
// NOT re-listed here — they already live at the crate root.
#[cfg(feature = "doc-store")]
pub use doc_store::{
    AttributeDef, AttributeType, AuditEvent, AuditRecord, BuildStatus, CursorPage, DocId, DocStore, DocStoreError, DocStoreSchema,
    FieldBuildProgress, FieldValue, FieldValuesPage, IndexKind, IndexSpec, IndexType, JobRecord, KeyType, KvKeyType, KvStoreSchema, KvValueType,
    LifecycleConfig, MAX_INDICES, MAX_LIST_VALUES, MAX_STR_KEY_LEN, MetricsHistory, NamespaceState, Page, Pagination, SchemaAmendment, SchemaError,
    StoreType, StrKey,
};

// Document-store types that only exist alongside `semantic-search`.
#[cfg(all(feature = "doc-store", feature = "semantic-search"))]
pub use doc_store::{QueueEntry, QueueEntryKind, ReindexStats, SemanticSearchContext, VecReindexProgress, VectorIndexConfig, VectorReindexOutcome};

// ── rkyv re-exports (for typed API) ──────────────────────────────────────────

/// Re-exported rkyv derive macros so users can `#[derive(Archive, Serialize, Deserialize)]`
/// without adding rkyv as a direct dependency.
pub mod rkyv_derives {
    pub use rkyv::{Archive, Deserialize, Serialize};
}

/// Zero-copy access to an archived value, re-exported from rkyv.
///
/// Useful inside a field-index [`ExtractorFn`] over values written with
/// [`AsyncDb::put_typed`]: validate-and-borrow the archived struct, then pull out
/// the indexed field — no full deserialisation. Pair with [`rancor`] for the
/// error type, e.g. `access::<ArchivedT, rancor::Error>(bytes)`.
pub use rkyv::access;

/// rkyv's error-handling module, re-exported for use with [`access`].
pub use rkyv::rancor;

/// The archived form of a type `T`, re-exported from rkyv.
///
/// Spells the target type for [`access`] when no named `Archived*` struct is
/// generated — e.g. `access::<Archived<u64>, rancor::Error>(key_bytes)` to read
/// back a `u64` key written with [`AsyncDb::put_typed`].
pub use rkyv::Archived;

// ── LSM configuration ────────────────────────────────────────────────────────

/// LSM-tree configuration (compaction threshold, thread count, data dir).
pub mod lsm {
    pub use crate::storage::lsm::tree::LSMConfig;
}
