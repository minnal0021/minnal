//! The storage engine's counters: what reads, writes, flushes, compaction,
//! garbage collection and the two write-ahead logs have done since the process
//! started.
//!
//! Each namespace's `KVStore` / `LSMTree` owns its own [`EngineMetrics`]
//! (threaded in through a `OnceLock`), so counters are recorded **per
//! namespace**; a standalone store or tree (in tests) records nothing.
//! `Database` keeps one more instance for what belongs to no single namespace
//! (WAL GC, group commit, the vector index WAL) and for the final totals of
//! every dropped namespace, folded in so engine-wide sums never go down while
//! the process runs. The engine-wide snapshot is the sum of every live
//! namespace's snapshot and that instance
//! ([`Database::metrics_snapshot`](crate::db::database::Database)).
//!
//! Every counter is a `Relaxed` atomic on a path that does far more work, so
//! recording costs next to nothing. The list below is the only definition: the
//! struct, its snapshot, the folds and the stored history's ids all come from
//! it, so a counter cannot be left out of one of them. Each counter's id is its
//! name in the stored history (`system_metrics`): ids are never reused or
//! changed, and a new counter takes the next free one.

use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;

macro_rules! engine_counters {
    ($( $(#[$meta:meta])* $id:literal => $name:ident, )*) => {
        /// The engine's counters for one namespace (or the database's own
        /// instance). Snapshot with [`EngineMetrics::snapshot`].
        #[derive(Debug, Default)]
        pub struct EngineMetrics {
            $( $(#[$meta])* pub $name: AtomicU64, )*
        }

        /// A point-in-time copy of every [`EngineMetrics`] counter.
        #[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
        pub struct EngineMetricsSnapshot {
            $( $(#[$meta])* pub $name: u64, )*
        }

        impl EngineMetrics {
            /// Read every counter.
            pub fn snapshot(&self) -> EngineMetricsSnapshot {
                EngineMetricsSnapshot { $( $name: self.$name.load(Ordering::Relaxed), )* }
            }

            /// Add a snapshot into these counters. Used when a namespace is
            /// dropped: its final totals are folded into the database's own
            /// instance, so engine-wide sums stay monotonic.
            pub fn add_snapshot(&self, o: &EngineMetricsSnapshot) {
                $( self.$name.fetch_add(o.$name, Ordering::Relaxed); )*
            }
        }

        impl EngineMetricsSnapshot {
            /// Every counter's stored-history id and name, in definition order.
            pub const COUNTERS: &'static [(u16, &'static str)] = &[ $( ($id, stringify!($name)), )* ];

            /// Add every counter of `o` into `self`: the engine-wide view is the
            /// sum of every namespace's snapshot.
            pub fn accumulate(&mut self, o: &EngineMetricsSnapshot) {
                $( self.$name += o.$name; )*
            }

            /// Call `visit` with each counter's id and value.
            pub fn for_each(&self, mut visit: impl FnMut(u16, u64)) {
                $( visit($id, self.$name); )*
            }

            /// A snapshot with every counter set to its own id (tests).
            #[cfg(test)]
            fn numbered() -> Self {
                Self { $( $name: $id, )* }
            }
        }
    };
}

engine_counters! {
    // ── Reads (user-facing point reads, at `KVStore::get`) ──────────────
    /// Point reads by key.
    1 => reads,
    /// Point reads that found a live value.
    2 => read_hits,
    /// Point reads that found nothing (absent or deleted).
    3 => read_misses,
    /// Multi-key scans (range or prefix).
    4 => scans,
    /// Rows those scans returned.
    5 => scan_rows,

    // ── LSM point-lookup internals (`get_with_seq`; includes GC-guard reads) ─
    /// Point lookups through the LSM (at least `reads`: GC validation reads too).
    6 => lookups,
    /// Lookups answered by the active memtable (no lower layer read).
    7 => fast_path_hits,
    /// Lookups that scanned at least one Level-0 file.
    8 => l0_probes,
    /// Lookups that scanned the Level-1 file (not bloom-rejected).
    9 => l1_probes,
    /// L1 lookups short-circuited by the bloom filter ("definitely absent").
    10 => bloom_rejects,
    /// L0 files a point lookup skipped unread: the key is outside the file's
    /// key range or its bloom filter says "definitely absent".
    11 => l0_bloom_rejects,
    /// SSTable lookups whose sparse-index hint failed validation, so the scan
    /// restarted from the head of the file. Correct but slow. Expected only
    /// briefly for L1 while a compaction swaps the file; a steady rate means
    /// the index offsets disagree with the files.
    12 => sparse_hint_rejects,

    // ── Writes ──────────────────────────────────────────────────────────
    /// WAL-backed upserts.
    13 => puts,
    /// WAL-backed deletes.
    14 => deletes,
    /// `merge` calls. Counts every attempt, including those the closure
    /// aborted or resolved to a no-op, so `merges` minus the merges that wrote
    /// is how often a merge cost a read but no fsync. A merge that does write
    /// also bumps `puts` or `deletes`.
    15 => merges,
    /// Upserts that skipped every log.
    16 => no_wal_puts,
    /// Deletes that skipped every log.
    17 => no_wal_deletes,
    /// Bytes appended to the main WAL.
    18 => wal_bytes_appended,
    /// WAL-backed writes (each returns once an fsync covers it; concurrent
    /// writes share fsyncs, see `wal_commit_rounds`).
    19 => wal_writes,
    /// In-memory applies that failed after retry (data still durable in the WAL).
    20 => apply_failures,

    // ── Field-index changes (queued by writes, applied off the write path) ─
    /// Field-index changes writes queued (one per field a write changed).
    21 => index_changes_queued,
    /// Queued changes the field-index worker applied.
    22 => index_changes_applied_by_worker,
    /// Queued changes writers applied themselves: a queue past its cap (the
    /// worker behind), no worker running, or a field reindex. A steady rate
    /// with the worker running means it cannot keep up.
    23 => index_changes_applied_by_writers,
    /// Queued changes the index checkpoint or `sync_field_indexes` applied.
    24 => index_changes_applied_by_barriers,
    /// Batches the field-index worker applied, one per hold of a field's lock.
    25 => index_apply_batches,

    // ── Flush / compaction ──────────────────────────────────────────────
    /// Memtables flushed to Level 0.
    26 => memtable_flushes,
    /// Level-0 to Level-1 compactions.
    27 => l0_l1_compactions,
    /// Bytes those compactions merged.
    28 => compaction_bytes_merged,
    /// Milliseconds spent compacting.
    29 => compaction_duration_ms,

    // ── Garbage collection ──────────────────────────────────────────────
    /// Value-log GC passes.
    30 => vlog_gc_runs,
    /// Milliseconds spent in value-log GC.
    31 => vlog_gc_duration_ms,
    /// Value-log segment files GC has unlinked.
    32 => vlog_segments_reclaimed,
    /// Bytes returned to the filesystem by unlinking those segments.
    33 => vlog_gc_bytes_reclaimed,
    /// Bytes of survivors GC rewrote to relocate them out of those segments:
    /// the cost of the pass. `bytes_rewritten / bytes_reclaimed` is GC's write
    /// amplification; it should sit near 1, and a value far above it means GC
    /// keeps relocating data it cannot free.
    34 => vlog_gc_bytes_rewritten,
    /// Main-WAL GC passes (engine-global).
    35 => wal_gc_runs,
    /// Main-WAL segments GC deleted (engine-global).
    36 => wal_segments_deleted,
    /// Main-WAL fsyncs issued by commit rounds (engine-global). Each covers
    /// every write appended before it started.
    37 => wal_commit_rounds,
    /// Writes that waited for a commit round (engine-global);
    /// `wal_commit_writes / wal_commit_rounds` is the average round size.
    38 => wal_commit_writes,

    // ── Vector index WAL (engine-global: only the database's own instance) ──
    /// Records appended to the vector index WAL.
    39 => vector_wal_appends,
    /// Bytes appended to the vector index WAL (frames included).
    40 => vector_wal_bytes_appended,
    /// Vector index WAL fsyncs: one per `sync` that had anything to make durable.
    41 => vector_wal_fsyncs,
    /// Vector index WAL syncs a memtable flush asked for because its namespace
    /// had unsynced records (each also counts in `vector_wal_fsyncs` if it
    /// fsynced).
    42 => vector_wal_flush_syncs,
    /// Vector index WAL GC passes.
    43 => vector_wal_gc_runs,
    /// Vector index WAL segments deleted by GC.
    44 => vector_wal_segments_deleted,
    /// Flushes of a namespace that held the vector index WAL's retired cut back.
    45 => vector_wal_pin_flushes,
    /// Vector index WAL records replayed into memtables at open.
    46 => vector_wal_records_replayed,
    /// Vector index WAL records skipped at open: their namespace was dropped.
    47 => vector_wal_records_skipped,
}

impl EngineMetrics {
    /// Record a user-facing point read and whether it found a live value.
    #[inline]
    pub fn record_read(&self, hit: bool) {
        self.reads.fetch_add(1, Ordering::Relaxed);
        if hit {
            self.read_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.read_misses.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record a multi-key scan and how many rows it returned.
    #[inline]
    pub fn record_scan(&self, rows: u64) {
        self.scans.fetch_add(1, Ordering::Relaxed);
        self.scan_rows.fetch_add(rows, Ordering::Relaxed);
    }

    /// Add one to `counter`.
    #[inline]
    pub fn bump(counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
    }

    /// Add `n` to `counter`.
    #[inline]
    pub fn add(counter: &AtomicU64, n: u64) {
        counter.fetch_add(n, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counter_ids_are_unique_and_below_the_other_counters() {
        let mut ids: Vec<u16> = EngineMetricsSnapshot::COUNTERS.iter().map(|(id, _)| *id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), EngineMetricsSnapshot::COUNTERS.len(), "duplicate counter id");
        assert!(ids.iter().all(|id| (1..crate::metrics::catalog::OTHER_COUNTERS_START).contains(id)));
    }

    #[test]
    fn fold_accumulate_and_visit_cover_every_counter() {
        let numbered = EngineMetricsSnapshot::numbered();
        let m = EngineMetrics::default();
        m.add_snapshot(&numbered);
        m.add_snapshot(&numbered);
        let mut twice = numbered.clone();
        twice.accumulate(&numbered);
        assert_eq!(m.snapshot(), twice, "a counter is missing from a fold");
        let mut seen = Vec::new();
        numbered.for_each(|id, value| {
            assert_eq!(u64::from(id), value, "visitor pairs a counter with the wrong id");
            seen.push(id);
        });
        assert_eq!(seen.len(), EngineMetricsSnapshot::COUNTERS.len());
    }
}
