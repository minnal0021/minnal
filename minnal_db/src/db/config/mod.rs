//! The engine's configuration (`DbConfig` and its parts). Defaults come from
//! `crate::defaults`; a config file maps onto it through `crate::config_file`.

use crate::defaults;
use crate::storage::lsm::tree::LSMConfig;
use std::path::PathBuf;
use std::time::Duration;

pub use crate::kv_store::SyncConfig;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScheduledTaskConfig {
    pub(crate) value_log_gc_interval: Duration,
    pub(crate) wal_gc_interval: Duration,
    pub(crate) lsm_compaction_interval: Duration,
    pub(crate) ttl_cleanup_interval: Duration,
    /// How often the index checkpoint worker runs.
    ///
    /// This sets the **crash-replay window**: after a crash, every field index
    /// replays the WAL from its last checkpoint, and that replay costs roughly
    /// 0.1 ms per distinct key in the window (rising with the store's size,
    /// because the cost tracks the bitmap being rewritten rather than the
    /// window). A 15-minute interval therefore meant a crash could face fifteen
    /// minutes of writes to replay — measured at 7-27 minutes to restart on a
    /// 16k-document store.
    ///
    /// It also bounds **WAL retention**: the index-replay watermark refuses to
    /// let WAL GC reclaim a segment a field still needs, so retention tracks
    /// this interval (see `ThresholdConfig::max_pinned_wal_segments`).
    ///
    /// The cost of a short interval is a flush of every field index plus a
    /// marker write (tmp + rename + two fsyncs) per field, per tick.
    pub(crate) index_checkpoint_interval: Duration,
    /// How long the field-index worker waits, once a write wakes it, before it
    /// applies what is queued: a burst of writes is applied in one pass, and
    /// the field's lock is taken once for it rather than once per write, so
    /// queries reading the field are interrupted less often. It is also the
    /// least time a query lags a write. Zero applies as soon as woken.
    pub(crate) index_apply_delay: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThresholdConfig {
    /// Percentage (`0..100`) of a **bucket** that may be garbage before GC runs
    /// on it at all. This is the *trigger*: it answers "is this namespace worth
    /// collecting yet?"
    pub value_log_waste_threshold: f64,
    /// Percentage (`0..100`) of an individual **sealed segment** that may be garbage
    /// before GC rewrites it. This is the *selection* rule, and it is a different
    /// question from the trigger above.
    ///
    /// Keep it **well below** `value_log_waste_threshold`. A segment under this
    /// threshold is treated as "clean" and left in place — its live records keep
    /// their pointers, and its garbage rides along, unreclaimed. If the two values
    /// were equal, garbage sitting just under the trigger could never be collected at
    /// all: every pass would skip those segments, report success, and reclaim almost
    /// nothing, while the same bytes keep the bucket over its trigger — GC on a
    /// treadmill. A lower threshold rewrites more segments (and their survivors) per
    /// pass but actually finishes the job.
    pub segment_gc_threshold: f64,
    /// Percentage (`0..100`) of garbage in a bucket's **active tail** segment at
    /// which GC seals the tail so it can be collected.
    ///
    /// The tail is normally off-limits (it is still being appended to). A large or
    /// busy namespace fills and rolls its tail on its own, sealing it; but a small
    /// or idle one may never fill a segment, so its garbage would sit in the tail
    /// forever — the waste trigger fires every interval, GC finds no *sealed*
    /// candidate, and reclaims nothing. Sealing the tail early costs a one-time
    /// rewrite of whatever is still live in it: at G% garbage it rewrites `(100-G)%`
    /// to free `G%`, so the breakeven (rewrite == freed) is 50%.
    ///
    /// `None` (the default) tracks [`value_log_waste_threshold`](Self::value_log_waste_threshold)
    /// — the same bar that decides a bucket is worth collecting also decides its tail
    /// is worth sealing, so garbage never strands between the two. Set `Some(pct)` to
    /// pin it (e.g. `50.0` to favour write-amplification over space). Resolve it with
    /// [`effective_tail_gc_min_garbage_pct`](Self::effective_tail_gc_min_garbage_pct).
    pub tail_gc_min_garbage_pct: Option<f64>,
    /// Percentage (`0..100`) of a field-index bitmap value region that may be
    /// dead space before the index checkpoint compacts it. The bitmap store is
    /// append-only: each time a field's buffered changes are written out (a
    /// *spill*), every changed container and a new directory for its bitmap are
    /// appended, and their previous copies become dead space; compaction
    /// reclaims it.
    pub index_blob_waste_threshold: f64,
    /// Absolute cap (bytes) on a single field index's reclaimable dead blob
    /// bytes before the write path requests an index checkpoint early (which
    /// compacts the field), instead of waiting for the next periodic tick.
    ///
    /// Dead bytes accrue per spill, not per write. Spills happen once per
    /// checkpoint and, between checkpoints, whenever the write buffers pass
    /// [`index_overlay_hard_bytes`](Self::index_overlay_hard_bytes), so this
    /// valve matters only when the buffers stay over the hard limit and spill
    /// on most writes.
    ///
    /// It is an absolute byte cap on purpose — a *ratio* trigger is useless
    /// here because a field with one large, often-rewritten bitmap crosses any
    /// ratio after a few spills and stays near 100%, so it would fire on nearly
    /// every write. Capping absolute dead bytes bounds the transient on-disk
    /// amplification to roughly this value per field, and it self-debounces:
    /// compaction resets the field's dead-byte count to 0. The count is O(1) to
    /// read, so the check is cheap on the hot write path (unlike
    /// `index_blob_waste_threshold`, which scans every slot).
    ///
    /// `0` disables the write-path valve. WAL replay at open still compacts
    /// inline on the default cap, since an unbounded replay could leave the
    /// database unable to open.
    pub index_blob_backpressure_bytes: u64,
    /// Soft limit (bytes) on the memory all of a database's field indexes hold
    /// in their write buffers (changed containers not yet written to their files).
    /// Crossing it requests an early index checkpoint, which writes every
    /// buffer out. Shared across fields, not per field.
    pub index_overlay_soft_bytes: u64,
    /// Hard limit (bytes) on the same memory. A write that leaves the total
    /// over it writes its own field's buffer out before returning, so the bound
    /// holds even if the checkpoint worker is slow or not running. Writing a
    /// buffer out appends it to the field's memory-mapped files and syncs them
    /// (values, then slots), on that writer's thread under the field's write
    /// lock — so a write that crosses this limit is slower than one that
    /// does not.
    /// A soft limit above this is clamped to it.
    pub index_overlay_hard_bytes: u64,
    /// Cap on how many fully-persisted WAL segments the **index-replay
    /// watermark** may hold back from WAL GC.
    ///
    /// WAL GC will not reclaim a segment an active field index still needs to
    /// replay after a crash. Normally that pin drains quickly: GC asks the
    /// checkpoint worker for an early checkpoint and defers a tick, so retention
    /// tracks checkpoint latency rather than the timer. If the checkpoint
    /// worker is disabled or wedged, nothing would ever advance the watermark and
    /// the WAL would grow without bound — so past this many pinned segments GC
    /// reclaims the oldest of them anyway.
    ///
    /// Doing so **knowingly strands part of a field index**: the backstop records
    /// a gap, which index health reports and a repair fixes (see
    /// `db/indexing/health.rs`). Counted in segments rather than bytes because it is
    /// GC's own unit of work. `0` disables the backstop, allowing unbounded
    /// pinned WAL — availability over disk, only for callers who know their
    /// checkpoint worker is healthy.
    pub max_pinned_wal_segments: u32,
}

impl ThresholdConfig {
    pub fn new(waste_threshold: f64) -> Self {
        Self {
            value_log_waste_threshold: waste_threshold,
            ..Self::default()
        }
    }

    /// The effective tail-seal bar: the explicit
    /// [`tail_gc_min_garbage_pct`](Self::tail_gc_min_garbage_pct) if set, otherwise the
    /// [`value_log_waste_threshold`](Self::value_log_waste_threshold) trigger it tracks.
    pub fn effective_tail_gc_min_garbage_pct(&self) -> f64 {
        self.tail_gc_min_garbage_pct.unwrap_or(self.value_log_waste_threshold)
    }

    /// Override the per-segment GC selection threshold (percentage `0..100`).
    pub fn with_segment_gc_threshold(mut self, threshold: f64) -> Self {
        self.segment_gc_threshold = threshold;
        self
    }

    /// Override the tail-seal bar (percentage `0..100`); `None` tracks the trigger.
    pub fn with_tail_gc_min_garbage_pct(mut self, threshold: Option<f64>) -> Self {
        self.tail_gc_min_garbage_pct = threshold;
        self
    }

    /// Override the field-index bitmap compaction threshold (percentage `0..100`).
    pub fn with_index_blob_waste_threshold(mut self, threshold: f64) -> Self {
        self.index_blob_waste_threshold = threshold;
        self
    }

    /// Override the index-checkpoint backpressure cap (bytes). See
    /// [`index_blob_backpressure_bytes`](Self::index_blob_backpressure_bytes).
    pub fn with_index_blob_backpressure_bytes(mut self, bytes: u64) -> Self {
        self.index_blob_backpressure_bytes = bytes;
        self
    }

    /// Override the field-index write-buffer limits (bytes). See
    /// [`index_overlay_soft_bytes`](Self::index_overlay_soft_bytes) and
    /// [`index_overlay_hard_bytes`](Self::index_overlay_hard_bytes).
    pub fn with_index_overlay_bytes(mut self, soft: u64, hard: u64) -> Self {
        self.index_overlay_soft_bytes = soft;
        self.index_overlay_hard_bytes = hard;
        self
    }

    /// Override the cap on WAL segments pinned by the index-replay watermark.
    /// See [`max_pinned_wal_segments`](Self::max_pinned_wal_segments).
    pub fn with_max_pinned_wal_segments(mut self, segments: u32) -> Self {
        self.max_pinned_wal_segments = segments;
        self
    }
}

impl Default for ThresholdConfig {
    fn default() -> Self {
        Self {
            value_log_waste_threshold: defaults::thresholds::VALUE_LOG_WASTE_THRESHOLD,
            segment_gc_threshold: defaults::thresholds::SEGMENT_GC_THRESHOLD,
            tail_gc_min_garbage_pct: defaults::thresholds::TAIL_GC_MIN_GARBAGE_PCT,
            index_blob_waste_threshold: defaults::thresholds::INDEX_BLOB_WASTE_THRESHOLD,
            index_blob_backpressure_bytes: defaults::thresholds::INDEX_BLOB_BACKPRESSURE_BYTES,
            index_overlay_soft_bytes: defaults::thresholds::INDEX_OVERLAY_SOFT_BYTES,
            index_overlay_hard_bytes: defaults::thresholds::INDEX_OVERLAY_HARD_BYTES,
            max_pinned_wal_segments: defaults::thresholds::MAX_PINNED_WAL_SEGMENTS,
        }
    }
}

impl Default for ScheduledTaskConfig {
    fn default() -> Self {
        Self {
            value_log_gc_interval: defaults::scheduled_tasks::VALUE_LOG_GC_INTERVAL,
            wal_gc_interval: defaults::scheduled_tasks::WAL_GC_INTERVAL,
            lsm_compaction_interval: defaults::scheduled_tasks::LSM_COMPACTION_INTERVAL,
            ttl_cleanup_interval: defaults::scheduled_tasks::TTL_CLEANUP_INTERVAL,
            index_checkpoint_interval: defaults::scheduled_tasks::INDEX_CHECKPOINT_INTERVAL,
            index_apply_delay: defaults::scheduled_tasks::INDEX_APPLY_DELAY,
        }
    }
}

impl ScheduledTaskConfig {
    pub fn new(value_log_gc_interval: Duration, wal_gc_interval: Duration, lsm_compaction_interval: Duration) -> Self {
        Self {
            value_log_gc_interval,
            wal_gc_interval,
            lsm_compaction_interval,
            ..Self::default()
        }
    }

    /// Set the TTL cleanup worker interval.
    pub fn with_ttl_cleanup_interval(mut self, interval: Duration) -> Self {
        self.ttl_cleanup_interval = interval;
        self
    }

    /// Set the index checkpoint interval. See
    /// [`index_checkpoint_interval`](Self::index_checkpoint_interval).
    pub fn with_index_checkpoint_interval(mut self, interval: Duration) -> Self {
        self.index_checkpoint_interval = interval;
        self
    }

    /// The configured index checkpoint interval.
    pub fn index_checkpoint_interval(&self) -> Duration {
        self.index_checkpoint_interval
    }

    /// Set the field-index worker's delay. See
    /// [`index_apply_delay`](Self::index_apply_delay).
    pub fn with_index_apply_delay(mut self, delay: Duration) -> Self {
        self.index_apply_delay = delay;
        self
    }

    /// The configured field-index worker delay.
    pub fn index_apply_delay(&self) -> Duration {
        self.index_apply_delay
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DbConfig {
    pub threshold_config: ThresholdConfig,
    pub sync_config: SyncConfig,
    pub scheduled_task_config: ScheduledTaskConfig,
    pub lsm_config: LSMConfig,
    /// Buckets the value log and the LSM tree of a namespace are split into,
    /// for a namespace created without a count of its own
    /// ([`NamespaceOptions`](crate::NamespaceOptions)). Each namespace keeps
    /// the count it was created with.
    pub num_buckets: usize,
    /// Maximum number of entries (including tombstones) in the in-memory skip list.
    pub skip_list_capacity: usize,
    /// Size of each new main-WAL segment in bytes (default 64 MiB, at most
    /// 4 GiB).
    ///
    /// Not fixed at creation: a WAL position is `(segment_id << 32) | byte`, so
    /// the size is not encoded in positions, existing segments keep the size
    /// they were created at, and new ones use whatever is configured now.
    pub wal_segment_size: u64,
    /// Size at which a value-log segment is sealed and a new one opened
    /// (default 256 MiB).
    ///
    /// It is **not** fixed at creation: no value pointer encodes a segment's size
    /// (only its id and a byte offset), so existing segments keep the size they
    /// were written at and new ones use whatever is configured now.
    ///
    /// Must be a multiple of 4096, at least 64 KiB, and at most 4 GiB (a record's
    /// offset within its segment is a `u32`).
    pub segment_size_bytes: u64,
    /// Directory for recovery fail-log files.
    /// `None` defaults to `<db_path>/fail_logs` at open time.
    pub fail_log_dir: Option<PathBuf>,
    /// Verify the per-record CRC32 of each value on **every read**.
    ///
    /// Values always carry a CRC on disk (written on the cheap write path);
    /// this flag controls whether reads re-verify it. Verifying catches silent
    /// corruption before a value is served, but adds a full CRC pass over the
    /// value to the read hot path — measurable for large values. Defaults to
    /// `false` (latency first); the SSTable-level CRC is always verified
    /// regardless of this flag.
    pub verify_checksums_on_read: bool,
}

impl Default for DbConfig {
    fn default() -> Self {
        Self {
            threshold_config: ThresholdConfig::default(),
            sync_config: SyncConfig::default(),
            scheduled_task_config: ScheduledTaskConfig::default(),
            lsm_config: LSMConfig::default(),
            num_buckets: defaults::sharding::NUM_BUCKETS,
            skip_list_capacity: defaults::memtable::MAX_CAPACITY,
            wal_segment_size: defaults::wal::SEGMENT_SIZE_BYTES,
            segment_size_bytes: defaults::value_log::SEGMENT_SIZE_BYTES,
            fail_log_dir: defaults::recovery::FAIL_LOG_DIR.map(PathBuf::from),
            verify_checksums_on_read: defaults::value_log::VERIFY_CHECKSUMS_ON_READ,
        }
    }
}

impl DbConfig {
    pub fn new(
        threshold_config: ThresholdConfig,
        scheduled_task_config: ScheduledTaskConfig,
        sync_config: SyncConfig,
        lsm_config: LSMConfig,
    ) -> Self {
        Self {
            threshold_config,
            sync_config,
            scheduled_task_config,
            lsm_config,
            ..Self::default()
        }
    }
}
