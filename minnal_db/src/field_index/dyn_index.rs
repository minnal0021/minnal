//! The type-erased field index the database stores.
//!
//! [`DynFieldIndex`] provides a uniform mutation interface over the
//! mmap-backed [`FieldIndex`] variants.  Persistence is handled directly by
//! the underlying `BlobStore` mmap files; use `open` / `flush` to
//! open or flush a file-backed index.
//!
//! The value→slot-id mapping (the "keymap") is persisted in a second
//! `BlobStore` under a `keymap/` subdirectory.  Each entry maps
//! `slot_id (u128) → serialised value bytes`. A new value's entry is written
//! when the value first appears; a freed slot's entry is removed by
//! [`DynFieldIndex::spill`], together with its bitmap blob, so the keymap never
//! frees a slot whose old bitmap is still on disk.
//!
//! Bitmap changes are buffered in memory and written by `spill` (see
//! [`FieldIndex`]'s *Changes are buffered in memory until the next spill*
//! section); [`DynFieldIndex::flush`] spills and then syncs both stores.
//!
//! # Crash safety — each store is crash-ordered, the pair is reconciled at open
//!
//! A [`DynFieldIndex`] spans **two** `BlobStore`s — the bitmap store
//! (`slot_id → RoaringBitmap`) and the keymap store (`slot_id → value bytes`).
//! Within each store a spill is crash-ordered: new blobs are appended and the
//! value region synced *before* any slot points at them, and slots carry a
//! checksum, so a crash never leaves a slot pointing at bytes that did not
//! reach disk (see `BlobStore`'s *Write order* section).
//!
//! There is **no marker tying the two stores to one logical point**, so after
//! a crash one can be ahead of the other: a value's keymap entry on disk with
//! no bitmap, or a bitmap no value maps to. [`DynFieldIndex::open`] reconciles
//! the pair before returning (drops values with no bitmap, removes bitmaps no
//! value maps to, and starts new slot ids above both), so an opened index is
//! always self-consistent. Entries a store dropped as damaged are counted in
//! [`DynFieldIndex::damaged_at_open`].
//!
//! What open cannot restore is *content*: rows changed after the last durable
//! spill, and rows of a value dropped by reconciliation. That is the
//! **owner's** job — the field index is a derived, reconstructable structure.
//! In `minnal_db`, `run_index_checkpoint` syncs both stores and only *then*
//! records the WAL offset (`IndexManager::checkpoint_fields`); on open it
//! replays every WAL entry since that offset on top of the loaded index, and a
//! non-zero `damaged_at_open` makes it record a full-rebuild gap
//! (`GapCause::DamagedIndexFile`).
//!
//! **Standalone users must provide their own replay** (e.g. an external log
//! from their last flush). An index-level marker is intentionally **not**
//! provided here because it would duplicate the owner's WAL-offset checkpoint.
//!

mod changes;
mod persist;

use std::collections::BTreeMap;
use std::path::Path;

use crate::field_index::RoaringBitmap;
use crate::field_index::blob_store::{BlobLayout, BlobStore};
use crate::field_index::typed_index::{FieldIndex, Reserved, SpillStage};
use crate::field_index::value::{IndexFieldType, IndexValue, IndexValueType};

// ── DynFieldIndex ──────────────────────────────────────────────────────────

/// On-disk blob growth/waste metrics for one field index, returned by
/// [`DynFieldIndex::blob_stats`]. `*_logical_bytes` is everything ever appended
/// (live + stale); `*_live_bytes` is what survives compaction; the difference is
/// reclaimable dead space. `*_waste_ratio` is `dead / logical`. The bitmap store
/// is the one that balloons under low-cardinality write amplification; track it
/// to guardrail against runaway disk use between compactions.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct IndexBlobStats {
    /// Number of distinct values currently indexed.
    pub distinct_values: usize,
    pub bitmap_logical_bytes: u64,
    pub bitmap_live_bytes: u64,
    pub bitmap_waste_ratio: f64,
    pub keymap_logical_bytes: u64,
    pub keymap_live_bytes: u64,
    pub keymap_waste_ratio: f64,
}

/// Inner (private) typed storage — one variant per supported value type.
pub(crate) enum DynFieldIndexInner {
    Bool(FieldIndex<bool>),
    Int(FieldIndex<i64>),
    Str(FieldIndex<String>),
}

/// One row's change to a field, for
/// [`DynFieldIndex::apply_without_spill`]. A value of `None` is an absent field:
/// the row is then under the *absent* entry instead of a value's.
#[derive(Debug, Clone, Copy)]
pub enum RowChange<'a> {
    /// Move the row from `old`'s entries to `new`'s ([`DynFieldIndex::update`]).
    /// Entries in both are left alone.
    Update {
        old: Option<&'a IndexValue>,
        new: Option<&'a IndexValue>,
    },
    /// Make this the row's only value ([`DynFieldIndex::set`]).
    Set(Option<&'a IndexValue>),
    /// Add the row under this value, for a row in no entry ([`DynFieldIndex::insert`]).
    Insert(Option<&'a IndexValue>),
    /// Take the row out of this value's entries ([`DynFieldIndex::remove`]).
    Remove(Option<&'a IndexValue>),
    /// Take the row out of every entry ([`DynFieldIndex::remove_all_for_row`]).
    RemoveAll,
}

/// Type-erased field index backed by mmap `BlobStore` instances.
///
/// Two stores are involved:
/// - **bitmap store** (`blobs.keys` / `blobs.vals`) — holds the per-value
///   [`RoaringBitmap`] data, managed by the inner [`FieldIndex`].
/// - **keymap store** (`keymap/blobs.keys` / `keymap/blobs.vals`) — maps each
///   `slot_id` to the serialised field value so the `BTreeMap<V, u128>`
///   ordering can be rebuilt on open.
///
/// For ephemeral (test) use, create with `new` — no keymap store is
/// allocated.  For persistent use, open the index directory with `open`
/// and flush changes with `flush`.
pub struct DynFieldIndex {
    pub(crate) inner: DynFieldIndexInner,
    /// Whether the field holds a list of values.
    list: bool,
    /// Mmap-backed keymap store: `slot_id → serialised V`.
    /// `None` for anonymous (in-memory) indexes.
    keymap_store: Option<BlobStore>,
    /// Keymap entries for new values, written by the next spill (with the
    /// same crash ordering as the bitmaps).
    keymap_pending: Vec<(u128, Vec<u8>)>,
    /// Slots freed by the last spill commit. Their keymap entries are removed
    /// by the next commit, after the bitmap removals are durable, so a crash
    /// can never leave a free slot id whose old bitmap is still on disk.
    keymap_free_next: Vec<u128>,
    /// True between [`stage`](Self::stage) and [`commit`](Self::commit) /
    /// [`abort`](Self::abort). No other spill may run meanwhile.
    stage_in_flight: bool,
    /// Entries dropped as damaged when the stores were opened.
    damaged_at_open: usize,
}

/// A spill in progress: [`DynFieldIndex::stage`] returns it, and
/// [`DynFieldIndex::commit`] or [`DynFieldIndex::abort`] consumes it.
#[derive(Debug)]
pub struct DynSpillStage {
    field: SpillStage,
    keymap_sets: Vec<(u128, u64, u32)>,
    keymap_pending: Vec<(u128, Vec<u8>)>,
    keymap_removals: Vec<u128>,
}

impl DynFieldIndex {
    /// Create an empty, anonymous (in-memory) index of the given type.
    pub fn new(field_type: impl Into<IndexFieldType>) -> Self {
        let field_type = field_type.into();
        let inner = match field_type.value {
            IndexValueType::Bool => DynFieldIndexInner::Bool(FieldIndex::new()),
            IndexValueType::Int => DynFieldIndexInner::Int(FieldIndex::new()),
            IndexValueType::Str => DynFieldIndexInner::Str(FieldIndex::new()),
        };
        Self::with_parts(inner, field_type.list, None)
    }

    fn with_parts(inner: DynFieldIndexInner, list: bool, keymap_store: Option<BlobStore>) -> Self {
        Self {
            inner,
            list,
            keymap_store,
            keymap_pending: Vec::new(),
            keymap_free_next: Vec::new(),
            stage_in_flight: false,
            damaged_at_open: 0,
        }
    }

    /// Charge this field's overlay to a shared budget (normally the database's).
    pub fn set_overlay_budget(&mut self, budget: std::sync::Arc<crate::field_index::IndexOverlayBudget>) {
        match &mut self.inner {
            DynFieldIndexInner::Bool(fi) => fi.set_overlay_budget(budget),
            DynFieldIndexInner::Int(fi) => fi.set_overlay_budget(budget),
            DynFieldIndexInner::Str(fi) => fi.set_overlay_budget(budget),
        }
    }

    /// The budget this field's overlay is charged against.
    pub fn overlay_budget(&self) -> &std::sync::Arc<crate::field_index::IndexOverlayBudget> {
        match &self.inner {
            DynFieldIndexInner::Bool(fi) => fi.overlay_budget(),
            DynFieldIndexInner::Int(fi) => fi.overlay_budget(),
            DynFieldIndexInner::Str(fi) => fi.overlay_budget(),
        }
    }

    /// Heap bytes this field's overlay holds (changes not yet spilled).
    pub fn overlay_bytes(&self) -> u64 {
        match &self.inner {
            DynFieldIndexInner::Bool(fi) => fi.overlay_bytes(),
            DynFieldIndexInner::Int(fi) => fi.overlay_bytes(),
            DynFieldIndexInner::Str(fi) => fi.overlay_bytes(),
        }
    }

    /// Fraction (`0.0..1.0`) of the bitmap value region that is reclaimable
    /// dead space: old copies of changed containers and directories, left behind
    /// when a spill appends their new copies.
    pub fn bitmap_waste_ratio(&self) -> f64 {
        match &self.inner {
            DynFieldIndexInner::Bool(fi) => fi.bitmap_waste_ratio(),
            DynFieldIndexInner::Int(fi) => fi.bitmap_waste_ratio(),
            DynFieldIndexInner::Str(fi) => fi.bitmap_waste_ratio(),
        }
    }

    /// Fraction (`0.0..1.0`) of the keymap value region that is reclaimable dead
    /// space. The keymap is written once per distinct value (not per document),
    /// so a fixed value set never bloats it — but under **distinct-value churn**
    /// (values that appear and are later fully removed, freeing their slot) the
    /// removed entries' bytes accumulate as dead space until compacted.
    pub fn keymap_waste_ratio(&self) -> f64 {
        self.keymap_store.as_ref().map_or(0.0, |ks| ks.waste_ratio())
    }

    /// Total reclaimable dead bytes across this field's bitmap **and** keymap
    /// stores — **O(1)** (incrementally tracked; see `BlobStore::dead_bytes`).
    ///
    /// This is the signal the write path checks against
    /// `index_blob_backpressure_bytes` to request an early index checkpoint,
    /// rather than the O(capacity) `bitmap_waste_ratio`. Both stores are summed
    /// because `maybe_compact` reclaims both.
    pub fn reclaimable_dead_bytes(&self) -> u64 {
        let bitmap = match &self.inner {
            DynFieldIndexInner::Bool(fi) => fi.bitmap_dead_bytes(),
            DynFieldIndexInner::Int(fi) => fi.bitmap_dead_bytes(),
            DynFieldIndexInner::Str(fi) => fi.bitmap_dead_bytes(),
        };
        bitmap.saturating_add(self.keymap_store.as_ref().map_or(0, |ks| ks.dead_bytes()))
    }

    /// Snapshot of this field's on-disk blob growth and reclaimable waste, for
    /// monitoring write amplification (each spill appends every changed
    /// container and a new directory per changed bitmap — see
    /// `index/CLAUDE.md`). Reads the header and every live slot's directory;
    /// decodes no container.
    pub fn blob_stats(&self) -> IndexBlobStats {
        let (bitmap_logical_bytes, bitmap_live_bytes) = match &self.inner {
            DynFieldIndexInner::Bool(fi) => fi.bitmap_blob_bytes(),
            DynFieldIndexInner::Int(fi) => fi.bitmap_blob_bytes(),
            DynFieldIndexInner::Str(fi) => fi.bitmap_blob_bytes(),
        };
        let (keymap_logical_bytes, keymap_live_bytes) = self.keymap_store.as_ref().map_or((0, 0), |ks| (ks.logical_bytes(), ks.live_bytes()));
        IndexBlobStats {
            distinct_values: self.distinct_count(),
            bitmap_logical_bytes,
            bitmap_live_bytes,
            bitmap_waste_ratio: self.bitmap_waste_ratio(),
            keymap_logical_bytes,
            keymap_live_bytes,
            keymap_waste_ratio: self.keymap_waste_ratio(),
        }
    }

    /// Compact the bitmap store and/or the keymap store whose waste ratio
    /// reaches `waste_threshold` (a fraction, `0.0..1.0`), reclaiming dead
    /// space. Returns `Ok(true)` if either store was compacted, `Ok(false)` if
    /// both were below threshold.
    ///
    /// The two stores key on the same slot IDs and tombstone the same slots
    /// together (a value's slot is freed in both when its bitmap empties), so
    /// compacting them independently keeps their live slot sets consistent.
    ///
    /// The caller is expected to [`flush`] afterwards to persist the shrink.
    ///
    /// [`flush`]: DynFieldIndex::flush
    pub fn maybe_compact(&mut self, waste_threshold: f64) -> std::io::Result<bool> {
        let mut compacted = false;
        if self.bitmap_waste_ratio() >= waste_threshold {
            match &mut self.inner {
                DynFieldIndexInner::Bool(fi) => fi.compact_bitmaps()?,
                DynFieldIndexInner::Int(fi) => fi.compact_bitmaps()?,
                DynFieldIndexInner::Str(fi) => fi.compact_bitmaps()?,
            };
            compacted = true;
        }
        if self.keymap_waste_ratio() >= waste_threshold
            && let Some(ks) = &mut self.keymap_store
        {
            ks.compact()?;
            compacted = true;
        }
        Ok(compacted)
    }

    /// Returns the type discriminant for this index.
    pub fn value_type(&self) -> IndexValueType {
        match &self.inner {
            DynFieldIndexInner::Bool(_) => IndexValueType::Bool,
            DynFieldIndexInner::Int(_) => IndexValueType::Int,
            DynFieldIndexInner::Str(_) => IndexValueType::Str,
        }
    }

    /// Whether the field holds a list of values.
    pub fn is_list(&self) -> bool {
        self.list
    }

    /// Whether no row is indexed, under a value or as absent.
    pub fn is_empty(&self) -> bool {
        match &self.inner {
            DynFieldIndexInner::Bool(fi) => fi.is_empty(),
            DynFieldIndexInner::Int(fi) => fi.is_empty(),
            DynFieldIndexInner::Str(fi) => fi.is_empty(),
        }
    }

    /// The rows whose documents have no value for the field.
    pub fn absent_rows(&self) -> RoaringBitmap {
        self.reserved_rows(Reserved::Absent)
    }

    fn reserved_rows(&self, entry: Reserved) -> RoaringBitmap {
        match &self.inner {
            DynFieldIndexInner::Bool(fi) => fi.reserved_rows(entry),
            DynFieldIndexInner::Int(fi) => fi.reserved_rows(entry),
            DynFieldIndexInner::Str(fi) => fi.reserved_rows(entry),
        }
    }

    fn insert_reserved(&mut self, entry: Reserved, row_ids: &[u128]) {
        match &mut self.inner {
            DynFieldIndexInner::Bool(fi) => fi.insert_reserved(entry, row_ids),
            DynFieldIndexInner::Int(fi) => fi.insert_reserved(entry, row_ids),
            DynFieldIndexInner::Str(fi) => fi.insert_reserved(entry, row_ids),
        }
    }

    fn remove_reserved(&mut self, entry: Reserved, row_id: u128) {
        match &mut self.inner {
            DynFieldIndexInner::Bool(fi) => fi.remove_reserved(entry, row_id),
            DynFieldIndexInner::Int(fi) => fi.remove_reserved(entry, row_id),
            DynFieldIndexInner::Str(fi) => fi.remove_reserved(entry, row_id),
        }
    }

    /// Returns the current number of distinct indexed values.
    pub fn distinct_count(&self) -> usize {
        match &self.inner {
            DynFieldIndexInner::Bool(fi) => fi.distinct_count(),
            DynFieldIndexInner::Int(fi) => fi.distinct_count(),
            DynFieldIndexInner::Str(fi) => fi.distinct_count(),
        }
    }

    /// Up to `limit` values above `after`, in order, each with its number of
    /// rows. A list field lists the elements of its lists. An `after` of another
    /// type than the field's lists nothing.
    pub fn values_after(&self, after: Option<&IndexValue>, limit: usize) -> Vec<(IndexValue, usize)> {
        fn wrap<V>(values: Vec<(V, usize)>, kind: fn(V) -> IndexValue) -> Vec<(IndexValue, usize)> {
            values.into_iter().map(|(v, rows)| (kind(v), rows)).collect()
        }
        match (&self.inner, after) {
            (DynFieldIndexInner::Bool(fi), None) => wrap(fi.values_after(None, limit), IndexValue::Bool),
            (DynFieldIndexInner::Bool(fi), Some(IndexValue::Bool(v))) => wrap(fi.values_after(Some(v), limit), IndexValue::Bool),
            (DynFieldIndexInner::Int(fi), None) => wrap(fi.values_after(None, limit), IndexValue::Int),
            (DynFieldIndexInner::Int(fi), Some(IndexValue::Int(v))) => wrap(fi.values_after(Some(v), limit), IndexValue::Int),
            (DynFieldIndexInner::Str(fi), None) => wrap(fi.values_after(None, limit), IndexValue::Str),
            (DynFieldIndexInner::Str(fi), Some(IndexValue::Str(v))) => wrap(fi.values_after(Some(v), limit), IndexValue::Str),
            _ => Vec::new(),
        }
    }

    /// Whether any bitmap blob has failed to load or store since this index was
    /// opened — i.e. a query may have silently dropped rows. The owner should
    /// rebuild this field from the WAL when this is `true`. Latches once set.
    /// See [`FieldIndex::corruption_detected`].
    pub fn corruption_detected(&self) -> bool {
        match &self.inner {
            DynFieldIndexInner::Bool(fi) => fi.corruption_detected(),
            DynFieldIndexInner::Int(fi) => fi.corruption_detected(),
            DynFieldIndexInner::Str(fi) => fi.corruption_detected(),
        }
    }
}

// ── tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod list_tests;
#[cfg(test)]
mod tests;
