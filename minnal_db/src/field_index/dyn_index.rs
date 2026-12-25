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

    /// Open (or create) a file-backed index in `dir`.
    ///
    /// The keymap is persisted in a `keymap/` subdirectory as an mmap-backed
    /// `BlobStore`.  On open the entries are iterated to rebuild the
    /// in-memory `BTreeMap` ordering.
    pub fn open(field_type: impl Into<IndexFieldType>, dir: &Path) -> std::io::Result<Self> {
        let IndexFieldType { value: value_type, list } = field_type.into();
        let bitmaps = if BlobStore::exists(dir) {
            BlobStore::open_with(dir, BlobLayout::Directory)?
        } else {
            BlobStore::create_with(dir, BlobLayout::Directory)?
        };

        let keymap_dir = dir.join("keymap");

        let (inner, keymap_store) = if BlobStore::exists(&keymap_dir) {
            // ── open existing mmap-backed keymap ──────────────────────────
            let ks = BlobStore::open(&keymap_dir)?;
            let inner = match value_type {
                IndexValueType::Bool => {
                    let (ordering, next_slot) = rebuild_ordering_bool(&ks);
                    log::debug!(
                        "DynFieldIndex::open: Bool keymap rebuilt from mmap (ordering_len={}, next_slot={next_slot})",
                        ordering.len()
                    );
                    DynFieldIndexInner::Bool(FieldIndex::from_parts(ordering, bitmaps, next_slot))
                }
                IndexValueType::Int => {
                    let (ordering, next_slot) = rebuild_ordering_int(&ks);
                    log::debug!(
                        "DynFieldIndex::open: Int keymap rebuilt from mmap (ordering_len={}, next_slot={next_slot})",
                        ordering.len()
                    );
                    DynFieldIndexInner::Int(FieldIndex::from_parts(ordering, bitmaps, next_slot))
                }
                IndexValueType::Str => {
                    let (ordering, next_slot) = rebuild_ordering_str(&ks);
                    log::debug!(
                        "DynFieldIndex::open: Str keymap rebuilt from mmap (ordering_len={}, next_slot={next_slot})",
                        ordering.len()
                    );
                    DynFieldIndexInner::Str(FieldIndex::from_parts(ordering, bitmaps, next_slot))
                }
            };
            (inner, ks)
        } else {
            // ── fresh index — create empty keymap store ───────────────────
            log::debug!("DynFieldIndex::open: no keymap found — starting empty");
            std::fs::create_dir_all(&keymap_dir)?;
            let ks = BlobStore::create(&keymap_dir)?;
            let inner = match value_type {
                IndexValueType::Bool => DynFieldIndexInner::Bool(FieldIndex::from_parts(BTreeMap::new(), bitmaps, 0)),
                IndexValueType::Int => DynFieldIndexInner::Int(FieldIndex::from_parts(BTreeMap::new(), bitmaps, 0)),
                IndexValueType::Str => DynFieldIndexInner::Str(FieldIndex::from_parts(BTreeMap::new(), bitmaps, 0)),
            };
            (inner, ks)
        };

        let mut idx = Self::with_parts(inner, list, Some(keymap_store));
        idx.reconcile_at_open();
        Ok(idx)
    }

    /// Bring the bitmap store and the keymap into agreement after any crash.
    ///
    /// The two stores are written by separate in-place updates that the kernel
    /// may persist in any order, so after a crash either can be ahead:
    ///
    /// - a value whose bitmap slot is missing (its keymap entry reached disk,
    ///   its bitmap did not, or the bitmap's removal did and the keymap's did
    ///   not): dropped from the ordering and the keymap. WAL replay restores it
    ///   if it still has rows;
    /// - a bitmap slot no value maps to (the bitmap reached disk, the keymap
    ///   entry did not): removed.
    ///
    /// New slot ids start above every id either store holds, so an id is never
    /// reused while some store may still hold its old data. Damaged entries the
    /// stores dropped at open are counted in [`damaged_at_open`](Self::damaged_at_open).
    fn reconcile_at_open(&mut self) {
        fn reconcile<V: Ord + Clone>(fi: &mut FieldIndex<V>, ks: &mut BlobStore) -> usize {
            let damaged = fi.damaged_at_open() + ks.damaged_at_open();
            // The reserved entries have no value to agree with.
            let stored: std::collections::HashSet<u128> = fi.bitmaps_mut().keys().into_iter().filter(|s| !Reserved::holds(*s)).collect();
            let mapped: std::collections::HashSet<u128> = fi.slots().collect();
            let max_stored = stored.iter().copied().max();
            for (value, slot) in fi.mapped_values() {
                if !stored.contains(&slot) {
                    fi.forget_value(&value);
                    ks.remove_key(slot);
                }
            }
            for slot in stored.difference(&mapped) {
                fi.bitmaps_mut().remove_key(*slot);
            }
            if let Some(m) = max_stored {
                fi.raise_next_slot(m + 1);
            }
            damaged
        }
        let Some(ks) = &mut self.keymap_store else { return };
        self.damaged_at_open = match &mut self.inner {
            DynFieldIndexInner::Bool(fi) => reconcile(fi, ks),
            DynFieldIndexInner::Int(fi) => reconcile(fi, ks),
            DynFieldIndexInner::Str(fi) => reconcile(fi, ks),
        };
    }

    /// Entries the stores dropped as damaged at open (torn by a crash). Non-zero
    /// means rows are missing from this field and it must be rebuilt.
    pub fn damaged_at_open(&self) -> usize {
        self.damaged_at_open
    }

    /// Write the in-memory overlay to the stores ([`spill`](Self::spill)), then
    /// sync both stores to disk ([`sync`](Self::sync)).
    pub fn flush(&mut self) -> std::io::Result<()> {
        self.spill();
        self.sync()
    }

    /// Write every buffered change out, crash-ordered: [`stage`](Self::stage),
    /// [`sync_values`](Self::sync_values), [`commit`](Self::commit), then sync
    /// the key tables. Does nothing while the checkpoint has a stage in flight
    /// (it commits that stage itself, moments later).
    ///
    /// Used when the overlay budget's hard limit is crossed and by
    /// [`flush`](Self::flush). The index checkpoint runs the steps itself so it
    /// can sync without holding the write lock.
    pub fn spill(&mut self) {
        if self.stage_in_flight {
            return;
        }
        let stage = self.stage();
        if let Err(e) = self.sync_values() {
            // Committing now would point slots at blobs that may not be on disk.
            log::error!("DynFieldIndex::spill: syncing values failed, keeping the changes buffered: {e}");
            self.abort(stage);
            return;
        }
        self.commit(stage);
        if let Err(e) = self.sync_keys() {
            log::error!("DynFieldIndex::spill: syncing key tables failed: {e}");
        }
    }

    /// Phase 1 of a spill: append every buffered bitmap and keymap entry to the
    /// stores' value regions without pointing any slot at them. Reads keep
    /// using the overlay. Follow with [`sync_values`](Self::sync_values), then
    /// [`commit`](Self::commit) (or [`abort`](Self::abort) if the sync failed).
    pub fn stage(&mut self) -> DynSpillStage {
        debug_assert!(!self.stage_in_flight, "one spill stage at a time");
        self.stage_in_flight = true;
        let field = match &mut self.inner {
            DynFieldIndexInner::Bool(fi) => fi.stage(),
            DynFieldIndexInner::Int(fi) => fi.stage(),
            DynFieldIndexInner::Str(fi) => fi.stage(),
        };
        let keymap_pending = std::mem::take(&mut self.keymap_pending);
        let keymap_sets = match &mut self.keymap_store {
            Some(ks) => keymap_pending
                .iter()
                .map(|(slot, bytes)| {
                    let (offset, len) = ks.append_value(bytes);
                    (*slot, offset, len)
                })
                .collect(),
            None => Vec::new(),
        };
        DynSpillStage {
            field,
            keymap_sets,
            keymap_pending,
            keymap_removals: std::mem::take(&mut self.keymap_free_next),
        }
    }

    /// Sync both stores' value regions (between [`stage`](Self::stage) and
    /// [`commit`](Self::commit)). Takes `&self`, so it can run under a read lock.
    pub fn sync_values(&self) -> std::io::Result<()> {
        match &self.inner {
            DynFieldIndexInner::Bool(fi) => fi.sync_values()?,
            DynFieldIndexInner::Int(fi) => fi.sync_values()?,
            DynFieldIndexInner::Str(fi) => fi.sync_values()?,
        }
        if let Some(ks) = &self.keymap_store {
            ks.sync_values()?;
        }
        Ok(())
    }

    /// Phase 2 of a spill: point the slots at the staged blobs and drop the
    /// overlay entries that did not change meanwhile. Keymap entries of slots
    /// freed by the *previous* commit are removed now; this commit's freed
    /// slots wait for the next one.
    pub fn commit(&mut self, stage: DynSpillStage) {
        let freed = match &mut self.inner {
            DynFieldIndexInner::Bool(fi) => fi.commit(stage.field),
            DynFieldIndexInner::Int(fi) => fi.commit(stage.field),
            DynFieldIndexInner::Str(fi) => fi.commit(stage.field),
        };
        if let Some(ks) = &mut self.keymap_store {
            for (slot, offset, len) in stage.keymap_sets {
                ks.set_slot(slot, offset, len);
            }
            for slot in stage.keymap_removals {
                ks.remove_key(slot);
            }
            self.keymap_free_next.extend(freed);
        }
        self.stage_in_flight = false;
    }

    /// Give up a staged spill (its value sync failed): the overlay still holds
    /// every change, the staged keymap work is queued again, and the appended
    /// bytes become dead space.
    pub fn abort(&mut self, stage: DynSpillStage) {
        let mut pending = stage.keymap_pending;
        pending.append(&mut self.keymap_pending);
        self.keymap_pending = pending;
        let mut removals = stage.keymap_removals;
        removals.append(&mut self.keymap_free_next);
        self.keymap_free_next = removals;
        self.stage_in_flight = false;
    }

    /// Sync both stores' key tables (after [`commit`](Self::commit)): bitmaps
    /// first, then the keymap.
    pub fn sync_keys(&self) -> std::io::Result<()> {
        match &self.inner {
            DynFieldIndexInner::Bool(fi) => fi.sync_keys()?,
            DynFieldIndexInner::Int(fi) => fi.sync_keys()?,
            DynFieldIndexInner::Str(fi) => fi.sync_keys()?,
        }
        if let Some(ks) = &self.keymap_store {
            ks.sync_keys()?;
        }
        Ok(())
    }

    /// Sync both stores' memory maps to disk: what has been spilled, not the
    /// overlay. Takes `&self` so the index checkpoint can run it under a read
    /// lock after spilling under the write lock.
    ///
    /// Both stores' value regions are synced before either key table. There
    /// is no marker across the two stores, so a crash part-way can leave them
    /// skewed; [`open`](Self::open) reconciles that, and the owner's replay
    /// restores the rows. See the module-level *Crash safety* section.
    pub fn sync(&self) -> std::io::Result<()> {
        // Values of both stores before the key table of either.
        self.sync_values()?;
        self.sync_keys()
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

    /// Record that `row_id` has `value` for this field: under each element of a
    /// list, or the *empty* entry for an empty one. A list field takes only
    /// [`IndexValue::List`]s, a single-value field only scalars.
    ///
    /// If this is the first row for `value`, its new slot's keymap entry is
    /// queued and written by the next [`spill`](Self::spill), with the bitmaps.
    ///
    /// # Errors
    /// Returns an error string on type mismatch (runtime type of `value` does
    /// not match the variant this index was created with), or when the value is
    /// too large to index — the keymap stores the serialised value with a `u32`
    /// length, so a value at or beyond 4 GiB is **rejected with a clean error**
    /// rather than truncated/corrupted deep in the store. (Only a `Str` value can
    /// reach the limit; `Bool`/`Int` are 1/8 bytes.) The caller can log and skip
    /// the field; the document itself is unaffected.
    pub fn insert(&mut self, value: &IndexValue, row_id: u128) -> Result<(), String> {
        self.insert_many(value, std::slice::from_ref(&row_id))
    }

    /// Record that every row in `row_ids` has `value` for this field.
    ///
    /// Changes the value's in-memory bitmap once for the whole batch. WAL
    /// replay uses this because it knows its whole key set before it writes.
    ///
    /// Same type-mismatch and size errors as [`insert`](Self::insert). An empty
    /// `row_ids` is a no-op.
    pub fn insert_many(&mut self, value: &IndexValue, row_ids: &[u128]) -> Result<(), String> {
        self.insert_rows(Some(value), row_ids)
    }

    /// [`insert_many`](Self::insert_many), or for `None` record that the rows'
    /// documents have no value for this field.
    pub fn insert_rows(&mut self, value: Option<&IndexValue>, row_ids: &[u128]) -> Result<(), String> {
        let result = self.insert_rows_unspilled(value, row_ids);
        if result.is_ok() {
            self.spill_if_over_budget();
        }
        result
    }

    fn insert_rows_unspilled(&mut self, value: Option<&IndexValue>, row_ids: &[u128]) -> Result<(), String> {
        let Some(value) = value else {
            self.insert_reserved(Reserved::Absent, row_ids);
            return Ok(());
        };
        self.check_value(value)?;
        if value.scalars().is_empty() {
            self.insert_reserved(Reserved::Empty, row_ids);
        }
        for scalar in value.scalars() {
            self.insert_scalar(scalar, row_ids)?;
        }
        Ok(())
    }

    /// Whether this field can hold `value`, checked whole before any of a
    /// list's elements is indexed, so a refused list leaves nothing behind.
    fn check_value(&self, value: &IndexValue) -> Result<(), String> {
        let is_list = matches!(value, IndexValue::List(_));
        let fits = |v: &IndexValue| {
            matches!(
                (self.value_type(), v),
                (IndexValueType::Bool, IndexValue::Bool(_)) | (IndexValueType::Int, IndexValue::Int(_)) | (IndexValueType::Str, IndexValue::Str(_))
            )
        };
        if is_list != self.list || !value.scalars().iter().all(fits) {
            let holds = IndexFieldType {
                value: self.value_type(),
                list: self.list,
            };
            return Err(format!("type mismatch: index holds {holds} values but received {value:?}"));
        }
        value.scalars().iter().try_for_each(|v| check_value_size(v, u32::MAX as usize))
    }

    /// Add rows under one scalar that [`check_value`](Self::check_value) passed.
    fn insert_scalar(&mut self, value: &IndexValue, row_ids: &[u128]) -> Result<(), String> {
        if row_ids.is_empty() {
            return Ok(());
        }
        match (&mut self.inner, value) {
            (DynFieldIndexInner::Bool(idx), IndexValue::Bool(v)) => {
                let prev = idx.next_slot();
                idx.insert_many(*v, row_ids);
                if idx.next_slot() != prev && self.keymap_store.is_some() {
                    let slot_id = idx.slot_id_for(v).unwrap();
                    self.keymap_pending.push((slot_id, serialize_bool(*v)));
                }
            }
            (DynFieldIndexInner::Int(idx), IndexValue::Int(v)) => {
                let prev = idx.next_slot();
                idx.insert_many(*v, row_ids);
                if idx.next_slot() != prev && self.keymap_store.is_some() {
                    let slot_id = idx.slot_id_for(v).unwrap();
                    self.keymap_pending.push((slot_id, serialize_int(*v)));
                }
            }
            (DynFieldIndexInner::Str(idx), IndexValue::Str(v)) => {
                let prev = idx.next_slot();
                idx.insert_many(v.clone(), row_ids);
                if idx.next_slot() != prev && self.keymap_store.is_some() {
                    let slot_id = idx.slot_id_for(v).unwrap();
                    self.keymap_pending.push((slot_id, serialize_str(v)));
                }
            }
            _ => {
                return Err(format!(
                    "type mismatch: index holds {:?} values but received {:?}",
                    self.value_type(),
                    value
                ));
            }
        }
        Ok(())
    }

    /// Apply one row's `change` **without** the hard-limit spill every other
    /// write method ends with, for a caller that applies several changes and
    /// spills once after: the store's write path applies the changes writes
    /// queued (`kv_store/index_queue.rs`), then calls
    /// [`spill_if_over_budget`](Self::spill_if_over_budget). Errors as the
    /// matching method's.
    pub fn apply_without_spill(&mut self, row_id: u128, change: RowChange<'_>) -> Result<(), String> {
        let rows = std::slice::from_ref(&row_id);
        match change {
            RowChange::Update { old, new } => {
                if old == new {
                    return Ok(());
                }
                self.move_row(old, new, row_id)
            }
            RowChange::Set(value) => {
                self.remove_all_for_rows_unspilled(rows);
                self.insert_rows_unspilled(value, rows)
            }
            RowChange::Insert(value) => self.insert_rows_unspilled(value, rows),
            RowChange::Remove(value) => {
                self.remove_value(value, row_id);
                Ok(())
            }
            RowChange::RemoveAll => {
                self.remove_all_for_rows_unspilled(rows);
                Ok(())
            }
        }
    }

    /// Take the row out of `old`'s entries and put it under `new`'s, leaving
    /// alone the values both lists hold.
    fn move_row(&mut self, old: Option<&IndexValue>, new: Option<&IndexValue>, row_id: u128) -> Result<(), String> {
        let (Some(IndexValue::List(old_values)), Some(IndexValue::List(new_values))) = (old, new) else {
            self.remove_value(old, row_id);
            return self.insert_rows_unspilled(new, &[row_id]);
        };
        if old_values.is_empty() || new_values.is_empty() || self.check_value(&IndexValue::List(new_values.clone())).is_err() {
            self.remove_value(old, row_id);
            return self.insert_rows_unspilled(new, &[row_id]);
        }
        for gone in old_values.iter().filter(|v| !new_values.contains(v)) {
            self.remove_inner(gone, row_id);
        }
        for added in new_values.iter().filter(|v| !old_values.contains(v)) {
            self.insert_scalar(added, &[row_id])?;
        }
        Ok(())
    }

    /// Take the row out of every entry `value` puts it under.
    fn remove_value(&mut self, value: Option<&IndexValue>, row_id: u128) -> bool {
        match value {
            None => self.remove_reserved(Reserved::Absent, row_id),
            Some(IndexValue::List(values)) if values.is_empty() => self.remove_reserved(Reserved::Empty, row_id),
            Some(value) => return value.scalars().iter().fold(true, |ok, v| self.remove_inner(v, row_id) & ok),
        }
        true
    }

    /// Whether the shared overlay budget is over its hard limit, so the next
    /// [`spill_if_over_budget`](Self::spill_if_over_budget) would spill.
    pub fn over_hard_limit(&self) -> bool {
        self.overlay_budget().over_hard()
    }

    /// Enforce the overlay budget's hard limit: when the shared budget is over
    /// it after this field's write, spill this field before returning. Every
    /// write path (the store's write path, WAL replay, reindex) goes through
    /// these methods, so the bound holds wherever the index is changed; the
    /// store's write path calls it itself, once per batch of queued changes
    /// ([`apply_without_spill`](Self::apply_without_spill)).
    pub fn spill_if_over_budget(&mut self) {
        if self.overlay_budget().over_hard() && self.overlay_bytes() > 0 {
            let started = std::time::Instant::now();
            self.spill();
            self.overlay_budget().note_hard_spill(started.elapsed());
        }
    }

    /// Scalar update: make `value` the **only** value `row_id` holds for this
    /// field, clearing it from every other bucket first.
    ///
    /// This is the safe single-call API for single-valued fields: it is
    /// [`remove_all_for_row`](Self::remove_all_for_row) followed by
    /// [`insert`](Self::insert), so the row ends up under exactly one value and
    /// the caller cannot forget the clear step that a bare `insert` requires.
    /// For a list field `value` is the whole new list.
    ///
    /// # Errors
    /// Returns the same type-mismatch error as [`insert`](Self::insert). The row
    /// has already been cleared from all buckets when this returns `Err`, so a
    /// type mismatch leaves the field with no value for the row.
    pub fn set(&mut self, value: &IndexValue, row_id: u128) -> Result<(), String> {
        self.remove_all_for_row(row_id);
        self.insert(value, row_id)
    }

    /// Targeted scalar update when the caller knows `row_id`'s **previous** value
    /// for this field: move the row from `old`'s bucket to `new`'s.
    ///
    /// This is `O(1)` — it touches at most the two affected buckets — unlike
    /// [`set`](Self::set) / [`remove_all_for_row`](Self::remove_all_for_row),
    /// which scan **every** value bucket to find the row (`O(distinct values)`,
    /// painful for high-cardinality fields). The document layer already has the
    /// old document, so it can supply `old` and avoid the scan.
    ///
    /// Cases: `old == new` is a no-op (value unchanged); `None` is an absent
    /// field, so `new = None` moves the row to the *absent* entry and
    /// `old = None` takes it out of there (harmless for a row not in it). Between
    /// two lists only the values that differ are touched. Use this
    /// only when `old` is **known correct** — if it is stale the row would be
    /// left in its real old bucket; callers that can't be sure should fall back
    /// to [`set`](Self::set) / [`remove_all_for_row`](Self::remove_all_for_row).
    ///
    /// # Errors
    /// Type mismatch from the `new` insert (same as [`insert`](Self::insert));
    /// the `old` removal has already happened when this returns `Err`.
    pub fn update(&mut self, old: Option<&IndexValue>, new: Option<&IndexValue>, row_id: u128) -> Result<(), String> {
        if old == new {
            return Ok(());
        }
        let result = self.move_row(old, new, row_id);
        self.spill_if_over_budget();
        result
    }

    /// Remove `row_id` from the bucket for `value`.
    ///
    /// If the value's bitmap becomes empty, its slot (and keymap entry) is
    /// freed at the next [`spill`](Self::spill).
    ///
    /// Returns `false` on type mismatch.
    pub fn remove(&mut self, value: &IndexValue, row_id: u128) -> bool {
        let removed = self.remove_value(Some(value), row_id);
        self.spill_if_over_budget();
        removed
    }

    fn remove_inner(&mut self, value: &IndexValue, row_id: u128) -> bool {
        match (&mut self.inner, value) {
            (DynFieldIndexInner::Bool(idx), IndexValue::Bool(v)) => {
                idx.remove(*v, row_id);
                true
            }
            (DynFieldIndexInner::Int(idx), IndexValue::Int(v)) => {
                idx.remove(*v, row_id);
                true
            }
            (DynFieldIndexInner::Str(idx), IndexValue::Str(v)) => {
                idx.remove(v.clone(), row_id);
                true
            }
            _ => false,
        }
    }

    /// Remove `row_id` from every value bucket it appears in.
    ///
    /// Slots whose bitmaps become empty are freed at the next
    /// [`spill`](Self::spill).
    pub fn remove_all_for_row(&mut self, row_id: u128) {
        self.remove_all_for_rows(std::slice::from_ref(&row_id));
    }

    /// Clear every row in `row_ids` from every bucket it occupies.
    ///
    /// One membership probe and at most one change per bucket for the whole
    /// batch; the single-row form probes every bucket once per row. Used by WAL
    /// replay, which clears its whole affected row set in one go.
    pub fn remove_all_for_rows(&mut self, row_ids: &[u128]) {
        self.remove_all_for_rows_unspilled(row_ids);
        self.spill_if_over_budget();
    }

    fn remove_all_for_rows_unspilled(&mut self, row_ids: &[u128]) {
        match &mut self.inner {
            DynFieldIndexInner::Bool(idx) => idx.remove_all_for_rows(row_ids),
            DynFieldIndexInner::Int(idx) => idx.remove_all_for_rows(row_ids),
            DynFieldIndexInner::Str(idx) => idx.remove_all_for_rows(row_ids),
        };
    }

    /// Call `f` with bitmaps that together hold every row whose document has a
    /// value for the field, an empty list included: all of them but the absent
    /// ones ([`absent_rows`](Self::absent_rows)).
    pub fn for_each_bitmap(&self, mut f: impl FnMut(&RoaringBitmap)) {
        if self.list {
            f(&self.reserved_rows(Reserved::Empty));
        }
        match &self.inner {
            DynFieldIndexInner::Bool(fi) => {
                for (_, bm) in fi.iter() {
                    f(&bm);
                }
            }
            DynFieldIndexInner::Int(fi) => {
                for (_, bm) in fi.iter() {
                    f(&bm);
                }
            }
            DynFieldIndexInner::Str(fi) => {
                for (_, bm) in fi.iter() {
                    f(&bm);
                }
            }
        }
    }
}

// ── Value serialisation helpers ────────────────────────────────────────────
//
// Each value type has a simple byte encoding used in the keymap BlobStore.
// Format:
//   Bool → 1B  (0x00 or 0x01)
//   Int  → 8B  LE i64
//   Str  → raw UTF-8 bytes

#[inline]
/// Byte length the value occupies in the keymap store (its serialised form).
fn value_blob_len(value: &IndexValue) -> usize {
    match value {
        IndexValue::Bool(_) => 1,
        IndexValue::Int(_) => 8,
        IndexValue::Str(s) => s.len(),
        IndexValue::List(values) => values.iter().map(value_blob_len).sum(),
    }
}

/// Reject an indexed value whose serialised form exceeds `max_bytes` (the keymap
/// store's `u32` length limit in production). Returns a clean error instead of
/// letting the length truncate to `u32` and corrupt the store. `max_bytes` is a
/// parameter so the bound can be exercised in tests without a multi-GiB value.
fn check_value_size(value: &IndexValue, max_bytes: usize) -> Result<(), String> {
    let len = value_blob_len(value);
    if len > max_bytes {
        return Err(format!("indexed field value of {len} bytes exceeds the {max_bytes}-byte index limit"));
    }
    Ok(())
}

fn serialize_bool(v: bool) -> Vec<u8> {
    vec![u8::from(v)]
}

#[inline]
fn serialize_int(v: i64) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}

#[inline]
fn serialize_str(v: &str) -> Vec<u8> {
    v.as_bytes().to_vec()
}

// ── Rebuild BTreeMap ordering from keymap BlobStore ────────────────────────

fn rebuild_ordering_bool(store: &BlobStore) -> (BTreeMap<bool, u128>, u128) {
    let mut map = BTreeMap::new();
    let mut max_slot: Option<u128> = None;
    for (slot_id, bytes) in store.iter_entries() {
        if bytes.is_empty() {
            continue;
        }
        let v = bytes[0] != 0;
        map.insert(v, slot_id);
        max_slot = Some(max_slot.map_or(slot_id, |m: u128| m.max(slot_id)));
    }
    let next_slot = max_slot.map_or(0, |m| m + 1);
    (map, next_slot)
}

fn rebuild_ordering_int(store: &BlobStore) -> (BTreeMap<i64, u128>, u128) {
    let mut map = BTreeMap::new();
    let mut max_slot: Option<u128> = None;
    for (slot_id, bytes) in store.iter_entries() {
        if bytes.len() < 8 {
            continue;
        }
        let v = i64::from_le_bytes(bytes[..8].try_into().unwrap());
        map.insert(v, slot_id);
        max_slot = Some(max_slot.map_or(slot_id, |m: u128| m.max(slot_id)));
    }
    let next_slot = max_slot.map_or(0, |m| m + 1);
    (map, next_slot)
}

fn rebuild_ordering_str(store: &BlobStore) -> (BTreeMap<String, u128>, u128) {
    let mut map = BTreeMap::new();
    let mut max_slot: Option<u128> = None;
    for (slot_id, bytes) in store.iter_entries() {
        let Ok(v) = String::from_utf8(bytes) else { continue };
        map.insert(v, slot_id);
        max_slot = Some(max_slot.map_or(slot_id, |m: u128| m.max(slot_id)));
    }
    let next_slot = max_slot.map_or(0, |m| m + 1);
    (map, next_slot)
}

// ── tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod list_tests;
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bool_insert_query() {
        let mut idx = DynFieldIndex::new(IndexValueType::Bool);
        idx.insert(&IndexValue::Bool(true), 1).unwrap();
        idx.insert(&IndexValue::Bool(false), 2).unwrap();
        idx.insert(&IndexValue::Bool(true), 3).unwrap();
        assert_eq!(idx.distinct_count(), 2);
    }

    #[test]
    fn test_int_insert_query() {
        let mut idx = DynFieldIndex::new(IndexValueType::Int);
        idx.insert(&IndexValue::Int(42), 10).unwrap();
        idx.insert(&IndexValue::Int(-7), 20).unwrap();
        idx.insert(&IndexValue::Int(42), 30).unwrap();
        assert_eq!(idx.distinct_count(), 2);
    }

    #[test]
    fn check_value_size_accepts_within_limit_and_rejects_over() {
        // Injectable limit lets us exercise the over-limit branch with a tiny
        // string instead of a 4 GiB one.
        assert!(check_value_size(&IndexValue::Str("ab".into()), 3).is_ok());
        assert!(check_value_size(&IndexValue::Str("abc".into()), 3).is_ok()); // boundary
        let err = check_value_size(&IndexValue::Str("abcd".into()), 3).unwrap_err();
        assert!(err.contains("exceeds the 3-byte"), "got: {err}");
        // Bool/Int are 1/8 bytes — never hit the (production-sized) limit.
        assert!(check_value_size(&IndexValue::Bool(true), 8).is_ok());
        assert!(check_value_size(&IndexValue::Int(-5), 8).is_ok());
    }

    #[test]
    fn insert_normal_values_are_within_the_u32_limit() {
        // A realistic value must pass the size guard on the real path.
        let mut idx = DynFieldIndex::new(IndexValueType::Str);
        assert!(idx.insert(&IndexValue::Str("active".into()), 1).is_ok());
        assert!(idx.set(&IndexValue::Str("archived".into()), 1).is_ok());
        assert!(
            idx.update(None, Some(&IndexValue::Str("done".into())), 2).is_ok(),
            "update goes through the same value-size guard"
        );
    }

    #[test]
    fn set_replaces_scalar_value_through_public_api() {
        // The scalar-update contract via the type-erased API: set() makes the
        // given value the row's only value for the field.
        let mut idx = DynFieldIndex::new(IndexValueType::Int);
        idx.set(&IndexValue::Int(42), 1).unwrap();
        idx.set(&IndexValue::Int(7), 1).unwrap(); // update row 1: 42 -> 7
        assert_eq!(query_int_eq(&idx, 7), vec![1], "row now matches its new value");
        assert!(query_int_eq(&idx, 42).is_empty(), "row no longer matches its old value");
        assert_eq!(idx.distinct_count(), 1, "no stale value bucket left behind");
    }

    #[test]
    fn update_moves_row_between_buckets_without_scanning() {
        let mut idx = DynFieldIndex::new(IndexValueType::Int);
        // Many distinct values so the row's value is unrelated to bucket count;
        // update must hit only the old + new buckets.
        for v in 0..100i64 {
            idx.insert(&IndexValue::Int(v), v as u128).unwrap();
        }
        // Row 5 currently has value 5; move it to a brand-new value 1000.
        idx.update(Some(&IndexValue::Int(5)), Some(&IndexValue::Int(1000)), 5).unwrap();
        assert_eq!(query_int_eq(&idx, 1000), vec![5]);
        assert!(query_int_eq(&idx, 5).is_empty(), "old value no longer matches the row");
        // Untouched rows are intact.
        assert_eq!(query_int_eq(&idx, 50), vec![50]);
    }

    #[test]
    fn update_unchanged_value_is_a_noop() {
        let mut idx = DynFieldIndex::new(IndexValueType::Int);
        idx.insert(&IndexValue::Int(7), 1).unwrap();
        let before = idx.distinct_count();
        // old == new ⇒ nothing changes, no bucket churn.
        idx.update(Some(&IndexValue::Int(7)), Some(&IndexValue::Int(7)), 1).unwrap();
        assert_eq!(query_int_eq(&idx, 7), vec![1]);
        assert_eq!(idx.distinct_count(), before);
    }

    #[test]
    fn update_none_to_some_is_a_fresh_insert() {
        let mut idx = DynFieldIndex::new(IndexValueType::Int);
        idx.update(None, Some(&IndexValue::Int(9)), 1).unwrap();
        assert_eq!(query_int_eq(&idx, 9), vec![1]);
    }

    #[test]
    fn update_some_to_none_removes_the_row() {
        let mut idx = DynFieldIndex::new(IndexValueType::Int);
        idx.insert(&IndexValue::Int(9), 1).unwrap();
        idx.update(Some(&IndexValue::Int(9)), None, 1).unwrap();
        assert!(query_int_eq(&idx, 9).is_empty());
        assert_eq!(idx.distinct_count(), 0, "emptied value bucket is dropped");
    }

    #[test]
    fn set_update_survives_reopen_with_keymap() {
        // A scalar update through set() must persist correctly: the emptied old
        // value's keymap entry is purged and the new one is durable across reopen.
        let dir = tempfile::TempDir::new().unwrap();
        {
            let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
            idx.set(&IndexValue::Int(42), 1).unwrap();
            idx.set(&IndexValue::Int(7), 1).unwrap();
            idx.flush().unwrap();
        }
        let idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
        assert_eq!(query_int_eq(&idx, 7), vec![1]);
        assert!(query_int_eq(&idx, 42).is_empty());
        assert_eq!(idx.distinct_count(), 1);
    }

    #[test]
    fn test_str_insert_query() {
        let mut idx = DynFieldIndex::new(IndexValueType::Str);
        idx.insert(&IndexValue::Str("hello".into()), 1).unwrap();
        idx.insert(&IndexValue::Str("world".into()), 2).unwrap();
        idx.insert(&IndexValue::Str("hello".into()), 3).unwrap();
        assert_eq!(idx.distinct_count(), 2);
    }

    #[test]
    fn test_remove_all_for_row() {
        let mut idx = DynFieldIndex::new(IndexValueType::Int);
        idx.insert(&IndexValue::Int(1), 100).unwrap();
        idx.insert(&IndexValue::Int(2), 100).unwrap();
        idx.insert(&IndexValue::Int(1), 200).unwrap();
        idx.remove_all_for_row(100);
        assert_eq!(idx.distinct_count(), 1);
    }

    #[test]
    fn test_type_mismatch_returns_error() {
        let mut idx = DynFieldIndex::new(IndexValueType::Bool);
        assert!(idx.insert(&IndexValue::Int(5), 1).is_err());
    }

    #[test]
    fn test_insert_many_distinct_values() {
        let mut idx = DynFieldIndex::new(IndexValueType::Int);
        for i in 0..10_000i64 {
            idx.insert(&IndexValue::Int(i), i as u128).unwrap();
        }
        assert_eq!(idx.distinct_count(), 10_000);
    }

    #[test]
    fn distinct_count_counts_unique_values_not_total_rows() {
        let mut idx = DynFieldIndex::new(IndexValueType::Str);
        assert_eq!(idx.distinct_count(), 0);
        idx.insert(&IndexValue::Str("a".into()), 1).unwrap();
        idx.insert(&IndexValue::Str("a".into()), 2).unwrap();
        assert_eq!(idx.distinct_count(), 1);
        idx.insert(&IndexValue::Str("b".into()), 3).unwrap();
        assert_eq!(idx.distinct_count(), 2);
    }

    #[test]
    fn test_open_flush_roundtrip_int() {
        let dir = tempfile::TempDir::new().unwrap();
        {
            let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
            idx.insert(&IndexValue::Int(42), 10).unwrap();
            idx.insert(&IndexValue::Int(-7), 20).unwrap();
            idx.flush().unwrap();
        }
        let idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
        assert_eq!(idx.distinct_count(), 2);
    }

    #[test]
    fn test_open_flush_roundtrip_str() {
        let dir = tempfile::TempDir::new().unwrap();
        {
            let mut idx = DynFieldIndex::open(IndexValueType::Str, dir.path()).unwrap();
            idx.insert(&IndexValue::Str("hello".into()), 1).unwrap();
            idx.insert(&IndexValue::Str("world".into()), 2).unwrap();
            idx.flush().unwrap();
        }
        let idx = DynFieldIndex::open(IndexValueType::Str, dir.path()).unwrap();
        assert_eq!(idx.distinct_count(), 2);
    }

    #[test]
    fn test_open_flush_roundtrip_bool() {
        let dir = tempfile::TempDir::new().unwrap();
        {
            let mut idx = DynFieldIndex::open(IndexValueType::Bool, dir.path()).unwrap();
            idx.insert(&IndexValue::Bool(true), 1).unwrap();
            idx.insert(&IndexValue::Bool(false), 2).unwrap();
            idx.flush().unwrap();
        }
        let idx = DynFieldIndex::open(IndexValueType::Bool, dir.path()).unwrap();
        assert_eq!(idx.distinct_count(), 2);
    }

    #[test]
    fn blob_stats_surfaces_low_cardinality_bloat_and_compaction() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut idx = DynFieldIndex::open(IndexValueType::Bool, dir.path()).unwrap();
        // Worst case for append-only write amplification: a single value (true)
        // over many rows, spilled after every insert (a checkpoint per write).
        // Each spill appends the whole (growing) bitmap, so logical bytes
        // balloon while the live footprint stays one small bitmap.
        for row in 0..2_000u128 {
            idx.insert(&IndexValue::Bool(true), row).unwrap();
            idx.spill();
        }

        let before = idx.blob_stats();
        assert_eq!(before.distinct_values, 1);
        assert!(
            before.bitmap_logical_bytes > before.bitmap_live_bytes.saturating_mul(4),
            "append-only rewrites must bloat logical >> live: {before:?}"
        );
        assert!(before.bitmap_waste_ratio > 0.5, "waste should be high under bloat: {before:?}");

        // Compaction reclaims the dead space the metric reported.
        idx.maybe_compact(0.0).unwrap();
        let after = idx.blob_stats();
        assert!(
            after.bitmap_logical_bytes <= before.bitmap_logical_bytes / 2,
            "compaction must shrink logical bytes: before={before:?} after={after:?}"
        );
        assert!(after.bitmap_waste_ratio < 0.1, "waste reads ≈0 after compaction: {after:?}");
        assert_eq!(after.distinct_values, 1, "live data is unchanged by compaction");
    }

    #[test]
    fn test_mmap_keymap_remove_cleans_up() {
        let dir = tempfile::TempDir::new().unwrap();
        {
            let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
            idx.insert(&IndexValue::Int(10), 1).unwrap();
            idx.insert(&IndexValue::Int(20), 2).unwrap();
            // Remove the only row for value 10 — keymap entry should be purged.
            idx.remove(&IndexValue::Int(10), 1);
            idx.flush().unwrap();
        }
        let idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
        assert_eq!(idx.distinct_count(), 1);
    }

    #[test]
    fn test_mmap_keymap_remove_all_for_row_cleans_up() {
        let dir = tempfile::TempDir::new().unwrap();
        {
            let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
            idx.insert(&IndexValue::Int(1), 100).unwrap();
            idx.insert(&IndexValue::Int(2), 100).unwrap();
            idx.insert(&IndexValue::Int(1), 200).unwrap();
            idx.remove_all_for_row(100);
            idx.flush().unwrap();
        }
        let idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
        // Value 2 had only row 100 → removed; value 1 still has row 200.
        assert_eq!(idx.distinct_count(), 1);
    }

    // ── Overlay (changes buffered until a spill) ────────────────────────────

    #[test]
    fn writes_between_spills_leave_no_dead_space() {
        // The case the overlay exists for: 2,000 writes to one value change one
        // in-memory bitmap, and the spill appends it once, not 2,000 copies.
        let dir = tempfile::TempDir::new().unwrap();
        let mut idx = DynFieldIndex::open(IndexValueType::Bool, dir.path()).unwrap();
        for row in 0..2_000u128 {
            idx.insert(&IndexValue::Bool(row % 2 == 0), row).unwrap();
        }
        assert_eq!(idx.blob_stats().bitmap_logical_bytes, 0, "nothing reaches the store before a spill");
        assert!(idx.overlay_bytes() > 0);
        idx.spill();
        let st = idx.blob_stats();
        assert_eq!(idx.overlay_bytes(), 0);
        assert_eq!(idx.reclaimable_dead_bytes(), 0, "one copy per bitmap, nothing dead: {st:?}");
        assert!(st.bitmap_live_bytes > 0);
    }

    #[test]
    fn overlay_is_charged_to_and_released_from_the_shared_budget() {
        let budget = std::sync::Arc::new(crate::field_index::IndexOverlayBudget::new(1 << 20, 2 << 20));
        let mut a = DynFieldIndex::new(IndexValueType::Int);
        let mut b = DynFieldIndex::new(IndexValueType::Int);
        a.set_overlay_budget(budget.clone());
        b.set_overlay_budget(budget.clone());
        for row in 0..10_000u128 {
            a.insert(&IndexValue::Int((row % 7) as i64), row).unwrap();
            b.insert(&IndexValue::Int(1), row).unwrap();
        }
        assert_eq!(budget.used(), a.overlay_bytes() + b.overlay_bytes());
        a.spill();
        assert_eq!(budget.used(), b.overlay_bytes());
        drop(b);
        assert_eq!(budget.used(), 0, "a dropped index returns its bytes");
    }

    #[test]
    fn a_write_past_the_hard_limit_spills_its_field() {
        // Two values over 140,000 rows: each ends with three 8 KB bitset
        // containers, ~48 KB together. A 40 KiB hard limit is crossed near the
        // end; the write that crosses it must spill, so the overlay never stays
        // above the limit after a write returns.
        let budget = std::sync::Arc::new(crate::field_index::IndexOverlayBudget::new(32 * 1024, 40 * 1024));
        let dir = tempfile::TempDir::new().unwrap();
        let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
        idx.set_overlay_budget(budget.clone());
        let mut max_seen = 0;
        for row in 0..140_000u128 {
            idx.insert(&IndexValue::Int((row % 2) as i64), row).unwrap();
            max_seen = max_seen.max(budget.used());
        }
        assert!(max_seen <= 40 * 1024, "overlay must stay within the hard limit, peaked at {max_seen}");
        assert!(idx.blob_stats().bitmap_live_bytes > 0, "the crossing write spilled to the store");
        assert_eq!(int_rows(&idx, 0).len(), 70_000);
        assert_eq!(int_rows(&idx, 1).len(), 70_000);
    }

    /// Once a field's changed bitmaps are bigger than the hard limit, every
    /// write spills. Each spill must append the containers that changed (one
    /// per bucket a write touches) plus their directories, not whole bitmaps.
    #[test]
    fn past_the_hard_limit_each_spill_appends_containers_not_bitmaps() {
        const ROWS: u128 = 32 * 65_536; // 32 containers per value
        let dir = tempfile::TempDir::new().unwrap();
        let mut idx = DynFieldIndex::open(IndexValueType::Bool, dir.path()).unwrap();
        for v in [false, true] {
            let rows: Vec<u128> = (0..ROWS).filter(|r| (r % 2 == 1) == v).collect();
            idx.insert_many(&IndexValue::Bool(v), &rows).unwrap();
        }
        idx.flush().unwrap();
        let bitmap_bytes = idx.blob_stats().bitmap_live_bytes / 2;
        assert!(bitmap_bytes > 32 * 8_192, "each bitmap is ~{bitmap_bytes} bytes");

        // A hard limit far below one bitmap: every write spills.
        let budget = std::sync::Arc::new(crate::field_index::IndexOverlayBudget::new(4 * 1024, 8 * 1024));
        idx.set_overlay_budget(budget.clone());
        let before = idx.blob_stats().bitmap_logical_bytes;
        let writes = 500u128;
        for i in 0..writes {
            let row = (i * 7_919) % ROWS;
            // Flip the row to the other value: touches one container in each bitmap.
            idx.update(
                Some(&IndexValue::Bool(!row.is_multiple_of(2))),
                Some(&IndexValue::Bool(row.is_multiple_of(2))),
                row,
            )
            .unwrap();
        }
        let per_write = (idx.blob_stats().bitmap_logical_bytes - before) / writes as u64;
        // Two containers (8 KiB bitset each, plus rkyv framing) and two
        // 32-entry directories per write; a whole-bitmap spill would be 2 × ~260 KiB.
        assert!(per_write < 2 * (8_192 + 64) + 2 * (32 * 28 + 32), "appended {per_write} bytes per write");
        assert_eq!(idx.overlay_bytes(), 0, "every write spilled");
    }

    #[test]
    fn reads_see_unspilled_changes_and_reopen_sees_spilled_ones() {
        let dir = tempfile::TempDir::new().unwrap();
        {
            let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
            idx.insert(&IndexValue::Int(5), 1).unwrap();
            idx.flush().unwrap();
            idx.insert(&IndexValue::Int(5), 2).unwrap();
            assert_eq!(int_rows(&idx, 5), vec![1, 2], "overlay read includes the unspilled row");
            idx.remove_all_for_row(1);
            assert_eq!(int_rows(&idx, 5), vec![2], "clearing probes the overlay and the store");
            idx.flush().unwrap();
        }
        let idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
        assert_eq!(int_rows(&idx, 5), vec![2]);
    }

    #[test]
    fn a_value_emptied_and_refilled_before_a_spill_keeps_its_slot() {
        // The keymap entry of an emptied value is removed only at the spill, so
        // refilling the value before then must reuse the slot: two keymap
        // entries for one value would reopen ambiguously.
        let dir = tempfile::TempDir::new().unwrap();
        {
            let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
            idx.insert(&IndexValue::Int(9), 1).unwrap();
            idx.flush().unwrap();
            idx.remove(&IndexValue::Int(9), 1);
            assert_eq!(idx.distinct_count(), 0);
            idx.insert(&IndexValue::Int(9), 2).unwrap();
            idx.flush().unwrap();
            assert_eq!(idx.keymap_store.as_ref().unwrap().count(), 1, "one keymap entry for value 9");
        }
        let idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
        assert_eq!(int_rows(&idx, 9), vec![2]);
        assert_eq!(idx.distinct_count(), 1);
    }

    #[test]
    fn a_crash_between_stage_and_commit_leaves_the_last_committed_state() {
        let dir = tempfile::TempDir::new().unwrap();
        {
            let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
            idx.insert(&IndexValue::Int(1), 10).unwrap();
            idx.flush().unwrap(); // committed: value 1 = {10}
            idx.insert(&IndexValue::Int(1), 11).unwrap();
            idx.insert(&IndexValue::Int(2), 20).unwrap();
            let _stage = idx.stage();
            idx.sync_values().unwrap();
            // Crash: the blobs are on disk, but no slot points at them.
        }
        let idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
        assert_eq!(int_rows(&idx, 1), vec![10], "the staged change is invisible without its commit");
        assert!(int_rows(&idx, 2).is_empty());
        assert_eq!(idx.distinct_count(), 1);
        assert_eq!(idx.damaged_at_open(), 0);
    }

    #[test]
    fn a_change_made_between_stage_and_commit_survives_the_commit() {
        let mut idx = DynFieldIndex::new(IndexValueType::Int);
        idx.insert(&IndexValue::Int(1), 10).unwrap();
        let stage = idx.stage();
        idx.insert(&IndexValue::Int(1), 11).unwrap(); // after the stage
        idx.commit(stage);
        assert_eq!(int_rows(&idx, 1), vec![10, 11], "the newer overlay copy is kept");
        assert!(idx.overlay_bytes() > 0, "and stays buffered for the next spill");
        idx.spill();
        assert_eq!(int_rows(&idx, 1), vec![10, 11]);
        assert_eq!(idx.overlay_bytes(), 0);
    }

    #[test]
    fn open_drops_a_value_whose_bitmap_never_reached_disk() {
        let dir = tempfile::TempDir::new().unwrap();
        {
            let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
            idx.insert(&IndexValue::Int(5), 1).unwrap();
            idx.flush().unwrap();
            // Simulate the crash order "keymap durable, bitmap not".
            let DynFieldIndexInner::Int(fi) = &mut idx.inner else { unreachable!() };
            let slot = fi.slot_id_for(&5).unwrap();
            fi.bitmaps_mut().remove_key(slot);
            fi.bitmaps_mut().sync_keys().unwrap();
        }
        let idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
        assert_eq!(idx.distinct_count(), 0, "a value with no bitmap is dropped (replay restores it)");
        assert_eq!(idx.keymap_store.as_ref().unwrap().count(), 0, "and its keymap entry with it");
    }

    #[test]
    fn open_removes_an_orphan_bitmap_and_never_reuses_its_slot() {
        let dir = tempfile::TempDir::new().unwrap();
        let orphan;
        {
            let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
            idx.insert(&IndexValue::Int(1), 1).unwrap();
            idx.insert(&IndexValue::Int(2), 2).unwrap();
            idx.flush().unwrap();
            // Simulate "bitmap durable, keymap entry not" for the newest slot.
            let DynFieldIndexInner::Int(fi) = &idx.inner else { unreachable!() };
            orphan = fi.slot_id_for(&2).unwrap();
            let ks = idx.keymap_store.as_mut().unwrap();
            ks.remove_key(orphan);
            ks.sync_keys().unwrap();
        }
        let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
        assert_eq!(idx.distinct_count(), 1);
        idx.insert(&IndexValue::Int(3), 3).unwrap();
        let DynFieldIndexInner::Int(fi) = &idx.inner else { unreachable!() };
        assert!(fi.slot_id_for(&3).unwrap() > orphan, "a new value must not take the orphan's slot id");
        assert_eq!(int_rows(&idx, 3), vec![3], "and must not inherit the orphan's rows");
    }

    #[test]
    fn a_freed_slot_keeps_its_keymap_entry_until_the_next_spill() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
        idx.insert(&IndexValue::Int(7), 1).unwrap();
        idx.flush().unwrap();
        idx.remove(&IndexValue::Int(7), 1);
        idx.flush().unwrap();
        assert_eq!(idx.keymap_store.as_ref().unwrap().count(), 1, "removed one spill after the bitmap");
        idx.flush().unwrap();
        assert_eq!(idx.keymap_store.as_ref().unwrap().count(), 0);
    }

    // ── Compaction (the checkpoint's actual entry point) ─────────────────────

    use crate::field_index::predicate::Predicate;

    /// Collect the rows for `value` from an `Int` index via the typed query path.
    fn int_rows(idx: &DynFieldIndex, value: i64) -> Vec<u128> {
        match &idx.inner {
            DynFieldIndexInner::Int(fi) => fi.evaluate(&Predicate::Eq(value)).iter().collect(),
            _ => unreachable!("expected Int index"),
        }
    }

    #[test]
    fn maybe_compact_respects_threshold_and_preserves_queries() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();

        // Two distinct values over many rows, spilled after every insert: each
        // spill appends the changed container and a new directory, so the
        // append-only value region accumulates dead space (the bloat compaction
        // exists to reclaim).
        for row in 0..2_000u128 {
            let v = if row % 2 == 0 { 1 } else { 2 };
            idx.insert(&IndexValue::Int(v), row).unwrap();
            idx.spill();
        }

        let waste = idx.bitmap_waste_ratio();
        assert!(waste > 0.0, "append-only rewrites must accumulate waste, got {waste}");

        // Below threshold (waste can never reach 100%) → no-op.
        assert!(!idx.maybe_compact(1.0).unwrap(), "waste below threshold must be a no-op");

        // At/above threshold → compaction runs and reclaims the dead space.
        assert!(idx.maybe_compact(0.0).unwrap(), "threshold 0 must always compact");
        assert!(idx.bitmap_waste_ratio() < waste, "compaction must reduce waste");

        // Queries still return the exact rows after compaction.
        let evens: Vec<u128> = (0..2_000u128).filter(|r| r % 2 == 0).collect();
        let odds: Vec<u128> = (0..2_000u128).filter(|r| r % 2 == 1).collect();
        assert_eq!(int_rows(&idx, 1), evens);
        assert_eq!(int_rows(&idx, 2), odds);
        assert_eq!(idx.distinct_count(), 2);
    }

    #[test]
    fn compact_then_reopen_preserves_int_field_index() {
        let dir = tempfile::TempDir::new().unwrap();
        {
            let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
            for row in 0..1_500u128 {
                idx.insert(&IndexValue::Int((row % 3) as i64), row).unwrap();
                idx.spill(); // one spill per write, to accumulate waste
            }
            assert!(idx.bitmap_waste_ratio() > 0.0);
            assert!(idx.maybe_compact(0.0).unwrap());
            idx.flush().unwrap();
        }

        // Reopen from disk: the staged-swap-compacted bitmap store is loaded and
        // the `ordering` map is rebuilt from the keymap — the two must still align.
        let idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
        assert_eq!(idx.distinct_count(), 3);
        for v in 0..3i64 {
            let expected: Vec<u128> = (0..1_500u128).filter(|r| (*r % 3) as i64 == v).collect();
            assert_eq!(int_rows(&idx, v), expected, "value {v} rows after compact + reopen");
        }
    }

    #[test]
    fn keymap_compaction_reclaims_churn_and_survives_reopen() {
        let dir = tempfile::TempDir::new().unwrap();
        {
            let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();

            // Distinct-value churn: create many distinct values (each appends a
            // keymap entry), then fully remove each (emptying its bitmap frees
            // the slot in both stores, leaving dead keymap space behind).
            for v in 0..500i64 {
                idx.insert(&IndexValue::Int(v), v as u128).unwrap();
            }
            idx.spill();
            for v in 0..500i64 {
                idx.remove(&IndexValue::Int(v), v as u128);
            }
            idx.spill(); // removes the 500 bitmaps and frees their slots
            idx.spill(); // keymap entries of freed slots go one spill later
            // A handful of survivors that must remain queryable after compaction.
            for v in 1_000..1_005i64 {
                idx.insert(&IndexValue::Int(v), v as u128).unwrap();
            }

            let keymap_waste = idx.keymap_waste_ratio();
            assert!(keymap_waste > 0.0, "churn must leave reclaimable keymap dead space, got {keymap_waste}");
            assert!(idx.maybe_compact(0.0).unwrap(), "compaction must run");
            assert!(idx.keymap_waste_ratio() < keymap_waste, "compaction must reduce keymap waste");
            idx.flush().unwrap();
        }

        // Reopen: the `ordering` map is rebuilt from the compacted keymap.
        let idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
        assert_eq!(idx.distinct_count(), 5);
        match &idx.inner {
            DynFieldIndexInner::Int(fi) => {
                for v in 1_000..1_005i64 {
                    assert_eq!(int_rows(&idx, v), vec![v as u128], "survivor {v} after keymap compact + reopen");
                }
                // A churned-out value must not resurrect.
                assert!(fi.evaluate(&Predicate::Eq(0)).is_empty(), "removed value must stay gone");
            }
            _ => unreachable!("expected Int index"),
        }
    }

    #[test]
    fn compact_then_reopen_preserves_str_field_index() {
        let dir = tempfile::TempDir::new().unwrap();
        let labels = ["alpha", "beta", "gamma"];
        {
            let mut idx = DynFieldIndex::open(IndexValueType::Str, dir.path()).unwrap();
            for row in 0..1_500u128 {
                idx.insert(&IndexValue::Str(labels[row as usize % labels.len()].into()), row).unwrap();
                idx.spill(); // one spill per write, to accumulate waste
            }
            assert!(idx.bitmap_waste_ratio() > 0.0);
            assert!(idx.maybe_compact(0.0).unwrap());
            idx.flush().unwrap();
        }

        // Variable-length string values exercise the UTF-8 keymap rebuild path.
        let idx = DynFieldIndex::open(IndexValueType::Str, dir.path()).unwrap();
        assert_eq!(idx.distinct_count(), labels.len());
        match &idx.inner {
            DynFieldIndexInner::Str(fi) => {
                for (i, label) in labels.iter().enumerate() {
                    let rows: Vec<u128> = fi.evaluate(&Predicate::Eq((*label).to_string())).iter().collect();
                    let expected: Vec<u128> = (0..1_500u128).filter(|r| *r as usize % labels.len() == i).collect();
                    assert_eq!(rows, expected, "label {label} rows after compact + reopen");
                }
            }
            _ => unreachable!("expected Str index"),
        }
    }

    // ── Bitmap/keymap skew (crash mid-flush) ────────────────────────────────
    //
    // flush() msyncs the bitmap store then the keymap store as two separate
    // steps with no marker between them, so a crash in between leaves the two
    // stores at different logical points. These tests reproduce that skew by
    // rolling one store's files back to an earlier snapshot (each snapshot is
    // itself a valid flushed state) and assert that reopening is non-fatal and
    // that re-applying the op — as the owner's WAL replay would — reconciles it.
    // See the module-level *Crash atomicity* docs.

    fn query_int_eq(idx: &DynFieldIndex, v: i64) -> Vec<u128> {
        match &idx.inner {
            DynFieldIndexInner::Int(fi) => fi.evaluate(&Predicate::Eq(v)).iter().collect(),
            _ => unreachable!("expected Int index"),
        }
    }

    #[test]
    fn skew_keymap_lags_bitmap_is_nonfatal_and_reconcilable() {
        let dir = tempfile::TempDir::new().unwrap();
        let keymap = dir.path().join("keymap");

        // Durable state knowing only value 100 (slot 0).
        {
            let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
            idx.insert(&IndexValue::Int(100), 0).unwrap();
            idx.flush().unwrap();
        }
        let ks_keys = std::fs::read(keymap.join("blobs.keys")).unwrap();
        let ks_vals = std::fs::read(keymap.join("blobs.vals")).unwrap();

        // Add value 200 (slot 1) and flush both stores durably.
        {
            let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
            idx.insert(&IndexValue::Int(200), 1).unwrap();
            idx.flush().unwrap();
        }

        // Roll the KEYMAP back: the bitmap store still has slot 1's bitmap, but
        // the keymap no longer maps slot 1 → 200 — exactly the state a crash
        // after the bitmap flush but before the keymap flush leaves behind.
        std::fs::write(keymap.join("blobs.keys"), &ks_keys).unwrap();
        std::fs::write(keymap.join("blobs.vals"), &ks_vals).unwrap();

        // Reopen: must not panic. The intact value survives; the torn value's
        // bitmap is orphaned (no keymap entry) so it queries empty.
        let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
        assert_eq!(query_int_eq(&idx, 100), vec![0], "intact value survives the skew");
        assert_eq!(query_int_eq(&idx, 200), Vec::<u128>::new(), "torn value's keymap entry was lost");

        // Owner reconciliation: replaying the same insert restores consistency.
        idx.insert(&IndexValue::Int(200), 1).unwrap();
        idx.flush().unwrap();
        assert_eq!(query_int_eq(&idx, 200), vec![1], "re-insert (WAL replay) reconciles the skew");
    }

    #[test]
    fn skew_bitmap_lags_keymap_is_nonfatal_and_reconcilable() {
        let dir = tempfile::TempDir::new().unwrap();

        // Durable state knowing only value 100 (slot 0).
        {
            let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
            idx.insert(&IndexValue::Int(100), 0).unwrap();
            idx.flush().unwrap();
        }
        let bm_keys = std::fs::read(dir.path().join("blobs.keys")).unwrap();
        let bm_vals = std::fs::read(dir.path().join("blobs.vals")).unwrap();

        // Add value 200 (slot 1) and flush both stores durably.
        {
            let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
            idx.insert(&IndexValue::Int(200), 1).unwrap();
            idx.flush().unwrap();
        }

        // Roll the BITMAP store back: the keymap still maps slot 1 → 200, but the
        // bitmap store lacks slot 1's bitmap — the reverse skew (crash after the
        // keymap flush but before the bitmap flush).
        std::fs::write(dir.path().join("blobs.keys"), &bm_keys).unwrap();
        std::fs::write(dir.path().join("blobs.vals"), &bm_vals).unwrap();

        // Reopen: must not panic. Value 200 is known to the ordering but its
        // bitmap is missing, so it queries empty rather than crashing.
        let mut idx = DynFieldIndex::open(IndexValueType::Int, dir.path()).unwrap();
        assert_eq!(query_int_eq(&idx, 100), vec![0], "intact value survives the skew");
        assert_eq!(query_int_eq(&idx, 200), Vec::<u128>::new(), "torn value's bitmap is missing");

        // Re-applying the insert (WAL replay) restores the missing bitmap bit.
        idx.insert(&IndexValue::Int(200), 1).unwrap();
        idx.flush().unwrap();
        assert_eq!(query_int_eq(&idx, 200), vec![1], "re-insert (WAL replay) reconciles the skew");
    }

    // ── Crash images: every spill phase, random page write-back ──────────────

    /// The four files of a persistent field index, by path relative to its dir.
    const INDEX_FILES: [&str; 4] = ["blobs.keys", "blobs.vals", "keymap/blobs.keys", "keymap/blobs.vals"];

    type Image = Vec<Vec<u8>>;

    fn snapshot(dir: &Path) -> Image {
        INDEX_FILES.iter().map(|f| std::fs::read(dir.join(f)).unwrap()).collect()
    }

    /// Small deterministic PRNG (xorshift64*).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// What the disk could hold after a crash: for each file in `unsynced`,
    /// every 4 KiB page is independently the durable (`old`) or the in-memory
    /// (`new`) copy, as the kernel writes a shared map back in any order. The
    /// other files are fully `new` (synced).
    fn crash_image(old: &Image, new: &Image, unsynced: &[usize], rng: &mut Rng) -> Image {
        const PAGE: usize = 4096;
        (0..INDEX_FILES.len())
            .map(|f| {
                if !unsynced.contains(&f) {
                    return new[f].clone();
                }
                let mut out = new[f].clone();
                for start in (0..out.len()).step_by(PAGE) {
                    if rng.below(2) == 0 {
                        let end = (start + PAGE).min(out.len());
                        for (i, b) in out[start..end].iter_mut().enumerate() {
                            *b = old[f].get(start + i).copied().unwrap_or(0);
                        }
                    }
                }
                out
            })
            .collect()
    }

    fn write_image(dir: &Path, image: &Image) {
        std::fs::create_dir_all(dir.join("keymap")).unwrap();
        for (f, bytes) in INDEX_FILES.iter().zip(image) {
            std::fs::write(dir.join(f), bytes).unwrap();
        }
    }

    /// Apply the scalar end state of `rows` the way WAL replay does: clear
    /// every affected row, then insert each under its value in `truth`.
    fn replay(idx: &mut DynFieldIndex, rows: &[u128], truth: &BTreeMap<u128, i64>) {
        idx.remove_all_for_rows(rows);
        let mut by_value: BTreeMap<i64, Vec<u128>> = BTreeMap::new();
        for r in rows {
            if let Some(&v) = truth.get(r) {
                by_value.entry(v).or_default().push(*r);
            }
        }
        for (v, rs) in by_value {
            idx.insert_many(&IndexValue::Int(v), &rs).unwrap();
        }
    }

    fn assert_matches(idx: &DynFieldIndex, truth: &BTreeMap<u128, i64>, what: &str) {
        let mut want: BTreeMap<i64, Vec<u128>> = BTreeMap::new();
        for (&r, &v) in truth {
            want.entry(v).or_default().push(r);
        }
        for v in 0..10i64 {
            assert_eq!(int_rows(idx, v), want.get(&v).cloned().unwrap_or_default(), "{what}: value {v}");
        }
        assert_eq!(idx.distinct_count(), want.len(), "{what}: distinct values");
    }

    /// Crash at every phase of a spill (stage → sync values → commit → sync
    /// keys), with a random subset of the unsynced pages written back; reopen,
    /// replay the window since the last durable spill, and compare with the
    /// ground truth. Rows span several containers so slots are rewritten
    /// container by container; the window creates, moves and empties values,
    /// and half the seeds compact the files first.
    #[test]
    fn every_spill_phase_crash_recovers_to_the_ground_truth() {
        const ROW_SPAN: u64 = 4 * 65_536;
        let (mut runs, mut damaged_runs) = (0, 0);
        for seed in 1..=24u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let live = tempfile::TempDir::new().unwrap();
            let mut idx = DynFieldIndex::open(IndexValueType::Int, live.path()).unwrap();
            let mut truth: BTreeMap<u128, i64> = BTreeMap::new();
            // Values 0..5 over many rows; value 6 on a handful (the window empties it).
            for _ in 0..3_000 {
                let r = rng.below(ROW_SPAN) as u128;
                let v = rng.below(6) as i64;
                idx.set(&IndexValue::Int(v), r).unwrap();
                truth.insert(r, v);
            }
            let sixes: Vec<u128> = (0..5).map(|i| ROW_SPAN as u128 + i).collect();
            for &r in &sixes {
                idx.set(&IndexValue::Int(6), r).unwrap();
                truth.insert(r, 6);
            }
            idx.flush().unwrap();
            if seed % 2 == 0 {
                // Churn, then compact, so the durable state is a compacted file.
                for _ in 0..200 {
                    let r = rng.below(ROW_SPAN) as u128;
                    let v = rng.below(6) as i64;
                    idx.set(&IndexValue::Int(v), r).unwrap();
                    truth.insert(r, v);
                }
                idx.flush().unwrap();
                assert!(idx.maybe_compact(0.0).unwrap());
                idx.flush().unwrap();
            }
            let durable = snapshot(live.path());
            let durable_truth = truth.clone();

            // The window: moves, deletes, a new value (7), value 6 emptied.
            let mut window: Vec<u128> = Vec::new();
            for _ in 0..300 {
                let r = rng.below(ROW_SPAN) as u128;
                match rng.below(5) {
                    0 => {
                        idx.remove_all_for_row(r);
                        truth.remove(&r);
                    }
                    1 => {
                        idx.set(&IndexValue::Int(7), r).unwrap();
                        truth.insert(r, 7);
                    }
                    _ => {
                        let v = rng.below(6) as i64;
                        idx.set(&IndexValue::Int(v), r).unwrap();
                        truth.insert(r, v);
                    }
                }
                window.push(r);
            }
            for &r in &sixes {
                idx.remove_all_for_row(r);
                truth.remove(&r);
                window.push(r);
            }
            window.sort_unstable();
            window.dedup();

            // Run the spill phase by phase, taking a crash image after each.
            let mut images = Vec::new();
            let stage = idx.stage();
            images.push(("after stage", crash_image(&durable, &snapshot(live.path()), &[0, 1, 2, 3], &mut rng)));
            idx.sync_values().unwrap();
            images.push(("after sync_values", crash_image(&durable, &snapshot(live.path()), &[0, 2], &mut rng)));
            // Writes between the stage and its commit (the checkpoint releases
            // the lock between phases): their containers must stay buffered.
            for _ in 0..50 {
                let r = rng.below(ROW_SPAN) as u128;
                let v = rng.below(8) as i64;
                idx.set(&IndexValue::Int(v), r).unwrap();
                truth.insert(r, v);
                window.push(r);
            }
            window.sort_unstable();
            window.dedup();
            idx.commit(stage);
            images.push(("after commit", crash_image(&durable, &snapshot(live.path()), &[0, 2], &mut rng)));
            idx.sync_keys().unwrap();
            images.push(("after sync_keys", snapshot(live.path())));
            assert_matches(&idx, &truth, "live index");
            idx.flush().unwrap();
            assert_eq!(idx.overlay_bytes(), 0);
            assert_matches(&idx, &truth, "live index after the next spill");

            for (phase, image) in images {
                let what = format!("seed {seed}, crash {phase}");
                let crashed = tempfile::TempDir::new().unwrap();
                write_image(crashed.path(), &image);
                let mut rec = DynFieldIndex::open(IndexValueType::Int, crashed.path()).unwrap();
                runs += 1;
                if rec.damaged_at_open() > 0 {
                    // A torn slot: the owner records a full-rebuild gap. Check
                    // the rebuild path converges too.
                    damaged_runs += 1;
                    let all: Vec<u128> = durable_truth.keys().chain(truth.keys()).copied().collect();
                    replay(&mut rec, &all, &truth);
                } else {
                    replay(&mut rec, &window, &truth);
                }
                assert_matches(&rec, &truth, &what);
                // And it survives its own spill + reopen.
                rec.flush().unwrap();
                drop(rec);
                let reopened = DynFieldIndex::open(IndexValueType::Int, crashed.path()).unwrap();
                assert_eq!(reopened.damaged_at_open(), 0, "{what}: clean after recovery");
                assert_matches(&reopened, &truth, &format!("{what}, reopened"));
            }
        }
        assert_eq!(runs, 24 * 4);
        assert!(damaged_runs < runs, "most crash images must recover by replay alone");
    }
}
