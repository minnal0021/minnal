//! Opening an index's files, bringing its two stores into agreement, and
//! writing buffered changes back to them.

use super::*;

impl DynFieldIndex {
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
