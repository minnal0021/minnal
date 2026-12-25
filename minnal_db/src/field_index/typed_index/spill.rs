//! Writing the overlay to the bitmap store: stage, sync the values, commit,
//! sync the keys.

use super::*;

impl<V: Ord + Clone> FieldIndex<V> {
    /// Write every change in the overlay to the blob store and empty it:
    /// [`stage`](Self::stage), sync the values, [`commit`](Self::commit).
    /// Returns the slots that were freed (the owner removes their keymap
    /// entries). Syncs the value region; the key table is synced by
    /// [`flush`](Self::flush).
    pub fn spill(&mut self) -> Vec<u128> {
        let stage = self.stage();
        if let Err(e) = self.bitmaps.sync_values() {
            log::error!("FieldIndex::spill: syncing the bitmap values failed: {e}");
        }
        self.commit(stage)
    }

    /// Phase 1 of a spill: for each changed slot, append its changed
    /// containers and a new directory to the value region, pointing no slot at
    /// them yet. The overlay keeps serving reads.
    ///
    /// Slots must not point at a blob before the blob is on disk, and the
    /// kernel writes a shared memory map back in any order, so the slots are
    /// changed only by [`commit`](Self::commit), after the caller has synced
    /// the values ([`sync_values`](Self::sync_values)).
    pub fn stage(&mut self) -> SpillStage {
        let mut stage = SpillStage::default();
        let slots: Vec<u128> = self.overlay.keys().copied().collect();
        'slots: for slot_id in slots {
            let ver = self.overlay_ver[&slot_id];
            if self.overlay[&slot_id].empty {
                stage.removals.push((slot_id, ver));
                continue;
            }
            let mut entries: BTreeMap<u128, DirEntry> = self.stored_dir(slot_id).into_iter().map(|e| (e.key, e)).collect();
            let mut blobs = Vec::new();
            let staged: Vec<(u128, u64)> = self.overlay[&slot_id].container_ver.iter().map(|(&k, &v)| (k, v)).collect();
            for (&key, c) in &self.overlay[&slot_id].containers {
                match c {
                    None => {
                        entries.remove(&key);
                    }
                    Some(c) => match codec::encode_container(c) {
                        Ok(bytes) => blobs.push((key, bytes)),
                        Err(e) => {
                            // Keep the stored copy, flag it.
                            self.corrupted.store(true, Ordering::Relaxed);
                            log::error!("FieldIndex::stage: container failed to serialize; keeping the stored copy (slot={slot_id}, error={e})");
                            continue 'slots;
                        }
                    },
                }
            }
            for (key, bytes) in blobs {
                let (offset, len) = self.bitmaps.append_value(&bytes);
                entries.insert(key, DirEntry { key, offset, len });
            }
            let dir: Vec<DirEntry> = entries.into_values().collect();
            let (offset, len) = self.bitmaps.append_value(&codec::encode_dir(&dir));
            stage.sets.push(StagedDir {
                slot: slot_id,
                ver,
                offset,
                len,
                containers: staged,
            });
        }
        stage
    }

    /// Phase 2 of a spill: point the slots at the staged directories, remove
    /// the blobs of emptied slots, and drop every overlay entry that has not
    /// changed since it was staged (one that has stays for the next spill).
    /// Returns the slots freed for good.
    pub fn commit(&mut self, stage: SpillStage) -> Vec<u128> {
        let mut freed = Vec::new();
        for set in stage.sets {
            self.bitmaps.set_slot(set.slot, set.offset, set.len);
            if !self.drop_overlay_entry_if_unchanged(set.slot, set.ver) {
                // Written to after the stage: keep only the containers that
                // changed since. Without this a bitmap written in every
                // checkpoint window would never shed a container, and every
                // spill would rewrite all of them.
                self.drop_staged_containers(set.slot, &set.containers);
            }
        }
        for (slot_id, ver) in stage.removals {
            if self.drop_overlay_entry_if_unchanged(slot_id, ver) {
                self.bitmaps.remove_key(slot_id);
                if let Some(value) = self.emptied.iter().find(|(_, s)| **s == slot_id).map(|(v, _)| v.clone()) {
                    self.emptied.remove(&value);
                    freed.push(slot_id);
                }
            }
        }
        freed
    }

    /// Remove `slot_id` from the overlay if its version is still `ver`, and
    /// return its bytes to the budget. Returns whether it was removed.
    fn drop_overlay_entry_if_unchanged(&mut self, slot_id: u128, ver: u64) -> bool {
        if self.overlay_ver.get(&slot_id) != Some(&ver) {
            return false;
        }
        self.overlay_ver.remove(&slot_id);
        if let Some(ch) = self.overlay.remove(&slot_id) {
            self.charge(-(ch.bytes as i64));
        }
        true
    }

    /// Drop from `slot_id`'s overlay entry every container in `staged` whose
    /// version is unchanged: the commit just made the staged copy the stored
    /// one.
    fn drop_staged_containers(&mut self, slot_id: u128, staged: &[(u128, u64)]) {
        let Some(ch) = self.overlay.get_mut(&slot_id) else { return };
        let mut freed = 0u64;
        for &(key, ver) in staged {
            if ch.container_ver.get(&key) == Some(&ver) {
                ch.container_ver.remove(&key);
                if let Some(c) = ch.containers.remove(&key) {
                    freed += OVERLAY_CONTAINER_OVERHEAD + c.map_or(0, |c| c.heap_bytes() as u64);
                }
            }
        }
        ch.bytes = ch.bytes.saturating_sub(freed);
        self.charge(-(freed as i64));
    }

    /// Sync the bitmap store's value region to disk (between
    /// [`stage`](Self::stage) and [`commit`](Self::commit)).
    pub fn sync_values(&self) -> std::io::Result<()> {
        self.bitmaps.sync_values()
    }

    /// Sync the bitmap store's key table to disk (after [`commit`](Self::commit)).
    pub fn sync_keys(&self) -> std::io::Result<()> {
        self.bitmaps.sync_keys()
    }
}
