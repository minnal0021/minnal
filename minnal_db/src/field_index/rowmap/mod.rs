//! Per-namespace dense row-ID map.
//!
//! Assigns **dense, monotonic** row IDs (0, 1, 2, …) to keys so the field-index
//! [`RoaringBitmap`](crate::field_index::RoaringBitmap)s pack densely — consecutive IDs share
//! a high key and fill a container instead of scattering one-per-doc the way
//! random hash IDs do.
//!
//! Two directions plus a counter, persisted as an mmap sidecar that is flushed
//! at the index checkpoint and rebuilt by WAL replay on open (the same
//! durability model as the field index — it is a *derived* structure):
//!
//! - **`key → id`** — an open-addressing hash table over the **full key bytes**
//!   (not a hash of them, so there are no ID collisions). Consulted on every put,
//!   delete, and replay. `O(1)` expected lookup / `O(1)` amortised insert. The
//!   slot table is file-backed (`rows.slots`) but **rebuilt from the id array on
//!   every open**, so it is never a persisted source of truth — see
//!   `slot_table`.
//! - **`id → key`** — an append-only array indexed directly by the dense ID
//!   (`rows.idarray`), pointing into an append-only key-bytes region
//!   (`rows.keybytes`). `O(1)` direct lookup, used to resolve query hits back to
//!   keys.
//! - **counter** — `next_id`, persisted in the marker.
//!
//! ## Durability
//!
//! Writes mutate the mmaps in memory; nothing is fsynced per write. [`flush`]
//! msyncs the append-only regions and then writes the `rowmap.ckpt` marker
//! (`{next_id, keybytes_pos, wal_offset}`) via tmp-then-rename+fsync — the atomic
//! commit point. Any bytes appended past the marker's recorded lengths are
//! ignored on [`open`] (treated as a torn, un-checkpointed tail) and rebuilt by
//! WAL replay, so a crash mid-flush never yields an inconsistent map.
//!
//! Entries are **never removed** (a deleted-then-recreated key reuses its ID), so
//! the table has no tombstones and `count == next_id` always. A field bitmap may
//! still hold the ID of a deleted key (a delete not yet on disk at a crash, a
//! gap not yet repaired), so handing a freed ID to another key would make it
//! match the old key's values. The only way IDs are freed is
//! [`reset`](RowMap::reset), and only when no field index of the namespace
//! exists (`Database::reset_rowmap`; the document store's `reindex-all` and
//! `drop-all` do it).
//!
//!
//! The parts, one file each:
//!
//! - this file: [`RowMap`] itself, its append-only key bytes and id array, and
//!   the public calls;
//! - `slot_table`: the `key → id` hash table, its slot layout and why it is
//!   rebuilt at every open;
//! - `marker`: the checkpoint marker, the map's commit point.
//!
//! [`flush`]: RowMap::flush
//! [`open`]: RowMap::open

mod marker;
mod slot_table;
#[cfg(test)]
mod tests;

use std::io;
use std::path::{Path, PathBuf};

use crate::field_index::growable_mmap::GrowableMmap;

use self::marker::{MARKER_FILE, invalid, read_marker, write_marker};
use self::slot_table::{INITIAL_SLOT_CAP, Probe, SLOT_SIZE, SLOTS_FILE, Slot, hash_bytes, read_slot, write_slot};

// ── Layout constants ──────────────────────────────────────────────────────────

const KEYBYTES_FILE: &str = "rows.keybytes";
const IDARRAY_FILE: &str = "rows.idarray";

/// `[key_off: u64 LE | key_len: u32 LE]` per ID in `rows.idarray`.
const ID_ENTRY_SIZE: usize = 12;

const INITIAL_KEYBYTES: usize = 4096;
const INITIAL_IDARRAY: usize = INITIAL_SLOT_CAP * ID_ENTRY_SIZE;

// ── RowMap ──────────────────────────────────────────────────────────────────────

/// Per-namespace dense row-ID map. See the module docs.
pub struct RowMap {
    dir: PathBuf,
    /// Append-only raw key bytes.
    keybytes: GrowableMmap,
    /// Append-only `id → (key_off, key_len)` array, indexed by ID.
    idarray: GrowableMmap,
    /// Open-addressing `key → id` table, file-backed by `rows.slots` and
    /// **rebuilt from `idarray` on every open** — see the `slot_table` module docs
    /// for why it is never adopted from disk.
    slots: GrowableMmap,
    cap: usize,
    next_id: u64,
    keybytes_pos: usize,
}

impl RowMap {
    /// Create a fresh, empty row map in `dir` (creating the directory).
    pub fn create(dir: &Path) -> io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let keybytes = GrowableMmap::create_file(&dir.join(KEYBYTES_FILE), INITIAL_KEYBYTES)?;
        let idarray = GrowableMmap::create_file(&dir.join(IDARRAY_FILE), INITIAL_IDARRAY)?;
        let slots = GrowableMmap::create_file(&dir.join(SLOTS_FILE), INITIAL_SLOT_CAP * SLOT_SIZE)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            keybytes,
            idarray,
            slots,
            cap: INITIAL_SLOT_CAP,
            next_id: 0,
            keybytes_pos: 0,
        })
    }

    /// Discard the row map in `dir` and start a fresh, empty one: every ID is
    /// freed and the files shrink back to their initial size.
    ///
    /// **Only safe when nothing references a row ID** — no field index of the
    /// namespace is active or has files on disk. The caller
    /// (`Database::reset_rowmap`) checks that; this function does not.
    ///
    /// Crash-safe on its own: removing the checkpoint marker (made durable by a
    /// directory fsync) is the commit point. [`open`](Self::open) treats a
    /// missing marker as a fresh map and `create` truncates every data file, so
    /// a crash before the removal leaves the old map and after it an empty one.
    /// Any `RowMap` still mapping these files must be dropped first: the
    /// truncation would leave its mappings past the end of the files.
    pub fn reset(dir: &Path) -> io::Result<Self> {
        if dir.exists() {
            match std::fs::remove_file(dir.join(MARKER_FILE)) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
            crate::support::fsync_dir(dir)?;
        }
        Self::create(dir)
    }

    /// Open an existing row map, or create a fresh one if no marker exists.
    ///
    /// The in-memory `key → id` table is rebuilt from `rows.idarray[0..next_id]`,
    /// so any torn tail appended past the marker is ignored.
    pub fn open(dir: &Path) -> io::Result<Self> {
        let Some((next_id, keybytes_pos)) = read_marker(&dir.join(MARKER_FILE))? else {
            return Self::create(dir);
        };

        let keybytes = GrowableMmap::open_file(&dir.join(KEYBYTES_FILE))?;
        let idarray = GrowableMmap::open_file(&dir.join(IDARRAY_FILE))?;

        // Validate the marker against the backing files before trusting it: the
        // id array must hold `next_id` entries, and `keybytes_pos` must lie within
        // the key-bytes file. Otherwise the rebuild below would slice out of
        // bounds (panic) on a corrupt/mismatched sidecar.
        let need_idarray = next_id
            .checked_mul(ID_ENTRY_SIZE as u64)
            .ok_or_else(|| invalid("next_id overflows id-array size"))?;
        if need_idarray > idarray.as_slice().len() as u64 {
            return Err(invalid(format!(
                "id array {} bytes too small for next_id {next_id} (need {need_idarray})",
                idarray.as_slice().len()
            )));
        }
        if keybytes_pos > keybytes.as_slice().len() {
            return Err(invalid(format!(
                "keybytes_pos {keybytes_pos} beyond key-bytes file ({} bytes)",
                keybytes.as_slice().len()
            )));
        }

        // Size the slot table for next_id entries at < 0.7 load, power-of-two.
        let mut cap = INITIAL_SLOT_CAP;
        while (next_id as usize) * 10 >= cap * 7 {
            cap *= 2;
        }
        // `create_file` opens with `.truncate(true)`, so this is a zeroed table of
        // exactly the right size and the rebuild below runs unchanged. The
        // truncate is load-bearing, not inherited habit: it is what keeps the
        // file write-only with respect to correctness, so no stale entry from a
        // previous run can survive to be read back. See the type docs.
        let slots = GrowableMmap::create_file(&dir.join(SLOTS_FILE), cap * SLOT_SIZE)?;

        let mut me = Self {
            dir: dir.to_path_buf(),
            keybytes,
            idarray,
            slots,
            cap,
            next_id,
            keybytes_pos,
        };

        // Rebuild the hash table from the durable id array.
        for id in 0..next_id {
            let (off, len) = me.id_entry(id);
            // Each entry's key bytes must lie within the committed key region.
            let end = off
                .checked_add(len as u64)
                .ok_or_else(|| invalid("id-array entry offset+len overflows"))?;
            if end > keybytes_pos as u64 {
                return Err(invalid(format!(
                    "id {id} key bytes [{off}, {end}) extend past keybytes_pos {keybytes_pos}"
                )));
            }
            let key = me.keybytes.as_slice()[off as usize..off as usize + len as usize].to_vec();
            let hash = hash_bytes(&key);
            let idx = me.find_empty(&key, hash);
            write_slot(
                me.slots.as_mut_slice(),
                idx,
                &Slot {
                    hash,
                    key_off: off,
                    key_len: len,
                    id,
                },
            );
        }
        Ok(me)
    }

    /// Number of distinct IDs allocated (also the next ID to be assigned).
    pub fn next_id(&self) -> u64 {
        self.next_id
    }

    /// True if no IDs have been allocated.
    pub fn is_empty(&self) -> bool {
        self.next_id == 0
    }

    /// Return the existing ID for `key`, allocating a new dense one if unseen.
    pub fn get_or_alloc(&mut self, key: &[u8]) -> u128 {
        let hash = hash_bytes(key);
        match self.probe(key, hash) {
            Probe::Found(id) => id as u128,
            Probe::Empty(slot_idx) => {
                if self.needs_rehash() {
                    self.rehash();
                    // Re-probe in the resized table.
                    let slot_idx = match self.probe(key, hash) {
                        Probe::Found(id) => return id as u128,
                        Probe::Empty(i) => i,
                    };
                    return self.insert_at(slot_idx, key, hash);
                }
                self.insert_at(slot_idx, key, hash)
            }
        }
    }

    /// Return the ID for `key`, or `None` if it was never allocated.
    pub fn get(&self, key: &[u8]) -> Option<u128> {
        match self.probe(key, hash_bytes(key)) {
            Probe::Found(id) => Some(id as u128),
            Probe::Empty(_) => None,
        }
    }

    /// Resolve a dense ID back to its key bytes.
    ///
    /// IDs are `u64` internally (dense, monotonic from 0 — `next_id` cannot
    /// realistically reach `u64::MAX`) but surfaced as `u128` for API uniformity
    /// with the rest of the index. A `u128` beyond `u64::MAX` therefore was never
    /// allocated here: `try_from` yields `None` rather than truncating the id.
    pub fn key_for(&self, id: u128) -> Option<Vec<u8>> {
        let id = u64::try_from(id).ok()?;
        if id >= self.next_id {
            return None;
        }
        let (off, len) = self.id_entry(id);
        Some(self.keybytes.as_slice()[off as usize..off as usize + len as usize].to_vec())
    }

    /// Flush the append-only regions and atomically commit the marker recording
    /// `wal_offset` as the WAL position this map reflects. The caller must flush
    /// the row map **before** any field index in the same checkpoint pass so the
    /// map stays at least as durable as every persisted bitmap bit.
    pub fn flush(&self, wal_offset: u64) -> io::Result<()> {
        self.keybytes.flush()?;
        self.idarray.flush()?;
        write_marker(&self.dir, self.next_id, self.keybytes_pos as u64, wal_offset)
    }

    // ── internals ──────────────────────────────────────────────────────────────

    /// Claim `slot_idx` for `key`, appending its bytes and id-array entry.
    ///
    /// `slot_idx` must be an **empty** slot. `probe` returns `Empty(start)` when
    /// it wraps a completely full table, and `start` is occupied in that case —
    /// writing there would drop a live `key → id` binding on the floor and hand
    /// the same id to two keys. The load factor makes a full table unreachable
    /// (`get_or_alloc` rehashes first), so this is a cheap assertion against a
    /// silent-corruption path, not an expected condition.
    fn insert_at(&mut self, slot_idx: usize, key: &[u8], hash: u32) -> u128 {
        debug_assert!(
            read_slot(self.slots.as_slice(), slot_idx).is_none(),
            "insert would overwrite an occupied slot ({slot_idx})"
        );
        let id = self.next_id;
        let key_off = self.keybytes_pos as u64;
        let key_len = crate::field_index::blob_store::u32_len(key.len(), "row key");

        // Append the key bytes.
        self.keybytes
            .ensure_capacity(self.keybytes_pos + key.len())
            .expect("keybytes grow failed");
        self.keybytes.as_mut_slice()[self.keybytes_pos..self.keybytes_pos + key.len()].copy_from_slice(key);
        self.keybytes_pos += key.len();

        // Append the id → (off, len) entry.
        let base = id as usize * ID_ENTRY_SIZE;
        self.idarray.ensure_capacity(base + ID_ENTRY_SIZE).expect("idarray grow failed");
        let ida = self.idarray.as_mut_slice();
        ida[base..base + 8].copy_from_slice(&key_off.to_le_bytes());
        ida[base + 8..base + 12].copy_from_slice(&key_len.to_le_bytes());

        write_slot(self.slots.as_mut_slice(), slot_idx, &Slot { hash, key_off, key_len, id });
        self.next_id += 1;
        id as u128
    }

    fn id_entry(&self, id: u64) -> (u64, u32) {
        let base = id as usize * ID_ENTRY_SIZE;
        let d = self.idarray.as_slice();
        let off = u64::from_le_bytes(d[base..base + 8].try_into().unwrap());
        let len = u32::from_le_bytes(d[base + 8..base + 12].try_into().unwrap());
        (off, len)
    }

    fn key_eq(&self, slot: &Slot, key: &[u8]) -> bool {
        slot.key_len as usize == key.len() && &self.keybytes.as_slice()[slot.key_off as usize..slot.key_off as usize + slot.key_len as usize] == key
    }
}
