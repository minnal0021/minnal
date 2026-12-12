//! The row map's `key → id` table: an open-addressing hash table over the
//! full key bytes, its 24-byte slot layout, probing and rehashing.
//!
//! ## The slot table is write-only (do not "optimise" the rebuild away)
//!
//! `rows.slots` is mapped from a file purely to keep it off the heap: a slot is
//! 24 bytes held under a 0.7 load factor, so ~34–69 bytes are resident per
//! distinct key ever written — 384 MiB at 10M keys. Anonymous pages can be
//! swapped but never *dropped*, so on the heap that memory would be held for as
//! long as the store is open; file-backed pages the kernel can evict and re-read.
//!
//! Nothing ever reads those bytes back across a restart. [`open`] recreates the
//! file with `.truncate(true)` and rebuilds from `idarray[0..next_id]`, and that
//! is **required, not laziness**. A `MAP_SHARED` mapping is written back by the
//! kernel whenever it likes, with no inter-page ordering, so after a crash the
//! file can hold entries for ids at or past the marker's `next_id`, or a
//! half-finished `rehash`. Unlike `keybytes`/`idarray` — which
//! are append-only, so the marker's length is a clean cut and anything past it
//! is an ignorable torn tail — scattered hash positions give no such cut, and a
//! stale entry is indistinguishable from a good one.
//!
//! Adopting one would be silent, permanent corruption rather than a slow path:
//! a surviving `"user:alice" → 7` when the committed id array reaches only 5
//! makes `get_or_alloc` hand back 7 without allocating, so the field index sets
//! bit 7 while `key_for(7)` resolves to nothing — and the next genuine
//! allocation reuses that id for a different key. **WAL replay cannot heal this:
//! replay adds entries, it never removes them.** Keeping every WAL entry since
//! the last checkpoint does not help either: that recovers a missing tail, and
//! this is unproven content.
//!
//! Trusting the file at open is possible, but it needs a real commit protocol —
//! an in-file `CLEAN`/`DIRTY` header msynced *before* the first slot mutation,
//! plus `header.next_id == marker.next_id`. It is deliberately not built,
//! because after a crash the table is `DIRTY` by construction and rebuilds
//! anyway: it would only ever speed up a clean restart, which is the one nobody
//! is waiting on.

use super::RowMap;
use crate::field_index::growable_mmap::GrowableMmap;

pub(super) const SLOTS_FILE: &str = "rows.slots";
/// Scratch file `rehash` builds the doubled table in before renaming it over
/// [`SLOTS_FILE`]. A leftover copy is harmless — the next open truncates it.
pub(super) const SLOTS_TMP_FILE: &str = "rows.slots.tmp";

pub(super) const SLOT_SIZE: usize = 24;

pub(super) const INITIAL_SLOT_CAP: usize = 16;

// ── Slot layout ─────────────────────────────────────────────────────────────────
//
// Byte layout (24 bytes), packed — every field is read with `from_le_bytes` on a
// byte slice, so nothing here needs alignment padding:
//
//   0..8    id_plus_one: u64 LE  (0 ⇒ EMPTY; an occupied slot stores id + 1)
//   8..16   key_off:     u64 LE  (offset into the key-bytes region)
//   16..20  key_len:     u32 LE
//   20..24  hash:        u32 LE  (low 32 bits of the key's FNV-1a hash)
//
// **A zero-filled slot must read as EMPTY**, which is what lets `create_file`'s
// truncate produce a valid empty table for free. Row IDs are dense from 0, so a
// raw `id` cannot be the sentinel — hence the `+ 1` encoding.
//
// 24 bytes with no padding, so the table holds as many slots per page as it can.

#[derive(Clone, Copy)]
pub(super) struct Slot {
    pub(super) hash: u32,
    pub(super) key_off: u64,
    pub(super) key_len: u32,
    pub(super) id: u64,
}

/// Read slot `i`, or `None` when it is empty.
pub(super) fn read_slot(data: &[u8], i: usize) -> Option<Slot> {
    let b = i * SLOT_SIZE;
    let id_plus_one = u64::from_le_bytes(data[b..b + 8].try_into().unwrap());
    if id_plus_one == 0 {
        return None;
    }
    Some(Slot {
        id: id_plus_one - 1,
        key_off: u64::from_le_bytes(data[b + 8..b + 16].try_into().unwrap()),
        key_len: u32::from_le_bytes(data[b + 16..b + 20].try_into().unwrap()),
        hash: u32::from_le_bytes(data[b + 20..b + 24].try_into().unwrap()),
    })
}

/// Write an **occupied** slot. There is no way to write an empty one because
/// entries are never removed; emptiness comes only from zeroed bytes.
pub(super) fn write_slot(data: &mut [u8], i: usize, s: &Slot) {
    let b = i * SLOT_SIZE;
    data[b..b + 8].copy_from_slice(&(s.id + 1).to_le_bytes());
    data[b + 8..b + 16].copy_from_slice(&s.key_off.to_le_bytes());
    data[b + 16..b + 20].copy_from_slice(&s.key_len.to_le_bytes());
    data[b + 20..b + 24].copy_from_slice(&s.hash.to_le_bytes());
}

/// FNV-1a over the raw key bytes, truncated to 32 bits.
///
/// Two independent uses, and the truncation is safe for both:
///
/// - **Position** (`hash % cap`). `cap` is a power of two, so this only ever
///   consumed the low `log2(cap)` bits — the high half was never read. Keeping
///   32 bits is therefore identical placement, not an approximation, as long as
///   `cap <= 2^32` (asserted in `rehash`; 2^32 slots would be a 96 GiB table).
/// - **Fast reject** before comparing key bytes. A 32-bit tag collides one time
///   in ~4 billion *within a probe chain*, and a collision costs one key compare
///   that then rejects — the key comparison is what decides, so this cannot
///   return a wrong id.
pub(super) fn hash_bytes(key: &[u8]) -> u32 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in key {
        h ^= b as u64;
        h = h.wrapping_mul(0x00000100000001b3);
    }
    h as u32
}

impl RowMap {
    pub(super) fn probe(&self, key: &[u8], hash: u32) -> Probe {
        let start = (hash as usize) % self.cap;
        let data = self.slots.as_slice();
        let mut i = start;
        loop {
            match read_slot(data, i) {
                None => return Probe::Empty(i),
                Some(s) if s.hash == hash && self.key_eq(&s, key) => return Probe::Found(s.id),
                Some(_) => {}
            }
            i = (i + 1) % self.cap;
            if i == start {
                return Probe::Empty(start);
            }
        }
    }

    /// Find the slot a new `key` would occupy (no duplicate-key check — callers
    /// only use this during a from-scratch rebuild where keys are unique).
    /// Find the slot an insert should land in.
    ///
    /// Bounded by `cap`: the 0.7 load factor means a correct table always has
    /// empty slots, so exhausting the probe is impossible in normal operation —
    /// but an unbounded loop turns any violation of that invariant into a
    /// **silent hang** with no diagnostics, which is the worst way for a storage
    /// engine to fail. Panicking says what went wrong. (Reachable, for example,
    /// if the slot file were ever adopted from disk instead of rebuilt, leaving
    /// stale entries on top of the rebuilt ones — see the module docs.)
    pub(super) fn find_empty(&self, _key: &[u8], hash: u32) -> usize {
        let start = (hash as usize) % self.cap;
        let data = self.slots.as_slice();
        let mut i = start;
        for _ in 0..self.cap {
            if read_slot(data, i).is_none() {
                return i;
            }
            i = (i + 1) % self.cap;
        }
        panic!(
            "row map slot table is full (cap {}, next_id {}) — the load-factor invariant was violated",
            self.cap, self.next_id
        );
    }

    pub(super) fn needs_rehash(&self) -> bool {
        (self.next_id as usize) * 10 >= self.cap * 7
    }

    /// Double the table and re-insert every occupied slot.
    ///
    /// Builds into a **scratch file** and renames it over `rows.slots`, rather
    /// than into anonymous memory. Both tables are live at once here, so this is
    /// the moment of peak footprint (~1.5× the final size); allocating the new
    /// one anonymously would reintroduce exactly the unreclaimable RSS this file
    /// backing exists to remove, at the worst possible time.
    ///
    /// The rename replaces the directory entry while our mapping keeps the old
    /// inode alive, so no remap is needed — assigning `self.slots` drops the old
    /// map and frees it. Nothing is fsynced: the table is rebuilt from `idarray`
    /// at every open, so a torn or leftover file costs nothing.
    pub(super) fn rehash(&mut self) {
        let new_cap = self.cap * 2;
        let tmp_path = self.dir.join(SLOTS_TMP_FILE);
        let mut new_slots = GrowableMmap::create_file(&tmp_path, new_cap * SLOT_SIZE).expect("rehash slot file alloc failed");
        // The stored 32-bit hash must place a key exactly where a freshly
        // computed one would; that holds only while `cap` fits in 32 bits.
        debug_assert!(new_cap <= u32::MAX as usize, "slot capacity outgrew the 32-bit stored hash");
        let old = self.slots.as_slice();
        for i in 0..self.cap {
            let Some(s) = read_slot(old, i) else { continue };
            let mut j = (s.hash as usize) % new_cap;
            let nd = new_slots.as_mut_slice();
            while read_slot(nd, j).is_some() {
                j = (j + 1) % new_cap;
            }
            write_slot(new_slots.as_mut_slice(), j, &s);
        }
        // Publish the new table, then drop the old mapping (which frees the
        // now-unlinked inode). Order matters only for disk-space transients.
        std::fs::rename(&tmp_path, self.dir.join(SLOTS_FILE)).expect("rehash slot file rename failed");
        self.slots = new_slots;
        self.cap = new_cap;
    }
}

pub(super) enum Probe {
    Found(u64),
    Empty(usize),
}
