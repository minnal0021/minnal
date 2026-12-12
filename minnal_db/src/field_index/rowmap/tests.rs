//! Tests of the row map: allocation, reopen, the never-adopted slot table,
//! reset and marker validation.

use super::marker::*;
use super::slot_table::*;
use super::*;
use tempfile::TempDir;

/// The marker removal is the reset's commit point: a crash right after it,
/// before the files are recreated, must open as an empty, usable map — never
/// as the old IDs.
#[test]
fn reset_frees_every_id_and_a_crash_after_the_marker_removal_opens_empty() {
    let dir = TempDir::new().unwrap();
    {
        let mut rm = RowMap::create(dir.path()).unwrap();
        for i in 0..1_000u32 {
            rm.get_or_alloc(format!("key{i}").as_bytes());
        }
        rm.flush(0).unwrap();
    }
    let mut rm = RowMap::reset(dir.path()).unwrap();
    assert_eq!(rm.next_id(), 0);
    assert_eq!(rm.get_or_alloc(b"key999"), 0, "IDs restart at 0");
    rm.flush(0).unwrap();
    drop(rm);
    assert_eq!(RowMap::open(dir.path()).unwrap().next_id(), 1);

    // Crash between the marker removal and the recreation: stale data files,
    // no marker.
    {
        let mut rm = RowMap::open(dir.path()).unwrap();
        for i in 0..500u32 {
            rm.get_or_alloc(format!("other{i}").as_bytes());
        }
        rm.flush(0).unwrap();
    }
    std::fs::remove_file(dir.path().join(MARKER_FILE)).unwrap();
    let mut rm = RowMap::open(dir.path()).unwrap();
    assert_eq!(rm.next_id(), 0, "no marker opens as an empty map");
    assert_eq!(rm.get(b"other7"), None);
    assert_eq!(rm.get_or_alloc(b"fresh"), 0);
}

#[test]
fn alloc_is_dense_and_stable() {
    let dir = TempDir::new().unwrap();
    let mut rm = RowMap::create(dir.path()).unwrap();
    assert_eq!(rm.get_or_alloc(b"alpha"), 0);
    assert_eq!(rm.get_or_alloc(b"beta"), 1);
    assert_eq!(rm.get_or_alloc(b"gamma"), 2);
    // Re-resolving returns the same dense id, not a new one.
    assert_eq!(rm.get_or_alloc(b"beta"), 1);
    assert_eq!(rm.get_or_alloc(b"alpha"), 0);
    assert_eq!(rm.next_id(), 3);
}

/// Measurement, not a correctness check — run explicitly:
/// `cargo test -p minnal_db --lib slot_table_footprint -- --ignored --nocapture`
///
/// Reports anonymous RSS against the slot file's size, which is the whole
/// point of phase 1: the same bytes, moved somewhere the kernel can reclaim.
#[test]
#[ignore = "measurement; run explicitly with --ignored --nocapture"]
fn slot_table_footprint() {
    fn rss_anon_kb() -> u64 {
        // RssAnon is the unreclaimable part — file-backed pages are RssFile.
        std::fs::read_to_string("/proc/self/status")
            .unwrap_or_default()
            .lines()
            .find_map(|l| {
                l.strip_prefix("RssAnon:")
                    .map(|v| v.trim().trim_end_matches(" kB").trim().parse::<u64>().unwrap_or(0))
            })
            .unwrap_or(0)
    }

    const N: u32 = 1_000_000;
    let dir = TempDir::new().unwrap();
    let before = rss_anon_kb();
    let mut rm = RowMap::create(dir.path()).unwrap();
    for i in 0..N {
        rm.get_or_alloc(format!("key-{i:08}").as_bytes());
    }
    let after = rss_anon_kb();
    let slot_bytes = std::fs::metadata(dir.path().join(SLOTS_FILE)).unwrap().len();

    println!(
        "keys={N} cap={} slot_file={} MiB anon_rss_delta={} MiB",
        rm.cap,
        slot_bytes / (1024 * 1024),
        (after - before) / 1024
    );
    assert_eq!(slot_bytes, (rm.cap * SLOT_SIZE) as u64);
}

/// Measurement, not a correctness check — run explicitly (use `--release`,
/// a debug build is not representative):
/// `cargo test -p minnal_db --release --lib rebuild_cost -- --ignored --nocapture`
///
/// Times the `open` rebuild, which is the price phase 1 keeps paying to
/// avoid ever adopting slot-file contents. `MINNAL_ROWMAP_KEYS` overrides
/// the key count.
#[test]
#[ignore = "measurement; run explicitly with --release --ignored --nocapture"]
fn rebuild_cost() {
    let n: u32 = std::env::var("MINNAL_ROWMAP_KEYS").ok().and_then(|v| v.parse().ok()).unwrap_or(1_000_000);
    let dir = TempDir::new().unwrap();

    let t0 = std::time::Instant::now();
    {
        let mut rm = RowMap::create(dir.path()).unwrap();
        for i in 0..n {
            rm.get_or_alloc(format!("key-{i:010}").as_bytes());
        }
        rm.flush(1).unwrap();
    }
    let populate = t0.elapsed();

    // Re-open several times so page-cache-warm cost is visible separately
    // from the first (cold-ish) open.
    let mut opens = Vec::new();
    for _ in 0..3 {
        let t = std::time::Instant::now();
        let rm = RowMap::open(dir.path()).unwrap();
        opens.push(t.elapsed());
        assert_eq!(rm.next_id(), n as u64);
    }

    let slot_mib = std::fs::metadata(dir.path().join(SLOTS_FILE)).unwrap().len() / (1024 * 1024);
    println!(
        "keys={n} slot_file={slot_mib} MiB  populate={:?}  open_rebuild={:?} {:?} {:?}  (~{:.0} ns/key)",
        populate,
        opens[0],
        opens[1],
        opens[2],
        opens[2].as_nanos() as f64 / n as f64
    );
}

/// Phase 1: the slot table is backed by a real file, not anonymous memory.
/// That is the whole point — anonymous pages can be swapped but never
/// dropped, so they are unreclaimable RSS for the life of the store.
#[test]
fn slot_table_is_file_backed_and_sized_to_capacity() {
    let dir = TempDir::new().unwrap();
    let slots = dir.path().join(SLOTS_FILE);

    let mut rm = RowMap::create(dir.path()).unwrap();
    assert!(slots.exists(), "the slot table must be backed by a file");
    assert_eq!(
        std::fs::metadata(&slots).unwrap().len(),
        (INITIAL_SLOT_CAP * SLOT_SIZE) as u64,
        "a fresh table is sized to the initial capacity"
    );

    // Past the 0.7 load factor the table rehashes; the file must grow with
    // it rather than the doubled copy landing back in anonymous memory.
    for i in 0u32..500 {
        rm.get_or_alloc(format!("key-{i}").as_bytes());
    }
    assert_eq!(
        std::fs::metadata(&slots).unwrap().len(),
        (rm.cap * SLOT_SIZE) as u64,
        "after rehashing, the file still backs the whole table"
    );
    assert!(
        !dir.path().join(SLOTS_TMP_FILE).exists(),
        "the rehash scratch file must be renamed into place, not left behind"
    );
}

/// Phase 1's load-bearing property: `open` **never adopts** slot-file
/// contents. The file is truncated and rebuilt from the durable id array, so
/// entries the marker never committed cannot survive to be read back.
///
/// Without this, a stale `key → id` for an uncommitted id would make
/// `get_or_alloc` hand back an id the id array does not have — silent,
/// permanent bitmap/key divergence that WAL replay cannot heal, because
/// replay adds entries and never removes them.
#[test]
fn open_rebuilds_the_slot_table_and_never_adopts_stale_entries() {
    let dir = TempDir::new().unwrap();
    {
        let mut rm = RowMap::create(dir.path()).unwrap();
        for i in 0u32..100 {
            rm.get_or_alloc(format!("doc:{i}").as_bytes());
        }
        rm.flush(1).unwrap();
        // Allocate past the committed marker, exactly as a run does between
        // checkpoints, then "crash" without flushing.
        for i in 100u32..150 {
            rm.get_or_alloc(format!("doc:{i}").as_bytes());
        }
    }

    // Find a slot the rebuild provably does not write, so the poison below
    // is a deterministic negative control rather than a coin flip: if `open`
    // ever stopped truncating, this entry would certainly survive.
    let victim = {
        let _ = RowMap::open(dir.path()).unwrap();
        let data = std::fs::read(dir.path().join(SLOTS_FILE)).unwrap();
        (0..data.len() / SLOT_SIZE)
            .find(|&i| read_slot(&data, i).is_none())
            .expect("a table under 0.7 load must have empty slots")
    };

    // Simulate the kernel having written back a slot for an uncommitted id —
    // which it may do at any time, in any order, for a MAP_SHARED mapping.
    {
        use std::os::unix::fs::FileExt;
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(dir.path().join(SLOTS_FILE))
            .unwrap();
        let mut poisoned = [0u8; SLOT_SIZE];
        write_slot(
            &mut poisoned,
            0,
            &Slot {
                hash: hash_bytes(b"doc:142"),
                key_off: 0,
                key_len: 7,
                id: 142,
            },
        );
        f.write_all_at(&poisoned, (victim * SLOT_SIZE) as u64).unwrap();
        f.sync_all().unwrap();
    }

    let rm = RowMap::open(dir.path()).unwrap();
    assert_eq!(rm.next_id(), 100, "only the committed ids survive");
    assert_eq!(
        rm.get(b"doc:142"),
        None,
        "an uncommitted entry must NOT be adopted — it would hand back an id the id array lacks"
    );
    for i in 0u32..100 {
        assert_eq!(
            rm.get(format!("doc:{i}").as_bytes()),
            Some(i as u128),
            "every committed key is rebuilt from the id array"
        );
    }

    // The strongest form of the property: the only occupied slots on disk are
    // the ones the rebuild just wrote. Anything else is residue that a future
    // lookup could reach.
    let data = std::fs::read(dir.path().join(SLOTS_FILE)).unwrap();
    let occupied = (0..data.len() / SLOT_SIZE).filter(|&i| read_slot(&data, i).is_some()).count();
    assert_eq!(occupied, 100, "the slot file must hold exactly the rebuilt entries, no residue");
}

#[test]
fn get_only_does_not_allocate() {
    // Bind the TempDir: passing `TempDir::new()?.path()` directly drops the
    // directory at the end of the statement, leaving the map pointed at a
    // path that no longer exists.
    let dir = TempDir::new().unwrap();
    let mut rm = RowMap::create(dir.path()).unwrap();
    rm.get_or_alloc(b"x");
    assert_eq!(rm.get(b"x"), Some(0));
    assert_eq!(rm.get(b"missing"), None);
    assert_eq!(rm.next_id(), 1, "get must not allocate");
}

#[test]
fn key_for_round_trips() {
    // Bind the TempDir: passing `TempDir::new()?.path()` directly drops the
    // directory at the end of the statement, leaving the map pointed at a
    // path that no longer exists.
    let dir = TempDir::new().unwrap();
    let mut rm = RowMap::create(dir.path()).unwrap();
    let id = rm.get_or_alloc(b"hello world");
    assert_eq!(rm.key_for(id).unwrap(), b"hello world");
    assert_eq!(rm.key_for(999), None);
}

#[test]
fn survives_rehash() {
    // Bind the TempDir: passing `TempDir::new()?.path()` directly drops the
    // directory at the end of the statement, leaving the map pointed at a
    // path that no longer exists.
    let dir = TempDir::new().unwrap();
    let mut rm = RowMap::create(dir.path()).unwrap();
    for i in 0u32..500 {
        assert_eq!(rm.get_or_alloc(format!("key-{i}").as_bytes()), i as u128);
    }
    // All still resolve to their original ids after several rehashes.
    for i in 0u32..500 {
        assert_eq!(rm.get(format!("key-{i}").as_bytes()), Some(i as u128));
        assert_eq!(rm.key_for(i as u128).unwrap(), format!("key-{i}").as_bytes());
    }
}

#[test]
fn persists_across_reopen() {
    let dir = TempDir::new().unwrap();
    {
        let mut rm = RowMap::create(dir.path()).unwrap();
        for i in 0u32..300 {
            rm.get_or_alloc(format!("doc:{i}").as_bytes());
        }
        rm.flush(12345).unwrap();
    }
    let rm = RowMap::open(dir.path()).unwrap();
    assert_eq!(rm.next_id(), 300);
    for i in 0u32..300 {
        assert_eq!(rm.get(format!("doc:{i}").as_bytes()), Some(i as u128));
        assert_eq!(rm.key_for(i as u128).unwrap(), format!("doc:{i}").as_bytes());
    }
}

#[test]
fn ignores_torn_tail_past_marker() {
    let dir = TempDir::new().unwrap();
    {
        let mut rm = RowMap::create(dir.path()).unwrap();
        rm.get_or_alloc(b"committed");
        rm.flush(1).unwrap();
        // Allocate more WITHOUT flushing — simulates a post-checkpoint tail
        // whose pages partially reached disk before a crash.
        rm.get_or_alloc(b"uncommitted-a");
        rm.get_or_alloc(b"uncommitted-b");
        rm.keybytes.flush().unwrap();
        rm.idarray.flush().unwrap();
    }
    let rm = RowMap::open(dir.path()).unwrap();
    assert_eq!(rm.next_id(), 1, "only the marker-committed id is recovered");
    assert_eq!(rm.get(b"committed"), Some(0));
    assert_eq!(rm.get(b"uncommitted-a"), None);
}

#[test]
fn open_missing_marker_is_fresh() {
    let dir = TempDir::new().unwrap();
    let mut rm = RowMap::open(dir.path()).unwrap();
    assert!(rm.is_empty());
    assert_eq!(rm.get_or_alloc(b"first"), 0);
}

// ── Marker / bounds validation on open ──────────────────────────────────
//
// A present-but-corrupt marker must be rejected with InvalidData rather than
// silently treated as fresh (which would reset next_id and reissue IDs that
// existing bitmaps already use) or panic with an out-of-bounds slice.

fn seed(dir: &Path) {
    let mut rm = RowMap::create(dir).unwrap();
    rm.get_or_alloc(b"alpha");
    rm.get_or_alloc(b"beta");
    rm.flush(0).unwrap();
}

fn corrupt_marker(dir: &Path, f: impl FnOnce(&mut [u8])) {
    let p = dir.join(MARKER_FILE);
    let mut b = std::fs::read(&p).unwrap();
    f(&mut b);
    std::fs::write(&p, &b).unwrap();
}

fn assert_invalid(dir: &Path) {
    match RowMap::open(dir) {
        Err(e) => assert_eq!(e.kind(), io::ErrorKind::InvalidData, "expected InvalidData, got: {e}"),
        Ok(_) => panic!("expected open() to reject corrupt marker"),
    }
}

#[test]
fn open_rejects_bad_marker_magic() {
    let dir = TempDir::new().unwrap();
    seed(dir.path());
    corrupt_marker(dir.path(), |b| b[0] ^= 0xFF);
    assert_invalid(dir.path());
}

#[test]
fn open_rejects_unsupported_marker_version() {
    let dir = TempDir::new().unwrap();
    seed(dir.path());
    corrupt_marker(dir.path(), |b| b[8..12].copy_from_slice(&(MARKER_VERSION + 1).to_le_bytes()));
    assert_invalid(dir.path());
}

#[test]
fn open_rejects_truncated_marker() {
    let dir = TempDir::new().unwrap();
    seed(dir.path());
    std::fs::write(dir.path().join(MARKER_FILE), [0u8; MARKER_SIZE - 1]).unwrap();
    assert_invalid(dir.path());
}

#[test]
fn open_rejects_next_id_larger_than_id_array() {
    let dir = TempDir::new().unwrap();
    seed(dir.path());
    // next_id far beyond what the id-array file can hold.
    corrupt_marker(dir.path(), |b| b[16..24].copy_from_slice(&(1u64 << 40).to_le_bytes()));
    assert_invalid(dir.path());
}

#[test]
fn open_rejects_keybytes_pos_past_file() {
    let dir = TempDir::new().unwrap();
    seed(dir.path());
    corrupt_marker(dir.path(), |b| b[24..32].copy_from_slice(&(1u64 << 40).to_le_bytes()));
    assert_invalid(dir.path());
}

#[test]
fn open_rejects_id_entry_past_keybytes_pos() {
    let dir = TempDir::new().unwrap();
    seed(dir.path());
    // Shrink keybytes_pos so the first id's key bytes fall outside it.
    corrupt_marker(dir.path(), |b| b[24..32].copy_from_slice(&1u64.to_le_bytes()));
    assert_invalid(dir.path());
}
