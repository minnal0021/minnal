//! Crashes: the bitmap store and the keymap out of step, and random page
//! write-back in every phase of a spill.

use super::*;

// ── Bitmap/keymap skew (crash mid-flush) ────────────────────────────────
//
// flush() msyncs the bitmap store then the keymap store as two separate
// steps with no marker between them, so a crash in between leaves the two
// stores at different logical points. These tests reproduce that skew by
// rolling one store's files back to an earlier snapshot (each snapshot is
// itself a valid flushed state) and assert that reopening is non-fatal and
// that re-applying the op — as the owner's WAL replay would — reconciles it.
// See the module-level *Crash atomicity* docs.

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
