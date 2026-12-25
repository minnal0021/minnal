//! Compaction, through `maybe_compact` as the checkpoint calls it.

use super::*;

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
