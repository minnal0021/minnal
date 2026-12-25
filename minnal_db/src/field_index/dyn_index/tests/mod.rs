//! A type-erased field index: values, rows, reopening, and in the submodules
//! what happens to it on disk.

mod compaction;
mod crash;
mod overlay;

use super::changes::check_value_size;
use super::*;
use crate::field_index::predicate::Predicate;

/// Collect the rows for `value` from an `Int` index via the typed query path.
fn int_rows(idx: &DynFieldIndex, value: i64) -> Vec<u128> {
    match &idx.inner {
        DynFieldIndexInner::Int(fi) => fi.evaluate(&Predicate::Eq(value)).iter().collect(),
        _ => unreachable!("expected Int index"),
    }
}

fn query_int_eq(idx: &DynFieldIndex, v: i64) -> Vec<u128> {
    match &idx.inner {
        DynFieldIndexInner::Int(fi) => fi.evaluate(&Predicate::Eq(v)).iter().collect(),
        _ => unreachable!("expected Int index"),
    }
}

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
