//! One field's bitmaps: values and rows, spills, and damaged blobs.

use super::*;

#[test]
fn insert_is_idempotent() {
    let mut idx = FieldIndex::<i64>::new();
    idx.insert(7, 1);
    idx.insert(7, 1); // same (value, row) again
    assert_eq!(idx.evaluate(&Predicate::Eq(7)).iter().collect::<Vec<_>>(), vec![1]);
    assert_eq!(idx.distinct_count(), 1);
}

#[test]
fn remove_all_for_row_returns_only_emptied_slots() {
    let mut idx = FieldIndex::<i64>::new();
    idx.insert(1, 100);
    idx.insert(2, 100);
    idx.insert(1, 200);
    // Row 100 empties value 2 (its only row) but not value 1 (row 200 remains).
    let emptied = idx.remove_all_for_row(100);
    assert_eq!(emptied.len(), 1, "only value 2's slot becomes empty");
    assert!(!idx.contains_value(&2i64));
    assert!(idx.contains_value(&1i64));
    assert_eq!(idx.evaluate(&Predicate::Eq(1)).iter().collect::<Vec<_>>(), vec![200]);
    assert_eq!(idx.distinct_count(), 1);
}

#[test]
fn insert_is_multivalued_a_row_can_be_under_several_values() {
    // Documented contract: insert() accumulates — a bare insert of a second
    // value puts the row under BOTH (correct for multi-valued fields, and the
    // footgun for scalar callers who forget to clear first).
    let mut idx = FieldIndex::<i64>::new();
    idx.insert(1, 100);
    idx.insert(2, 100); // second value for the same row, no clear
    assert_eq!(idx.evaluate(&Predicate::Eq(1)).iter().collect::<Vec<_>>(), vec![100]);
    assert_eq!(idx.evaluate(&Predicate::Eq(2)).iter().collect::<Vec<_>>(), vec![100]);
}

#[test]
fn set_enforces_one_value_per_row() {
    // set() is the scalar API: it replaces rather than accumulates.
    let mut idx = FieldIndex::<i64>::new();
    idx.set(1, 100);
    assert_eq!(idx.evaluate(&Predicate::Eq(1)).iter().collect::<Vec<_>>(), vec![100]);

    // Updating row 100 to value 2 removes it from value 1.
    let emptied = idx.set(2, 100);
    assert_eq!(idx.evaluate(&Predicate::Eq(2)).iter().collect::<Vec<_>>(), vec![100]);
    assert!(idx.evaluate(&Predicate::Eq(1)).is_empty(), "old value no longer matches the row");
    assert_eq!(emptied.len(), 1, "value 1's bucket emptied and is reported");
    assert_eq!(idx.distinct_count(), 1, "row 100 is under exactly one value");
}

#[test]
fn set_leaves_other_rows_under_the_same_value_intact() {
    let mut idx = FieldIndex::<i64>::new();
    idx.set(7, 1);
    idx.set(7, 2); // two rows share value 7
    // Re-pointing row 1 to value 9 must not disturb row 2's membership in 7.
    idx.set(9, 1);
    assert_eq!(idx.evaluate(&Predicate::Eq(7)).iter().collect::<Vec<_>>(), vec![2]);
    assert_eq!(idx.evaluate(&Predicate::Eq(9)).iter().collect::<Vec<_>>(), vec![1]);
}

#[test]
fn remove_last_row_drops_value_entry() {
    let mut idx = FieldIndex::<i64>::new();
    idx.insert(5, 1);
    assert!(idx.contains_value(&5i64));
    idx.remove(5, 1);
    assert!(!idx.contains_value(&5i64));
    assert_eq!(idx.distinct_count(), 0);
    assert!(idx.evaluate(&Predicate::Eq(5)).is_empty());
}

#[test]
fn iter_yields_values_in_sorted_order() {
    let mut idx = FieldIndex::<i64>::new();
    idx.insert(30, 3);
    idx.insert(10, 1);
    idx.insert(20, 2);
    let values: Vec<i64> = idx.iter().map(|(v, _)| *v).collect();
    assert_eq!(values, vec![10, 20, 30]);
}

#[test]
fn update_only_rewrites_the_affected_bucket() {
    let mut idx = FieldIndex::<i64>::new();
    // High cardinality: 200 distinct values, one row each.
    for v in 0..200i64 {
        idx.insert(v, v as u128);
    }

    // Re-assign row 0 to a fresh distinct value 100 times. With the
    // per-bucket write-back each reassignment touches only the old and new
    // buckets, so the append-only bitmap store's waste stays bounded; the
    // previous "rewrite every bucket" behaviour re-appended all ~200 bitmaps
    // on every update, driving waste toward 1.0.
    for v in 1_000..1_100i64 {
        idx.remove_all_for_row(0);
        idx.insert(v, 0);
    }

    // Correctness: row 0 ended up in value 1099 only; its prior values are gone.
    assert_eq!(idx.evaluate(&Predicate::Eq(1099)).iter().collect::<Vec<_>>(), vec![0]);
    assert!(idx.evaluate(&Predicate::Eq(0)).is_empty());
    assert!(idx.evaluate(&Predicate::Eq(1050)).is_empty());
    // The other 199 untouched values still resolve to their single row.
    assert_eq!(idx.evaluate(&Predicate::Eq(50)).iter().collect::<Vec<_>>(), vec![50]);

    // Bounded write amplification: updates must not have re-appended every
    // bucket (which would push waste toward ~0.99).
    let waste = idx.bitmap_waste_ratio();
    assert!(waste < 0.8, "update must not rewrite every bucket; waste={waste}");
}

#[test]
fn healthy_index_reports_no_corruption() {
    let mut idx = FieldIndex::<i64>::new();
    idx.insert(7, 1);
    idx.insert(8, 2);
    assert_eq!(idx.evaluate(&Predicate::Eq(7)).iter().collect::<Vec<_>>(), vec![1]);
    assert!(!idx.corruption_detected(), "normal load/store must not flag corruption");
}

#[test]
fn load_bitmap_returns_empty_on_corrupt_blob() {
    let mut idx = FieldIndex::<i64>::new();
    idx.insert(7, 1);
    idx.spill(); // the corruption below is in the store, not the overlay
    let slot = idx.slot_id_for(&7).unwrap();
    // A blob that is not a directory fails its magic/checksum check, so
    // load_bitmap falls back to an empty bitmap instead of propagating an
    // error.
    idx.bitmaps.upsert(slot, &1u32.to_le_bytes());
    assert!(idx.load_bitmap(slot).is_empty());
    // …but the failure is now observable rather than silent.
    assert!(idx.corruption_detected(), "a failed bitmap load must latch the corruption flag");
}

#[test]
fn missing_slot_is_not_treated_as_corruption() {
    // A slot with no blob at all is a legitimate empty bitmap, not corruption.
    let idx = FieldIndex::<i64>::new();
    assert!(idx.evaluate(&Predicate::Eq(123)).is_empty());
    assert!(!idx.corruption_detected());
}

#[test]
fn load_bitmap_returns_empty_on_corrupt_rkyv_payload() {
    // A valid directory pointing at a container blob whose rkyv payload is
    // garbage: checked access surfaces an error that load_bitmap swallows
    // into an empty container, and the corruption flag latches.
    let mut idx = FieldIndex::<i64>::new();
    idx.insert(7, 1);
    idx.spill(); // the corruption below is in the store, not the overlay
    let slot = idx.slot_id_for(&7).unwrap();

    let (offset, len) = idx.bitmaps.append_value(&[0xFFu8; 32]);
    let dir = codec::encode_dir(&[DirEntry { key: 0, offset, len }]);
    idx.bitmaps.upsert(slot, &dir);

    assert!(idx.load_bitmap(slot).is_empty());
    assert!(idx.corruption_detected(), "an invalid rkyv payload must latch the corruption flag");
}

/// The point of the directory layout: one write to a large bitmap appends
/// one container and one directory at the next spill, not the bitmap.
#[test]
fn a_spill_appends_only_the_changed_container() {
    let mut idx = FieldIndex::<bool>::new();
    // 64 containers' worth of rows under `true`.
    idx.insert_many(true, &(0..64u128 * 65_536).step_by(3).collect::<Vec<_>>());
    idx.spill();
    let (before, _) = idx.bitmap_blob_bytes();
    let whole: u64 = idx.load_bitmap(idx.slot_id_for(&true).unwrap()).num_containers() as u64;
    assert_eq!(whole, 64);

    idx.insert(true, 5 * 65_536 + 1);
    idx.spill();
    let (after, live) = idx.bitmap_blob_bytes();
    let appended = after - before;
    // One bitset container (8 KiB + framing) plus a 64-entry directory.
    assert!(
        appended < 8_192 + 512 + 64 * 28 + 64,
        "appended {appended} bytes for one changed container"
    );
    assert!(live > 64 * 8_192, "the bitmap itself is ~{live} bytes");
    assert!(idx.evaluate(&Predicate::Eq(true)).contains(5 * 65_536 + 1));
}

/// A bitmap written between a spill's stage and its commit keeps only the
/// containers changed since the stage; the ones the commit wrote out leave
/// the overlay (and the budget), and later spills do not rewrite them.
#[test]
fn a_commit_sheds_the_containers_it_wrote_even_when_the_slot_changed_since() {
    let mut idx = FieldIndex::<bool>::new();
    // Touch 8 containers of `true`.
    idx.insert_many(true, &(0..8u128).map(|c| c * 65_536 + 1).collect::<Vec<_>>());
    let stage = idx.stage();
    idx.insert(true, 8 * 65_536 + 1); // a 9th container, after the stage
    idx.commit(stage);
    let slot = idx.slot_id_for(&true).unwrap();
    let held: Vec<u128> = idx.overlay[&slot].containers.keys().copied().collect();
    assert_eq!(held, vec![8], "only the container changed after the stage stays buffered");
    let one = idx.overlay_bytes();
    assert!(one < 1_024, "overlay holds {one} bytes for one small container");

    let (before, _) = idx.bitmap_blob_bytes();
    idx.spill();
    let (after, _) = idx.bitmap_blob_bytes();
    assert!(after - before < 512, "the next spill rewrites one container, appended {}", after - before);
    let got: Vec<u128> = idx.evaluate(&Predicate::Eq(true)).iter().collect();
    assert_eq!(got, (0..9u128).map(|c| c * 65_536 + 1).collect::<Vec<_>>());
    assert_eq!(idx.overlay_bytes(), 0);
}

/// A write to a bitmap with many containers holds one container and a fixed
/// overhead in the overlay: nothing that grows with the bitmap (such as a
/// copy of its directory).
#[test]
fn overlay_memory_does_not_grow_with_the_bitmap() {
    let mut idx = FieldIndex::<bool>::new();
    // 20,000 one-row containers (sparse row ids).
    idx.insert_many(true, &(0..20_000u128).map(|c| c << 16).collect::<Vec<_>>());
    idx.spill();
    assert_eq!(idx.overlay_bytes(), 0);
    idx.insert(true, (7u128 << 16) + 1); // into an existing container
    idx.insert(true, 99_999u128 << 16); // a new container
    idx.remove(true, 12u128 << 16); // empties a stored container
    let held = idx.overlay_bytes();
    assert!(held < 512, "overlay holds {held} bytes for three one-row containers");
    assert_eq!(idx.evaluate(&Predicate::Eq(true)).cardinality(), 20_001);
}

/// Reads merge the overlay over the stored containers, and emptying every
/// container (some stored, some only in the overlay) frees the slot.
#[test]
fn overlay_and_store_merge_and_empty_together() {
    let mut idx = FieldIndex::<i64>::new();
    let rows: Vec<u128> = vec![1, 70_000, 140_000, 5 << 40];
    idx.insert_many(3, &rows[..2]);
    idx.spill();
    idx.insert_many(3, &rows[2..]);
    let got: Vec<u128> = idx.evaluate(&Predicate::Eq(3)).iter().collect();
    assert_eq!(got, rows);
    for &r in &rows[..3] {
        idx.remove(3, r);
    }
    assert!(idx.contains_value(&3i64));
    let emptied = idx.remove_all_for_row(5 << 40);
    assert_eq!(emptied.len(), 1);
    assert!(!idx.contains_value(&3i64));
    assert_eq!(idx.spill().len(), 1, "the emptied slot is freed by the spill");
    assert_eq!(idx.bitmaps.count(), 0);
    assert_eq!(idx.overlay_bytes(), 0);
}
