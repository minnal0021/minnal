//! Changes buffered in memory until a spill, and the spill's phases.

use super::*;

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
