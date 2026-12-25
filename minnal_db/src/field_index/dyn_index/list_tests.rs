//! List fields and the reserved entries: rows with an empty list, and rows
//! without the field.

use super::*;

fn list(values: &[&str]) -> IndexValue {
    IndexValue::list(values.iter().map(|v| IndexValue::Str((*v).to_owned())))
}

fn tags() -> IndexFieldType {
    IndexFieldType::list_of(IndexValueType::Str)
}

fn rows(idx: &DynFieldIndex, value: &str) -> Vec<u128> {
    let DynFieldIndexInner::Str(fi) = &idx.inner else {
        panic!("a string index")
    };
    fi.evaluate(&crate::field_index::predicate::Predicate::Eq(value.to_owned()))
        .iter()
        .collect()
}

fn absent(idx: &DynFieldIndex) -> Vec<u128> {
    idx.absent_rows().iter().collect()
}

/// Every row with a list, an empty one included.
fn present(idx: &DynFieldIndex) -> Vec<u128> {
    let mut all = RoaringBitmap::new();
    idx.for_each_bitmap(|bm| all.or_inplace(bm));
    all.iter().collect()
}

#[test]
fn a_row_is_filed_under_each_value_of_its_list_and_moves_with_it() {
    let mut idx = DynFieldIndex::new(tags());
    let (ab, bc, none) = (list(&["b", "a", "a"]), list(&["b", "c"]), list(&[]));
    idx.apply_without_spill(1, RowChange::Insert(Some(&ab))).unwrap();
    assert_eq!((rows(&idx, "a"), rows(&idx, "b")), (vec![1], vec![1]));

    idx.apply_without_spill(
        1,
        RowChange::Update {
            old: Some(&ab),
            new: Some(&bc),
        },
    )
    .unwrap();
    assert_eq!((rows(&idx, "a"), rows(&idx, "b"), rows(&idx, "c")), (vec![], vec![1], vec![1]));

    // Emptied: a known answer, so still present; then absent; then back.
    idx.apply_without_spill(
        1,
        RowChange::Update {
            old: Some(&bc),
            new: Some(&none),
        },
    )
    .unwrap();
    assert_eq!((rows(&idx, "b"), present(&idx), absent(&idx)), (vec![], vec![1], vec![]));
    idx.apply_without_spill(1, RowChange::Update { old: Some(&none), new: None }).unwrap();
    assert_eq!((present(&idx), absent(&idx)), (vec![], vec![1]));
    idx.apply_without_spill(1, RowChange::Set(Some(&ab))).unwrap();
    assert_eq!((rows(&idx, "a"), absent(&idx)), (vec![1], vec![]));

    idx.apply_without_spill(1, RowChange::Remove(Some(&ab))).unwrap();
    assert!(idx.is_empty() && present(&idx).is_empty());
}

/// `RemoveAll` and `Set`, which do not know the old value, clear the reserved
/// entries as well.
#[test]
fn clearing_a_row_blind_clears_its_reserved_entries() {
    let mut idx = DynFieldIndex::new(tags());
    idx.apply_without_spill(1, RowChange::Insert(None)).unwrap();
    idx.apply_without_spill(2, RowChange::Insert(Some(&list(&[])))).unwrap();
    assert!(!idx.is_empty(), "absent and empty rows are content");
    idx.apply_without_spill(1, RowChange::RemoveAll).unwrap();
    idx.apply_without_spill(2, RowChange::Set(Some(&list(&["x"])))).unwrap();
    assert_eq!((absent(&idx), rows(&idx, "x")), (vec![], vec![2]));
    idx.remove_all_for_rows(&[1, 2]);
    assert!(idx.is_empty());
}

/// A list with a value of another type changes nothing, not even for the values
/// before it.
#[test]
fn a_list_with_a_wrong_value_is_refused_whole() {
    let mut idx = DynFieldIndex::new(tags());
    let bad = IndexValue::List(vec![IndexValue::Str("a".into()), IndexValue::Int(1)]);
    assert!(idx.apply_without_spill(1, RowChange::Insert(Some(&bad))).is_err());
    assert!(idx.is_empty());
    assert!(
        idx.apply_without_spill(1, RowChange::Insert(Some(&IndexValue::Str("a".into())))).is_err(),
        "a scalar is not a list"
    );
    let mut scalar = DynFieldIndex::new(IndexValueType::Str);
    assert!(scalar.apply_without_spill(1, RowChange::Insert(Some(&list(&["a"])))).is_err());
}

/// The reserved entries have no keymap entry, and opening must not take them for
/// orphans; new values' slots must not start above them.
#[test]
fn reserved_entries_survive_a_reopen_and_a_compaction() {
    let dir = tempfile::TempDir::new().unwrap();
    {
        let mut idx = DynFieldIndex::open(tags(), dir.path()).unwrap();
        idx.apply_without_spill(1, RowChange::Insert(None)).unwrap();
        idx.apply_without_spill(2, RowChange::Insert(Some(&list(&[])))).unwrap();
        idx.apply_without_spill(3, RowChange::Insert(Some(&list(&["a", "b"])))).unwrap();
        idx.flush().unwrap();
        // Leaves dead space behind, for the compaction.
        idx.apply_without_spill(4, RowChange::Insert(None)).unwrap();
        idx.flush().unwrap();
        assert!(idx.maybe_compact(0.0).unwrap());
    }
    let mut idx = DynFieldIndex::open(tags(), dir.path()).unwrap();
    assert_eq!(idx.damaged_at_open(), 0);
    assert_eq!((absent(&idx), present(&idx), rows(&idx, "b")), (vec![1, 4], vec![2, 3], vec![3]));
    idx.apply_without_spill(5, RowChange::Insert(Some(&list(&["new"])))).unwrap();
    idx.flush().unwrap();
    drop(idx);
    let idx = DynFieldIndex::open(tags(), dir.path()).unwrap();
    assert_eq!((rows(&idx, "new"), absent(&idx)), (vec![5], vec![1, 4]));
}
