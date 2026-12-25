//! List fields in the engine: crash replay, repair and TTL expiry keep the
//! values, empty and absent entries in step with the stored values.

use super::*;
use crate::field_index::{FieldId, IndexFieldType, IndexValue, IndexValueType};

/// `a,b` is a list, `-` an empty one, and anything starting with `?` has none.
fn extract(bytes: &[u8]) -> Option<IndexValue> {
    match std::str::from_utf8(bytes).ok()? {
        s if s.starts_with('?') => None,
        "-" => Some(IndexValue::list([])),
        s => Some(IndexValue::list(s.split(',').map(|v| IndexValue::Str(v.to_owned())))),
    }
}

fn activate(db: &Database, ns: NamespaceId) -> FieldId {
    let field_type = IndexFieldType::list_of(IndexValueType::Str);
    let field_id = db.register_index_field(ns, "tags", field_type).unwrap();
    db.activate_field_index(ns, field_id, field_type, Arc::new(extract)).unwrap();
    field_id
}

fn keys(db: &Database, ns: NamespaceId, query: &str) -> Vec<String> {
    db.sync_field_indexes();
    let mut keys: Vec<String> = db
        .query_keys(ns, query)
        .unwrap()
        .keys
        .into_iter()
        .map(|k| String::from_utf8(k).unwrap())
        .collect();
    keys.sort();
    keys
}

fn assert_final_state(db: &Database, ns: NamespaceId, what: &str) {
    assert_eq!(keys(db, ns, "tags CONTAINS 'a'"), ["k1"], "{what}");
    assert_eq!(keys(db, ns, "tags CONTAINS 'b'"), ["k1", "k2"], "{what}");
    assert_eq!(keys(db, ns, "tags IS MISSING"), ["k3"], "{what}");
    assert_eq!(keys(db, ns, "NOT tags IS MISSING"), ["k1", "k2", "k4"], "{what}");
}

fn write_all(db: &Database) {
    for (k, v) in [("k1", "c"), ("k2", "a,b"), ("k3", "a"), ("k4", "?"), ("k5", "?"), ("k6", "-")] {
        db.put(k.as_bytes(), v.as_bytes()).unwrap();
    }
}

fn change_all(db: &Database) {
    for (k, v) in [("k1", "a,b"), ("k2", "b"), ("k3", "?"), ("k4", "-")] {
        db.put(k.as_bytes(), v.as_bytes()).unwrap();
    }
    db.delete(b"k5").unwrap();
    db.delete(b"k6").unwrap();
}

/// Changes since the last checkpoint are replayed over the older entries on
/// disk, reserved ones included.
#[test]
fn a_crash_replays_lists_empties_and_absences() {
    let dir = TempDir::new().unwrap();
    let ns = DEFAULT_NAMESPACE_ID;
    let db = Database::open(dir.path(), create_db_config()).unwrap();
    activate(&db, ns);
    write_all(&db);
    db.sync_field_indexes();
    db.run_index_checkpoint().unwrap();
    change_all(&db);
    assert_final_state(&db, ns, "live");
    db.crash();

    let db = Database::open(dir.path(), create_db_config()).unwrap();
    activate(&db, ns);
    assert_final_state(&db, ns, "after the crash");
    db.shutdown().unwrap();
}

/// A full rebuild takes out rows of keys that are gone, from every entry.
#[test]
fn a_full_rebuild_puts_every_entry_right() {
    let dir = TempDir::new().unwrap();
    let ns = DEFAULT_NAMESPACE_ID;
    let db = Database::open(dir.path(), create_db_config()).unwrap();
    let field_id = activate(&db, ns);
    write_all(&db);
    change_all(&db);
    db.sync_field_indexes();
    {
        // What lost changes would leave: rows in the wrong entries, and the rows
        // of the two deleted keys still under *absent* and *empty*.
        let store = db.get_store(ns).unwrap();
        let row = |k: &str| store.resolve_row_id_alloc(k.as_bytes());
        let ns_index = store.namespace_index.read();
        let mut index = ns_index.get(field_id).unwrap().index.write();
        index.insert_rows(None, &[row("k1"), row("k5")]).unwrap();
        index.insert_rows(Some(&IndexValue::list([])), &[row("k3"), row("k6")]).unwrap();
        index
            .insert_rows(Some(&IndexValue::list([IndexValue::Str("a".into())])), &[row("k4")])
            .unwrap();
    }
    assert_eq!(db.query_keys(ns, "tags IS MISSING").unwrap().keys.len(), 3, "the damage is in place");
    crate::db::test_support::record_test_gap(&db, ns, field_id);
    db.repair_field_index(ns, field_id).unwrap();
    assert_final_state(&db, ns, "after the repair");
    let store = db.get_store(ns).unwrap();
    let ns_index = store.namespace_index.read();
    assert_eq!(
        ns_index.get(field_id).unwrap().index.read().absent_rows().iter().count(),
        1,
        "k5's row is gone"
    );
    drop(ns_index);
    db.shutdown().unwrap();
}

/// Expiry takes a key out of the absent and empty entries too.
#[test]
fn expiry_clears_every_entry() {
    let dir = TempDir::new().unwrap();
    let ns = DEFAULT_NAMESPACE_ID;
    let db = Database::open(dir.path(), create_db_config()).unwrap();
    let field_id = activate(&db, ns);
    write_all(&db);
    let store = db.get_store(ns).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(5));
    assert_eq!(store.expire_records(std::time::Duration::ZERO, usize::MAX).unwrap(), 6);
    db.sync_field_indexes();
    assert!(store.namespace_index.read().get(field_id).unwrap().index.read().is_empty());
    db.shutdown().unwrap();
}

/// A type other than the registered one is refused.
#[test]
fn a_list_field_does_not_activate_as_a_single_value_one() {
    let dir = TempDir::new().unwrap();
    let ns = DEFAULT_NAMESPACE_ID;
    let db = Database::open(dir.path(), create_db_config()).unwrap();
    let id = activate(&db, ns);
    assert!(db.register_index_field(ns, "tags", IndexValueType::Str).is_err());
    assert!(db.activate_field_index(ns, id, IndexValueType::Str, Arc::new(extract)).is_err());
    db.shutdown().unwrap();
}
