//! Each namespace's bucket count: chosen when it is created, kept in its
//! catalog record, and the one its store opens with.

use super::*;
use crate::namespace::{CATALOG_NAMESPACE, DEFAULT_NAMESPACE, NamespaceOptions, SYSTEM_NAMESPACE};

/// The buckets `name`'s value-log files belong to.
fn buckets_on_disk(dir: &TempDir, name: &str) -> usize {
    let vlog = crate::layout::namespace_value_log_dir(&crate::layout::namespace_data_dir(dir.path(), name));
    crate::storage::value_log::ValueLog::buckets_on_disk(&vlog).unwrap()
}

fn config_with_buckets(n: usize) -> DbConfig {
    let mut config = create_db_config();
    config.num_buckets = n;
    config
}

/// The configured count is the default for new namespaces only: a namespace
/// opened with another count than it was written with would look its keys up
/// in the wrong buckets.
#[test]
fn each_namespace_keeps_its_bucket_count_when_the_default_changes() {
    let dir = TempDir::new().unwrap();
    let keys = |ns: NamespaceId, db: &Database| (0..30u32).map(|i| db.get_ns(ns, format!("k{i}").as_bytes()).unwrap()).collect::<Vec<_>>();
    let (wide, small) = {
        let db = Database::open(dir.path(), config_with_buckets(3)).unwrap();
        let wide = db.create_namespace("wide").unwrap();
        let small = db.namespace_id_or_create("small", &NamespaceOptions::small()).unwrap();
        for ns in [NamespaceId::DEFAULT, wide, small] {
            for i in 0..30u32 {
                db.put_ns(ns, format!("k{i}").as_bytes(), format!("v{i}").as_bytes()).unwrap();
            }
        }
        db.shutdown().unwrap();
        (wide, small)
    };

    let db = Database::open(dir.path(), config_with_buckets(5)).unwrap();
    let later = db.create_namespace("later").unwrap();
    let expected: Vec<_> = (0..30u32).map(|i| Some(format!("v{i}").into_bytes())).collect();
    for (name, ns, buckets) in [(DEFAULT_NAMESPACE, NamespaceId::DEFAULT, 3), ("wide", wide, 3), ("small", small, 1)] {
        assert_eq!(db.registry.read().buckets(ns), Some(buckets), "{name}");
        assert_eq!(buckets_on_disk(&dir, name), buckets, "{name}");
        assert_eq!(keys(ns, &db), expected, "every key of {name} is found");
    }
    assert_eq!(db.registry.read().buckets(later), Some(5));
    assert_eq!(buckets_on_disk(&dir, "later"), 5);
    db.shutdown().unwrap();
}

#[test]
fn asking_for_a_namespace_with_another_bucket_count_fails() {
    let dir = TempDir::new().unwrap();
    let db = Database::open(dir.path(), config_with_buckets(3)).unwrap();
    let wide = db.create_namespace("wide").unwrap();
    assert!(matches!(
        db.namespace_id_or_create("wide", &NamespaceOptions::small()),
        Err(KVError::BucketCountMismatch { has: 3, requested: 1, .. })
    ));
    let three = NamespaceOptions {
        buckets: Some(3),
        ..NamespaceOptions::default()
    };
    assert_eq!(db.namespace_id_or_create("wide", &three).unwrap(), wide);
    assert_eq!(db.create_namespace("wide").unwrap(), wide, "no count asked for: any will do");
    let none = NamespaceOptions {
        buckets: Some(0),
        ..NamespaceOptions::default()
    };
    assert!(db.namespace_id_or_create("empty", &none).is_err());
    assert!(!db.namespace_exists("empty"));
    db.shutdown().unwrap();
}

/// The engine's own `system` and `system_catalog` hold two files each, not
/// two per default bucket.
#[test]
fn the_engines_own_namespaces_have_one_bucket() {
    let dir = TempDir::new().unwrap();
    let db = Database::open(dir.path(), config_with_buckets(4)).unwrap();
    db.shutdown().unwrap();
    for (name, buckets) in [(CATALOG_NAMESPACE, 1), (SYSTEM_NAMESPACE, 1), (DEFAULT_NAMESPACE, 4)] {
        assert_eq!(buckets_on_disk(&dir, name), buckets, "{name}");
    }
}
