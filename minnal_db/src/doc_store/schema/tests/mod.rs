//! Which schemas are valid, and how they are stored; amendments, semantic
//! search and documents are in the submodules.

mod amendments;
mod documents;
mod semantic;

use super::*;
use crate::doc_store::schema::kv::valid_kv_schema;
use std::collections::HashSet;

/// An index field name must be something a query can reference and the
/// extractor can read. A dotted, hyphenated, digit-leading or keyword name
/// would give an index no query could name and, for a dotted name, one the
/// extractor never populates.
#[test]
fn index_field_names_must_be_query_identifiers() {
    for bad in ["address.city", "created-at", "has space", "1st", "in", "NOT", "True", "false", "é"] {
        let mut schema = valid_schema();
        schema.indices[0].field = bad.to_owned();
        assert!(
            matches!(schema.validate(), Err(SchemaError::InvalidFieldName { .. })),
            "'{bad}' must be rejected"
        );
    }
    for good in ["status_2", "_private", "isTrue", "notes", "inbox", "Order"] {
        let mut schema = valid_schema();
        schema.indices[0].field = good.to_owned();
        assert!(schema.validate().is_ok(), "'{good}' must be accepted");
    }
}

fn valid_schema() -> DocStoreSchema {
    DocStoreSchema {
        store_type: StoreType::Doc,
        namespace: "products".to_owned(),
        ns_id: None,
        key_type: KeyType::Uuid,
        attributes: vec![],
        indices: vec![IndexSpec::new("status", IndexType::Str), IndexSpec::new("price", IndexType::Int)],
        semantic_search_enabled: false,
        embedding_fields: vec![],
        vector_index: None,
    }
}

#[test]
fn valid_schema_passes_validation() {
    assert!(valid_schema().validate().is_ok());
}

#[test]
fn a_store_name_has_a_length_limit_that_leaves_room_for_its_companions() {
    let longest = "x".repeat(MAX_STORE_NAME_LEN);
    assert!(validate_store_name(&longest).is_ok());
    for suffix in crate::namespace::VECTOR_COMPANION_SUFFIXES {
        assert!(crate::layout::namespace_name_problem(&format!("{longest}{suffix}")).is_none(), "{suffix}");
    }
    assert!(matches!(
        validate_store_name(&format!("{longest}x")),
        Err(SchemaError::StoreNameTooLong { len, max }) if len == MAX_STORE_NAME_LEN + 1 && max == MAX_STORE_NAME_LEN
    ));
}

#[test]
fn empty_namespace_is_rejected() {
    let mut s = valid_schema();
    s.namespace = String::new();
    assert!(matches!(s.validate(), Err(SchemaError::InvalidNamespace)));
}

#[test]
fn namespace_with_spaces_is_rejected() {
    let mut s = valid_schema();
    s.namespace = "my namespace".to_owned();
    assert!(matches!(s.validate(), Err(SchemaError::InvalidNamespace)));
}

#[test]
fn namespace_with_dots_is_rejected() {
    let mut s = valid_schema();
    s.namespace = "my.namespace".to_owned();
    assert!(matches!(s.validate(), Err(SchemaError::InvalidNamespace)));
}

#[test]
fn namespace_with_hyphens_and_underscores_is_valid() {
    let mut s = valid_schema();
    s.namespace = "my-name_space_01".to_owned();
    assert!(s.validate().is_ok());
}

#[test]
fn too_many_indices_is_rejected() {
    let mut s = valid_schema();
    s.indices = (0..=MAX_INDICES).map(|i| IndexSpec::new(format!("field_{i}"), IndexType::Int)).collect();
    assert!(matches!(s.validate(), Err(SchemaError::TooManyIndices { count: 11, max: 10 })));
}

#[test]
fn exactly_max_indices_is_valid() {
    let mut s = valid_schema();
    s.indices = (0..MAX_INDICES).map(|i| IndexSpec::new(format!("field_{i}"), IndexType::Bool)).collect();
    assert!(s.validate().is_ok());
}

#[test]
fn empty_field_name_is_rejected() {
    let mut s = valid_schema();
    s.indices.push(IndexSpec::new(String::new(), IndexType::Str));
    assert!(matches!(s.validate(), Err(SchemaError::EmptyFieldName { .. })));
}

#[test]
fn duplicate_field_names_are_rejected() {
    let mut s = valid_schema();
    s.indices.push(IndexSpec::new("status", IndexType::Bool));
    assert!(matches!(s.validate(), Err(SchemaError::DuplicateFieldName { .. })));
}

#[test]
fn all_key_types_are_valid() {
    for key_type in [KeyType::Uuid, KeyType::U64, KeyType::U128] {
        let s = DocStoreSchema {
            store_type: StoreType::Doc,
            namespace: "ns".to_owned(),
            ns_id: None,
            key_type,
            attributes: vec![],
            indices: vec![],
            semantic_search_enabled: false,
            embedding_fields: vec![],
            vector_index: None,
        };
        assert!(s.validate().is_ok());
    }
}

#[test]
fn all_index_types_roundtrip_json() {
    let s = DocStoreSchema {
        store_type: StoreType::Doc,
        namespace: "ns".to_owned(),
        ns_id: None,
        key_type: KeyType::U64,
        attributes: vec![],
        indices: vec![
            IndexSpec::new("active", IndexType::Bool),
            IndexSpec::new("count", IndexType::Int),
            IndexSpec::new("tag", IndexType::Str),
        ],
        semantic_search_enabled: false,
        embedding_fields: vec![],
        vector_index: None,
    };
    let json = serde_json::to_string(&s).unwrap();
    let restored: DocStoreSchema = serde_json::from_str(&json).unwrap();
    assert_eq!(s, restored);
}

#[test]
fn index_field_names_are_unique_across_types() {
    let s = DocStoreSchema {
        store_type: StoreType::Doc,
        namespace: "ns".to_owned(),
        ns_id: None,
        key_type: KeyType::U128,
        attributes: vec![],
        indices: vec![IndexSpec::new("score", IndexType::Int), IndexSpec::new("score", IndexType::Str)],
        semantic_search_enabled: false,
        embedding_fields: vec![],
        vector_index: None,
    };
    assert!(matches!(
        s.validate(),
        Err(SchemaError::DuplicateFieldName { field }) if field == "score"
    ));
}

#[test]
fn zero_indices_is_valid() {
    let s = DocStoreSchema {
        store_type: StoreType::Doc,
        namespace: "empty".to_owned(),
        ns_id: None,
        key_type: KeyType::Uuid,
        attributes: vec![],
        indices: vec![],
        semantic_search_enabled: false,
        embedding_fields: vec![],
        vector_index: None,
    };
    assert!(s.validate().is_ok());
}

#[test]
fn field_names_are_unique_in_valid_schema() {
    let s = valid_schema();
    let names: HashSet<_> = s.indices.iter().map(|i| &i.field).collect();
    assert_eq!(names.len(), s.indices.len());
}

#[test]
fn attribute_name_conflicts_with_index_field_is_rejected() {
    let s = DocStoreSchema {
        store_type: StoreType::Doc,
        namespace: "ns".to_owned(),
        ns_id: None,
        key_type: KeyType::Uuid,
        attributes: vec![AttributeDef {
            name: "status".to_owned(), // same as index field
            attr_type: AttributeType::Str,
            list: false,
            description: None,
        }],
        indices: vec![IndexSpec::new("status", IndexType::Str)],
        semantic_search_enabled: false,
        embedding_fields: vec![],
        vector_index: None,
    };
    assert!(matches!(s.validate(), Err(SchemaError::DuplicateFieldName { .. })));
}

// ── On-disk type discrimination ───────────────────────────────────────────
// The authoritative discriminant is the mandatory `store_type` field; the
// loaders dispatch on it via `peek_store_type`, and the typed `load`/`validate`
// reject the wrong kind. (The key_type sets happen to be disjoint, but that
// is not what tells the two schemas apart.)

#[test]
fn peek_store_type_reads_the_discriminant() {
    assert_eq!(peek_store_type(&serde_json::to_string(&valid_schema()).unwrap()), Some(StoreType::Doc));
    assert_eq!(peek_store_type(&serde_json::to_string(&valid_kv_schema()).unwrap()), Some(StoreType::Kv));
    assert_eq!(peek_store_type("not json"), None);
    assert_eq!(peek_store_type(r#"{"namespace":"x"}"#), None);
}

#[test]
fn store_type_is_mandatory_on_the_wire() {
    // A schema JSON without store_type must fail to deserialize.
    let json = r#"{"namespace":"x","key_type":"u64","indices":[]}"#;
    assert!(serde_json::from_str::<DocStoreSchema>(json).is_err());
    let json = r#"{"namespace":"x","key_type":"str","value_type":"str"}"#;
    assert!(serde_json::from_str::<KvStoreSchema>(json).is_err());
}

#[test]
fn validate_rejects_wrong_store_type() {
    let mut doc = valid_schema();
    doc.store_type = StoreType::Kv;
    assert!(matches!(doc.validate(), Err(SchemaError::WrongStoreType { expected: "doc", .. })));

    let mut kv = valid_kv_schema();
    kv.store_type = StoreType::Doc;
    assert!(matches!(kv.validate(), Err(SchemaError::WrongStoreType { expected: "kv", .. })));
}
