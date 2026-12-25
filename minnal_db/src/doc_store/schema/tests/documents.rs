//! Checking a document against its schema.

use super::*;

fn schema_with_attrs() -> DocStoreSchema {
    DocStoreSchema {
        store_type: StoreType::Doc,
        namespace: "things".to_owned(),
        ns_id: None,
        key_type: KeyType::Uuid,
        attributes: vec![
            AttributeDef {
                name: "label".to_owned(),
                attr_type: AttributeType::Str,
                list: false,
                description: None,
            },
            AttributeDef {
                name: "count".to_owned(),
                attr_type: AttributeType::Int,
                list: false,
                description: None,
            },
            AttributeDef {
                name: "active".to_owned(),
                attr_type: AttributeType::Bool,
                list: false,
                description: None,
            },
        ],
        indices: vec![
            IndexSpec::new("status", IndexType::Str),
            IndexSpec::new("score", IndexType::Int),
            IndexSpec::new("flag", IndexType::Bool),
        ],
        semantic_search_enabled: false,
        embedding_fields: vec![],
        vector_index: None,
    }
}

#[test]
fn valid_doc_with_all_fields_passes() {
    let s = schema_with_attrs();
    let doc = serde_json::json!({
        "status": "active",
        "score": 42,
        "flag": true,
        "label": "hello",
        "count": 7,
        "active": false,
        "extra": "ignored"
    });
    assert!(s.validate_doc(&doc).is_ok());
}

#[test]
fn valid_doc_with_absent_fields_passes() {
    let s = schema_with_attrs();
    // All schema fields absent — absent fields are not an error.
    let doc = serde_json::json!({ "unrelated": 1 });
    assert!(s.validate_doc(&doc).is_ok());
}

#[test]
fn non_object_doc_is_rejected() {
    let s = schema_with_attrs();
    assert!(matches!(s.validate_doc(&serde_json::json!([1, 2])), Err(SchemaError::DocNotObject)));
    assert!(matches!(s.validate_doc(&serde_json::json!("string")), Err(SchemaError::DocNotObject)));
    assert!(matches!(s.validate_doc(&serde_json::json!(42)), Err(SchemaError::DocNotObject)));
    assert!(matches!(s.validate_doc(&serde_json::json!(null)), Err(SchemaError::DocNotObject)));
}

#[test]
fn wrong_type_on_str_index_field_is_rejected() {
    let s = schema_with_attrs();
    let doc = serde_json::json!({ "status": 99 }); // Int instead of Str
    assert!(matches!(
        s.validate_doc(&doc),
        Err(SchemaError::FieldTypeMismatch { field, expected, actual })
            if field == "status" && expected == "string" && actual == "number"
    ));
}

#[test]
fn wrong_type_on_int_index_field_is_rejected() {
    let s = schema_with_attrs();
    let doc = serde_json::json!({ "score": "ninety" }); // Str instead of Int
    assert!(matches!(
        s.validate_doc(&doc),
        Err(SchemaError::FieldTypeMismatch { field, expected, actual })
            if field == "score" && expected == "integer" && actual == "string"
    ));
}

#[test]
fn float_on_int_index_field_is_rejected() {
    let s = schema_with_attrs();
    let doc = serde_json::json!({ "score": 1.5 }); // float is not an integer
    assert!(matches!(
        s.validate_doc(&doc),
        Err(SchemaError::FieldTypeMismatch { field, .. }) if field == "score"
    ));
}

#[test]
fn wrong_type_on_bool_index_field_is_rejected() {
    let s = schema_with_attrs();
    let doc = serde_json::json!({ "flag": "yes" }); // Str instead of Bool
    assert!(matches!(
        s.validate_doc(&doc),
        Err(SchemaError::FieldTypeMismatch { field, expected, actual })
            if field == "flag" && expected == "bool" && actual == "string"
    ));
}

#[test]
fn wrong_type_on_str_attribute_is_rejected() {
    let s = schema_with_attrs();
    let doc = serde_json::json!({ "label": false }); // Bool instead of Str
    assert!(matches!(
        s.validate_doc(&doc),
        Err(SchemaError::FieldTypeMismatch { field, expected, actual })
            if field == "label" && expected == "string" && actual == "bool"
    ));
}

#[test]
fn wrong_type_on_int_attribute_is_rejected() {
    let s = schema_with_attrs();
    let doc = serde_json::json!({ "count": "many" }); // Str instead of Int
    assert!(matches!(
        s.validate_doc(&doc),
        Err(SchemaError::FieldTypeMismatch { field, .. }) if field == "count"
    ));
}

#[test]
fn wrong_type_on_bool_attribute_is_rejected() {
    let s = schema_with_attrs();
    let doc = serde_json::json!({ "active": 1 }); // Int instead of Bool
    assert!(matches!(
        s.validate_doc(&doc),
        Err(SchemaError::FieldTypeMismatch { field, .. }) if field == "active"
    ));
}

#[test]
fn negative_integer_is_valid_for_int_index() {
    let s = schema_with_attrs();
    let doc = serde_json::json!({ "score": -100 });
    assert!(s.validate_doc(&doc).is_ok());
}

// ── Dot-path (nested field) tests ─────────────────────────────────────────

fn schema_with_nested_fields() -> DocStoreSchema {
    DocStoreSchema {
        store_type: StoreType::Doc,
        namespace: "nested".to_owned(),
        ns_id: None,
        key_type: KeyType::Uuid,
        attributes: vec![AttributeDef {
            name: "meta.created_by".to_owned(),
            attr_type: AttributeType::Str,
            list: false,
            description: None,
        }],
        indices: vec![
            IndexSpec::new("address.city", IndexType::Str),
            IndexSpec::new("stats.count", IndexType::Int),
        ],
        semantic_search_enabled: false,
        embedding_fields: vec![],
        vector_index: None,
    }
}

#[test]
fn nested_index_field_with_correct_type_passes() {
    let s = schema_with_nested_fields();
    let doc = serde_json::json!({
        "address": { "city": "London" },
        "stats": { "count": 10 }
    });
    assert!(s.validate_doc(&doc).is_ok());
}

#[test]
fn nested_index_field_with_wrong_type_is_rejected() {
    let s = schema_with_nested_fields();
    let doc = serde_json::json!({
        "address": { "city": 42 }  // Int instead of Str
    });
    assert!(matches!(
        s.validate_doc(&doc),
        Err(SchemaError::FieldTypeMismatch { field, .. }) if field == "address.city"
    ));
}

#[test]
fn nested_attribute_with_correct_type_passes() {
    let s = schema_with_nested_fields();
    let doc = serde_json::json!({ "meta": { "created_by": "alice" } });
    assert!(s.validate_doc(&doc).is_ok());
}

#[test]
fn nested_attribute_with_wrong_type_is_rejected() {
    let s = schema_with_nested_fields();
    let doc = serde_json::json!({ "meta": { "created_by": false } }); // Bool instead of Str
    assert!(matches!(
        s.validate_doc(&doc),
        Err(SchemaError::FieldTypeMismatch { field, .. }) if field == "meta.created_by"
    ));
}

#[test]
fn absent_nested_field_is_not_an_error() {
    let s = schema_with_nested_fields();
    // "address" key is entirely absent
    let doc = serde_json::json!({ "other": "value" });
    assert!(s.validate_doc(&doc).is_ok());
}
