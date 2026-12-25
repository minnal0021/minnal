//! List fields in a schema: how they are declared, and what documents they
//! accept.

use super::*;
use crate::doc_store::tests::test_support::make_schema;
use serde_json::json;

#[test]
fn a_list_index_reads_and_writes_as_json() {
    let spec: IndexSpec =
        serde_json::from_value(json!({"field": "skills", "index_type": "str", "list": true, "description": "Skills named"})).unwrap();
    assert_eq!((spec.list, spec.description.as_deref()), (true, Some("Skills named")));
    let plain: IndexSpec = serde_json::from_value(json!({"field": "x", "index_type": "int"})).unwrap();
    assert!(!plain.list && plain.description.is_none());
    assert_eq!(
        serde_json::to_value(&plain).unwrap(),
        json!({"field": "x", "index_type": "int"}),
        "defaults are left out"
    );
}

#[test]
fn a_list_field_takes_an_array_of_its_type() {
    let mut schema = make_schema("docs", vec![IndexSpec::list("skills", IndexType::Str)]);
    schema.attributes.push(AttributeDef {
        name: "years".into(),
        attr_type: AttributeType::Int,
        list: true,
        description: None,
    });
    for ok in [
        json!({}),
        json!({"skills": null}),
        json!({"skills": []}),
        json!({"skills": ["a", "a"], "years": [1, 2]}),
    ] {
        schema.validate_doc(&ok).unwrap();
    }
    assert!(matches!(
        schema.validate_doc(&json!({"skills": "a"})),
        Err(SchemaError::FieldTypeMismatch { expected: "array", .. })
    ));
    assert!(matches!(
        schema.validate_doc(&json!({"skills": ["a", 1]})),
        Err(SchemaError::FieldTypeMismatch { field, .. }) if field == "skills[1]"
    ));
    assert!(matches!(
        schema.validate_doc(&json!({"skills": ["a", null]})),
        Err(SchemaError::FieldTypeMismatch { field, .. }) if field == "skills[1]"
    ));
    assert!(matches!(
        schema.validate_doc(&json!({"years": ["x"]})),
        Err(SchemaError::FieldTypeMismatch { field, .. }) if field == "years[0]"
    ));
}

#[test]
fn an_indexed_list_is_limited_and_an_attribute_is_not() {
    let mut schema = make_schema("docs", vec![IndexSpec::list("skills", IndexType::Int)]);
    schema.attributes.push(AttributeDef {
        name: "free".into(),
        attr_type: AttributeType::Int,
        list: true,
        description: None,
    });
    let of = |n: usize| (0..n).collect::<Vec<_>>();
    schema.validate_doc(&json!({"skills": of(MAX_LIST_VALUES), "free": of(1000)})).unwrap();
    assert!(matches!(
        schema.validate_doc(&json!({"skills": of(MAX_LIST_VALUES + 1)})),
        Err(SchemaError::ListTooLong { len: 65, max: 64, .. })
    ));
}

/// A single-value field still refuses an array.
#[test]
fn a_single_value_field_refuses_an_array() {
    let schema = make_schema("docs", vec![IndexSpec::new("status", IndexType::Str)]);
    assert!(matches!(
        schema.validate_doc(&json!({"status": ["a"]})),
        Err(SchemaError::FieldTypeMismatch { actual: "array", .. })
    ));
}

/// Embedding text is read from string fields; a list has none.
#[test]
fn a_list_cannot_be_an_embedding_field() {
    let mut schema = make_schema("docs", vec![]);
    schema.attributes.push(AttributeDef {
        name: "tags".into(),
        attr_type: AttributeType::Str,
        list: true,
        description: None,
    });
    schema.semantic_search_enabled = true;
    schema.embedding_fields = vec!["tags".into()];
    assert!(schema.validate().is_err());
}
