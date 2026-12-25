//! Semantic-search settings in a schema.

use super::*;

#[test]
fn semantic_search_disabled_by_default() {
    let s = valid_schema();
    assert!(!s.semantic_search_enabled);
    assert!(s.embedding_fields.is_empty());
    assert!(!s.is_semantic_search_enabled());
}

#[test]
fn semantic_search_enabled_with_single_str_attribute_is_valid() {
    let mut s = valid_schema();
    s.attributes.push(AttributeDef {
        name: "description".to_owned(),
        attr_type: AttributeType::Str,
        list: false,
        description: None,
    });
    s.semantic_search_enabled = true;
    s.embedding_fields = vec!["description".to_owned()];
    assert!(s.validate().is_ok());
    assert!(s.is_semantic_search_enabled());
}

#[test]
fn semantic_search_enabled_with_multiple_str_attributes_is_valid() {
    let mut s = valid_schema();
    s.attributes.push(AttributeDef {
        name: "title".to_owned(),
        attr_type: AttributeType::Str,
        list: false,
        description: None,
    });
    s.attributes.push(AttributeDef {
        name: "body".to_owned(),
        attr_type: AttributeType::Str,
        list: false,
        description: None,
    });
    s.semantic_search_enabled = true;
    s.embedding_fields = vec!["title".to_owned(), "body".to_owned()];
    assert!(s.validate().is_ok());
    assert!(s.is_semantic_search_enabled());
}

#[test]
fn semantic_search_enabled_without_fields_is_rejected() {
    let mut s = valid_schema();
    s.semantic_search_enabled = true;
    assert!(matches!(s.validate(), Err(SchemaError::SemanticSearchMissingField)));
}

#[test]
fn semantic_search_enabled_with_empty_string_in_fields_is_rejected() {
    let mut s = valid_schema();
    s.semantic_search_enabled = true;
    s.embedding_fields = vec![String::new()];
    assert!(matches!(s.validate(), Err(SchemaError::SemanticSearchMissingField)));
}

#[test]
fn embedding_field_conflicting_with_index_is_rejected() {
    let mut s = valid_schema();
    s.semantic_search_enabled = true;
    s.embedding_fields = vec!["status".to_owned()]; // "status" is already an index field
    assert!(matches!(
        s.validate(),
        Err(SchemaError::EmbeddingFieldConflict { field }) if field == "status"
    ));
}

#[test]
fn embedding_field_must_be_declared_as_str_attribute() {
    let mut s = valid_schema();
    s.semantic_search_enabled = true;
    s.embedding_fields = vec!["body".to_owned()]; // not declared in attributes
    assert!(matches!(
        s.validate(),
        Err(SchemaError::EmbeddingFieldNotString { field }) if field == "body"
    ));
}

#[test]
fn embedding_field_declared_as_non_str_attribute_is_rejected() {
    let mut s = valid_schema();
    s.attributes.push(AttributeDef {
        name: "count".to_owned(),
        attr_type: AttributeType::Int,
        list: false, // Int, not Str
        description: None,
    });
    s.semantic_search_enabled = true;
    s.embedding_fields = vec!["count".to_owned()];
    assert!(matches!(
        s.validate(),
        Err(SchemaError::EmbeddingFieldNotString { field }) if field == "count"
    ));
}

#[test]
fn duplicate_embedding_fields_are_rejected() {
    let mut s = valid_schema();
    s.attributes.push(AttributeDef {
        name: "body".to_owned(),
        attr_type: AttributeType::Str,
        list: false,
        description: None,
    });
    s.semantic_search_enabled = true;
    s.embedding_fields = vec!["body".to_owned(), "body".to_owned()];
    assert!(matches!(
        s.validate(),
        Err(SchemaError::DuplicateFieldName { field }) if field == "body"
    ));
}

#[test]
fn is_semantic_search_enabled_false_when_disabled() {
    let mut s = valid_schema();
    s.attributes.push(AttributeDef {
        name: "body".to_owned(),
        attr_type: AttributeType::Str,
        list: false,
        description: None,
    });
    s.semantic_search_enabled = false;
    s.embedding_fields = vec!["body".to_owned()];
    assert!(!s.is_semantic_search_enabled());
}

#[test]
fn semantic_search_schema_roundtrips_json() {
    let mut s = valid_schema();
    s.attributes.push(AttributeDef {
        name: "body".to_owned(),
        attr_type: AttributeType::Str,
        list: false,
        description: None,
    });
    s.semantic_search_enabled = true;
    s.embedding_fields = vec!["body".to_owned()];
    let json = serde_json::to_string(&s).unwrap();
    let restored: DocStoreSchema = serde_json::from_str(&json).unwrap();
    assert!(restored.semantic_search_enabled);
    assert_eq!(restored.embedding_fields, vec!["body"]);
    assert!(restored.is_semantic_search_enabled());
}

#[test]
fn semantic_search_disabled_schema_omits_fields_in_json() {
    let s = valid_schema(); // semantic_search_enabled defaults to false
    let json = serde_json::to_string(&s).unwrap();
    // embedding_fields is empty so skip_serializing_if applies
    assert!(!json.contains("embedding_fields"));
    assert!(!json.contains("embedding_field"));
}
