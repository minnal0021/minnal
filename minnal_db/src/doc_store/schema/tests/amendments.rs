//! Amending a schema.

use super::*;

#[test]
fn amendment_add_attribute() {
    let mut s = valid_schema();
    s.apply_amendment(SchemaAmendment::AddAttribute {
        name: "email".to_owned(),
        attr_type: AttributeType::Str,
        list: false,
        description: Some("user email".to_owned()),
    })
    .unwrap();
    assert_eq!(s.attributes.len(), 1);
    assert_eq!(s.attributes[0].name, "email");
}

#[test]
fn amendment_cannot_add_indexed_field_as_attribute() {
    let mut s = valid_schema();
    // "status" is already an index field
    let result = s.apply_amendment(SchemaAmendment::AddAttribute {
        name: "status".to_owned(),
        attr_type: AttributeType::Str,
        list: false,
        description: None,
    });
    assert!(matches!(result, Err(SchemaError::AttributeIsIndexed { .. })));
}

#[test]
fn amendment_remove_attribute() {
    let mut s = valid_schema();
    s.attributes.push(AttributeDef {
        name: "email".to_owned(),
        attr_type: AttributeType::Str,
        list: false,
        description: None,
    });
    s.apply_amendment(SchemaAmendment::RemoveAttribute { name: "email".to_owned() }).unwrap();
    assert!(s.attributes.is_empty());
}

#[test]
fn amendment_cannot_remove_indexed_attribute() {
    let mut s = valid_schema();
    // "status" is an index field, not a plain attribute
    let result = s.apply_amendment(SchemaAmendment::RemoveAttribute { name: "status".to_owned() });
    assert!(matches!(result, Err(SchemaError::AttributeIsIndexed { .. })));
}

#[test]
fn amendment_update_attribute() {
    let mut s = valid_schema();
    s.attributes.push(AttributeDef {
        name: "score".to_owned(),
        attr_type: AttributeType::Int,
        list: false,
        description: None,
    });
    s.apply_amendment(SchemaAmendment::UpdateAttribute {
        name: "score".to_owned(),
        attr_type: AttributeType::Str,
        list: false,
        description: Some("updated".to_owned()),
    })
    .unwrap();
    let attr = s.attributes.iter().find(|a| a.name == "score").unwrap();
    assert_eq!(attr.attr_type, AttributeType::Str);
    assert_eq!(attr.description.as_deref(), Some("updated"));
}

// ── AddEmbeddingAttribute amendment tests ─────────────────────────────────

#[test]
fn amendment_add_embedding_attribute_happy_path() {
    let mut s = valid_schema();
    s.apply_amendment(SchemaAmendment::AddEmbeddingAttribute {
        name: "body".to_owned(),
        description: Some("doc body".to_owned()),
        vector_index: None,
    })
    .unwrap();
    let attr = s.attributes.iter().find(|a| a.name == "body").unwrap();
    assert_eq!(attr.attr_type, AttributeType::Str);
    assert_eq!(attr.description.as_deref(), Some("doc body"));
    assert!(s.embedding_fields.contains(&"body".to_owned()));
    assert!(s.semantic_search_enabled);
}

#[test]
fn amendment_add_embedding_attribute_enables_semantic_search() {
    let mut s = valid_schema();
    assert!(!s.semantic_search_enabled);
    s.apply_amendment(SchemaAmendment::AddEmbeddingAttribute {
        name: "summary".to_owned(),
        description: None,
        vector_index: None,
    })
    .unwrap();
    assert!(s.semantic_search_enabled);
}

#[test]
fn amendment_add_embedding_attribute_empty_name_rejected() {
    let mut s = valid_schema();
    let result = s.apply_amendment(SchemaAmendment::AddEmbeddingAttribute {
        name: String::new(),
        description: None,
        vector_index: None,
    });
    assert!(matches!(result, Err(SchemaError::EmptyAttributeName)));
}

#[test]
fn amendment_add_embedding_attribute_conflicts_with_index_field() {
    let mut s = valid_schema();
    // "status" is already an index field
    let result = s.apply_amendment(SchemaAmendment::AddEmbeddingAttribute {
        name: "status".to_owned(),
        description: None,
        vector_index: None,
    });
    assert!(matches!(
        result,
        Err(SchemaError::EmbeddingFieldConflict { field }) if field == "status"
    ));
}

#[test]
fn amendment_add_embedding_attribute_duplicate_attribute_rejected() {
    let mut s = valid_schema();
    s.attributes.push(AttributeDef {
        name: "body".to_owned(),
        attr_type: AttributeType::Str,
        list: false,
        description: None,
    });
    let result = s.apply_amendment(SchemaAmendment::AddEmbeddingAttribute {
        name: "body".to_owned(),
        description: None,
        vector_index: None,
    });
    assert!(matches!(
        result,
        Err(SchemaError::DuplicateFieldName { field }) if field == "body"
    ));
}

/// A namespace has at most one vector index: once an embedding attribute has
/// enabled semantic search, adding another is rejected (drop the vector index
/// first). The caller may instead declare multiple embedding fields up front
/// at create time.
#[test]
fn amendment_add_embedding_attribute_rejected_when_already_enabled() {
    let mut s = valid_schema();
    s.apply_amendment(SchemaAmendment::AddEmbeddingAttribute {
        name: "title".to_owned(),
        description: None,
        vector_index: None,
    })
    .unwrap();
    assert!(s.semantic_search_enabled);

    let result = s.apply_amendment(SchemaAmendment::AddEmbeddingAttribute {
        name: "body".to_owned(),
        description: None,
        vector_index: None,
    });
    assert!(
        matches!(result, Err(SchemaError::SemanticSearchAlreadyEnabled { .. })),
        "second embedding add must be rejected, got {result:?}"
    );
    // The rejected field left no trace.
    assert_eq!(s.embedding_fields, vec!["title"]);
    assert!(!s.attributes.iter().any(|a| a.name == "body"));
}

#[test]
fn amendment_enable_vector_index_multi_field() {
    let mut s = valid_schema();
    s.apply_amendment(SchemaAmendment::EnableVectorIndex {
        fields: vec!["title".to_owned(), "body".to_owned()],
        vector_index: None,
    })
    .unwrap();
    assert!(s.semantic_search_enabled);
    assert_eq!(s.embedding_fields, vec!["title", "body"]);
    assert!(s.attributes.iter().any(|a| a.name == "title" && a.attr_type == AttributeType::Str));
    assert!(s.attributes.iter().any(|a| a.name == "body"));
    assert!(s.validate().is_ok());
}

#[test]
fn amendment_enable_vector_index_reuses_an_existing_string_attribute() {
    // A dropped vector index leaves its fields as plain attributes; enabling
    // it again over the same fields must not declare them twice.
    let mut s = valid_schema();
    s.attributes.push(AttributeDef {
        name: "body".to_owned(),
        attr_type: AttributeType::Str,
        list: false,
        description: Some("kept".to_owned()),
    });
    s.apply_amendment(SchemaAmendment::EnableVectorIndex {
        fields: vec!["body".to_owned(), "title".to_owned()],
        vector_index: None,
    })
    .unwrap();
    assert_eq!(s.embedding_fields, vec!["body", "title"]);
    let bodies: Vec<_> = s.attributes.iter().filter(|a| a.name == "body").collect();
    assert_eq!(bodies.len(), 1);
    assert_eq!(bodies[0].description.as_deref(), Some("kept"));
    assert!(s.validate().is_ok());
}

#[test]
fn amendment_enable_vector_index_rejects_an_attribute_of_another_type() {
    let mut s = valid_schema();
    s.attributes.push(AttributeDef {
        name: "count".to_owned(),
        attr_type: AttributeType::Int,
        list: false,
        description: None,
    });
    let result = s.apply_amendment(SchemaAmendment::EnableVectorIndex {
        fields: vec!["count".to_owned()],
        vector_index: None,
    });
    assert!(matches!(result, Err(SchemaError::EmbeddingFieldNotString { field }) if field == "count"));
    assert!(!s.semantic_search_enabled && s.embedding_fields.is_empty());
}

#[test]
fn amendment_enable_vector_index_rejected_when_already_enabled() {
    let mut s = valid_schema();
    s.apply_amendment(SchemaAmendment::EnableVectorIndex {
        fields: vec!["title".to_owned()],
        vector_index: None,
    })
    .unwrap();
    let result = s.apply_amendment(SchemaAmendment::EnableVectorIndex {
        fields: vec!["body".to_owned()],
        vector_index: None,
    });
    assert!(matches!(result, Err(SchemaError::SemanticSearchAlreadyEnabled { .. })));
}

#[test]
fn amendment_enable_vector_index_empty_fields_rejected() {
    let mut s = valid_schema();
    let result = s.apply_amendment(SchemaAmendment::EnableVectorIndex {
        fields: vec![],
        vector_index: None,
    });
    assert!(matches!(result, Err(SchemaError::SemanticSearchMissingField)));
    assert!(!s.semantic_search_enabled);
}

#[test]
fn amendment_enable_vector_index_duplicate_in_list_rejected() {
    let mut s = valid_schema();
    let result = s.apply_amendment(SchemaAmendment::EnableVectorIndex {
        fields: vec!["dup".to_owned(), "dup".to_owned()],
        vector_index: None,
    });
    assert!(matches!(result, Err(SchemaError::DuplicateFieldName { field }) if field == "dup"));
    // Nothing applied on failure.
    assert!(!s.semantic_search_enabled);
    assert!(s.embedding_fields.is_empty());
}

#[test]
fn amendment_enable_vector_index_conflict_with_index_field_rejected() {
    let mut s = valid_schema(); // has an index on "status"
    let result = s.apply_amendment(SchemaAmendment::EnableVectorIndex {
        fields: vec!["status".to_owned()],
        vector_index: None,
    });
    assert!(matches!(result, Err(SchemaError::EmbeddingFieldConflict { field }) if field == "status"));
}
