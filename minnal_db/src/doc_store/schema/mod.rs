//! Store schemas: what a document store ([`DocStoreSchema`]) or a key-value
//! store ([`KvStoreSchema`]) is, as created, persisted and amended. `store`
//! keeps every schema (`SchemaStore`, the only reader and writer of the
//! `system_schema` namespace); `kv` holds the key-value schema.

use crate::namespace::NamespaceId;
pub mod kv;
pub mod store;
pub use crate::vector_index::vector_settings;

use json_dotpath::DotPaths;
use serde::{Deserialize, Serialize};

use self::vector_settings::{IndexDefaults, MaintenanceSpec, SearchSpec, VectorIndexSettings, VectorIndexSpec};
use crate::doc_store::error::SchemaError;

/// The key-value store schema (defined in `kv`), re-exported so both schema
/// families are reached through `doc_store::schema`.
pub use crate::doc_store::schema::kv::{KvKeyType, KvStoreSchema, KvValueType};

/// Maximum number of indices allowed per document store.
pub const MAX_INDICES: usize = 10;

/// Most values a document may give an indexed list field, repeats included.
/// Each is an entry its write queues work for.
pub const MAX_LIST_VALUES: usize = 64;

/// The kind of store a schema describes.
///
/// This is the **explicit, mandatory** discriminant between the two schema
/// families — a document store ([`DocStoreSchema`]) versus a raw key-value store
/// ([`KvStoreSchema`]). The kind is never inferred from `key_type`: the two
/// families' key types happen to be disjoint, which is no contract. Every
/// persisted schema and every create/import payload must carry a `store_type`
/// that parses into this enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StoreType {
    /// A JSON document store (`DocStoreSchema`): indices, attributes, doc CRUD.
    Doc,
    /// A raw key-value store (`KvStoreSchema`): opaque values, no indices.
    Kv,
}

impl StoreType {
    /// Human-readable label for error messages.
    pub fn label(self) -> &'static str {
        match self {
            StoreType::Doc => "doc",
            StoreType::Kv => "kv",
        }
    }
}

/// Read just the `store_type` discriminant from a raw schema JSON document,
/// without committing to either full schema struct.
///
/// Returns `None` if the JSON is unparseable or carries no parseable
/// `store_type`. This is the authoritative way to tell a doc-store schema from a
/// KV-store schema on disk — used by the loaders to dispatch to the right struct.
pub(crate) fn peek_store_type(json: &str) -> Option<StoreType> {
    #[derive(Deserialize)]
    struct Discriminant {
        store_type: StoreType,
    }
    serde_json::from_str::<Discriminant>(json).ok().map(|d| d.store_type)
}

/// The key type for document identifiers in the store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KeyType {
    /// 128-bit UUID (stored as 16 bytes, big-endian for key ordering).
    Uuid,
    /// Unsigned 64-bit integer.
    U64,
    /// Unsigned 128-bit integer.
    U128,
    /// UTF-8 string of at most [`MAX_STR_KEY_LEN`] bytes, stored verbatim so
    /// that byte order matches string order.
    ///
    /// Unlike the fixed-width integer types, string keys are variable length,
    /// so their row IDs come from the dense row map rather than from the key
    /// bytes themselves — see `activate_indices`.
    ///
    /// [`MAX_STR_KEY_LEN`]: crate::doc_store::key::MAX_STR_KEY_LEN
    Str,
}

/// The value type for an indexed field, matching the underlying index engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IndexType {
    /// Boolean field (`true` / `false`).
    Bool,
    /// Signed 64-bit integer field.
    Int,
    /// UTF-8 string field.
    Str,
}

/// The technology backing an index: a RoaringBitmap field index or a vector ANN index.
///
/// Serialises as `"attribute"` / `"vector"` in JSON so REST API responses are
/// self-describing without requiring callers to parse `IndexId` internals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IndexKind {
    /// RoaringBitmap field index — updated synchronously on every write.
    Attribute,
    /// Vector (IVF + RaBitQ) ANN index — updated asynchronously via the embedding queue.
    Vector,
}

/// The value type for a non-indexed document attribute.
///
/// Mirrors [`IndexType`] so that attribute definitions are self-contained.
/// Non-indexed attributes are tracked in the schema for documentation and
/// to prevent accidentally indexing a field with the wrong type later.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AttributeType {
    Bool,
    Int,
    Str,
}

/// A non-indexed field declared in the schema.
///
/// Non-indexed attributes live in the stored JSON document but do not have a
/// live field index in the underlying `minnal_db` namespace.  They can be
/// added, removed, or type-updated freely via [`SchemaAmendment`] as long as
/// no [`IndexSpec`] references the same field name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttributeDef {
    /// The JSON field name (e.g. `"email"`, `"created_at"`).
    pub name: String,
    /// Declared value type — used for documentation and future validation.
    pub attr_type: AttributeType,
    /// Whether the field holds a JSON array of `attr_type` values.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub list: bool,
    /// Optional human-readable description.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// Specification for a single index on a JSON document attribute.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexSpec {
    /// The top-level JSON attribute name to index (e.g. `"status"`, `"age"`).
    pub field: String,
    /// The value type used by the index engine for this field: of its value, or
    /// of each value of its list.
    pub index_type: IndexType,
    /// Whether the field holds a JSON array of `index_type` values, at most
    /// [`MAX_LIST_VALUES`]. Queried with `CONTAINS`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub list: bool,
    /// What the field means, for people and programs choosing a field to query.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

impl IndexSpec {
    /// An index on a field that holds one value.
    pub fn new(field: impl Into<String>, index_type: IndexType) -> Self {
        Self {
            field: field.into(),
            index_type,
            list: false,
            description: None,
        }
    }

    /// An index on a field that holds a list of values.
    pub fn list(field: impl Into<String>, index_type: IndexType) -> Self {
        Self {
            list: true,
            ..Self::new(field, index_type)
        }
    }

    /// The same index, described.
    pub fn with_description(self, description: impl Into<String>) -> Self {
        Self {
            description: Some(description.into()),
            ..self
        }
    }
}

/// A single schema change applied by `DocStore::amend`.
///
/// Only **non-indexed** attributes may be amended.  Attempting to remove or
/// update an attribute that is currently indexed returns
/// `DocStoreError::AttributeIsIndexed`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SchemaAmendment {
    /// Add a new non-indexed attribute.  Fails if the name already exists in
    /// `attributes` or `indices`.
    AddAttribute {
        name: String,
        attr_type: AttributeType,
        #[serde(default)]
        list: bool,
        description: Option<String>,
    },
    /// Remove a non-indexed attribute.  Fails if the name has an active index.
    RemoveAttribute { name: String },
    /// Change the declared type (and optional description) of a non-indexed
    /// attribute.  Fails if the name has an active index.
    UpdateAttribute {
        name: String,
        attr_type: AttributeType,
        #[serde(default)]
        list: bool,
        description: Option<String>,
    },
    /// Add a new `str` attribute and register it as an embedding field for
    /// semantic search.  Sets `semantic_search_enabled = true`.  Fails if the
    /// name already exists in `attributes` or `indices`, or if a vector index is
    /// already present (drop it first — a namespace has at most one).
    ///
    /// `vector_index` sets the namespace's vector-index settings the first time
    /// semantic search is enabled (omitted fields take their defaults); later it
    /// may only repeat the fixed ones (see [`vector_settings`]).
    AddEmbeddingAttribute {
        name: String,
        description: Option<String>,
        vector_index: Option<VectorIndexSpec>,
    },
    /// Enable the namespace's (single) vector index over **one or more**
    /// embedding fields in a single call.  Each name is registered as an
    /// embedding field and declared as a `str` attribute unless it already is
    /// one, and `semantic_search_enabled` is set.  Fails if a vector index is
    /// already present (drop it first), if `fields` is empty, or if any name is
    /// an index field, an attribute of another type, or duplicated within the
    /// list.  An existing `str` attribute is accepted because dropping a vector
    /// index keeps its fields as attributes: re-enabling over the same fields
    /// must work.
    ///
    /// This is the post-create way to (re)create a multi-field vector index:
    /// `DELETE /stores/{ns}/indices/vector` then enable with the full field set.
    ///
    /// `vector_index` is handled as for [`AddEmbeddingAttribute`](Self::AddEmbeddingAttribute).
    EnableVectorIndex {
        fields: Vec<String>,
        vector_index: Option<VectorIndexSpec>,
    },
    /// Change the namespace's search settings (`min_probes`, `max_probes`,
    /// `first_pass_top_k`, `top_k`) and/or its partition
    /// maintenance settings. Takes effect on later searches, splits and merges;
    /// nothing is re-embedded. Fails if the namespace has never had semantic
    /// search enabled.
    UpdateVectorSearch {
        search: SearchSpec,
        maintenance: Option<MaintenanceSpec>,
    },
}

/// Schema definition for a single document store instance.
///
/// One `DocStoreSchema` maps to exactly one namespace in the underlying
/// `minnal_db`.  The `ns_id` is `None` until the store is created via
/// `DocStore::create`, after which it is persisted in the schema JSON so
/// that drop operations can locate and clean up index directories.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocStoreSchema {
    /// The `minnal_db` namespace this store maps to.
    pub namespace: String,
    /// Mandatory store-kind discriminant; must be [`StoreType::Doc`].
    pub store_type: StoreType,
    /// The minnal_db internal namespace ID — set after creation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ns_id: Option<NamespaceId>,
    /// The type used as the document key.
    pub key_type: KeyType,
    /// Non-indexed attribute declarations (documentation / future validation).
    #[serde(default)]
    pub attributes: Vec<AttributeDef>,
    /// Field indices (0 to [`MAX_INDICES`] inclusive).
    pub indices: Vec<IndexSpec>,
    /// Whether semantic (vector) search is enabled for this store.
    ///
    /// When `true`, `embedding_fields` must be non-empty.  Both conditions
    /// together are required before a vector index KV store is set up by
    /// `DocStore::create`.
    #[serde(default)]
    pub semantic_search_enabled: bool,
    /// The top-level JSON fields whose string values are concatenated and
    /// embedded for semantic search.
    ///
    /// Each field must be declared as a `Str` attribute in `attributes`.
    /// Must be non-empty when `semantic_search_enabled` is `true`.
    /// Ignored if `semantic_search_enabled` is `false`.
    ///
    /// When building the embedding, fields are joined as:
    /// `"field_name: field_value\nfield_name: field_value\n…"`.
    /// Fields absent from the document are omitted from the concatenation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub embedding_fields: Vec<String>,
    /// The namespace's vector-index settings: embedding model and dimension,
    /// chunking, code widths and search defaults (see
    /// [`vector_settings`]). Filled in with defaults the first time
    /// semantic search is enabled. Kept when the vector index is dropped: the
    /// model, dimension, chunking and Pass-1 code width are fixed for the
    /// namespace's life.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vector_index: Option<VectorIndexSpec>,
}

impl DocStoreSchema {
    /// Validate the schema.
    ///
    /// Rules:
    /// - `namespace` must be non-empty; only ASCII alphanumerics, `_`, or `-`.
    /// - At most [`MAX_INDICES`] indices.
    /// - Every index field name must be non-empty and unique.
    /// - Non-indexed attribute names must be non-empty, unique among themselves,
    ///   and must not overlap with index field names.
    pub fn validate(&self) -> Result<(), SchemaError> {
        if self.store_type != StoreType::Doc {
            return Err(SchemaError::WrongStoreType {
                namespace: self.namespace.clone(),
                expected: "doc",
                found: "kv",
            });
        }
        validate_store_name(&self.namespace)?;

        if self.indices.len() > MAX_INDICES {
            return Err(SchemaError::TooManyIndices {
                count: self.indices.len(),
                max: MAX_INDICES,
            });
        }

        let mut seen = std::collections::HashSet::new();
        for (i, spec) in self.indices.iter().enumerate() {
            if spec.field.is_empty() {
                return Err(SchemaError::EmptyFieldName { index: i });
            }
            validate_index_field_name(&spec.field)?;
            if !seen.insert(spec.field.clone()) {
                return Err(SchemaError::DuplicateFieldName { field: spec.field.clone() });
            }
        }

        for attr in &self.attributes {
            if attr.name.is_empty() {
                return Err(SchemaError::EmptyAttributeName);
            }
            if seen.contains(&attr.name) {
                return Err(SchemaError::DuplicateFieldName { field: attr.name.clone() });
            }
            seen.insert(attr.name.clone());
        }

        if self.semantic_search_enabled {
            if self.embedding_fields.is_empty() {
                return Err(SchemaError::SemanticSearchMissingField);
            }

            let indexed_fields = self.indexed_field_names();
            // Build a set of attributes declared as Str for quick lookup.
            let str_attributes: std::collections::HashSet<&str> = self
                .attributes
                .iter()
                .filter(|a| a.attr_type == AttributeType::Str && !a.list)
                .map(|a| a.name.as_str())
                .collect();

            let mut seen_embedding = std::collections::HashSet::new();
            for f in &self.embedding_fields {
                if f.is_empty() {
                    return Err(SchemaError::SemanticSearchMissingField);
                }
                // The embedding text reads top-level keys only (`doc.get(f)`),
                // while type validation follows dotted paths — so a dotted
                // embedding field passed validation and was never embedded.
                if f.contains('.') {
                    return Err(SchemaError::InvalidFieldName {
                        field: f.clone(),
                        reason: "an embedding field must be a top-level key (no '.')",
                    });
                }
                if !seen_embedding.insert(f.as_str()) {
                    return Err(SchemaError::DuplicateFieldName { field: f.clone() });
                }
                if indexed_fields.contains(f.as_str()) {
                    return Err(SchemaError::EmbeddingFieldConflict { field: f.clone() });
                }
                if !str_attributes.contains(f.as_str()) {
                    return Err(SchemaError::EmbeddingFieldNotString { field: f.clone() });
                }
            }
        }

        if let Some(spec) = &self.vector_index {
            spec.resolve()?;
        }

        Ok(())
    }

    /// The namespace's resolved vector-index settings (the defaults when the
    /// schema has none yet).
    pub fn vector_settings(&self) -> Result<VectorIndexSettings, SchemaError> {
        Ok(vector_settings::resolve_or_default(self.vector_index.as_ref())?)
    }

    /// Fill `vector_index` with its defaults when semantic search is on (or the
    /// schema gives settings), so the saved schema shows the values in force.
    /// Called when a store is created or imported, with the server's defaults.
    pub fn settle_vector_index(&mut self, defaults: &IndexDefaults) -> Result<(), SchemaError> {
        if self.semantic_search_enabled || self.vector_index.is_some() {
            self.vector_index = Some(vector_settings::settle(None, self.vector_index.as_ref(), defaults)?);
        }
        Ok(())
    }

    /// Returns `true` when `semantic_search_enabled` is set and at least one
    /// `embedding_fields` entry is configured.
    ///
    /// Use this guard before setting up the vector index KV store.
    pub fn is_semantic_search_enabled(&self) -> bool {
        self.semantic_search_enabled && !self.embedding_fields.is_empty()
    }

    /// Return the names of all indexed fields.
    pub fn indexed_field_names(&self) -> std::collections::HashSet<&str> {
        self.indices.iter().map(|s| s.field.as_str()).collect()
    }

    /// Apply a [`SchemaAmendment`] in-place, enforcing the constraint that
    /// indexed fields cannot be removed or type-changed.
    ///
    /// Returns an error (via [`SchemaError`]) rather than panicking on
    /// constraint violations so that callers can propagate the error cleanly.
    pub fn apply_amendment(&mut self, amendment: SchemaAmendment) -> Result<(), SchemaError> {
        let indexed: std::collections::HashSet<&str> = self.indexed_field_names();
        match amendment {
            SchemaAmendment::AddAttribute {
                name,
                attr_type,
                list,
                description,
            } => {
                if indexed.contains(name.as_str()) {
                    return Err(SchemaError::AttributeIsIndexed { name });
                }
                if self.attributes.iter().any(|a| a.name == name) {
                    return Err(SchemaError::DuplicateFieldName { field: name });
                }
                self.attributes.push(AttributeDef {
                    name,
                    attr_type,
                    list,
                    description,
                });
                Ok(())
            }
            SchemaAmendment::RemoveAttribute { name } => {
                if indexed.contains(name.as_str()) {
                    return Err(SchemaError::AttributeIsIndexed { name });
                }
                let before = self.attributes.len();
                self.attributes.retain(|a| a.name != name);
                if self.attributes.len() == before {
                    return Err(SchemaError::AttributeNotFound { name });
                }
                Ok(())
            }
            SchemaAmendment::UpdateAttribute {
                name,
                attr_type,
                list,
                description,
            } => {
                if indexed.contains(name.as_str()) {
                    return Err(SchemaError::AttributeIsIndexed { name });
                }
                match self.attributes.iter_mut().find(|a| a.name == name) {
                    Some(attr) => {
                        attr.attr_type = attr_type;
                        attr.list = list;
                        attr.description = description;
                        Ok(())
                    }
                    None => Err(SchemaError::AttributeNotFound { name }),
                }
            }
            SchemaAmendment::AddEmbeddingAttribute {
                name,
                description,
                vector_index,
            } => {
                // A namespace has at most one vector index. Adding an embedding
                // attribute is how the vector index is created; once it exists,
                // reject further adds — the caller must drop the vector index
                // first (which also clears its backing data).
                if self.semantic_search_enabled {
                    return Err(SchemaError::SemanticSearchAlreadyEnabled {
                        namespace: self.namespace.clone(),
                    });
                }
                if name.is_empty() {
                    return Err(SchemaError::EmptyAttributeName);
                }
                if indexed.contains(name.as_str()) {
                    return Err(SchemaError::EmbeddingFieldConflict { field: name });
                }
                if self.attributes.iter().any(|a| a.name == name) {
                    return Err(SchemaError::DuplicateFieldName { field: name });
                }
                if self.embedding_fields.contains(&name) {
                    return Err(SchemaError::DuplicateFieldName { field: name });
                }
                let settled = vector_settings::settle(self.vector_index.as_ref(), vector_index.as_ref(), &IndexDefaults::default())?;
                self.vector_index = Some(settled);
                self.attributes.push(AttributeDef {
                    name: name.clone(),
                    attr_type: AttributeType::Str,
                    list: false,
                    description,
                });
                self.embedding_fields.push(name);
                self.semantic_search_enabled = true;
                Ok(())
            }
            SchemaAmendment::EnableVectorIndex { fields, vector_index } => {
                // One vector index per namespace — reject if already present.
                if self.semantic_search_enabled {
                    return Err(SchemaError::SemanticSearchAlreadyEnabled {
                        namespace: self.namespace.clone(),
                    });
                }
                if fields.is_empty() {
                    return Err(SchemaError::SemanticSearchMissingField);
                }
                // Validate every field up front so a bad entry leaves the schema
                // untouched (no partial application).
                let mut seen = std::collections::HashSet::new();
                for name in &fields {
                    if name.is_empty() {
                        return Err(SchemaError::SemanticSearchMissingField);
                    }
                    if !seen.insert(name.as_str()) {
                        return Err(SchemaError::DuplicateFieldName { field: name.clone() });
                    }
                    if indexed.contains(name.as_str()) {
                        return Err(SchemaError::EmbeddingFieldConflict { field: name.clone() });
                    }
                    if self
                        .attributes
                        .iter()
                        .any(|a| &a.name == name && (a.attr_type != AttributeType::Str || a.list))
                    {
                        return Err(SchemaError::EmbeddingFieldNotString { field: name.clone() });
                    }
                }
                let settled = vector_settings::settle(self.vector_index.as_ref(), vector_index.as_ref(), &IndexDefaults::default())?;
                self.vector_index = Some(settled);
                for name in fields {
                    if !self.attributes.iter().any(|a| a.name == name) {
                        self.attributes.push(AttributeDef {
                            name: name.clone(),
                            attr_type: AttributeType::Str,
                            list: false,
                            description: None,
                        });
                    }
                    self.embedding_fields.push(name);
                }
                self.semantic_search_enabled = true;
                Ok(())
            }
            SchemaAmendment::UpdateVectorSearch { search, maintenance } => {
                self.vector_index = Some(vector_settings::update_search(
                    self.vector_index.as_ref(),
                    &self.namespace,
                    &search,
                    maintenance.as_ref(),
                )?);
                Ok(())
            }
        }
    }
}

// ── Doc validation helpers ─────────────────────────────────────────────────

fn json_type_name(val: &serde_json::Value) -> &'static str {
    match val {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "bool",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

/// Check a present field's value against its declaration: one value of
/// `attr_type`, or an array of them for a `list`.
fn check_field(field: &str, attr_type: AttributeType, list: bool, val: &serde_json::Value) -> Result<(), SchemaError> {
    if !list {
        if attr_type.matches_value(val) {
            return Ok(());
        }
        return Err(SchemaError::FieldTypeMismatch {
            field: field.to_owned(),
            expected: attr_type.expected_json_type(),
            actual: json_type_name(val),
        });
    }
    let values = val.as_array().ok_or_else(|| SchemaError::FieldTypeMismatch {
        field: field.to_owned(),
        expected: "array",
        actual: json_type_name(val),
    })?;
    match values.iter().enumerate().find(|(_, v)| !attr_type.matches_value(v)) {
        None => Ok(()),
        Some((index, v)) => Err(SchemaError::FieldTypeMismatch {
            field: format!("{field}[{index}]"),
            expected: attr_type.expected_json_type(),
            actual: json_type_name(v),
        }),
    }
}

impl From<IndexType> for AttributeType {
    fn from(t: IndexType) -> Self {
        match t {
            IndexType::Bool => Self::Bool,
            IndexType::Int => Self::Int,
            IndexType::Str => Self::Str,
        }
    }
}

impl AttributeType {
    fn expected_json_type(self) -> &'static str {
        match self {
            AttributeType::Bool => "bool",
            AttributeType::Int => "integer",
            AttributeType::Str => "string",
        }
    }

    fn matches_value(self, val: &serde_json::Value) -> bool {
        match self {
            AttributeType::Bool => val.is_boolean(),
            AttributeType::Int => val.as_i64().is_some(),
            AttributeType::Str => val.is_string(),
        }
    }
}

/// Words the query lexer reads as keywords, whatever their case.
const QUERY_KEYWORDS: [&str; 6] = ["and", "or", "not", "in", "true", "false"];

/// The longest store name, in bytes. A store's namespaces include its vector
/// companions (`{name}_sparse_vector_meta` and the like), and each must fit a file
/// name; this leaves them ample room.
pub const MAX_STORE_NAME_LEN: usize = 128;

/// Check a store name: non-empty, at most [`MAX_STORE_NAME_LEN`] bytes, only ASCII
/// alphanumerics, `_` or `-`, and not a system namespace's (`system`, or starting
/// with `system_`, such as `system_schema`, where every store's schema is kept).
pub fn validate_store_name(name: &str) -> Result<(), SchemaError> {
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        return Err(SchemaError::InvalidNamespace);
    }
    if name.len() > MAX_STORE_NAME_LEN {
        return Err(SchemaError::StoreNameTooLong {
            len: name.len(),
            max: MAX_STORE_NAME_LEN,
        });
    }
    if name == crate::SYSTEM_NAMESPACE || name.starts_with("system_") {
        return Err(SchemaError::ReservedNamespace { namespace: name.to_owned() });
    }
    // These names belong to the vector index of the store named by the rest. A
    // store called `foo_dense_vector` would be taken for `foo`'s: removed by a
    // restart or by dropping `foo`, and written to by a semantic `foo`.
    if crate::namespace::VECTOR_COMPANION_SUFFIXES.iter().any(|suffix| name.ends_with(suffix)) {
        return Err(SchemaError::ReservedNamespace { namespace: name.to_owned() });
    }
    Ok(())
}

/// Check that an index field name is one the query language can name and the
/// index extractor can read: an identifier `[A-Za-z_][A-Za-z0-9_]*` that is not
/// a query keyword in any case.
///
/// Without this, an index could be created that no query can ever reference
/// (`created-at`, `in`, `NOT`), and a dotted name (`address.city`) was worse:
/// `validate_doc` follows the dotted path, so nested documents were accepted,
/// but the extractor reads a top-level key of that literal name, so the index
/// stayed empty — silently.
pub(crate) fn validate_index_field_name(field: &str) -> Result<(), SchemaError> {
    let invalid = |reason| {
        Err(SchemaError::InvalidFieldName {
            field: field.to_owned(),
            reason,
        })
    };
    let mut chars = field.chars();
    if !chars.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_') {
        return invalid("an index field name must start with a letter or '_'");
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return invalid("an index field name may contain only letters, digits and '_' (no '.', '-' or spaces)");
    }
    if QUERY_KEYWORDS.iter().any(|k| k.eq_ignore_ascii_case(field)) {
        return invalid("an index field name cannot be a query keyword (AND, OR, NOT, IN, TRUE, FALSE)");
    }
    Ok(())
}

impl DocStoreSchema {
    /// Validate that a document conforms to this schema.
    ///
    /// Rules:
    /// - `doc` must be a JSON object.
    /// - For every [`IndexSpec`]: if the field is present its JSON type must
    ///   match the declared [`IndexType`] (`bool`, integer number, or string), or
    ///   for a list field be an array of at most [`MAX_LIST_VALUES`] of them.
    /// - For every [`AttributeDef`]: if the field is present its JSON type must
    ///   match the declared [`AttributeType`], or be an array of it.
    ///
    /// Fields that are absent from the document are not an error — they are
    /// simply omitted from the index / treated as missing attributes.
    pub fn validate_doc(&self, doc: &serde_json::Value) -> Result<(), SchemaError> {
        if !doc.is_object() {
            return Err(SchemaError::DocNotObject);
        }

        for spec in &self.indices {
            if let Some(val) = doc.dot_get::<serde_json::Value>(&spec.field).unwrap_or(None) {
                let attr_type = AttributeType::from(spec.index_type);
                check_field(&spec.field, attr_type, spec.list, &val)?;
                if let Some(values) = val.as_array().filter(|v| v.len() > MAX_LIST_VALUES) {
                    return Err(SchemaError::ListTooLong {
                        field: spec.field.clone(),
                        len: values.len(),
                        max: MAX_LIST_VALUES,
                    });
                }
            }
        }

        for attr in &self.attributes {
            if let Some(val) = doc.dot_get::<serde_json::Value>(&attr.name).unwrap_or(None) {
                check_field(&attr.name, attr.attr_type, attr.list, &val)?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod list_tests;
#[cfg(test)]
mod tests;
