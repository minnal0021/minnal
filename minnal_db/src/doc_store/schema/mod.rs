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
mod tests {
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

    // ── Semantic search configuration tests ───────────────────────────────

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

    // ── validate_doc tests ────────────────────────────────────────────────────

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
}
