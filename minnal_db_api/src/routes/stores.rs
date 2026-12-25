//! Store lifecycle endpoints — a single unified `/stores` path for both
//! document stores and KV stores, dispatched on the schema's `store_type`:
//!
//! ```text
//! GET    /stores                 → list all stores (doc and KV)
//! POST   /stores                 → create a store (store_type in payload picks doc vs kv)
//! DELETE /stores/{ns}            → drop a store (kind resolved from its schema)
//! GET    /stores/{ns}/schema     → fetch a store's schema (doc or KV)
//! PATCH  /stores/{ns}/schema     → amend schema (doc stores only; KV → 409)
//! ```

use axum::{
    Json,
    extract::{Path, State},
    http::StatusCode,
    response::IntoResponse,
};
use minnal_db::doc_store::schema::vector_settings::{MaintenanceSpec, SearchSpec, VectorIndexSettings, VectorIndexSpec};
use minnal_db::{AttributeType, DocStoreError, DocStoreSchema, KvStoreSchema, SchemaAmendment, SchemaError, StoreType};
use serde::Deserialize;
use tracing::{debug, info, warn};

use crate::{AppState, error::AppError};

/// Read the mandatory `store_type` discriminant from a raw create/import
/// payload, returning a 400 if it is missing or unparseable.
pub(crate) fn store_type_from_value(body: &serde_json::Value) -> Result<StoreType, AppError> {
    body.get("store_type")
        .and_then(|v| serde_json::from_value::<StoreType>(v.clone()).ok())
        .ok_or_else(|| {
            AppError::from(DocStoreError::InvalidId(
                "payload is missing a valid 'store_type' (expected \"doc\" or \"kv\")".into(),
            ))
        })
}

pub async fn list(State(state): State<AppState>) -> Result<impl IntoResponse, AppError> {
    debug!("listing stores");
    // Combine both kinds; each schema carries its own `store_type` so callers
    // can tell them apart.
    let mut stores = state.store.list()?;
    stores.extend(state.store.list_kv()?);
    Ok(Json(stores))
}

/// `POST /stores` — create a doc or KV store, dispatched on the payload's
/// `store_type`.
pub async fn create(State(state): State<AppState>, Json(body): Json<serde_json::Value>) -> Result<impl IntoResponse, AppError> {
    match store_type_from_value(&body)? {
        StoreType::Doc => {
            let schema: DocStoreSchema =
                serde_json::from_value(body).map_err(|e| AppError::from(DocStoreError::Schema(SchemaError::Malformed(e))))?;
            create_doc_schema(&state, schema).await
        }
        StoreType::Kv => {
            let schema: KvStoreSchema = serde_json::from_value(body).map_err(|e| AppError::from(DocStoreError::Schema(SchemaError::Malformed(e))))?;
            create_kv_schema(&state, schema).await
        }
    }
}

/// `202 Accepted` with the store's name and its new lifecycle state: the
/// lifecycle governor finishes the create or drop in the background, and
/// `GET /stores/{ns}` (or `GET /stores`) shows when it is done.
fn accepted(namespace: &str, state: minnal_db::NamespaceState) -> (StatusCode, Json<serde_json::Value>) {
    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({ "namespace": namespace, "state": state.as_str() })),
    )
}

/// Core doc-store creation, shared by `POST /stores` and schema import.
/// Answers once the store is recorded as `creating`; see [`accepted`].
pub(crate) async fn create_doc_schema(state: &AppState, schema: DocStoreSchema) -> Result<(StatusCode, Json<serde_json::Value>), AppError> {
    // Reject semantic-search-enabled stores when the server runs without
    // semantic search: writes would never be embedded.
    if schema.semantic_search_enabled {
        require_semantic_search(state)?;
        // An invalid `vector_index` is reported by `create` itself.
        if let Ok(settings) = schema.vector_settings() {
            probe_model(state, &settings).await?;
        }
    }
    let ns = schema.namespace.clone();
    info!(namespace = %ns, semantic_search = schema.semantic_search_enabled, "creating store");
    state.store.begin_create(schema).await?;
    Ok(accepted(&ns, minnal_db::NamespaceState::Creating))
}

/// `DELETE /stores/{ns}`: answers `202` once the store is `deleting` (it then
/// refuses every request but the admin views); the lifecycle governor removes
/// it, and it is gone once `GET /stores/{ns}` answers 404. A store already being
/// deleted answers 202 again; one still being created cannot be dropped (409).
pub async fn drop_store(State(state): State<AppState>, Path(ns): Path<String>) -> Result<impl IntoResponse, AppError> {
    info!(namespace = %ns, "dropping store");
    let store_type = state.store.store_type(&ns).map_err(|e| AppError::from(e).with_ns(&ns))?;
    match store_type {
        StoreType::Doc => state.store.begin_remove(&ns),
        StoreType::Kv => state.store.begin_remove_kv(&ns),
    }
    .map_err(|e| AppError::from(e).with_ns(&ns))?;
    Ok(accepted(&ns, minnal_db::NamespaceState::Deleting))
}

pub async fn get_schema(State(state): State<AppState>, Path(ns): Path<String>) -> Result<impl IntoResponse, AppError> {
    match state.store.store_type(&ns).map_err(|e| AppError::from(e).with_ns(&ns))? {
        StoreType::Doc => Ok(Json(
            serde_json::to_value(state.store.get_schema(&ns)?).map_err(|e| AppError::from(DocStoreError::from(e)))?,
        )),
        StoreType::Kv => Ok(Json(
            serde_json::to_value(state.store.get_kv_schema(&ns).map_err(|e| AppError::from(e).with_ns(&ns))?)
                .map_err(|e| AppError::from(DocStoreError::from(e)))?,
        )),
    }
}

/// Request body for `PATCH /stores/{ns}/schema`.
///
/// Uses a `"op"` discriminant to select the amendment type:
/// ```json
/// {"op": "add_attribute",    "name": "email", "attr_type": "str", "description": "..."}
/// {"op": "remove_attribute", "name": "email"}
/// {"op": "update_attribute", "name": "email", "attr_type": "int"}
/// ```
#[allow(clippy::enum_variant_names)]
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub(crate) enum AmendRequest {
    AddAttribute {
        name: String,
        attr_type: AttributeType,
        /// Whether the field holds an array of `attr_type` values.
        #[serde(default)]
        list: bool,
        description: Option<String>,
    },
    RemoveAttribute {
        name: String,
    },
    UpdateAttribute {
        name: String,
        attr_type: AttributeType,
        /// Whether the field holds an array of `attr_type` values.
        #[serde(default)]
        list: bool,
        description: Option<String>,
    },
    AddEmbeddingAttribute {
        name: String,
        description: Option<String>,
        #[serde(default)]
        vector_index: Option<VectorIndexSpec>,
    },
    EnableVectorIndex {
        fields: Vec<String>,
        #[serde(default)]
        vector_index: Option<VectorIndexSpec>,
    },
    /// `{"op": "update_vector_search", "search": {"max_probes": 200},
    /// "maintenance": {"target_posting_size": 256}}`: change the store's search
    /// and/or partition maintenance settings (doc and KV stores).
    UpdateVectorSearch {
        #[serde(default)]
        search: SearchSpec,
        #[serde(default)]
        maintenance: Option<MaintenanceSpec>,
    },
}

impl From<AmendRequest> for SchemaAmendment {
    fn from(r: AmendRequest) -> Self {
        match r {
            AmendRequest::AddAttribute {
                name,
                attr_type,
                list,
                description,
            } => SchemaAmendment::AddAttribute {
                name,
                attr_type,
                list,
                description,
            },
            AmendRequest::RemoveAttribute { name } => SchemaAmendment::RemoveAttribute { name },
            AmendRequest::UpdateAttribute {
                name,
                attr_type,
                list,
                description,
            } => SchemaAmendment::UpdateAttribute {
                name,
                attr_type,
                list,
                description,
            },
            AmendRequest::AddEmbeddingAttribute {
                name,
                description,
                vector_index,
            } => SchemaAmendment::AddEmbeddingAttribute {
                name,
                description,
                vector_index,
            },
            AmendRequest::EnableVectorIndex { fields, vector_index } => SchemaAmendment::EnableVectorIndex { fields, vector_index },
            AmendRequest::UpdateVectorSearch { search, maintenance } => SchemaAmendment::UpdateVectorSearch { search, maintenance },
        }
    }
}

pub async fn amend_schema(
    State(state): State<AppState>,
    Path(ns): Path<String>,
    Json(req): Json<AmendRequest>,
) -> Result<impl IntoResponse, AppError> {
    info!(namespace = %ns, "amending schema");

    // Search defaults apply to doc and KV stores alike.
    if let AmendRequest::UpdateVectorSearch { search, maintenance } = &req {
        state.store.update_vector_search(&ns, search, maintenance.as_ref()).await?;
        return Ok(StatusCode::NO_CONTENT.into_response());
    }

    // Enabling the vector index (single- or multi-field) requires semantic
    // search infrastructure, and a model the embedding service serves.
    if matches!(&req, AmendRequest::AddEmbeddingAttribute { .. } | AmendRequest::EnableVectorIndex { .. }) {
        require_semantic_search(&state)?;
        // Apply to a copy first: the probe needs the resulting settings, and a
        // rejected model must leave the stored schema untouched.
        let mut preview = state.store.get_schema(&ns)?;
        let amendment: SchemaAmendment = match &req {
            AmendRequest::AddEmbeddingAttribute {
                name,
                description,
                vector_index,
            } => SchemaAmendment::AddEmbeddingAttribute {
                name: name.clone(),
                description: description.clone(),
                vector_index: vector_index.clone(),
            },
            AmendRequest::EnableVectorIndex { fields, vector_index } => SchemaAmendment::EnableVectorIndex {
                fields: fields.clone(),
                vector_index: vector_index.clone(),
            },
            _ => unreachable!("matched above"),
        };
        if preview.apply_amendment(amendment).is_ok()
            && let Ok(settings) = preview.vector_settings()
        {
            probe_model(&state, &settings).await?;
        }
    }

    // Removing the last embedding field turns semantic search off, and the
    // vector index is removed by a `vector_cleanup` job: 202 with its name.
    if let AmendRequest::RemoveAttribute { name } = &req {
        return Ok(match state.store.begin_remove_attribute(&ns, name)? {
            Some(job) => {
                info!(namespace = %ns, "last embedding field removed — vector index cleanup started");
                crate::routes::indices::job_accepted(&ns, &job).into_response()
            }
            None => StatusCode::NO_CONTENT.into_response(),
        });
    }

    state.store.amend(&ns, req.into()).await?;
    Ok(StatusCode::NO_CONTENT.into_response())
}

/// Refuse a semantic-search operation when the server runs without semantic
/// search.
fn require_semantic_search(state: &AppState) -> Result<(), AppError> {
    if state.embedding_service.is_none() {
        return Err(DocStoreError::EmbeddingFailed("semantic search is not configured on this server".into()).into());
    }
    Ok(())
}

/// Ask the embedding service whether it serves `settings`' model at its
/// dimension. A rejection (unknown model, another dimension) fails the request;
/// an unreachable or still-loading service only warns, because the embed queue
/// retries until it comes back.
async fn probe_model(state: &AppState, settings: &VectorIndexSettings) -> Result<(), AppError> {
    let Some(service) = &state.embedding_service else {
        return Ok(());
    };
    // The local check first: it is free, and names the models this server
    // allows, when it lists them.
    state.store.check_vector_model(settings)?;
    let probe = minnal_db::semantic_search::service::SemanticSearchConfig {
        model_name: settings.embedding_model.clone(),
        embedding_dim: settings.embedding_dim as usize,
        ..service.clone()
    };
    match minnal_db::semantic_search::service::check_embedding_service(&probe).await {
        Ok(()) => Ok(()),
        Err(e) if e.is_configuration_error() => Err(DocStoreError::EmbeddingModelUnavailable {
            model: settings.embedding_model.clone(),
            dim: settings.embedding_dim,
            reason: e.to_string(),
        }
        .into()),
        Err(e) => {
            warn!(
                model = %settings.embedding_model, dim = settings.embedding_dim,
                "embedding service check failed; accepting the store, embeds will retry: {e}"
            );
            Ok(())
        }
    }
}

// ── KV store creation (shared core) ─────────────────────────────────────────────

/// Core KV-store creation, shared by `POST /stores` and schema import.
/// Answers once the store is recorded as `creating`; see [`accepted`].
pub(crate) async fn create_kv_schema(state: &AppState, schema: KvStoreSchema) -> Result<(StatusCode, Json<serde_json::Value>), AppError> {
    if schema.semantic_search_enabled {
        require_semantic_search(state)?;
        if let Ok(settings) = schema.vector_settings() {
            probe_model(state, &settings).await?;
        }
    }
    let ns = schema.namespace.clone();
    info!(namespace = %ns, value_type = ?schema.value_type, "creating KV store");
    state.store.begin_create_kv(schema).await?;
    Ok(accepted(&ns, minnal_db::NamespaceState::Creating))
}
