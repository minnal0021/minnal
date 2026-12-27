//! The state the handlers share: the open store and what the API needs beside it.

use std::{
    collections::HashMap,
    sync::{Arc, atomic::AtomicBool},
    time::Instant,
};

use minnal_db::doc_store::StoredSchema;
use minnal_db::semantic_search::service::SemanticSearchConfig as EmbeddingServiceConfig;
use minnal_db::{AsyncDb, DocStore, DocStoreSchema, KvStoreSchema};

/// What every handler can reach, passed to it by axum's `State` extractor.
///
/// Make one per open store and clone it: clones share the same state.
#[derive(Clone)]
pub struct AppState {
    /// The underlying document store.
    pub(crate) store: Arc<DocStore>,
    /// The engine under it (the store's own handle), for the admin routes on the
    /// engine's statistics and maintenance.
    pub(crate) db: Arc<AsyncDb>,
    /// Embedding-service settings for semantic search (URL, timeouts, cache
    /// TTL), used to probe a namespace's model when it enables semantic search.
    ///
    /// `None` only where a server is built without semantic search (tests).
    /// Set once at startup and never mutated.
    pub(crate) embedding_service: Option<EmbeddingServiceConfig>,
    /// Monotonic timestamp recorded when this state was made, at server start.
    ///
    /// Used by the `GET /admin/storage/health` endpoint to report uptime.
    pub(crate) started_at: Instant,
    /// Set while a (background) index checkpoint (field-index flush + compaction)
    /// is running, so the on-demand endpoint can reject overlapping runs instead
    /// of stacking expensive flush/compaction passes.
    pub(crate) index_checkpoint_running: Arc<AtomicBool>,
}

impl AppState {
    /// The state for serving `store`.
    ///
    /// `embedding_service` is the configuration `store` was opened with
    /// (`ConfigFile::semantic_search_config`). With `None`, a request that turns
    /// semantic search on is refused. The uptime that the API reports starts now.
    pub fn new(store: Arc<DocStore>, embedding_service: Option<EmbeddingServiceConfig>) -> Self {
        Self {
            db: store.db(),
            store,
            embedding_service,
            started_at: Instant::now(),
            index_checkpoint_running: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Every document store's schema by name, from the store's schema cache
    /// (no I/O; always current, whoever changed a schema).
    pub(crate) fn doc_schemas(&self) -> HashMap<String, Arc<DocStoreSchema>> {
        self.store
            .schemas()
            .into_iter()
            .filter_map(|s| match s {
                StoredSchema::Doc(s) => Some((s.namespace.clone(), s)),
                StoredSchema::Kv(_) => None,
            })
            .collect()
    }

    /// Every KV store's schema by name; see [`doc_schemas`](Self::doc_schemas).
    pub(crate) fn kv_schemas(&self) -> HashMap<String, Arc<KvStoreSchema>> {
        self.store
            .schemas()
            .into_iter()
            .filter_map(|s| match s {
                StoredSchema::Kv(s) => Some((s.namespace.clone(), s)),
                StoredSchema::Doc(_) => None,
            })
            .collect()
    }
}
