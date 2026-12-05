//! Semantic search over a document store: a whole-store search and a search
//! filtered by a predicate, with the per-request settings both resolve, and
//! the system-wide query-embedding cache they read through.

use super::*;

impl DocStore {
    /// The per-call config and partition for semantic namespace `namespace`
    /// (`ns_id`, from its schema) with `settings`, with one request's search
    /// `overrides` applied.
    pub(super) async fn namespace_semantics(
        &self,
        namespace: &str,
        ns_id: Option<crate::namespace::NamespaceId>,
        settings: &crate::doc_store::schema::vector_settings::VectorIndexSettings,
        overrides: &SearchSpec,
    ) -> Result<NamespaceSemantics, DocStoreError> {
        let ctx = self
            .semantic_ctx
            .as_ref()
            .ok_or_else(|| DocStoreError::EmbeddingFailed("semantic search not configured on this store".into()))?;
        // Validate the overrides before touching storage.
        overrides.apply(settings.search)?;
        let ns_id = ns_id.ok_or_else(|| DocStoreError::MissingNsId {
            namespace: namespace.to_owned(),
        })?;
        Ok(ctx.for_namespace(&self.db, namespace, ns_id, settings).await?.with_overrides(overrides)?)
    }

    /// Clear the system-wide query-embedding cache, returning the number of
    /// entries removed.
    ///
    /// Entries are keyed by embedding model, dimension and query text and hold
    /// the whole-query embedding, so neither a namespace's model nor its
    /// chunking settings (which only affect documents) invalidate them. Clear it when the service
    /// produces different vectors under the same model name, or stale vectors
    /// are served until the TTL expires. Exposed via the admin API.
    pub async fn clear_query_embedding_cache(&self) -> Result<usize, DocStoreError> {
        let ttl = self
            .semantic_ctx
            .as_ref()
            .map(|c| c.config.query_embedding_cache_ttl)
            .unwrap_or(crate::defaults::semantic_search::QUERY_EMBEDDING_CACHE_TTL);
        Ok(vector_kv::clear_cached_query_embeddings(&self.db, ttl).await?)
    }

    /// Run an approximate nearest-neighbour semantic search against `namespace`.
    ///
    /// Embeds `query_text` using the configured embedding service, then scores
    /// every quantised vector in the namespace's companion KV store and returns
    /// the top results sorted by descending dot-product similarity.
    ///
    /// The namespace's search settings (`min_probes`, `max_probes`,
    /// `first_pass_top_k`, `top_k`) apply unless `overrides` sets them for this query; overrides are
    /// validated against the same ranges as the schema.
    ///
    /// Returns [`DocStoreError::SemanticSearchNotEnabled`] if the namespace does
    /// not have `semantic_search_enabled`, and [`DocStoreError::EmbeddingFailed`]
    /// if no [`SemanticSearchContext`] is attached or the embedding service call
    /// fails.
    pub async fn search_semantic(
        &self,
        namespace: &str,
        query_text: &str,
        overrides: &SearchSpec,
        pagination: Pagination,
    ) -> Result<Page<crate::semantic_search::index::vector_index::QueryResult>, DocStoreError> {
        self.timed(namespace, crate::metrics::Operation::Search, async {
            if self.semantic_ctx.is_none() {
                return Err(DocStoreError::EmbeddingFailed("semantic search not configured on this store".into()));
            }
            let schema = self.load_schema(namespace)?;
            if !schema.semantic_search_enabled {
                return Err(DocStoreError::SemanticSearchNotEnabled {
                    namespace: namespace.to_string(),
                });
            }
            let ns = self
                .namespace_semantics(namespace, schema.ns_id, &self.schemas.vector_settings(namespace)?.0, overrides)
                .await?;

            debug!("semantic search namespace='{}' top_k={}", namespace, ns.config.top_k_results);
            let (query_dense, query_sparse) = ns.query_embeddings(&self.db, query_text).await?;

            let db_store = vector_kv::DbVectorStore::new(&self.db, namespace)
                .await
                .map_err(|e| DocStoreError::EmbeddingFailed(e.to_string()))?;

            // Search under the routing epoch: a split cannot delete a posting's old
            // keys while this search may still be scanning by the routing before it.
            let _epoch = ns.partition.read_epoch().await;
            let partition = ns.partition.snapshot();
            let all = crate::semantic_search::service::search(
                &ns.config,
                namespace,
                &*partition,
                &query_sparse,
                &query_dense,
                &db_store,
                None::<fn(&[u8]) -> bool>,
                None,
            )
            .await?;

            debug!("semantic search namespace='{}' returned {} results", namespace, all.len());
            Ok(Page::from_vec(all, pagination))
        })
        .await
    }

    /// Run an approximate nearest-neighbour semantic search restricted to documents
    /// that also satisfy an index `predicate`.
    ///
    /// This is a two-phase operation:
    /// 1. Execute `predicate` against the index layer to obtain a set of matching
    ///    document IDs (same semantics as [`query`]).
    /// 2. Run ANN search, but skip any candidate whose raw ID bytes are not in
    ///    that set — so only documents that pass both the semantic ranking *and*
    ///    the predicate are returned.
    ///
    /// Returns the same errors as [`search_semantic`], and propagates any index
    /// query errors from `predicate`.
    ///
    /// [`query`]: DocStore::query
    /// [`search_semantic`]: DocStore::search_semantic
    pub async fn search_semantic_filtered(
        &self,
        namespace: &str,
        query_text: &str,
        predicate: &str,
        overrides: &SearchSpec,
        pagination: Pagination,
    ) -> Result<Page<crate::semantic_search::index::vector_index::QueryResult>, DocStoreError> {
        self.timed(namespace, crate::metrics::Operation::FilteredSearch, async {
            // Refuse before evaluating the predicate: a store without semantic
            // search cannot answer, however cheap or costly the predicate is.
            if self.semantic_ctx.is_none() {
                return Err(DocStoreError::EmbeddingFailed("semantic search not configured on this store".into()));
            }
            let schema = self.load_schema(namespace)?;
            if !schema.semantic_search_enabled {
                return Err(DocStoreError::SemanticSearchNotEnabled {
                    namespace: namespace.to_string(),
                });
            }
            // Validate overrides before evaluating the predicate, too.
            let ns = self
                .namespace_semantics(namespace, schema.ns_id, &self.schemas.vector_settings(namespace)?.0, overrides)
                .await?;

            // Phase 1: evaluate the predicate into a test on document keys. Pass 1
            // applies it to every chunk it scans, before scoring, so the predicate
            // filters candidates ahead of top-k selection (a pre-filter: a selective
            // predicate still gets its top k). The matches stay a row bitmap unless
            // they are few (`db::indexing::row_filter`): they are never all turned
            // into keys. A degraded predicate index means the candidate set itself
            // is short, so the ANN results are filtered against an incomplete
            // allow-list. That has to reach the caller just as it does for a plain
            // query.
            let schema_ns_id = schema.ns_id.ok_or_else(|| DocStoreError::MissingNsId {
                namespace: namespace.to_owned(),
            })?;
            let (filter, outcome) = self.db.query_filter(schema_ns_id, predicate.to_owned()).await?;
            let degraded_fields = self.degraded_field_names(schema_ns_id, &outcome);

            // Phase 2: ANN search with the filter closure.
            let (query_dense, query_sparse) = ns.query_embeddings(&self.db, query_text).await?;

            let db_store = vector_kv::DbVectorStore::new(&self.db, namespace)
                .await
                .map_err(|e| DocStoreError::EmbeddingFailed(e.to_string()))?;

            // Search under the routing epoch: a split cannot delete a posting's old
            // keys while this search may still be scanning by the routing before it.
            let _epoch = ns.partition.read_epoch().await;
            let partition = ns.partition.snapshot();
            let all = crate::semantic_search::service::search(
                &ns.config,
                namespace,
                &*partition,
                &query_sparse,
                &query_dense,
                &db_store,
                Some(move |id: &[u8]| filter.contains(id)),
                None,
            )
            .await?;

            Ok(Page::from_vec(all, pagination).with_degraded_fields(degraded_fields))
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::doc_store::tests::test_support::*;

    /// Semantic search on a store without it enabled is the caller's mistake,
    /// so it must surface as `SemanticSearchNotEnabled` (422 over REST), not as
    /// `EmbeddingFailed`, which blames the embedding service and becomes a 500.
    /// The check runs before any embedding call, so no service is needed here.
    #[tokio::test]
    async fn semantic_search_on_a_store_without_it_reports_not_enabled() {
        let db_dir = TempDir::new().unwrap();
        let store = open_fresh(db_dir.path()).await;
        store.create(make_schema("plain", vec![])).await.unwrap();
        store
            .create_kv(make_kv_schema("plain_kv", KvKeyType::Str, KvValueType::Str))
            .await
            .unwrap();

        let err = store
            .search_semantic("plain", "q", &SearchSpec::default(), Pagination::default())
            .await
            .unwrap_err();
        assert!(matches!(err, DocStoreError::SemanticSearchNotEnabled { .. }), "search_semantic: {err:?}");

        let err = store
            .search_semantic_filtered("plain", "q", "x = 1", &SearchSpec::default(), Pagination::default())
            .await
            .unwrap_err();
        assert!(
            matches!(err, DocStoreError::SemanticSearchNotEnabled { .. }),
            "search_semantic_filtered: {err:?}"
        );

        let err = store
            .kv_search_semantic("plain_kv", "q", &SearchSpec::default(), Pagination::default())
            .await
            .unwrap_err();
        assert!(
            matches!(err, DocStoreError::SemanticSearchNotEnabled { .. }),
            "kv_search_semantic: {err:?}"
        );

        store.shutdown().await.unwrap();
    }
}
