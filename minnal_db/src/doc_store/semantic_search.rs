//! Semantic search over a document store: a whole-store search and a search
//! filtered by a predicate, with the per-request settings both resolve, and
//! the system-wide query-embedding cache they read through.

use super::*;
use crate::semantic_search::service::{FilterPath, FilterPlanInput, ProbeReport, filter_plan};
use crate::vector_index::search_strategy::FilterStrategy;

/// How a semantic search answered, for its response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SearchReport {
    /// How far the search read the index; `None` when it read no posting (the
    /// exact path chosen at the start).
    pub probe: Option<ProbeReport>,
    /// With a predicate: the path taken and how many documents matched.
    pub filter: Option<FilterReport>,
}

/// How a filtered search applied its predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilterReport {
    /// Every match scored, the predicate checked on each chunk the indexed
    /// search scanned, or the second abandoned for the first part-way.
    pub path: FilterPath,
    /// Documents the predicate matched.
    pub matches: usize,
}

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
            let outcome = crate::semantic_search::service::search_with_report(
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

            debug!("semantic search namespace='{}' returned {} results", namespace, outcome.results.len());
            Ok(Page::from_vec(outcome.results, pagination).with_search_report(SearchReport {
                probe: Some(outcome.probe),
                filter: None,
            }))
        })
        .await
    }

    /// Run an approximate nearest-neighbour semantic search restricted to documents
    /// that also satisfy an index `predicate`.
    ///
    /// This is a two-phase operation:
    /// 1. Execute `predicate` against the index layer to obtain its matching
    ///    documents (same semantics as [`query`]).
    /// 2. Choose how to apply it (the store's `filter_strategy`, under `auto`
    ///    by estimated cost: [`filter_plan::plan`]). The **exact** path
    ///    scores every match by its whole-document code; it is always taken
    ///    for at most `first_pass_top_k` matches, where Pass 1 would have
    ///    nothing to choose between and an indexed search would miss the
    ///    matches outside the postings it reads.
    /// 3. The **inline** path runs the ANN search, skipping any candidate the
    ///    predicate does not match before it is scored, so only documents that
    ///    pass both the semantic ranking *and* the predicate are returned.
    ///    Under `auto`, an adaptive search that finds the matches sparser than
    ///    estimated stops reading and takes the exact path instead.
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

            // Phase 1: evaluate the predicate into a test on document keys. The
            // matches stay a row bitmap unless they are few
            // (`db::indexing::row_filter`), and are turned into keys only when the
            // exact path below scores every one. A degraded predicate index means
            // the matches themselves are short, so the results are drawn from an
            // incomplete allow-list. That has to reach the caller just as it does
            // for a plain query.
            let schema_ns_id = schema.ns_id.ok_or_else(|| DocStoreError::MissingNsId {
                namespace: namespace.to_owned(),
            })?;
            let (filter, outcome) = self.db.query_filter(schema_ns_id, predicate.to_owned()).await?;
            let degraded_fields = self.degraded_field_names(schema_ns_id, &outcome);

            // Phase 2: the path, from the match count and the partition's size
            // (`Filtered-Search-Design.md` → Part 3).
            let matches = outcome.total;
            let path = {
                let partition = ns.partition.snapshot();
                filter_path(
                    ns.search.filter_strategy,
                    &FilterPlanInput {
                        matches,
                        target: ns.config.first_pass_sparse_search_top_k,
                        total_entries: partition.total_entries(),
                        postings: partition.postings(),
                        max_probes: ns.config.probe.per_query(),
                        adaptive: ns.config.probe.ceiling.is_some(),
                        reads_chunks: ns.config.ranks_by_chunks(),
                    },
                )
            };
            let db_store = vector_kv::DbVectorStore::new(&self.db, namespace)
                .await
                .map_err(|e| DocStoreError::EmbeddingFailed(e.to_string()))?;

            // Inline: the ANN search, testing each scanned chunk's document
            // against the filter before scoring it, so the predicate filters
            // candidates ahead of top-k selection (a pre-filter). Under `auto`
            // an adaptive search hands over to the exact path when the matches
            // turn out sparser near the query than estimated.
            let mut probe = None;
            let (query_dense, filter) = if path == FilterPath::Inline {
                let (query_dense, query_sparse) = ns.query_embeddings(&self.db, query_text).await?;
                let switch = ns.search.filter_strategy == FilterStrategy::Auto;
                // Search under the routing epoch: a split cannot delete a posting's
                // old keys while this search may still be scanning by the routing
                // before it.
                let _epoch = ns.partition.read_epoch().await;
                let partition = ns.partition.snapshot();
                let searched = if switch {
                    crate::semantic_search::service::search_filtered_with_report(
                        &ns.config,
                        namespace,
                        &*partition,
                        &query_sparse,
                        &query_dense,
                        &db_store,
                        &filter,
                        matches,
                        None,
                    )
                    .await?
                } else {
                    crate::semantic_search::service::search_with_report(
                        &ns.config,
                        namespace,
                        &*partition,
                        &query_sparse,
                        &query_dense,
                        &db_store,
                        Some(&filter),
                        None,
                    )
                    .await?
                };
                if !searched.switched_to_exact {
                    return Ok(Page::from_vec(searched.results, pagination)
                        .with_degraded_fields(degraded_fields)
                        .with_search_report(SearchReport {
                            probe: Some(searched.probe),
                            filter: Some(FilterReport {
                                path: FilterPath::Inline,
                                matches,
                            }),
                        }));
                }
                probe = Some(searched.probe);
                (Some(query_dense), filter)
            } else {
                (None, filter)
            };

            // Exact: every match scored by Pass 2's estimator, with no posting
            // read (`Filtered-Search-Design.md` → Part 1). Whole-document codes
            // do not depend on the partition; the matches' chunks do, and a
            // `chunk_weight` reads them, so the routing epoch is held for those.
            let report = SearchReport {
                probe,
                filter: Some(FilterReport {
                    path: if probe.is_some() {
                        FilterPath::InlineThenExact
                    } else {
                        FilterPath::Exact
                    },
                    matches,
                }),
            };
            let keys = self.db.matching_keys(schema_ns_id, filter).await?;
            if keys.is_empty() {
                return Ok(Page::from_vec(Vec::new(), pagination)
                    .with_degraded_fields(degraded_fields)
                    .with_search_report(report));
            }
            let query_dense = match query_dense {
                Some(q) => q,
                None => ns.query_embeddings(&self.db, query_text).await?.0,
            };
            let _epoch = if ns.config.ranks_by_chunks() {
                Some(ns.partition.read_epoch().await)
            } else {
                None
            };
            let partition = ns.partition.snapshot();
            let all = crate::semantic_search::service::search_exact(&ns.config, namespace, &*partition, &query_dense, &db_store, keys, None).await?;
            Ok(Page::from_vec(all, pagination)
                .with_degraded_fields(degraded_fields)
                .with_search_report(report))
        })
        .await
    }
}

/// The path a filtered search starts on under `strategy`: at most
/// `first_pass_top_k` matches always take the exact path; above that `exact`
/// and `inline` are taken as named, and `auto` follows the cost model.
fn filter_path(strategy: FilterStrategy, input: &FilterPlanInput) -> FilterPath {
    match strategy {
        _ if input.matches <= input.target => FilterPath::Exact,
        FilterStrategy::Exact => FilterPath::Exact,
        FilterStrategy::Inline => FilterPath::Inline,
        FilterStrategy::Auto => filter_plan::plan(input),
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

    /// At most `first_pass_top_k` matches always take the exact path, whatever
    /// the strategy; above it, `exact` and `inline` are taken as named.
    #[test]
    fn few_matches_are_always_scored_and_forced_strategies_are_obeyed() {
        let input = |matches| FilterPlanInput {
            matches,
            target: 1_000,
            total_entries: 100_000,
            postings: 1_000,
            max_probes: 256,
            adaptive: true,
            reads_chunks: false,
        };
        for s in [FilterStrategy::Auto, FilterStrategy::Exact, FilterStrategy::Inline] {
            assert_eq!(filter_path(s, &input(1_000)), FilterPath::Exact);
        }
        assert_eq!(filter_path(FilterStrategy::Exact, &input(50_000)), FilterPath::Exact);
        assert_eq!(filter_path(FilterStrategy::Inline, &input(1_001)), FilterPath::Inline);
        assert_eq!(filter_path(FilterStrategy::Auto, &input(50_000)), filter_plan::plan(&input(50_000)));
    }
}
