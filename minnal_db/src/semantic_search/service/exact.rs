//! The exact path of a filtered search: score every document a predicate
//! matches by its whole-document code, with no index and no Pass 1.
//!
//! An indexed search reads only the postings nearest the query, so a match
//! whose chunks all sit further away is never seen, and a predicate that
//! matches few documents returns fewer results than it could. When the
//! matches are few, scoring all of them costs less than reading postings, and
//! the result is the true top `top_k` of the matches under Pass 2's score: the
//! score the indexed search ranks its final results by. A document with no
//! dense entry (not yet embedded, or no text) is skipped, as the indexed search
//! would never find it either. Design: `Filtered-Search-Design.md` → *Part 1*.
//!
//! Whole-document codes are encoded against the zero centre and do not depend
//! on the partition, so without a `chunk_weight` the exact path needs no routing
//! epoch: a split or a rebuild cannot change what it reads.
//!
//! With a `chunk_weight`, a match's score also takes in its best chunk
//! (`best_chunk`). Its chunks are found through its document record and read by
//! key, still with no posting read, but where they are filed does depend on the
//! partition: the caller then holds the routing epoch, and `layout` must be a
//! snapshot taken inside it.

use log::debug;

use super::best_chunk::best_chunks;
use super::pass1::Pass1Scorer;
use super::pass2::{DenseScorer, TopK};
use super::{SCORING_GATE, SemanticSearchConfig};
use crate::semantic_search::cluster::IvfLayout;
use crate::semantic_search::index::vector_index::{QueryResult, VectorKvStore};

/// Matches whose dense entries are read, and then scored, at a time: it bounds
/// a search's memory to about this many codes (about 800 bytes each at 768
/// dimensions, so about 1.6 MB), and lets the scoring permit go between
/// batches. Each batch is one blocking read, so a smaller batch costs about
/// 75 µs more per batch, not less.
const EXACT_BATCH: usize = 2_048;

/// Score every document of `doc_ids` against the whole-query embedding
/// `query_dense_embedding` and return the best `top_k` (`config.top_k_results`
/// when `None`), best first. `layout` supplies the rotation codes are stored in
/// and, with a `chunk_weight`, the centres chunk codes are decoded with; the
/// caller then holds the partition's routing epoch.
///
/// Each batch's dense entries are read with no permit held, then scored
/// holding a `SCORING_GATE` permit, which is released before the next read:
/// a permit is never held across an `.await`.
pub async fn search_exact<K, L>(
    config: &SemanticSearchConfig,
    namespace: &str,
    layout: &L,
    query_dense_embedding: &[f32],
    kv_store: &K,
    doc_ids: Vec<Vec<u8>>,
    top_k: Option<usize>,
) -> Result<Vec<QueryResult>, crate::KVError>
where
    K: VectorKvStore,
    L: IvfLayout + ?Sized,
{
    search_exact_in_batches(config, namespace, layout, query_dense_embedding, kv_store, doc_ids, top_k, EXACT_BATCH).await
}

/// [`search_exact`] reading `batch` matches at a time; tests pass a small
/// batch so a search spans several.
#[allow(clippy::too_many_arguments)]
async fn search_exact_in_batches<K, L>(
    config: &SemanticSearchConfig,
    namespace: &str,
    layout: &L,
    query_dense_embedding: &[f32],
    kv_store: &K,
    doc_ids: Vec<Vec<u8>>,
    top_k: Option<usize>,
    batch: usize,
) -> Result<Vec<QueryResult>, crate::KVError>
where
    K: VectorKvStore,
    L: IvfLayout + ?Sized,
{
    if query_dense_embedding.is_empty() || doc_ids.is_empty() {
        return Ok(vec![]);
    }
    debug!("exact search: scoring {} matching documents", doc_ids.len());
    let rotated = layout.rotate(query_dense_embedding);
    let queries = [query_dense_embedding.to_vec()];
    let chunk_scorer = config
        .ranks_by_chunks()
        .then(|| Pass1Scorer::new(config, namespace, layout, &queries, vec![rotated.clone()]));
    let scorer = DenseScorer::new(namespace, config.number_of_bits_for_dense_quantisation, query_dense_embedding, rotated);
    let mut top = TopK::new(top_k.unwrap_or(config.top_k_results));
    let mut doc_ids = doc_ids.into_iter().peekable();
    while doc_ids.peek().is_some() {
        let ids: Vec<Vec<u8>> = doc_ids.by_ref().take(batch).collect();
        let raw = kv_store.get_dense_entries_batch(&ids).await?;
        let chunks = match &chunk_scorer {
            Some(_) => kv_store.get_doc_chunks_batch(&ids).await?,
            None => Vec::new(),
        };
        let _permit = SCORING_GATE.acquire().await.expect("SCORING_GATE is never closed");
        let best = chunk_scorer.as_ref().map(|s| best_chunks(config, s, &ids, &chunks));
        top.extend(scorer.score_all(ids, raw, best.as_ref()));
    }
    Ok(top.into_results())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semantic_search::cluster::{Cluster, ClusterIndex, ProbeSettings};
    use crate::semantic_search::service::{index_embeddings, search};
    use crate::semantic_search::vector_kv::{DbVectorStore, create_vector_namespaces, upsert_vectors};

    const DIM: usize = 768;

    fn unit_vec(seed: u64) -> Vec<f32> {
        let mut st = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut v: Vec<f32> = (0..DIM)
            .map(|_| {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                (st >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect();
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter_mut().for_each(|x| *x /= n);
        v
    }

    /// Matches read at a time in these tests, so a search spans several
    /// batches.
    const BATCH: usize = 3;

    /// A store of 300 random documents, one chunk each, filed in 16 postings,
    /// with every tenth document "matching". Returns the database, the
    /// partition and the matching keys.
    async fn fixture(dir: &std::path::Path) -> (crate::AsyncDb, ClusterIndex, Vec<Vec<u8>>) {
        let index = ClusterIndex::from_clusters((0..16u32).map(|id| (id, Cluster::new(id, unit_vec(1000 + u64::from(id))))).collect());
        let db = crate::AsyncDb::open_with_config(dir.to_owned(), crate::support::test_db_config())
            .await
            .unwrap();
        db.namespace("docs".to_string()).await.unwrap();
        create_vector_namespaces(&db, "docs").await.unwrap();
        let config = SemanticSearchConfig::default();
        for d in 0..300u64 {
            let v = unit_vec(d);
            let vis = index_embeddings(&config, &index, &v, std::slice::from_ref(&v)).unwrap();
            upsert_vectors(&db, "docs", &d.to_be_bytes(), "t", &vis).await.unwrap();
        }
        let matches = (0..300u64).step_by(10).map(|d| d.to_be_bytes().to_vec()).collect();
        (db, index, matches)
    }

    /// The exact path returns what the indexed search returns when that search
    /// reads every posting and hands every match to Pass 2: the same documents
    /// with the same scores, in the same order. With one posting read, the
    /// indexed search misses matches the exact path finds.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_exact_path_equals_an_indexed_search_that_reads_everything() {
        let dir = tempfile::TempDir::new().unwrap();
        let (db, index, matches) = fixture(dir.path()).await;
        let store = DbVectorStore::new(&db, "docs").await.unwrap();
        let config = SemanticSearchConfig {
            first_pass_sparse_search_top_k: 300,
            top_k_results: 10,
            ..SemanticSearchConfig::default()
        };
        let is_match = |id: &[u8]| matches.iter().any(|m| m == id);
        for seed in [7_000u64, 7_001, 7_002] {
            let q = unit_vec(seed);
            let exact = search_exact_in_batches(&config, "docs", &index, &q, &store, matches.clone(), None, BATCH)
                .await
                .unwrap();
            assert_eq!(exact.len(), 10, "30 matches fill a top 10");
            assert!(exact.windows(2).all(|w| w[0].dot_product >= w[1].dot_product), "best first");

            let everything = SemanticSearchConfig {
                probe: ProbeSettings::fixed(16),
                ..config.clone()
            };
            let indexed = search(&everything, "docs", &index, std::slice::from_ref(&q), &q, &store, Some(is_match), None)
                .await
                .unwrap();
            let ids = |r: &[QueryResult]| r.iter().map(|r| (r.document_id.clone(), r.dot_product)).collect::<Vec<_>>();
            assert_eq!(ids(&exact), ids(&indexed), "query {seed}");

            let one_posting = SemanticSearchConfig {
                probe: ProbeSettings::fixed(1),
                ..config.clone()
            };
            let narrow = search(&one_posting, "docs", &index, std::slice::from_ref(&q), &q, &store, Some(is_match), None)
                .await
                .unwrap();
            assert!(narrow.len() < exact.len(), "query {seed}: one posting found {} matches", narrow.len());
        }
        db.shutdown().await.unwrap();
    }

    /// A match with no dense entry (never embedded) is skipped, and the rest
    /// are still ranked; no matches, or `top_k` above the matches, return what
    /// there is.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_exact_path_skips_documents_with_no_dense_entry() {
        let dir = tempfile::TempDir::new().unwrap();
        let (db, index, matches) = fixture(dir.path()).await;
        let store = DbVectorStore::new(&db, "docs").await.unwrap();
        let config = SemanticSearchConfig::default();
        let q = unit_vec(7_000);

        let mut with_missing = matches.clone();
        with_missing.push(b"never-embedded".to_vec());
        let all = search_exact_in_batches(&config, "docs", &index, &q, &store, with_missing, Some(100), BATCH)
            .await
            .unwrap();
        assert_eq!(all.len(), matches.len(), "every embedded match, and nothing else");
        assert!(all.iter().all(|r| matches.contains(&r.document_id)));

        let none = search_exact(&config, "docs", &index, &q, &store, vec![], None).await.unwrap();
        assert!(none.is_empty());
        db.shutdown().await.unwrap();
    }
}
