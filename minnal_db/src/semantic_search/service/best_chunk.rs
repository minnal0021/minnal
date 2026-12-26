//! Ranking by a document's best chunk as well as by the whole document.
//!
//! Pass 2 scores a document by one embedding of its whole text, so a long
//! document in which a single passage answers the query is scored on the blend
//! of everything it says. With a `chunk_weight` `w` above 0, the final score is
//!
//! ```text
//! (1 - w) x whole-document score + w x best chunk's score
//! ```
//!
//! Both are estimates of a dot product with the same query embedding, so they
//! are averaged as they are. `best-chunk-ranking-study.md` measures it.
//!
//! An indexed search already knows each candidate's best chunk from Pass 1,
//! among the postings it read. The exact path and the probe trace read no
//! posting, so [`best_chunks`] reads a document's chunks by its id.

use rayon::prelude::*;

use super::SemanticSearchConfig;
use super::pass1::{Pass1Entry, Pass1Scorer};
use crate::semantic_search::cluster::IvfLayout;
use crate::semantic_search::index::vector_index::DocChunkEntries;

/// Fewest documents one rayon task scores the chunks of: a document has a few
/// chunks, each cheaper than a whole-document code. The reason for a floor is
/// at [`MIN_ONE_BIT_ENTRIES_PER_TASK`](super::MIN_ONE_BIT_ENTRIES_PER_TASK).
const MIN_DOCS_PER_TASK: usize = 64;

/// Documents' best-chunk scores and how much they count.
pub(super) struct BestChunks {
    weight: f32,
    /// Per document, in the caller's order; `None` for one with no usable chunk.
    scores: Vec<Option<f32>>,
}

impl BestChunks {
    /// `scores` counting for `weight` of the final score.
    pub(super) fn new(weight: f32, scores: Vec<Option<f32>>) -> Self {
        Self { weight, scores }
    }

    /// The final score of the `i`-th document, whose whole-document score is
    /// `whole`. A document with no chunk score keeps `whole`: nothing is known
    /// about its chunks, which is not a reason to move it.
    pub(super) fn blend(&self, i: usize, whole: f32) -> f32 {
        match self.scores.get(i).copied().flatten() {
            Some(chunk) => (1.0 - self.weight) * whole + self.weight * chunk,
            None => whole,
        }
    }
}

/// Each document's best chunk against the scorer's one query vector, from its
/// chunk entries `chunks` (as `get_doc_chunks_batch` returns them for
/// `doc_ids`). Scored as Pass 1 scores them. Call it holding a `SCORING_GATE`
/// permit.
pub(super) fn best_chunks<L: IvfLayout + ?Sized>(
    config: &SemanticSearchConfig,
    scorer: &Pass1Scorer<'_, L>,
    doc_ids: &[Vec<u8>],
    chunks: &[DocChunkEntries],
) -> BestChunks {
    let scores = doc_ids
        .par_iter()
        .zip(chunks)
        .with_min_len(MIN_DOCS_PER_TASK)
        .map_init(Vec::<u64>::new, |words_buf, (doc_id, entries)| {
            let mut row = [f32::NEG_INFINITY];
            let mut scored = false;
            for (cluster_id, raw_bytes) in entries {
                let entry = Pass1Entry {
                    cluster_id: *cluster_id,
                    doc_id,
                    raw_bytes,
                };
                scored |= scorer.score_entry(&entry, words_buf, &mut row);
            }
            scored.then_some(row[0])
        })
        .collect();
    BestChunks::new(config.chunk_weight, scores)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_score_is_the_weighted_average_and_the_whole_document_without_a_chunk() {
        let b = BestChunks::new(0.25, vec![Some(0.8), None]);
        assert!((b.blend(0, 0.4) - 0.5).abs() < 1e-6);
        assert_eq!(b.blend(1, 0.4), 0.4);
        assert_eq!(BestChunks::new(1.0, vec![Some(0.8)]).blend(0, 0.4), 0.8);
    }
    use crate::semantic_search::cluster::{Cluster, ClusterIndex, ProbeSettings};
    use crate::semantic_search::index::vector_index::{ClusterEntries, QueryResult, SparseScan, VectorKvStore};
    use crate::semantic_search::service::{index_embeddings, pass1_probe_trace, search, search_exact};
    use crate::semantic_search::vector_kv::{DbVectorStore, create_vector_namespaces, upsert_vectors};
    use std::collections::HashMap;

    const DIM: usize = 768;
    const DOCS: u64 = 200;
    /// The document one of whose chunks is the query itself.
    const PASSAGE: u64 = 77;

    fn unit_vec(seed: u64) -> Vec<f32> {
        let mut st = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let v: Vec<f32> = (0..DIM)
            .map(|_| {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                (st >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect();
        unit(v)
    }

    fn unit(v: Vec<f32>) -> Vec<f32> {
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.into_iter().map(|x| x / n).collect()
    }

    fn query() -> Vec<f32> {
        unit_vec(9_000)
    }

    /// Documents of three unrelated chunks, so each sits in up to three of the
    /// 16 postings, and an unrelated whole-document vector. `PASSAGE` has the
    /// query as its middle chunk; document 0's whole vector leans to the query.
    async fn fixture(dir: &std::path::Path, pass1_bits: usize) -> (crate::AsyncDb, ClusterIndex) {
        let index = ClusterIndex::from_clusters((0..16u32).map(|id| (id, Cluster::new(id, unit_vec(1_000 + u64::from(id))))).collect());
        let db = crate::AsyncDb::open_with_config(dir.to_owned(), crate::support::test_db_config())
            .await
            .unwrap();
        create_vector_namespaces(&db, "docs").await.unwrap();
        let config = config(0.0, pass1_bits);
        for d in 0..DOCS {
            let mut whole = unit_vec(20_000 + d);
            if d == 0 {
                whole = unit(whole.iter().zip(query()).map(|(w, q)| w + 0.4 * q).collect());
            }
            let mut chunks: Vec<Vec<f32>> = (0..3).map(|c| unit_vec(30_000 + d * 3 + c)).collect();
            if d == PASSAGE {
                chunks[1] = query();
            }
            let vis = index_embeddings(&config, &index, &whole, &chunks).unwrap();
            upsert_vectors(&db, "docs", &d.to_be_bytes(), "t", &vis).await.unwrap();
        }
        (db, index)
    }

    fn config(chunk_weight: f32, pass1_bits: usize) -> SemanticSearchConfig {
        SemanticSearchConfig {
            chunk_weight,
            pass1_bits,
            top_k_results: DOCS as usize,
            probe: ProbeSettings::fixed(16),
            ..SemanticSearchConfig::default()
        }
    }

    fn all_ids() -> Vec<Vec<u8>> {
        (0..DOCS).map(|d| d.to_be_bytes().to_vec()).collect()
    }

    async fn indexed(c: &SemanticSearchConfig, index: &ClusterIndex, store: &impl VectorKvStore) -> Vec<QueryResult> {
        let q = query();
        search(c, "docs", index, std::slice::from_ref(&q), &q, store, None::<fn(&[u8]) -> bool>, None)
            .await
            .unwrap()
    }

    fn scores(r: &[QueryResult]) -> HashMap<Vec<u8>, f32> {
        r.iter().map(|r| (r.document_id.clone(), r.dot_product)).collect()
    }

    /// At every code width: the exact path, which finds chunks through their
    /// document, scores and orders every document as an indexed search that
    /// reads every posting does, and that score is the weighted average of the
    /// scores at weights 0 and 1.
    #[tokio::test(flavor = "multi_thread")]
    async fn both_paths_score_the_weighted_average() {
        for bits in [1, 2, 4] {
            let dir = tempfile::TempDir::new().unwrap();
            let (db, index) = fixture(dir.path(), bits).await;
            let store = DbVectorStore::new(&db, "docs").await.unwrap();
            let mut at = HashMap::new();
            for w in [0.0f32, 0.25, 1.0] {
                let c = config(w, bits);
                let exact = search_exact(&c, "docs", &index, &query(), &store, all_ids(), None).await.unwrap();
                let pairs = |r: &[QueryResult]| r.iter().map(|r| (r.document_id.clone(), r.dot_product)).collect::<Vec<_>>();
                assert_eq!(exact.len(), DOCS as usize);
                assert_eq!(pairs(&exact), pairs(&indexed(&c, &index, &store).await), "{bits} bits, weight {w}");
                at.insert(w.to_bits(), scores(&exact));
            }
            let of = |w: f32| &at[&w.to_bits()];
            for (id, &blended) in of(0.25) {
                let expected = 0.75 * of(0.0)[id] + 0.25 * of(1.0)[id];
                assert!((blended - expected).abs() < 1e-5, "{blended} != {expected}");
            }
            db.shutdown().await.unwrap();
        }
    }

    /// A document that answers the query in one passage comes first once chunks
    /// count, and not when only the whole document does.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_weight_lifts_a_document_with_one_matching_passage() {
        let dir = tempfile::TempDir::new().unwrap();
        let (db, index) = fixture(dir.path(), 1).await;
        let store = DbVectorStore::new(&db, "docs").await.unwrap();
        let first = |r: Vec<QueryResult>| r[0].document_id.clone();
        assert_eq!(first(indexed(&config(0.0, 1), &index, &store).await), 0u64.to_be_bytes());
        assert_eq!(first(indexed(&config(0.5, 1), &index, &store).await), PASSAGE.to_be_bytes());
        db.shutdown().await.unwrap();
    }

    /// The probe trace reports the score a search ranks by.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_probe_trace_reports_the_blended_score() {
        let dir = tempfile::TempDir::new().unwrap();
        let (db, index) = fixture(dir.path(), 1).await;
        let store = DbVectorStore::new(&db, "docs").await.unwrap();
        for w in [0.0, 0.5] {
            let c = config(w, 1);
            let expected = scores(&indexed(&c, &index, &store).await);
            let trace = pass1_probe_trace(&c, "docs", &index, &query(), 0..16, &store).await.unwrap();
            let reported: Vec<_> = trace.iter().flat_map(|p| [&p.min, &p.max]).flatten().collect();
            assert!(!reported.is_empty());
            for d in reported {
                assert_eq!(d.pass2, expected.get(&d.document_id).copied(), "weight {w}");
            }
        }
        db.shutdown().await.unwrap();
    }

    /// The database store, failing if a document's chunks are asked for.
    struct NoDocChunks(DbVectorStore);

    impl VectorKvStore for NoDocChunks {
        async fn scan_sparse_cluster(&self, cluster_id: u32) -> Result<ClusterEntries, crate::KVError> {
            self.0.scan_sparse_cluster(cluster_id).await
        }
        async fn get_dense_entry(&self, doc_id: &[u8]) -> Result<Option<Vec<u8>>, crate::KVError> {
            self.0.get_dense_entry(doc_id).await
        }
        async fn get_dense_entries_batch(&self, doc_ids: &[Vec<u8>]) -> Result<Vec<Option<Vec<u8>>>, crate::KVError> {
            self.0.get_dense_entries_batch(doc_ids).await
        }
        async fn get_doc_chunks_batch(&self, _: &[Vec<u8>]) -> Result<Vec<DocChunkEntries>, crate::KVError> {
            Err(crate::KVError::Io(std::io::Error::other("chunks read by document")))
        }
        async fn scan_sparse_clusters_batch(&self, cluster_ids: &[u32]) -> Result<SparseScan, crate::KVError> {
            self.0.scan_sparse_clusters_batch(cluster_ids).await
        }
    }

    /// Reading chunks by document is paid for only where it is needed: never at
    /// weight 0, nor by an indexed search, which has scored them in Pass 1. A
    /// failed read reaches the caller.
    #[tokio::test(flavor = "multi_thread")]
    async fn chunks_are_read_by_document_only_on_the_exact_path_with_a_weight() {
        let dir = tempfile::TempDir::new().unwrap();
        let (db, index) = fixture(dir.path(), 1).await;
        let store = NoDocChunks(DbVectorStore::new(&db, "docs").await.unwrap());
        let exact = |w| {
            let (index, store) = (&index, &store);
            async move { search_exact(&config(w, 1), "docs", index, &query(), store, all_ids(), None).await }
        };
        assert_eq!(exact(0.0).await.unwrap().len(), DOCS as usize);
        assert_eq!(indexed(&config(0.5, 1), &index, &store).await.len(), DOCS as usize);
        assert!(exact(0.5).await.is_err());
        db.shutdown().await.unwrap();
    }
}
