//! Pass 2's scoring: a document's whole-document (dense) code scored against
//! the query, and the best `top_k` kept. [`search`](super::search) ranks its
//! Pass-1 candidates through it,
//! [`pass1_probe_trace`](super::pass1_probe_trace) reports Pass-2 scores
//! through it, and the exact path ([`search_exact`](super::search_exact))
//! ranks every match of a selective predicate through it, so a document gets
//! the same score whichever way it is reached.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use log::{error, warn};
use rayon::prelude::*;

use super::best_chunk::BestChunks;
use super::doc_id_hex;
use crate::semantic_search::cluster::ZERO_CENTRE;
use crate::semantic_search::index::distance_estimator::MultiBitQuanDotProductEstimator;
use crate::semantic_search::index::vector_index::{QuantisationStyle, QueryResult, VectorIndex};

/// Fewest Pass-2 candidates one rayon task scores (about a microsecond each), for
/// the reason given at [`MIN_ONE_BIT_ENTRIES_PER_TASK`](super::MIN_ONE_BIT_ENTRIES_PER_TASK).
const MIN_CANDIDATES_PER_TASK: usize = 64;

/// A scored document, ordered by its final score: its whole-document score,
/// averaged with its best chunk's under a `chunk_weight`.
pub(super) struct HeapEntry {
    dot_product: f32,
    error_bound: f32,
    document_id: Vec<u8>,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.dot_product.total_cmp(&other.dot_product).is_eq()
    }
}
impl Eq for HeapEntry {}
impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.dot_product.total_cmp(&other.dot_product)
    }
}

/// Scores whole-document codes against one query.
///
/// The dense namespace must hold MultiBit codes at exactly the configured
/// width: the estimator and its scaled query sum are built for that width, so
/// a SingleBit or wrong-width code would be scored over an incompatible layout.
///
/// Whole-document codes are encoded against the zero centre
/// (`Dynamic-RaBitQ-Index-Design.md` → M2c), so `⟨q, c⟩ = 0` and one estimator
/// serves every document. A code encoded against anything else is a write-path
/// bug or corruption: skipped, counted and logged, never silently scored
/// against the wrong centre.
pub(super) struct DenseScorer<'a> {
    namespace: &'a str,
    style: QuantisationStyle,
    estimator: MultiBitQuanDotProductEstimator,
    rotated_dense: Vec<f32>,
}

impl<'a> DenseScorer<'a> {
    /// A scorer for `query_dense` (and the same query rotated into the index's
    /// space, `rotated_dense`) over `bits`-wide codes of `namespace`.
    pub(super) fn new(namespace: &'a str, bits: usize, query_dense: &[f32], rotated_dense: Vec<f32>) -> Self {
        // Constant for the whole query and width across every code, so computed once.
        let scaled_query_sum = MultiBitQuanDotProductEstimator::scaled_query_sum(&rotated_dense, bits);
        let origin = vec![0.0f32; query_dense.len()];
        Self {
            namespace,
            style: QuantisationStyle::MultiBit { number_of_bits: bits },
            estimator: MultiBitQuanDotProductEstimator::with_scaled_query_sum(ZERO_CENTRE, query_dense, &origin, scaled_query_sum),
            rotated_dense,
        }
    }

    /// Score one document's dense entry: `(⟨q, d⟩ estimate, error bound)`, or
    /// `None` for an entry that is corrupt, not exactly one code, of the wrong
    /// style, or not encoded against the zero centre (each logged, the corrupt
    /// ones counted). `words_buf` is reused across calls.
    pub(super) fn score(&self, doc_id: &[u8], raw_bytes: &[u8], words_buf: &mut Vec<u64>) -> Option<(f32, f32)> {
        let list = match VectorIndex::access_list(raw_bytes) {
            Ok(list) => list,
            Err(e) => {
                // Corrupt dense entry: skip it, but log it so index corruption is
                // not mistaken for a candidate simply scoring poorly in pass 2.
                crate::metrics::vector_corruption::record_dense_corrupt_skipped(self.namespace);
                warn!(
                    "skipping corrupt dense vector entry: doc_id={} ({} bytes): {e}",
                    doc_id_hex(doc_id),
                    raw_bytes.len(),
                );
                return None;
            }
        };
        // The dense namespace stores exactly one MultiBit entry per document
        // (embed_document emits a single whole-doc dense vector; upsert only
        // writes a dense value when at least one MultiBit entry is present). A
        // count other than 1 means a write-path bug, a duplicate, or corruption —
        // skip rather than silently scoring an arbitrary `first()` and letting a
        // stale entry shadow the correct one.
        if list.len() != 1 {
            warn!(
                "skipping dense vector entry with {} entries (expected exactly 1): doc_id={}",
                list.len(),
                doc_id_hex(doc_id),
            );
            return None;
        }
        let vi = &list[0];
        let style = vi.style();
        if style != self.style {
            warn!(
                "skipping dense vector entry with wrong quantisation style: doc_id={} expected {:?}, found {style:?}",
                doc_id_hex(doc_id),
                self.style,
            );
            return None;
        }
        if vi.centre_id() != ZERO_CENTRE {
            crate::metrics::vector_corruption::record_dense_corrupt_skipped(self.namespace);
            error!(
                "skipping dense vector entry not encoded against the zero centre: doc_id={} centre_id={}",
                doc_id_hex(doc_id),
                vi.centre_id(),
            );
            return None;
        }
        vi.copy_packed_into(words_buf);
        let dot_product = self
            .estimator
            .estimate_from_parts(&self.rotated_dense, words_buf, vi.addition_factor(), vi.scaling_factor());
        Some((dot_product, vi.error_bound()))
    }

    /// Score every document of `doc_ids` against its entry in `raw` (the
    /// same order; `None` for a document with no dense entry, which is
    /// skipped), in parallel on the rayon pool. With `best_chunks` (in
    /// `doc_ids`' order), each score is averaged with the document's best
    /// chunk's. Call it holding a `SCORING_GATE` permit.
    ///
    /// Entries are read zero-copy from their rkyv archive (packed words copied
    /// into a per-worker buffer), and ids are moved, not cloned, into the
    /// results.
    pub(super) fn score_all(&self, doc_ids: Vec<Vec<u8>>, raw: Vec<Option<Vec<u8>>>, best_chunks: Option<&BestChunks>) -> Vec<HeapEntry> {
        doc_ids
            .into_par_iter()
            .zip(raw.into_par_iter())
            .enumerate()
            .with_min_len(MIN_CANDIDATES_PER_TASK)
            .map_init(Vec::<u64>::new, |words_buf, (i, (document_id, raw_bytes))| {
                let (whole, error_bound) = self.score(&document_id, &raw_bytes?, words_buf)?;
                Some(HeapEntry {
                    dot_product: best_chunks.map_or(whole, |b| b.blend(i, whole)),
                    error_bound,
                    document_id,
                })
            })
            .flatten()
            .collect()
    }
}

/// The best `k` scored documents seen so far.
pub(super) struct TopK {
    k: usize,
    heap: BinaryHeap<Reverse<HeapEntry>>,
}

impl TopK {
    /// An empty selection of at most `k` documents.
    pub(super) fn new(k: usize) -> Self {
        Self {
            k,
            heap: BinaryHeap::with_capacity(k + 1),
        }
    }

    /// Offer every entry of `scored`; each is kept if it beats the worst kept.
    pub(super) fn extend(&mut self, scored: impl IntoIterator<Item = HeapEntry>) {
        for entry in scored {
            if self.heap.len() < self.k {
                self.heap.push(Reverse(entry));
            } else if self.heap.peek().is_some_and(|Reverse(min)| entry.dot_product > min.dot_product) {
                self.heap.pop();
                self.heap.push(Reverse(entry));
            }
        }
    }

    /// How many documents are kept.
    pub(super) fn len(&self) -> usize {
        self.heap.len()
    }

    /// The kept documents, best first.
    pub(super) fn into_results(self) -> Vec<QueryResult> {
        self.heap
            .into_sorted_vec()
            .into_iter()
            .map(|Reverse(e)| QueryResult {
                document_id: e.document_id,
                dot_product: e.dot_product,
                error_bound: e.error_bound,
            })
            .collect()
    }
}
