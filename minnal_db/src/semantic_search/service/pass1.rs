//! Pass 1's scoring: each probed entry's chunk codes scored against the query
//! (ColBERT MaxSim), then grouped by document. [`search`](super::search) scores
//! the postings it reads through [`Pass1Scorer`], and
//! [`pass1_probe_trace`](super::pass1_probe_trace) scores single entries through
//! it, so the trace reports exactly what a search computes.

use std::collections::HashMap;

use log::warn;
use rayon::prelude::*;

use super::{DocFilter, MIN_ONE_BIT_ENTRIES_PER_TASK, SemanticSearchConfig, doc_id_hex};

/// Entries whose documents are checked against a predicate at a time; a test
/// that takes a lock holds it for one batch of in-memory lookups. Every write
/// to the store waits for the holds in progress, so a batch is kept small:
/// 128 cut writes' p99 wait three- to fourfold against 1,024 at light search
/// load, at no measured cost to the search (`Filtered-Search-Design.md` →
/// 4c).
pub(crate) const CHECK_BATCH: usize = 128;
use crate::semantic_search::cluster::IvfLayout;
use crate::semantic_search::index::distance_estimator::Pass1Estimator;
use crate::semantic_search::index::vector_index::{QuantisationStyle, SparseScan, VectorIndex};

/// Scores Pass-1 entries against one search's query vectors.
///
/// One estimator per (centre, query vector): `⟨q, c⟩` and the query sum are
/// constant across every code encoded against that centre. Codes are decoded
/// through their own `centre_id`, never the posting they sit in (a posting can
/// hold codes encoded against an older centre). A namespace keeps every centre
/// it ever had (splits and rebuilds add them; codes keep theirs), so the table
/// is filled lazily: a centre's estimators are built by the first scoring
/// thread that meets one of its codes, and a search pays only for the centres
/// its probed codes use. A code naming a centre the layout does not have is
/// skipped (and counted).
pub(super) struct Pass1Scorer<'a, L: IvfLayout + ?Sized> {
    namespace: &'a str,
    layout: &'a L,
    /// The query vectors in the original space (for `⟨q, c⟩` and probing).
    queries: &'a [Vec<f32>],
    /// The same vectors in the space codes are computed in.
    rotated: Vec<Vec<f32>>,
    query_sums: Vec<f32>,
    pass1_bits: usize,
    style: QuantisationStyle,
    dim: usize,
    centre_estimators: CentreEstimators,
}

/// One scan's documents after scoring: each scored document once, as its first
/// entry's position in the scan, with its per-query-vector maxima.
pub(super) struct ScannedDocs {
    /// Per document, the position in the scan of one of its entries.
    pub(super) entries: Vec<u32>,
    /// Per document, `n_query` maxima `max_j ⟨q_i, d_j⟩`, in `entries`' order.
    pub(super) maxes: Vec<f32>,
    n_query: usize,
}

impl ScannedDocs {
    /// Each document's `n_query` maxima, in `entries`' order.
    pub(super) fn per_doc_maxes(&self) -> std::slice::Chunks<'_, f32> {
        self.maxes.chunks(self.n_query.max(1))
    }

    /// Each document as (its entry's position in the scan, `S(q, d)`).
    pub(super) fn scores(&self) -> impl Iterator<Item = (u32, f32)> + '_ {
        self.entries
            .iter()
            .zip(self.maxes.chunks(self.n_query.max(1)))
            .map(|(&entry, maxes)| (entry, maxsim_score(maxes)))
    }
}

impl<'a, L: IvfLayout + ?Sized> Pass1Scorer<'a, L> {
    /// A scorer for `queries` (and the same vectors rotated, `rotated`) at the
    /// Pass-1 width of `config`.
    pub(super) fn new(config: &SemanticSearchConfig, namespace: &'a str, layout: &'a L, queries: &'a [Vec<f32>], rotated: Vec<Vec<f32>>) -> Self {
        let pass1_bits = config.pass1_bits;
        Self {
            namespace,
            layout,
            queries,
            query_sums: rotated.iter().map(|q| Pass1Estimator::query_sum(q)).collect(),
            dim: rotated.first().map_or(0, Vec::len),
            rotated,
            pass1_bits,
            style: QuantisationStyle::pass1(pass1_bits),
            centre_estimators: CentreEstimators::new(layout),
        }
    }

    /// `centre_id`'s estimators, one per query vector, built on first use.
    fn estimators_of(&self, centre_id: u32) -> Option<&[Pass1Estimator]> {
        self.centre_estimators
            .cell(centre_id)?
            .get_or_init(|| {
                let centre = self.layout.centre(centre_id)?;
                Some(
                    self.queries
                        .iter()
                        .zip(&self.query_sums)
                        .map(|(q, &sum)| Pass1Estimator::with_query_sum(self.pass1_bits, centre_id, q, centre, sum))
                        .collect(),
                )
            })
            .as_deref()
    }

    /// Score one entry's chunks into `row` ([`score_pass1_entry`]).
    pub(super) fn score_entry(&self, entry: &Pass1Entry<'_>, words_buf: &mut Vec<u64>, row: &mut [f32]) -> bool {
        score_pass1_entry(
            self.namespace,
            entry,
            &self.style,
            self.dim,
            &self.rotated,
            &|centre_id| self.estimators_of(centre_id),
            words_buf,
            row,
        )
    }

    /// Score every entry of `scan` whose document passes `doc_filter`, in
    /// parallel, and group the scored entries by document. Call it holding a
    /// `SCORING_GATE` permit.
    ///
    /// For each document `d` and query vector `q_i` (ColBERT's "query token";
    /// one whole-query vector in production), the result holds the best
    /// estimated similarity over `d`'s chunks in the scan, `max_j ⟨q_i, d_j⟩`;
    /// its sparse score is the sum of those maxima ([`maxsim_score`]).
    pub(super) fn score<F: DocFilter>(&self, scan: &SparseScan, doc_filter: Option<&F>) -> ScannedDocs {
        let n_query = self.queries.len();
        // Rayon splits the *entries* (by position in the scan), not the clusters: IVF
        // clusters are heavily skewed (one cluster can hold a third of a corpus), and
        // splitting by cluster left that cluster's scan on a single thread. Entries are
        // read in place from the scan's buffers; nothing is copied or listed.
        let n_entries = scan.len();

        // Score each entry into its own row of a flat `n_query`-wide matrix: row[i] is
        // max_j ⟨q_i, d_j⟩ over that entry's chunks. Rows start at NEG_INFINITY so an
        // observed-but-negative max is kept (true ColBERT MaxSim, no clipping to 0).
        // Skipped entries (filtered, corrupt, wrong style, empty) are marked in `kept`.
        // Scoring reads each entry zero-copy from its rkyv archive (packed words copied
        // into a per-worker reused buffer), so no per-entry or per-doc allocation.
        let mut entry_maxes = vec![f32::NEG_INFINITY; n_entries * n_query];
        let mut kept = vec![false; n_entries];
        let mut doc_orders = vec![DocOrder::default(); n_entries];
        if let Some(filter) = doc_filter.filter(|f| f.batched()) {
            self.score_in_checked_batches(scan, filter, &mut entry_maxes, &mut kept, &mut doc_orders);
        } else {
            entry_maxes
                .par_chunks_mut(n_query.max(1))
                .zip(kept.par_iter_mut())
                .zip(doc_orders.par_iter_mut())
                .enumerate()
                .with_min_len(MIN_ONE_BIT_ENTRIES_PER_TASK / self.pass1_bits)
                .for_each_init(Vec::<u64>::new, |words_buf, (i, ((row, kept), doc_order))| {
                    let Some((cluster_id, doc_id, raw_bytes)) = scan.get(i) else {
                        return;
                    };
                    if doc_filter.is_some_and(|f| !f.contains(doc_id)) {
                        return;
                    }
                    let entry = Pass1Entry {
                        cluster_id,
                        doc_id,
                        raw_bytes,
                    };
                    *kept = self.score_entry(&entry, words_buf, row);
                    *doc_order = DocOrder::new(doc_id, i);
                });
        }

        // Group entries by document (a document's chunks can sit in several probed
        // clusters) by sorting the kept entries' `DocOrder`s, then fold each group's
        // rows with an element-wise max. Sorting replaces a per-document HashMap
        // entry — and its key/row allocations — per worker, plus the cross-worker
        // merge of those maps. The sort keys are contiguous integers: a comparator
        // that looked each doc id up in the scan (a random read per side of every
        // comparison) cost more than scoring every entry.
        let doc_id_of = |entry: u32| scan.get(entry as usize).map_or(&[][..], |(_, doc_id, _)| doc_id);
        let mut order: Vec<DocOrder> = doc_orders
            .into_iter()
            .zip(&kept)
            .filter(|(_, kept)| **kept)
            .map(|(order, _)| order)
            .collect();
        order.par_sort_unstable_by(|a, b| a.cmp_by(b, doc_id_of));
        let mut docs = ScannedDocs {
            entries: Vec::new(),
            maxes: Vec::new(),
            n_query,
        };
        for group in order.chunk_by(|a, b| a.cmp_by(b, doc_id_of).is_eq()) {
            let start = docs.maxes.len();
            docs.maxes.resize(start + n_query, f32::NEG_INFINITY);
            let doc_maxes = &mut docs.maxes[start..];
            for order in group {
                let i = order.entry as usize;
                for (doc_max, &entry_max) in doc_maxes.iter_mut().zip(&entry_maxes[i * n_query..(i + 1) * n_query]) {
                    if entry_max > *doc_max {
                        *doc_max = entry_max;
                    }
                }
            }
            docs.entries.push(group[0].entry);
        }
        docs
    }

    /// [`score`](Self::score)'s scoring with a batched `filter`: each task
    /// takes `CHECK_BATCH` entries at a time, checks them with one
    /// [`contains_each`](DocFilter::contains_each) (for the row map, one hold of
    /// its lock), then scores those that pass. The check sits in the scoring
    /// task, just before the scoring, so it adds no pass over the entries.
    fn score_in_checked_batches<F: DocFilter>(
        &self,
        scan: &SparseScan,
        filter: &F,
        entry_maxes: &mut [f32],
        kept: &mut [bool],
        doc_orders: &mut [DocOrder],
    ) {
        let n_query = self.queries.len().max(1);
        // Tasks of exactly the floor's size, each checking and scoring its
        // entries a batch at a time, so the batch size never changes how the
        // work is split: letting rayon split a list of 128-entry batches at
        // the floor gave a 256-posting search fewer tasks than 1,024-entry
        // batches did, and a lone filtered search 0.3-0.5 ms more latency
        // (`Filtered-Search-Design.md` → 4c).
        let task = (MIN_ONE_BIT_ENTRIES_PER_TASK / self.pass1_bits).next_multiple_of(CHECK_BATCH);
        entry_maxes
            .par_chunks_mut(n_query * task)
            .zip(kept.par_chunks_mut(task))
            .zip(doc_orders.par_chunks_mut(task))
            .enumerate()
            .for_each_init(
                || (Vec::<u64>::new(), Vec::<&[u8]>::new(), Vec::<bool>::new()),
                |(words_buf, ids, passes), (t, ((rows, kept), doc_orders))| {
                    let batches = rows
                        .chunks_mut(n_query * CHECK_BATCH)
                        .zip(kept.chunks_mut(CHECK_BATCH))
                        .zip(doc_orders.chunks_mut(CHECK_BATCH));
                    for (b, ((rows, kept), doc_orders)) in batches.enumerate() {
                        let start = t * task + b * CHECK_BATCH;
                        ids.clear();
                        ids.extend((start..start + kept.len()).map(|i| scan.get(i).map_or(&[][..], |(_, doc_id, _)| doc_id)));
                        passes.clear();
                        passes.resize(kept.len(), false);
                        filter.contains_each(ids, passes);
                        for (j, row) in rows.chunks_mut(n_query).enumerate() {
                            if !passes[j] {
                                continue;
                            }
                            let Some((cluster_id, doc_id, raw_bytes)) = scan.get(start + j) else {
                                continue;
                            };
                            let entry = Pass1Entry {
                                cluster_id,
                                doc_id,
                                raw_bytes,
                            };
                            kept[j] = self.score_entry(&entry, words_buf, row);
                            doc_orders[j] = DocOrder::new(doc_id, start + j);
                        }
                    }
                },
            );
    }

    /// How many centres' estimators were built.
    #[cfg(test)]
    pub(super) fn built(&self) -> usize {
        self.centre_estimators.built()
    }
}

/// Aggregate a document's per-query-token MaxSim maxima into its sparse score:
/// `S(q, d) = Σ_i max_j ⟨q_i, d_j⟩` (true ColBERT MaxSim).
///
/// Observed per-token maxima are summed **as-is, including negative ones** — there
/// is no ReLU clipping, so a document that anti-correlates with a query token is
/// penalised rather than treated as neutral. A token never matched against any
/// probed chunk arrives here as `f32::NEG_INFINITY` (its fold/reduce init) and is
/// treated as `0` — *absence* is neutral, but an observed negative match is not.
pub(super) fn maxsim_score(per_query_maxes: &[f32]) -> f32 {
    per_query_maxes.iter().map(|&m| if m == f32::NEG_INFINITY { 0.0 } else { m }).sum()
}

/// A Pass-1 entry's document id as a sort key, for grouping entries by document.
///
/// `head` is the id's first 16 bytes, big-endian and zero-padded. With `len` it
/// orders and identifies any id of up to 16 bytes (every `u64`, `u128` and `uuid`
/// key) as integers, in the ids' byte order; longer ids (`str` keys) compare
/// their bytes only when the heads tie.
#[derive(Clone, Copy, Default)]
pub(super) struct DocOrder {
    head: u128,
    len: u32,
    /// The entry's position in the scan.
    pub(super) entry: u32,
}

impl DocOrder {
    pub(super) fn new(doc_id: &[u8], entry: usize) -> Self {
        let mut head = [0u8; 16];
        let n = doc_id.len().min(16);
        head[..n].copy_from_slice(&doc_id[..n]);
        Self {
            head: u128::from_be_bytes(head),
            len: doc_id.len() as u32,
            entry: entry as u32,
        }
    }

    /// Byte order of the two ids, reading their bytes (through `doc_id_of`) only
    /// when both are longer than `head` and their heads tie.
    pub(super) fn cmp_by<'a>(&self, other: &Self, doc_id_of: impl Fn(u32) -> &'a [u8]) -> std::cmp::Ordering {
        self.head.cmp(&other.head).then_with(|| {
            if self.len > 16 && other.len > 16 {
                doc_id_of(self.entry).cmp(doc_id_of(other.entry))
            } else {
                self.len.cmp(&other.len)
            }
        })
    }
}

/// One Pass-1 entry as the scan returns it: a document's chunk codes in one
/// posting.
pub(super) struct Pass1Entry<'a> {
    pub(super) cluster_id: u32,
    pub(super) doc_id: &'a [u8],
    pub(super) raw_bytes: &'a [u8],
}

/// Score one Pass-1 entry's chunks into `row`: `row[i]` becomes
/// `max(row[i], max_j ⟨q_i, d_j⟩)` over the entry's chunks `d_j`. Returns
/// whether any chunk was scored. A corrupt entry, one of the wrong
/// quantisation style, or a chunk naming a centre the layout lacks is skipped
/// and counted. [`search`](super::search) and
/// [`pass1_probe_trace`](super::pass1_probe_trace) both score through this,
/// so the trace reports exactly what a search computes.
#[allow(clippy::too_many_arguments)]
#[inline]
fn score_pass1_entry<'e>(
    namespace: &str,
    entry: &Pass1Entry<'_>,
    pass1_style: &QuantisationStyle,
    dim: usize,
    rotated_queries: &[Vec<f32>],
    estimators_of: &impl Fn(u32) -> Option<&'e [Pass1Estimator]>,
    words_buf: &mut Vec<u64>,
    row: &mut [f32],
) -> bool {
    let Pass1Entry {
        cluster_id,
        doc_id,
        raw_bytes,
    } = *entry;
    let vi_list = match VectorIndex::access_list(raw_bytes) {
        Ok(list) => list,
        Err(e) => {
            // Corrupt sparse entry: skip it, but make it visible so a degraded
            // index is distinguishable from "no semantic match".
            crate::metrics::vector_corruption::record_sparse_corrupt_skipped(namespace);
            warn!(
                "skipping corrupt sparse vector entry: cluster_id={cluster_id} doc_id={} ({} bytes): {e}",
                doc_id_hex(doc_id),
                raw_bytes.len(),
            );
            return false;
        }
    };
    if vi_list.is_empty() {
        return false;
    }
    // The sparse namespace must hold only chunk codes of the namespace's
    // Pass-1 width; any other entry would be scored over the wrong packed
    // layout, yielding garbage. Reject the blob instead — a wrong style is
    // a write-path bug or corruption, not data.
    if let Some(bad) = vi_list.iter().map(|vi| vi.style()).find(|s| s != pass1_style) {
        warn!(
            "skipping sparse vector entry with wrong quantisation style: cluster_id={cluster_id} doc_id={} expected {pass1_style:?}, found {bad:?}",
            doc_id_hex(doc_id),
        );
        return false;
    }
    // Per chunk: find its centre's estimators (a document's chunks in one
    // posting almost always share a centre, so the last lookup is reused),
    // copy its packed words once, then update every query token's running max.
    let mut last: Option<(u32, Option<&[Pass1Estimator]>)> = None;
    let mut scored_any = false;
    for vi in vi_list.iter() {
        let centre_id = vi.centre_id();
        let estimators = match last {
            Some((id, estimators)) if id == centre_id => estimators,
            _ => {
                let estimators = estimators_of(centre_id);
                last = Some((centre_id, estimators));
                estimators
            }
        };
        let Some(estimators) = estimators else {
            crate::metrics::vector_corruption::record_sparse_corrupt_skipped(namespace);
            continue;
        };
        vi.copy_packed_into(words_buf);
        if estimators.first().is_some_and(|e| words_buf.len() < e.packed_words(dim)) {
            crate::metrics::vector_corruption::record_sparse_corrupt_skipped(namespace);
            continue;
        }
        let (addition_factor, scaling_factor) = (vi.addition_factor(), vi.scaling_factor());
        for ((q, estimator), row_max) in rotated_queries.iter().zip(estimators).zip(row.iter_mut()) {
            let score = estimator.estimate_from_parts(q, words_buf, addition_factor, scaling_factor);
            if score > *row_max {
                *row_max = score;
            }
        }
        scored_any = true;
    }
    scored_any
}

/// Pass-1 estimators per centre for one search, built on first use (see
/// [`search`](super::search)). Indexed by centre id when the ids are dense enough, so a lookup
/// is an index and creating the table costs one empty slot per id, not one
/// estimator per centre.
enum CentreEstimators {
    Dense(Vec<std::sync::OnceLock<Option<Vec<Pass1Estimator>>>>),
    Sparse(HashMap<u32, std::sync::OnceLock<Option<Vec<Pass1Estimator>>>>),
}

impl CentreEstimators {
    /// Ids above this are kept in a map rather than a table indexed by id.
    const DENSE_LIMIT: u32 = 1 << 22;

    fn new<L: IvfLayout + ?Sized>(layout: &L) -> Self {
        match layout.max_centre_id() {
            Some(max) if max < Self::DENSE_LIMIT => Self::Dense((0..=max).map(|_| std::sync::OnceLock::new()).collect()),
            Some(_) => Self::Sparse(layout.centre_ids().into_iter().map(|id| (id, std::sync::OnceLock::new())).collect()),
            None => Self::Dense(Vec::new()),
        }
    }

    fn cell(&self, centre_id: u32) -> Option<&std::sync::OnceLock<Option<Vec<Pass1Estimator>>>> {
        match self {
            Self::Dense(cells) => cells.get(centre_id as usize),
            Self::Sparse(cells) => cells.get(&centre_id),
        }
    }

    /// How many centres' estimators were built.
    #[cfg(test)]
    fn built(&self) -> usize {
        let built = |c: &std::sync::OnceLock<Option<Vec<_>>>| c.get().is_some_and(Option::is_some);
        match self {
            Self::Dense(cells) => cells.iter().filter(|c| built(c)).count(),
            Self::Sparse(cells) => cells.values().filter(|c| built(c)).count(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Grouping by `DocOrder` must sort and group exactly as comparing the ids'
    /// bytes does, or Pass 1 would split a document or merge two: ids of 0–40
    /// bytes, many sharing a 16-byte head, with zero bytes where padding sits.
    #[test]
    fn doc_order_sorts_and_groups_as_the_id_bytes_do() {
        let mut s = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let shared = [7u8; 16];
        let ids: Vec<Vec<u8>> = (0..4_000)
            .map(|_| {
                let len = (next() % 41) as usize;
                let mut id: Vec<u8> = (0..len).map(|_| (next() % 3) as u8).collect();
                if next() % 2 == 0 {
                    let n = len.min(16);
                    id[..n].copy_from_slice(&shared[..n]);
                }
                id
            })
            .collect();
        let doc_id_of = |entry: u32| ids[entry as usize].as_slice();
        let mut orders: Vec<DocOrder> = ids.iter().enumerate().map(|(i, id)| DocOrder::new(id, i)).collect();
        orders.sort_by(|a, b| a.cmp_by(b, doc_id_of));
        let sorted: Vec<&[u8]> = orders.iter().map(|o| doc_id_of(o.entry)).collect();
        let mut expected: Vec<&[u8]> = ids.iter().map(Vec::as_slice).collect();
        expected.sort();
        assert_eq!(sorted, expected);
        for pair in orders.windows(2) {
            let same = pair[0].cmp_by(&pair[1], doc_id_of).is_eq();
            assert_eq!(same, doc_id_of(pair[0].entry) == doc_id_of(pair[1].entry));
        }
    }

    #[test]
    fn maxsim_score_sums_positive_maxima() {
        assert_eq!(maxsim_score(&[1.0, 0.5, 0.25]), 1.75);
    }

    #[test]
    fn maxsim_score_keeps_negative_maxima_no_clipping() {
        // True ColBERT: an observed negative per-token max is summed as-is, not
        // clipped to 0. 0.8 + (-0.5) = 0.3 (a ReLU clip would have given 0.8).
        assert!((maxsim_score(&[0.8, -0.5]) - 0.3).abs() < 1e-6);
    }

    #[test]
    fn maxsim_score_all_negative_is_negative() {
        // The reviewer's case: every per-token max is negative → the document's
        // sparse score is negative, not floored at 0.
        assert!((maxsim_score(&[-0.5, -0.25, -0.1]) - (-0.85)).abs() < 1e-6);
        assert!(maxsim_score(&[-0.5, -0.25, -0.1]) < 0.0);
    }

    #[test]
    fn maxsim_score_treats_unobserved_tokens_as_zero() {
        // A token never matched against any probed chunk arrives as NEG_INFINITY
        // and contributes 0 (absence is neutral), while an observed negative counts.
        assert!((maxsim_score(&[0.6, f32::NEG_INFINITY]) - 0.6).abs() < 1e-6);
        assert!((maxsim_score(&[f32::NEG_INFINITY, -0.4]) - (-0.4)).abs() < 1e-6);
        assert_eq!(maxsim_score(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), 0.0);
    }
}
