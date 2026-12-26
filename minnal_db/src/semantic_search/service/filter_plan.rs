//! Choosing how a search with a predicate applies it
//! (`Filtered-Search-Design.md` → Part 3).
//!
//! There are two ways. The **exact** path reads every matching document's
//! whole-document code by key and scores it, so its cost grows with the
//! matches. The **inline** path reads postings nearest the query and checks the
//! predicate on each candidate, reading on until it has `first_pass_top_k`
//! matches, then scores those as the exact path scores a match (Pass 2). Its
//! Pass-1 cost grows with the entries it must read to find the matches, which
//! shrinks as the matches grow. The planner ([`plan`]) estimates both from
//! the match count and the partition's size and takes the cheaper; `exact_is_cheaper`
//! repeats the estimate between waves with the rate the search measured, so
//! an inline search that finds the matches sparser than estimated hands over
//! to the exact path.

use super::{SearchOutcome, SemanticSearchConfig, search_inner};
use crate::semantic_search::cluster::IvfLayout;
use crate::semantic_search::index::vector_index::VectorKvStore;

// The cost model's constants, fitted by least squares to the frozen eval's
// FiQA sweep (57,600 documents, 981 postings, gemma, 1-bit Pass-1 and 8-bit
// Pass-2 codes, one client): the exact path's median latency over five
// predicates, and the inline path's over 51 settings, every one within 0.8 ms
// of the model. See `Filtered-Search-Design.md` → Part 3, *Measured*. They
// are not settings: re-measure them after a change to the scan or the exact
// path's read.

/// Time the exact path spends per match: reading its whole-document code by
/// key and scoring it. Pass 2 costs the same per candidate.
pub(crate) const EXACT_NS_PER_MATCH: f64 = 580.0;

/// Further time the exact path spends per match when a `chunk_weight` makes it
/// read and score the match's chunks. Pass 2 of an inline search does not pay
/// it: Pass 1 has scored the chunks already. Fitted like the rest, on FiQA,
/// whose documents have 3 chunks in 2 postings; profiles with 9.5 chunks in
/// 4.5 postings took 2,200 ns.
pub(crate) const EXACT_CHUNKS_NS_PER_MATCH: f64 = 1_550.0;

/// Time the exact path spends whatever the matches.
pub(crate) const EXACT_FIXED_NS: f64 = 220_000.0;

/// Time an inline search spends per entry it reads in Pass 1 (an entry is one
/// document's chunks in one posting).
pub(crate) const INLINE_NS_PER_ENTRY: f64 = 50.0;

/// Time an inline search spends apart from its entries and its Pass 2:
/// ranking the postings, and starting each wave's reads.
pub(crate) const INLINE_FIXED_NS: f64 = 830_000.0;

/// The path a filtered search takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterPath {
    /// Every match scored; no posting read.
    Exact,
    /// The index read, with the predicate checked on each candidate.
    Inline,
    /// The index read, then abandoned for the exact path when the matches
    /// turned out too sparse near the query.
    InlineThenExact,
}

impl FilterPath {
    /// The path's name, as a search response reports it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Inline => "inline",
            Self::InlineThenExact => "inline_then_exact",
        }
    }
}

/// What the planner knows before a filtered search reads anything.
#[derive(Debug, Clone, Copy)]
pub struct FilterPlanInput {
    /// Documents the predicate matched.
    pub matches: usize,
    /// Documents Pass 1 wants (`first_pass_top_k`).
    pub target: usize,
    /// Entries in the partition.
    pub total_entries: u64,
    /// Postings in the partition.
    pub postings: usize,
    /// Postings read before any widening (`max_probes`).
    pub max_probes: usize,
    /// Whether the search may read past `max_probes` (an adaptive probe).
    pub adaptive: bool,
    /// Whether the exact path would read each match's chunks too (a
    /// `chunk_weight` above 0).
    pub reads_chunks: bool,
}

/// The path a filtered search starts on under the `auto` strategy.
///
/// A predicate matching at most `target` documents takes the exact path:
/// Pass 1 would keep every match anyway, and an indexed search would miss
/// those outside the postings it reads. Above that, the cheaper path by
/// estimated cost. (The doc store applies the `exact` and `inline` strategies
/// itself, keeping the first rule.)
pub fn plan(input: &FilterPlanInput) -> FilterPath {
    if input.matches <= input.target || exact_cost(input.matches, input.reads_chunks) <= inline_cost(input) {
        FilterPath::Exact
    } else {
        FilterPath::Inline
    }
}

/// Estimated nanoseconds the exact path takes for `matches` matches, reading
/// their chunks as well when `reads_chunks`.
fn exact_cost(matches: usize, reads_chunks: bool) -> f64 {
    let chunks = if reads_chunks { matches as f64 * EXACT_CHUNKS_NS_PER_MATCH } else { 0.0 };
    EXACT_FIXED_NS + pass2_cost(matches) + chunks
}

/// Estimated nanoseconds to read and score `n` whole-document codes by key:
/// Pass 2 over `n` candidates, or the exact path less its fixed time and any
/// chunks.
fn pass2_cost(n: usize) -> f64 {
    n as f64 * EXACT_NS_PER_MATCH
}

/// Estimated nanoseconds an inline search takes, assuming the matches are
/// spread evenly over the partition: its Pass-1 reading, then Pass 2 over the
/// `target` best matches, which costs what the exact path costs for as many.
///
/// Its first wave reads `max_probes` postings of average size whatever it
/// finds. A fixed probe stops there. An adaptive one reads on until it has
/// `target` matches: with `matches` of the partition's documents matching,
/// that is about `target × total_entries / matches` entries, at most the
/// whole partition.
fn inline_cost(input: &FilterPlanInput) -> f64 {
    let postings = input.postings.max(1) as f64;
    let entries = input.total_entries as f64;
    let first_wave = entries * (input.max_probes as f64 / postings).min(1.0);
    let read = if input.adaptive {
        let to_target = input.target as f64 * entries / input.matches.max(1) as f64;
        first_wave.max(to_target.min(entries))
    } else {
        first_wave
    };
    INLINE_FIXED_NS + read * INLINE_NS_PER_ENTRY + pass2_cost(input.target)
}

/// Between waves of an inline search that has read `entries_read` entries and
/// found `found` of the `target` matches it wants: whether scoring all
/// `matches` matches (with their chunks, if `reads_chunks`) would now cost less
/// than finishing inline, that is
/// reading on for the rest at the rate found so far and then Pass 2 over
/// `target` of them. What was read, and the inline path's fixed time, are
/// spent either way. Nothing found yet means
/// no rate, and the rest may lie anywhere, so the exact path is taken.
pub(super) fn exact_is_cheaper(matches: usize, target: usize, found: usize, entries_read: u64, reads_chunks: bool) -> bool {
    if found >= target {
        return false;
    }
    if found == 0 {
        return true;
    }
    let to_read = (target - found) as f64 * entries_read as f64 / found as f64;
    exact_cost(matches, reads_chunks) < to_read * INLINE_NS_PER_ENTRY + pass2_cost(target)
}

/// The inline path of a search whose predicate `doc_filter` matches `matches`
/// documents: [`search_with_report`](super::search_with_report) with the
/// predicate checked on each candidate, except that an adaptive search stops
/// reading, before Pass 2, once scoring every match would cost less than
/// reading on (`exact_is_cheaper`). The outcome then has
/// `switched_to_exact` set and no results, and the caller runs the exact path.
#[allow(clippy::too_many_arguments)]
pub async fn search_filtered_with_report<K, F, L>(
    config: &SemanticSearchConfig,
    namespace: &str,
    layout: &L,
    query_sparse_embeddings: &[Vec<f32>],
    query_dense_embedding: &[f32],
    kv_store: &K,
    doc_filter: F,
    matches: usize,
    top_k: Option<usize>,
) -> Result<SearchOutcome, crate::KVError>
where
    K: VectorKvStore,
    F: super::DocFilter,
    L: IvfLayout + ?Sized,
{
    search_inner(
        config,
        namespace,
        layout,
        query_sparse_embeddings,
        query_dense_embedding,
        kv_store,
        Some((doc_filter, Some(matches))),
        top_k,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(matches: usize, adaptive: bool) -> FilterPlanInput {
        FilterPlanInput {
            matches,
            target: 1_000,
            total_entries: 100_000,
            postings: 1_000,
            max_probes: 256,
            adaptive,
            reads_chunks: false,
        }
    }

    /// At most `target` matches takes the exact path, however cheap reading
    /// the index would be.
    #[test]
    fn few_matches_are_always_scored() {
        let cheap_index = FilterPlanInput {
            total_entries: 1_000,
            ..input(1_000, true)
        };
        assert_eq!(plan(&cheap_index), FilterPath::Exact);
    }

    /// The exact path where its cost is below the inline one's and the inline
    /// path above: one crossover, where the two estimates meet.
    #[test]
    fn the_plan_switches_from_exact_to_inline_once_as_the_matches_grow() {
        let paths: Vec<FilterPath> = (1_001..=100_000).step_by(100).map(|m| plan(&input(m, true))).collect();
        let first_inline = paths.iter().position(|&p| p == FilterPath::Inline).expect("inline somewhere");
        assert!(first_inline > 0, "a match count just above the target takes the exact path");
        assert!(paths[first_inline..].iter().all(|&p| p == FilterPath::Inline), "one crossover");
        let m = 1_001 + 100 * first_inline;
        assert!(exact_cost(m, false) > inline_cost(&input(m, true)));
        assert!(exact_cost(m - 100, false) <= inline_cost(&input(m - 100, true)));
    }

    /// A fixed probe never reads past its first wave, so its inline cost is
    /// that wave's whatever the matches. An adaptive one costs the same once
    /// the first wave holds enough matches (10,000 of 100,000 entries: 2,560
    /// in its 25,600), and more below that (2,000: about 50,000 entries).
    #[test]
    fn a_fixed_probe_costs_its_first_wave() {
        let fixed = inline_cost(&input(2_000, false));
        assert_eq!(fixed, inline_cost(&input(90_000, false)));
        assert_eq!(fixed, inline_cost(&input(10_000, true)));
        assert!(fixed < inline_cost(&input(2_000, true)));
    }

    /// Between waves: nothing found hands over at once; enough found never
    /// does; otherwise the rate found decides.
    #[test]
    fn the_switch_follows_the_measured_rate() {
        assert!(exact_is_cheaper(5_000, 1_000, 0, 25_000, false));
        assert!(!exact_is_cheaper(5_000, 1_000, 1_000, 25_000, false));
        // 50 of 1,000 found in 25,600 entries: ~486,000 more to read.
        assert!(exact_is_cheaper(3_000, 1_000, 50, 25_600, false));
        // 900 found in 25,600 entries: ~2,800 more to read.
        assert!(!exact_is_cheaper(3_000, 1_000, 900, 25_600, false));
    }
    /// Reading the matches' chunks makes the exact path dearer and leaves the
    /// inline one as it was, so the plan turns to the index at fewer matches,
    /// before the search and between waves. At most `target` matches are still
    /// all scored.
    #[test]
    fn reading_chunks_moves_the_crossover_to_fewer_matches() {
        let first_inline = |reads_chunks| {
            (1_001..=100_000)
                .step_by(100)
                .find(|&m| {
                    plan(&FilterPlanInput {
                        reads_chunks,
                        ..input(m, true)
                    }) == FilterPath::Inline
                })
                .expect("inline somewhere")
        };
        assert!(first_inline(true) < first_inline(false));
        let few = FilterPlanInput {
            reads_chunks: true,
            ..input(1_000, true)
        };
        assert_eq!(plan(&few), FilterPath::Exact);
        // 500 of 1,000 found in 25,600 entries: ~25,600 more to read (~1.3 ms).
        assert!(exact_is_cheaper(2_500, 1_000, 500, 25_600, false));
        assert!(!exact_is_cheaper(2_500, 1_000, 500, 25_600, true));
    }
}
