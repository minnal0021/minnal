//! The adaptive probe: reading postings in waves until Pass 1 has found enough
//! documents (`Filtered-Search-Design.md` → Part 2).
//!
//! A search's first wave is the `max_probes` postings nearest the query, what a
//! fixed probe reads. When they hold fewer documents than the search's target
//! (`first_pass_top_k`; with a predicate, matching documents), an adaptive
//! probe reads the next-nearest postings in another wave, sized from the rate
//! at which the waves so far found documents, and repeats until it has the
//! target, has read `probe_ceiling` postings, or has read every posting.
//! [`Waves`] plans the waves and [`Found`] collects the documents they find.
//!
//! Reading on never costs a document a fixed probe would have found: Pass 1's
//! cut to `first_pass_top_k` keeps every document with an entry in the
//! `max_probes` nearest postings before any found further out ([`Protected`]).
//! The cut ranks by Pass 1's coarse estimate, so without that, a later wave's
//! documents could push out one the fixed probe handed to Pass 2. Only the
//! cut changes: the waves still stop on every document found, and Pass 2
//! still gets at most `first_pass_top_k`.

use std::collections::{HashMap, HashSet};

use super::pass1::{ScannedDocs, maxsim_score};
use crate::semantic_search::cluster::{IvfLayout, ProbeSettings, select_probes};
use crate::semantic_search::index::vector_index::SparseScan;

/// A wave asks for this much more than the estimate of what is still needed:
/// a quarter of headroom, since postings further from the query tend to hold
/// fewer matches than the ones the estimate came from.
const HEADROOM: f64 = 1.25;

/// How a search read the index, for its response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProbeReport {
    /// Whether the probe could widen past `max_probes`.
    pub adaptive: bool,
    /// Postings read.
    pub postings_read: usize,
    /// Entries those postings held (an entry is one document's chunks in one
    /// posting).
    pub entries_read: u64,
    /// Waves read: 1 when the nearest `max_probes` postings were enough.
    pub waves: usize,
    /// Documents Pass 1 found (matching ones, with a predicate), before it
    /// kept the best `first_pass_top_k`.
    pub candidates: usize,
    /// `false` when Pass 1 found fewer than `first_pass_top_k` documents while
    /// postings it did not read could hold more: Pass 2 ranked a short pool.
    pub complete: bool,
}

/// Plans one search's waves.
pub(super) struct Waves<'a, L: IvfLayout + ?Sized> {
    layout: &'a L,
    queries: &'a [Vec<f32>],
    probe: ProbeSettings,
    target: usize,
    /// Every posting the search may read, nearest first, to the ceiling's
    /// depth. Ranked only once a search reads past its first `max_probes`.
    ranking: Option<Vec<u32>>,
    read: HashSet<u32>,
    entries_read: u64,
    waves: usize,
    /// With a predicate matching this many documents: stop reading once
    /// scoring them all would cost less than reading on (`filter_plan`).
    exact_switch: Option<usize>,
    /// Whether scoring them would read their chunks too, which costs more.
    exact_reads_chunks: bool,
    /// Whether the waves stopped for that reason.
    switched: bool,
    /// The postings a fixed probe reads, when the first wave read more than
    /// them (it can only without a predicate); `None` when the first wave is
    /// exactly those postings.
    fixed: Option<HashSet<u32>>,
}

impl<'a, L: IvfLayout + ?Sized> Waves<'a, L> {
    /// Waves for a search of `queries` under `probe`, wanting `target`
    /// documents.
    pub(super) fn new(layout: &'a L, queries: &'a [Vec<f32>], probe: ProbeSettings, target: usize) -> Self {
        Self {
            layout,
            queries,
            probe,
            target,
            ranking: None,
            read: HashSet::new(),
            entries_read: 0,
            waves: 0,
            exact_switch: None,
            exact_reads_chunks: false,
            switched: false,
            fixed: None,
        }
    }

    /// Stop reading, and report [`switched`](Self::switched), once scoring all
    /// `matches` documents of the search's predicate would cost less than
    /// reading on for the rest of the target at the rate found so far.
    /// `reads_chunks`: the exact path would read each match's chunks as well.
    pub(super) fn with_exact_switch(mut self, matches: Option<usize>, reads_chunks: bool) -> Self {
        self.exact_switch = matches;
        self.exact_reads_chunks = reads_chunks;
        self
    }

    /// Whether the waves stopped because the exact path became the cheaper.
    pub(super) fn switched(&self) -> bool {
        self.switched
    }

    /// The first wave: each query vector's `max_probes` nearest postings.
    ///
    /// With `by_entries` (a search without a predicate, where every document
    /// counts), an adaptive probe sizes it before reading anything: an entry is
    /// one document in one posting, so postings whose entries total less than
    /// the target cannot hold enough documents, and the next-nearest are added
    /// until they can. Done only when the layout knows its postings' sizes.
    pub(super) fn first(&mut self, by_entries: bool) -> Vec<u32> {
        let (mut ids, mut planned) = select_probes(self.layout, self.queries, &self.probe);
        let sizes_known = ids.first().is_some_and(|&p| self.layout.posting_entries(p).is_some());
        if let Some(ceiling) = self.probe.ceiling
            && by_entries
            && sizes_known
            && planned < self.target as u64
        {
            let chosen: HashSet<u32> = ids.iter().copied().collect();
            self.rank_postings();
            for &p in self.ranking.as_deref().unwrap_or_default() {
                if ids.len() >= ceiling || planned >= self.target as u64 {
                    break;
                }
                if !chosen.contains(&p) {
                    ids.push(p);
                    planned += self.layout.posting_entries(p).unwrap_or(0);
                }
            }
            if ids.len() > chosen.len() {
                self.fixed = Some(chosen);
            }
        }
        ids
    }

    /// Which documents of the wave just [recorded](Self::record) the cut keeps
    /// first: those with an entry in a posting a fixed probe reads. That is
    /// every document of the first wave, unless it read further (then those
    /// in the fixed probe's postings), and none of a later one.
    pub(super) fn protected(&self) -> Protected {
        match (self.waves, &self.fixed) {
            (1, None) => Protected::All,
            (1, Some(fixed)) => Protected::InPostings(fixed.clone()),
            _ => Protected::Nothing,
        }
    }

    /// Record a wave just read: its postings and the entries their scan held.
    pub(super) fn record(&mut self, postings: &[u32], entries: usize) {
        self.read.extend(postings.iter().copied());
        self.entries_read += entries as u64;
        self.waves += 1;
    }

    /// The next wave, given `found` documents so far; `None` when the search
    /// should stop: the probe is fixed, the target is met, the ceiling is
    /// reached, every posting has been read, or (with an exact switch) the
    /// exact path has become the cheaper.
    ///
    /// The wave is the larger of two sizes, taken in distance order: the
    /// postings whose entries reach the estimate of what is still needed, from
    /// the rate the waves so far found documents at, with a quarter of headroom;
    /// and half of everything read so far, so the total grows by at least half
    /// each wave whatever the estimates say. With no document found yet there
    /// is no rate, and the second size alone applies.
    pub(super) fn next(&mut self, found: usize) -> Option<Vec<u32>> {
        let ceiling = self.probe.ceiling?;
        let read = self.read.len();
        if found >= self.target || read >= ceiling {
            return None;
        }
        if let Some(matches) = self.exact_switch
            && super::filter_plan::exact_is_cheaper(matches, self.target, found, self.entries_read, self.exact_reads_chunks)
        {
            self.switched = true;
            return None;
        }
        let need_entries = if found == 0 {
            0
        } else {
            ((self.target - found) as f64 * self.entries_read as f64 / found as f64 * HEADROOM).ceil() as u64
        };
        let min_postings = read.div_ceil(2).max(1);
        let room = ceiling - read;
        // A posting whose size the layout does not know counts as the average
        // of those read so far.
        let average = (self.entries_read / read.max(1) as u64).max(1);
        self.rank_postings();
        let mut wave = Vec::new();
        let mut entries = 0u64;
        for &p in self.ranking.as_deref().unwrap_or_default() {
            if wave.len() >= room || (wave.len() >= min_postings && entries >= need_entries) {
                break;
            }
            if !self.read.contains(&p) {
                wave.push(p);
                entries += self.layout.posting_entries(p).unwrap_or(average);
            }
        }
        (!wave.is_empty()).then_some(wave)
    }

    /// The search's report, having found `found` documents.
    pub(super) fn report(&self, found: usize) -> ProbeReport {
        let every_posting_read = self.layout.posting_count().is_some_and(|n| self.read.len() >= n);
        ProbeReport {
            adaptive: self.probe.ceiling.is_some(),
            postings_read: self.read.len(),
            entries_read: self.entries_read,
            waves: self.waves,
            candidates: found,
            complete: found >= self.target || every_posting_read,
        }
    }

    /// Rank every posting nearest first, to the ceiling's depth, once: each
    /// query vector's ranking, interleaved by rank (in production there is one
    /// vector).
    fn rank_postings(&mut self) {
        if self.ranking.is_some() {
            return;
        }
        let depth = self.probe.ceiling.unwrap_or(self.probe.per_query());
        let (layout, queries) = (self.layout, self.queries);
        self.ranking = Some({
            let lists = layout.probe(queries, depth);
            let mut seen = HashSet::new();
            let mut order = Vec::new();
            for rank in 0..lists.iter().map(Vec::len).max().unwrap_or(0) {
                for list in &lists {
                    if let Some(&p) = list.get(rank)
                        && seen.insert(p)
                    {
                        order.push(p);
                    }
                }
            }
            order
        });
    }
}

/// Which of a wave's documents Pass 1's cut keeps before any other: those a
/// fixed probe would have found (see the module comment).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Protected {
    /// Every document of the wave.
    All,
    /// The documents with an entry in one of these postings.
    InPostings(HashSet<u32>),
    /// None of them.
    Nothing,
}

impl Protected {
    /// The documents of `scan` this protects, when it is not all or none.
    fn docs<'s>(&self, scan: &'s SparseScan) -> HashSet<&'s [u8]> {
        let Self::InPostings(postings) = self else {
            return HashSet::new();
        };
        (0..scan.len())
            .filter_map(|i| scan.get(i))
            .filter(|(posting, _, _)| postings.contains(posting))
            .map(|(_, doc_id, _)| doc_id)
            .collect()
    }
}

/// The documents a search's waves found, each with its per-query-vector maxima
/// (`max_j ⟨q_i, d_j⟩` over its chunks in every posting read).
pub(super) enum Found {
    /// Nothing read yet.
    Nothing,
    /// One wave, the common case: its scan and its documents, which name
    /// their ids by position in the scan, so no id is copied until a document
    /// survives the cut.
    OneWave {
        scan: SparseScan,
        docs: ScannedDocs,
        protected: Protected,
    },
    /// Several waves: a document can have entries in more than one, so the
    /// waves are merged by id, keeping each query vector's best chunk and
    /// whether any wave protected it.
    Waves { docs: HashMap<Vec<u8>, FoundDoc> },
}

/// A document found in one of several waves.
pub(super) struct FoundDoc {
    /// Per query vector, its best chunk's estimate.
    maxes: Vec<f32>,
    /// Whether the cut keeps it first.
    protected: bool,
}

impl Found {
    /// Documents found.
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Nothing => 0,
            Self::OneWave { docs, .. } => docs.entries.len(),
            Self::Waves { docs } => docs.len(),
        }
    }

    /// Add a wave's scan and its scored documents, of which `protected` are
    /// kept first by the cut ([`Waves::protected`]).
    pub(super) fn add(self, scan: SparseScan, docs: ScannedDocs, protected: Protected) -> Self {
        match self {
            Self::Nothing => Self::OneWave { scan, docs, protected },
            Self::OneWave {
                scan: first,
                docs: first_docs,
                protected: first_protected,
            } => {
                let mut merged = HashMap::with_capacity(first_docs.entries.len() + docs.entries.len());
                merge(&mut merged, &first, &first_docs, &first_protected);
                merge(&mut merged, &scan, &docs, &protected);
                Self::Waves { docs: merged }
            }
            Self::Waves { docs: mut merged } => {
                merge(&mut merged, &scan, &docs, &protected);
                Self::Waves { docs: merged }
            }
        }
    }

    /// The best `k` documents, each id with its sparse score, in no particular
    /// order: protected documents first, then by their sparse score `S(q, d)`. Pass 2 re-scores
    /// and ranks them, so an O(n) partition is enough (a full sort of every
    /// probed document was about 4 ms on a 57k-document corpus).
    ///
    /// The protected documents are those a fixed probe would have found, and
    /// a search reads past those postings only when they hold fewer than `k`
    /// documents, so every one of them is kept whenever any other document is.
    pub(super) fn into_best(self, k: usize) -> Vec<(Vec<u8>, f32)> {
        match self {
            Self::Nothing => Vec::new(),
            Self::OneWave { scan, docs, protected } => {
                let kept = protected.docs(&scan);
                let is_protected = |entry: u32| match protected {
                    Protected::All => true,
                    Protected::Nothing => false,
                    Protected::InPostings(_) => scan.get(entry as usize).is_some_and(|(_, id, _)| kept.contains(id)),
                };
                let mut ranked: Vec<(u32, bool, f32)> = docs.scores().map(|(entry, score)| (entry, is_protected(entry), score)).collect();
                keep_best(&mut ranked, k, |d| (d.1, d.2));
                ranked
                    .iter()
                    .filter_map(|&(entry, _, score)| scan.get(entry as usize).map(|(_, doc_id, _)| (doc_id.to_vec(), score)))
                    .collect()
            }
            Self::Waves { docs } => {
                let mut ranked: Vec<(Vec<u8>, bool, f32)> = docs.into_iter().map(|(id, doc)| (id, doc.protected, maxsim_score(&doc.maxes))).collect();
                keep_best(&mut ranked, k, |d| (d.1, d.2));
                ranked.into_iter().map(|(id, _, score)| (id, score)).collect()
            }
        }
    }
}

/// Merge a wave's documents into `merged`, keeping each query vector's best,
/// and marking those `protected` names.
fn merge(merged: &mut HashMap<Vec<u8>, FoundDoc>, scan: &SparseScan, docs: &ScannedDocs, protected: &Protected) {
    let kept = protected.docs(scan);
    for (&entry, maxes) in docs.entries.iter().zip(docs.per_doc_maxes()) {
        let Some((_, doc_id, _)) = scan.get(entry as usize) else {
            continue;
        };
        let is_protected = match protected {
            Protected::All => true,
            Protected::Nothing => false,
            Protected::InPostings(_) => kept.contains(doc_id),
        };
        match merged.get_mut(doc_id) {
            Some(best) => {
                best.maxes.iter_mut().zip(maxes).for_each(|(b, &m)| *b = b.max(m));
                best.protected |= is_protected;
            }
            None => {
                merged.insert(
                    doc_id.to_vec(),
                    FoundDoc {
                        maxes: maxes.to_vec(),
                        protected: is_protected,
                    },
                );
            }
        }
    }
}

/// Keep the `k` items of `items` with the highest `key`, in no order: a
/// protected item (`true`) before any other, then by score.
fn keep_best<T>(items: &mut Vec<T>, k: usize, key: impl Fn(&T) -> (bool, f32)) {
    if items.len() > k {
        items.select_nth_unstable_by(k, |a, b| {
            let (a, b) = (key(a), key(b));
            b.0.cmp(&a.0).then(b.1.total_cmp(&a.1))
        });
        items.truncate(k);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semantic_search::cluster::{Cluster, ClusterIndex, WithEntryCounts};

    /// Eight postings on the axes, each holding `entries` entries, and a query
    /// nearest posting 0, then 1, 2, … 7.
    fn axes(entries: u64) -> (WithEntryCounts<ClusterIndex>, Vec<Vec<f32>>) {
        let dim = 16;
        let unit = |i: usize| (0..dim).map(|d| if d == i { 1.0 } else { 0.0 }).collect::<Vec<f32>>();
        let layout = ClusterIndex::from_clusters((0..8u32).map(|id| (id, Cluster::new(id, unit(id as usize)))).collect());
        let mut q = vec![0.0f32; dim];
        (0..8).for_each(|i| q[i] = 1.0 / (i as f32 + 1.0));
        let entries = (0..8u32).map(|id| (id, entries)).collect();
        (WithEntryCounts { layout, entries }, vec![q])
    }

    /// A fixed probe reads `max_probes` postings and stops, short or not.
    #[test]
    fn a_fixed_probe_reads_one_wave() {
        let (layout, q) = axes(10);
        let mut waves = Waves::new(&layout, &q, ProbeSettings::fixed(2), 1000);
        let first = waves.first(true);
        assert_eq!(first, vec![0, 1]);
        waves.record(&first, 20);
        assert_eq!(waves.next(20), None);
        let report = waves.report(20);
        assert_eq!(
            (report.adaptive, report.postings_read, report.waves, report.complete),
            (false, 2, 1, false)
        );
    }

    /// Without a predicate every entry is a document, so the first wave takes
    /// the nearest postings until their entries can hold the target; with one,
    /// matches cannot be counted ahead, and it is `max_probes`.
    #[test]
    fn the_first_wave_grows_until_its_entries_can_hold_the_target() {
        let (layout, q) = axes(10);
        let mut waves = Waves::new(&layout, &q, ProbeSettings::adaptive(2, 8), 35);
        assert_eq!(waves.first(true), vec![0, 1, 2, 3]);
        let mut waves = Waves::new(&layout, &q, ProbeSettings::adaptive(2, 8), 35);
        assert_eq!(waves.first(false), vec![0, 1]);
        // A ceiling below what the target needs caps it.
        let mut waves = Waves::new(&layout, &q, ProbeSettings::adaptive(2, 3), 35);
        assert_eq!(waves.first(true), vec![0, 1, 2]);
    }

    /// A wave asks for the entries the rate found so far says are still needed,
    /// with a quarter of headroom, nearest first; with nothing found yet it
    /// adds half of what was read. It never reads a posting twice.
    #[test]
    fn a_wave_is_sized_from_the_rate_found_or_grows_by_half() {
        let (layout, q) = axes(10);
        // 5 documents in 20 entries; 25 more need 100 entries, 125 with headroom:
        // more than the 6 postings left, so all of them.
        let mut waves = Waves::new(&layout, &q, ProbeSettings::adaptive(2, 8), 30);
        let first = waves.first(false);
        waves.record(&first, 20);
        assert_eq!(waves.next(5), Some(vec![2, 3, 4, 5, 6, 7]));
        // 20 documents in 20 entries; 10 more need 13 entries: two postings.
        let mut waves = Waves::new(&layout, &q, ProbeSettings::adaptive(2, 8), 30);
        let first = waves.first(false);
        waves.record(&first, 20);
        assert_eq!(waves.next(20), Some(vec![2, 3]));
        // Nothing found: half of what was read, at least one.
        let mut waves = Waves::new(&layout, &q, ProbeSettings::adaptive(2, 8), 30);
        let first = waves.first(false);
        waves.record(&first, 20);
        let second = waves.next(0).unwrap();
        assert_eq!(second, vec![2]);
        waves.record(&second, 10);
        assert_eq!(waves.next(0), Some(vec![3, 4]));
    }

    /// The waves stop at the target, at the ceiling, and when every posting is
    /// read; the report says whether Pass 1 found enough or read everything.
    #[test]
    fn the_waves_stop_at_the_target_the_ceiling_or_the_last_posting() {
        let (layout, q) = axes(10);
        let mut waves = Waves::new(&layout, &q, ProbeSettings::adaptive(2, 8), 30);
        let first = waves.first(false);
        waves.record(&first, 20);
        assert_eq!(waves.next(30), None, "target met");
        assert!(waves.report(30).complete);

        let mut waves = Waves::new(&layout, &q, ProbeSettings::adaptive(2, 3), 30);
        let first = waves.first(false);
        waves.record(&first, 20);
        let second = waves.next(1).unwrap();
        assert_eq!(second, vec![2], "the ceiling leaves room for one");
        waves.record(&second, 10);
        assert_eq!(waves.next(1), None, "ceiling reached");
        let report = waves.report(1);
        assert_eq!((report.postings_read, report.waves, report.complete), (3, 2, false));

        let mut waves = Waves::new(&layout, &q, ProbeSettings::adaptive(8, 4096), 30);
        let first = waves.first(false);
        waves.record(&first, 80);
        assert_eq!(waves.next(1), None, "every posting read");
        assert!(waves.report(1).complete, "nothing left that could hold more");
    }

    mod searches {
        use crate::semantic_search::cluster::{Cluster, ClusterIndex, ProbeSettings, WithEntryCounts};
        use crate::semantic_search::index::vector_index::QueryResult;
        use crate::semantic_search::service::{
            SemanticSearchConfig, index_embeddings, search_exact, search_filtered_with_report, search_with_report,
        };
        use crate::semantic_search::vector_kv::{DbVectorStore, create_vector_namespaces, upsert_vectors};

        const DIM: usize = 768;
        const DOCS: u64 = 300;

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

        /// 300 random documents of three chunks each, filed in 16 postings, so a
        /// document's chunks are mostly in different postings and the waves of
        /// one search meet the same document more than once.
        async fn fixture(dir: &std::path::Path) -> (crate::AsyncDb, ClusterIndex) {
            let index = ClusterIndex::from_clusters((0..16u32).map(|id| (id, Cluster::new(id, unit_vec(1000 + u64::from(id))))).collect());
            let db = crate::AsyncDb::open_with_config(dir.to_owned(), crate::support::test_db_config())
                .await
                .unwrap();
            db.namespace("docs".to_string()).await.unwrap();
            create_vector_namespaces(&db, "docs").await.unwrap();
            let config = SemanticSearchConfig::default();
            for d in 0..DOCS {
                let chunks: Vec<Vec<f32>> = (0..3).map(|c| unit_vec(d * 10 + c + 50_000)).collect();
                let vis = index_embeddings(&config, &index, &unit_vec(d), &chunks).unwrap();
                upsert_vectors(&db, "docs", &d.to_be_bytes(), "t", &vis).await.unwrap();
            }
            (db, index)
        }

        fn ids(r: &[QueryResult]) -> Vec<(Vec<u8>, f32)> {
            r.iter().map(|r| (r.document_id.clone(), r.dot_product)).collect()
        }

        /// Whether `wider`'s results are at least as good as `narrower`'s at
        /// every rank: Pass 2's score of a document does not depend on how it
        /// was found, so a Pass-2 pool holding all of another's ranks this way.
        fn at_least_as_good(wider: &[QueryResult], narrower: &[QueryResult]) -> bool {
            let sorted = |r: &[QueryResult]| {
                let mut s: Vec<f32> = r.iter().map(|r| r.dot_product).collect();
                s.sort_by(|a, b| b.total_cmp(a));
                s
            };
            let (w, n) = (sorted(wider), sorted(narrower));
            w.len() >= n.len() && w.iter().zip(&n).all(|(w, n)| w >= n)
        }

        /// An adaptive search with too few documents in its nearest posting reads
        /// on until Pass 1 has its target, exactly as far as before the cut
        /// changed: it finds what a fixed search of the postings it read finds.
        /// Its cut keeps every document of the nearest posting, so its results
        /// are never worse at any rank than a fixed search of that one posting,
        /// though the later waves' documents outnumber the target and Pass 1's
        /// coarse score would cut some of the nearest posting's.
        #[tokio::test(flavor = "multi_thread")]
        async fn an_adaptive_search_keeps_every_document_a_fixed_search_would() {
            let dir = tempfile::TempDir::new().unwrap();
            let (db, index) = fixture(dir.path()).await;
            let store = DbVectorStore::new(&db, "docs").await.unwrap();
            let adaptive = SemanticSearchConfig {
                first_pass_sparse_search_top_k: 120,
                top_k_results: 20,
                probe: ProbeSettings::adaptive(1, 16),
                ..SemanticSearchConfig::default()
            };
            let run = |config: SemanticSearchConfig, q: Vec<f32>| {
                let (store, index) = (&store, &index);
                async move {
                    search_with_report(
                        &config,
                        "docs",
                        index,
                        std::slice::from_ref(&q),
                        &q,
                        store,
                        None::<fn(&[u8]) -> bool>,
                        None,
                    )
                    .await
                    .unwrap()
                }
            };
            for seed in 7_000u64..7_040 {
                let q = unit_vec(seed);
                let out = run(adaptive.clone(), q.clone()).await;
                let p = out.probe;
                assert!(p.adaptive && p.waves > 1 && p.complete, "query {seed}: {p:?}");
                assert!(p.candidates >= 120 && p.postings_read < 16, "query {seed}: {p:?}");

                let same_postings = run(
                    SemanticSearchConfig {
                        probe: ProbeSettings::fixed(p.postings_read),
                        ..adaptive.clone()
                    },
                    q.clone(),
                )
                .await;
                assert_eq!(same_postings.probe.candidates, p.candidates, "query {seed}");

                let nearest = run(
                    SemanticSearchConfig {
                        probe: ProbeSettings::fixed(1),
                        ..adaptive.clone()
                    },
                    q.clone(),
                )
                .await;
                assert!(
                    nearest.probe.candidates < 120 && !nearest.probe.complete,
                    "query {seed}: {:?}",
                    nearest.probe
                );
                assert!(
                    at_least_as_good(&out.results, &nearest.results),
                    "query {seed}: adaptive {:?} lost to the nearest posting's {:?}",
                    ids(&out.results),
                    ids(&nearest.results)
                );
            }
            db.shutdown().await.unwrap();
        }

        /// Without a predicate and with its postings' sizes known, the first
        /// wave itself reads past `max_probes` until its entries can hold the
        /// target. The cut then keeps first the documents with an entry in the
        /// `max_probes` nearest postings, so the results are again never worse
        /// than a fixed search's. (The sizes given here understate the real
        /// ones, so one wave reads several postings and finds more than the
        /// target.)
        #[tokio::test(flavor = "multi_thread")]
        async fn a_first_wave_past_max_probes_keeps_the_fixed_probes_documents() {
            let dir = tempfile::TempDir::new().unwrap();
            let (db, index) = fixture(dir.path()).await;
            let store = DbVectorStore::new(&db, "docs").await.unwrap();
            let sized = WithEntryCounts {
                layout: index,
                entries: (0..16u32).map(|id| (id, 30)).collect(),
            };
            let config = |probe| SemanticSearchConfig {
                first_pass_sparse_search_top_k: 120,
                top_k_results: 20,
                probe,
                ..SemanticSearchConfig::default()
            };
            for seed in 7_000u64..7_040 {
                let q = unit_vec(seed);
                let run = |c: SemanticSearchConfig| {
                    let (q, store, sized) = (q.clone(), &store, &sized);
                    async move {
                        search_with_report(&c, "docs", sized, std::slice::from_ref(&q), &q, store, None::<fn(&[u8]) -> bool>, None)
                            .await
                            .unwrap()
                    }
                };
                let out = run(config(ProbeSettings::adaptive(1, 16))).await;
                let p = out.probe;
                assert!(p.waves == 1 && p.postings_read > 1 && p.candidates > 120, "query {seed}: {p:?}");
                let nearest = run(config(ProbeSettings::fixed(1))).await;
                assert!(
                    at_least_as_good(&out.results, &nearest.results),
                    "query {seed}: adaptive {:?} lost to the nearest posting's {:?}",
                    ids(&out.results),
                    ids(&nearest.results)
                );
            }
            db.shutdown().await.unwrap();
        }

        /// With a predicate, the waves count matching documents: a predicate
        /// matching every tenth document reads on until it has the target, and
        /// one that cannot reach the target reads every posting and returns what
        /// scoring every match returns.
        #[tokio::test(flavor = "multi_thread")]
        async fn an_adaptive_filtered_search_reads_on_until_it_has_enough_matches() {
            let dir = tempfile::TempDir::new().unwrap();
            let (db, index) = fixture(dir.path()).await;
            let store = DbVectorStore::new(&db, "docs").await.unwrap();
            let matches: Vec<Vec<u8>> = (0..DOCS).step_by(10).map(|d| d.to_be_bytes().to_vec()).collect();
            let is_match = |id: &[u8]| matches.iter().any(|m| m == id);
            let config = |target, probe| SemanticSearchConfig {
                first_pass_sparse_search_top_k: target,
                top_k_results: 10,
                probe,
                ..SemanticSearchConfig::default()
            };
            for seed in [7_000u64, 7_001, 7_002] {
                let q = unit_vec(seed);
                let run = |c: SemanticSearchConfig| {
                    let q = q.clone();
                    let store = &store;
                    let index = &index;
                    async move {
                        search_with_report(&c, "docs", index, std::slice::from_ref(&q), &q, store, Some(is_match), None)
                            .await
                            .unwrap()
                    }
                };
                let enough = run(config(20, ProbeSettings::adaptive(1, 16))).await;
                assert!(enough.probe.candidates >= 20 && enough.probe.complete, "query {seed}: {:?}", enough.probe);
                let fixed = run(config(20, ProbeSettings::fixed(1))).await;
                assert!(fixed.probe.candidates < 20 && !fixed.probe.complete, "query {seed}: {:?}", fixed.probe);

                let all = run(config(1000, ProbeSettings::adaptive(1, 16))).await;
                assert_eq!((all.probe.postings_read, all.probe.candidates), (16, matches.len()), "query {seed}");
                assert!(all.probe.complete, "every posting was read");
                let exact = search_exact(&config(1000, ProbeSettings::fixed(1)), "docs", &index, &q, &store, matches.clone(), None)
                    .await
                    .unwrap();
                assert_eq!(ids(&all.results), ids(&exact), "query {seed}");
            }
            db.shutdown().await.unwrap();
        }

        /// A filtered search given its match count stops reading for the exact
        /// path when that is the cheaper: at once when its first wave finds no
        /// match, never when the matches are so many that scoring them all
        /// costs more than any read, and then it equals the search without the
        /// count.
        #[tokio::test(flavor = "multi_thread")]
        async fn a_filtered_search_hands_over_to_the_exact_path_when_that_is_cheaper() {
            let dir = tempfile::TempDir::new().unwrap();
            let (db, index) = fixture(dir.path()).await;
            let store = DbVectorStore::new(&db, "docs").await.unwrap();
            let config = SemanticSearchConfig {
                first_pass_sparse_search_top_k: 20,
                top_k_results: 10,
                probe: ProbeSettings::adaptive(1, 16),
                ..SemanticSearchConfig::default()
            };
            let tenth: Vec<Vec<u8>> = (0..DOCS).step_by(10).map(|d| d.to_be_bytes().to_vec()).collect();
            let is_tenth = |id: &[u8]| tenth.iter().any(|m| m == id);
            for seed in [7_000u64, 7_001, 7_002] {
                let q = unit_vec(seed);
                let qs = std::slice::from_ref(&q);

                let nowhere = |id: &[u8]| id == b"absent";
                let out = search_filtered_with_report(&config, "docs", &index, qs, &q, &store, nowhere, 2_000, None)
                    .await
                    .unwrap();
                assert!(out.switched_to_exact && out.results.is_empty(), "query {seed}: {:?}", out.probe);
                assert_eq!(
                    (out.probe.waves, out.probe.postings_read, out.probe.candidates),
                    (1, 1, 0),
                    "query {seed}"
                );

                let many = search_filtered_with_report(&config, "docs", &index, qs, &q, &store, is_tenth, usize::MAX / 2, None)
                    .await
                    .unwrap();
                let plain = search_with_report(&config, "docs", &index, qs, &q, &store, Some(is_tenth), None)
                    .await
                    .unwrap();
                assert!(!many.switched_to_exact, "query {seed}");
                assert_eq!(many.probe, plain.probe, "query {seed}");
                assert_eq!(ids(&many.results), ids(&plain.results), "query {seed}");
            }
            db.shutdown().await.unwrap();
        }
    }
}
