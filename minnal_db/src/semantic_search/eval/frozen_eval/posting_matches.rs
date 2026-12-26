//! Where an inline filtered search's matches sit among the postings it reads,
//! and what reading each posting's keys before its codes would save, for
//! `Filtered-Search-Design.md` → Part 5 (`MINNAL_BENCH_POSTING_MATCHES=1`).
//!
//! Each predicate is run as the doc store's `auto` strategy runs it, with an
//! adaptive probe: the planner's path, then the inline search, which may hand
//! over to the exact path. A search that took the exact path from the start
//! reads no postings and is only counted. For every search that started
//! inline, the postings it read (the nearest ones, as many as it reported) are
//! then read again four ways, each timed from the scan to the end of the check
//! (scoring is the same in all four, since only matches are scored):
//!
//! 1. **today**: keys and codes of every posting, then the check;
//! 2. **keys first**: the keys alone, the check, then the codes of the postings
//!    holding at least one match ([`KVStore::read_scanned_values`]);
//! 3. **matches only**: as 2, reading only the matches' codes (Part 4a);
//! 4. **bitmap bound**: keys and codes of the postings holding a match, then
//!    the check: what a per-posting match bitmap would read, without the cost
//!    of the bitmap itself.
//!
//! Every way checks in a pass of its own, which a real search does not make
//! (it checks inside the scoring), so this overstates what *matches only*
//! saves; [`whole_search`](super::whole_search) times it in whole searches.
//!
//! The predicates run on a namespace of their own over the eval's keys, so the
//! check goes through the row map, as in a `str`, `uuid` or `u128` store.
//! *Spread* predicates keep every `k`-th document by row; *topic* predicates
//! keep one or two of the adaptive sweep's topics ([`adaptive::topics`]).

use std::collections::HashSet;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;

use super::adaptive::{TOPIC_SETS, topics};
use super::inline_cost::{InlineCost, key};
use super::{FIRST_PASS, NS};
use crate::db::indexing::row_filter::RowFilter;
use crate::field_index::{IndexValue, IndexValueType};
use crate::kv_store::KVStore;
use crate::kv_store::index_set::ExtractorFn;
use crate::semantic_search::cluster::{ProbeSettings, select_probes};
use crate::semantic_search::composite_key;
use crate::semantic_search::index::vector_index::SparseScan;
use crate::semantic_search::service::{CHECK_BATCH, FilterPath, FilterPlanInput, SemanticSearchConfig, filter_plan, search_filtered_with_report};
use crate::semantic_search::vector_kv::sparse_vectors_ns;

/// The namespace the predicates are built on.
const MATCHES_NS: &str = "eval_posting_matches";
/// `max_probes` measured.
const PROBES: [usize; 2] = [64, 256];
/// A spread predicate keeps every `k`-th document, for each `k` here.
const KEEP_EVERY: [usize; 3] = [2, 10, 40];
/// A posting with at most this many matches counts as holding few.
const FEW: usize = 2;
/// The adaptive probe's ceiling, the production default.
const CEILING: usize = crate::defaults::semantic_search::search_defaults::PROBE_CEILING as usize;

/// A predicate, as the field index evaluates it.
pub(super) struct Predicate {
    pub(super) title: String,
    pub(super) query: String,
}

/// One predicate's tallies at one `max_probes`, summed over the queries.
#[derive(Default)]
struct Tally {
    /// Queries that took the exact path, started inline and stayed, and
    /// started inline and handed over.
    paths: [usize; 3],
    postings: f64,
    empty: f64,
    few: f64,
    entries: f64,
    empty_entries: f64,
    /// Per inline search, ms: today, keys first, matches only, bitmap bound.
    ms: [Vec<f64>; 4],
}

impl InlineCost<'_> {
    /// Run the measurement and return its report.
    pub(super) async fn posting_matches(&self) -> String {
        let live: Vec<usize> = (0..self.deleted.len()).filter(|&d| !self.deleted[d]).collect();
        let ns = self.matches_namespace(&live).await;
        let coordinator = self.db.coordinator_for_test();
        let sparse = coordinator.get_store_by_name(&sparse_vectors_ns(NS)).expect("sparse store");
        let predicates = self.predicates();

        let mut md = String::new();
        let _ = writeln!(
            md,
            "# Where an inline search's matches sit\n\n{} documents, {} postings, first_pass_top_k {FIRST_PASS}, \
             adaptive probe, ceiling {CEILING}, `auto` strategy; row-map check. Postings are those the inline \
             searches read (the exact path reads none). Read times are means per inline search, from the scan to \
             the end of the check.\n",
            live.len(),
            self.ivf.postings()
        );
        let _ = writeln!(
            md,
            "| predicate | matches | max_probes | exact / inline / handed over | postings read | with no match | \
             with 1–{FEW} | entries in postings with no match | today ms | keys first ms | matches only ms | bitmap bound ms |"
        );
        let _ = writeln!(md, "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|");
        for p in &predicates {
            let (filter, outcome) = coordinator.query_filter(ns, &p.query).expect("predicate");
            let matches = outcome.total;
            for n in PROBES {
                let t = self.tally(&sparse, &filter, matches, n).await;
                let inline = (t.paths[1] + t.paths[2]).max(1) as f64;
                let pct = |x: f64, of: f64| if of > 0.0 { 100.0 * x / of } else { 0.0 };
                let mean = |v: &Vec<f64>| {
                    if v.is_empty() {
                        "–".to_string()
                    } else {
                        format!("{:.2}", v.iter().sum::<f64>() / v.len() as f64)
                    }
                };
                let _ = writeln!(
                    md,
                    "| {} | {matches} | {n} | {} / {} / {} | {:.0} | {:.1}% | {:.1}% | {:.1}% | {} | {} | {} | {} |",
                    p.title,
                    t.paths[0],
                    t.paths[1],
                    t.paths[2],
                    t.postings / inline,
                    pct(t.empty, t.postings),
                    pct(t.few, t.postings),
                    pct(t.empty_entries, t.entries),
                    mean(&t.ms[0]),
                    mean(&t.ms[1]),
                    mean(&t.ms[2]),
                    mean(&t.ms[3]),
                );
                eprintln!("  posting matches: {} at {n} done", p.title);
            }
        }
        md
    }

    /// The predicates measured: *spread* ones keeping 1 document in each `k`
    /// of [`KEEP_EVERY`], and *topic* ones keeping the topics of each of
    /// [`TOPIC_SETS`], on [`matches_namespace`](Self::matches_namespace)'s
    /// fields.
    pub(super) fn predicates(&self) -> Vec<Predicate> {
        let (_, by_size) = topics(self.frozen, self.deleted);
        let mut predicates: Vec<Predicate> = KEEP_EVERY
            .into_iter()
            .map(|k| Predicate {
                title: format!("Spread: 1 in {k} documents"),
                query: format!("spread < {}", 40 / k),
            })
            .collect();
        for set in TOPIC_SETS {
            let chosen: Vec<String> = set.iter().filter_map(|&r| by_size.get(r)).map(usize::to_string).collect();
            predicates.push(Predicate {
                title: format!("Topic: {} of {} topics, by size rank {set:?}", chosen.len(), by_size.len()),
                query: format!("topic IN ({})", chosen.join(", ")),
            });
        }
        predicates
    }

    /// Every query's `auto` search of `filter` at `max_probes` = `n`, and the
    /// four reads of the postings each inline search read.
    async fn tally(&self, sparse: &KVStore, filter: &RowFilter, matches: usize, n: usize) -> Tally {
        let config = SemanticSearchConfig {
            probe: ProbeSettings::adaptive(n, CEILING),
            first_pass_sparse_search_top_k: FIRST_PASS,
            ..self.config.clone()
        };
        let path = filter_plan::plan(&FilterPlanInput {
            matches,
            target: FIRST_PASS,
            total_entries: self.ivf.total_entries(),
            postings: self.ivf.postings(),
            max_probes: n,
            adaptive: true,
            reads_chunks: self.config.ranks_by_chunks(),
        });
        let mut t = Tally::default();
        for qi in 0..self.frozen.n_queries() {
            if path == FilterPath::Exact {
                t.paths[0] += 1;
                continue;
            }
            let q = self.frozen.query(qi).to_vec();
            let out = search_filtered_with_report(
                &config,
                NS,
                self.ivf,
                std::slice::from_ref(&q),
                &q,
                self.store,
                filter,
                matches,
                Some(FIRST_PASS),
            )
            .await
            .expect("search");
            t.paths[if out.switched_to_exact { 2 } else { 1 }] += 1;
            // The waves read the nearest postings in distance order, so the
            // postings read are the nearest `postings_read`.
            let (ids, _) = select_probes(self.ivf, std::slice::from_ref(&q), &ProbeSettings::fixed(out.probe.postings_read));
            assert_eq!(ids.len(), out.probe.postings_read, "the nearest postings are those read");
            self.read_four_ways(sparse, filter, &ids, qi, &mut t);
        }
        t
    }

    /// Read `ids` the four ways, timing each, and count their matches. The
    /// ways run in an order that rotates with `turn`, so none always runs
    /// first.
    fn read_four_ways(&self, sparse: &KVStore, filter: &RowFilter, ids: &[u32], turn: usize, t: &mut Tally) {
        let set: HashSet<u32> = ids.iter().copied().collect();
        // What each way must find, untimed: every key's posting and match.
        let (pass, posting) = check_keys(filter, &sparse.lsm.scan_prefixes(&set).expect("keys"));
        let matches = pass.iter().filter(|p| **p).count();
        let in_held = postings_with_a_match(&pass, &posting);
        let held_set: HashSet<u32> = posting.iter().zip(&in_held).filter(|(_, h)| **h).map(|(p, _)| *p).collect();
        let held: Vec<u32> = ids.iter().copied().filter(|p| held_set.contains(p)).collect();
        let held_entries = in_held.iter().filter(|h| **h).count();

        for way in (0..4).map(|j| (turn + j) % 4) {
            let start = Instant::now();
            let (read, found) = match way {
                // 1. Today: keys and codes of every posting, then the check.
                0 => {
                    let scan = SparseScan::new(sparse.scan_prefixes_batch(ids).expect("scan"));
                    (scan.len(), check_scan(filter, &scan))
                }
                // 2. Keys first, then the codes of the postings holding a match.
                1 => {
                    let keys = sparse.lsm.scan_prefixes(&set).expect("keys");
                    let (pass, posting) = check_keys(filter, &keys);
                    let keep = postings_with_a_match(&pass, &posting);
                    let found = pass.iter().filter(|p| **p).count();
                    (sparse.read_scanned_values(keys, |i| keep[i]).expect("values").len(), found)
                }
                // 3. Keys first, then the codes of the matches only.
                2 => {
                    let keys = sparse.lsm.scan_prefixes(&set).expect("keys");
                    let (pass, _) = check_keys(filter, &keys);
                    let found = pass.iter().filter(|p| **p).count();
                    (sparse.read_scanned_values(keys, |i| pass[i]).expect("values").len(), found)
                }
                // 4. What a per-posting bitmap would read: the postings
                // holding a match, keys and codes, then the check.
                _ => {
                    let scan = SparseScan::new(sparse.scan_prefixes_batch(&held).expect("scan"));
                    (scan.len(), check_scan(filter, &scan))
                }
            };
            t.ms[way].push(start.elapsed().as_secs_f64() * 1e3);
            assert_eq!(found, matches, "way {way} finds every match");
            let expected = match way {
                0 => pass.len(),
                2 => matches,
                _ => held_entries,
            };
            assert_eq!(read, expected, "way {way} reads what it should");
        }

        // Matches per posting read.
        let mut per_posting: std::collections::HashMap<u32, (usize, usize)> = ids.iter().map(|&p| (p, (0, 0))).collect();
        for (i, p) in posting.iter().enumerate() {
            let slot = per_posting.entry(*p).or_default();
            slot.0 += 1;
            slot.1 += usize::from(pass[i]);
        }
        for &(entries, hits) in per_posting.values() {
            t.postings += 1.0;
            t.entries += entries as f64;
            if hits == 0 {
                t.empty += 1.0;
                t.empty_entries += entries as f64;
            } else if hits <= FEW {
                t.few += 1.0;
            }
        }
    }

    /// A namespace holding every live document's key, with two `Int` fields:
    /// `spread` = the row mod 40 and `topic` = the document's topic. Its row
    /// ids come from a row map, as in a `str`, `uuid` or `u128` store.
    pub(super) async fn matches_namespace(&self, live: &[usize]) -> crate::namespace::NamespaceId {
        let ns = self.db.namespace(MATCHES_NS.to_string()).await.expect("namespace");
        let coordinator = self.db.coordinator_for_test();
        for (name, byte) in [("spread", 0usize), ("topic", 1)] {
            let field = coordinator.register_index_field(ns.id(), name, IndexValueType::Int).expect("field");
            let extractor: ExtractorFn = Arc::new(move |bytes: &[u8]| Some(IndexValue::Int(i64::from(*bytes.get(byte)?))));
            coordinator
                .activate_field_index(ns.id(), field, IndexValueType::Int, extractor)
                .expect("activate");
        }
        let (topic, _) = topics(self.frozen, self.deleted);
        for &d in live {
            ns.put(key(d), vec![(d % 40) as u8, topic[d] as u8]).await.expect("put");
        }
        self.db.sync_field_indexes().await.expect("sync");
        ns.id()
    }
}

/// Check every entry of `scan` as Pass 1 does (batches of `CHECK_BATCH` on
/// the pool) and return how many pass.
fn check_scan(filter: &RowFilter, scan: &SparseScan) -> usize {
    let docs: Vec<&[u8]> = (0..scan.len()).filter_map(|i| scan.get(i)).map(|(_, id, _)| id).collect();
    let mut pass = vec![false; docs.len()];
    check(filter, &docs, &mut pass);
    pass.iter().filter(|p| **p).count()
}

/// Check every scanned key's document, and give each key's posting.
pub(super) fn check_keys(filter: &RowFilter, keys: &crate::storage::lsm::tree::PrefixScanKeys) -> (Vec<bool>, Vec<u32>) {
    let decoded: Vec<(u32, &[u8])> = (0..keys.len())
        .map(|i| composite_key::decode(keys.key(i)).unwrap_or((u32::MAX, &[])))
        .collect();
    let docs: Vec<&[u8]> = decoded.iter().map(|&(_, d)| d).collect();
    let mut pass = vec![false; docs.len()];
    check(filter, &docs, &mut pass);
    (pass, decoded.into_iter().map(|(p, _)| p).collect())
}

/// Check `docs` as Pass 1 does: `CHECK_BATCH` at a time on the pool.
pub(super) fn check(filter: &RowFilter, docs: &[&[u8]], out: &mut [bool]) {
    out.par_chunks_mut(CHECK_BATCH)
        .zip(docs.par_chunks(CHECK_BATCH))
        .for_each(|(out, ids)| filter.contains_each(ids, out));
}

/// Per key, whether its posting holds a passing key. Keys come in key order,
/// so each posting's keys are one run.
fn postings_with_a_match(pass: &[bool], posting: &[u32]) -> Vec<bool> {
    let mut keep = vec![false; pass.len()];
    let mut start = 0;
    while start < posting.len() {
        let end = start + posting[start..].iter().take_while(|&&p| p == posting[start]).count();
        let any = pass[start..end].iter().any(|p| *p);
        keep[start..end].fill(any);
        start = end;
    }
    keep
}
