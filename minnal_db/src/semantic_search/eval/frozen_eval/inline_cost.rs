//! What an inline filtered search spends per entry it reads, for
//! `Filtered-Search-Design.md` → Part 4 (`MINNAL_BENCH_INLINE_COST=1`).
//!
//! For each query and `max_probes`, the postings a fixed probe reads are
//! scanned twice: once for their keys alone (the key index, no codes), once
//! for keys and codes, as a search reads them. The difference is what reading
//! the codes costs, which is all that skipping non-matches before the read
//! (Part 4a) could save.
//!
//! The scanned documents are then checked against four predicate tests, each
//! timed three ways: one entry at a time on one thread; one entry at a time on
//! the rayon pool, in the tasks Pass 1 scores in; and on the pool in batches of
//! 1,024 entries ([`DocFilter::contains_each`]), as Pass 1 checks them:
//!
//! - **free**: a lookup by row in a `Vec<bool>`, the eval's own test and the
//!   floor any test is measured against;
//! - **key set**: a hash set of the matching keys, what a predicate matching
//!   at most 10,000 documents becomes in production;
//! - **row map, 20% / 60%**: the field index's row bitmap reached through the
//!   namespace's row map under its read lock, what a broader predicate becomes
//!   in a store whose row ids come from a row map (`str`, `uuid` and `u128`
//!   keys). The predicates are built on a namespace of their own over the
//!   eval's keys, so the row map holds the eval's documents.
//!
//! Last, a whole fixed-probe search is timed with the free test and with the
//! 60% row-map filter, passed as the doc store passes it, so the check's cost
//! is also seen where it is paid.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;

use super::NS;
use crate::AsyncDb;
use crate::db::indexing::row_filter::RowFilter;
use crate::field_index::{IndexValue, IndexValueType};
use crate::kv_store::index_set::ExtractorFn;
use crate::semantic_search::NamespaceIvf;
use crate::semantic_search::cluster::{ProbeSettings, select_probes};
use crate::semantic_search::eval::frozen::Frozen;
use crate::semantic_search::index::vector_index::SparseScan;
use crate::semantic_search::service::{DocFilter, SemanticSearchConfig, search_with_report};
use crate::semantic_search::vector_kv::{DbVectorStore, sparse_vectors_ns};

/// `max_probes` measured.
const PROBES: [usize; 3] = [64, 256, 1024];
/// Entries per rayon task, as Pass 1 scores 1-bit codes.
const TASK_ENTRIES: usize = 4_096;
/// Entries per batch, as Pass 1 checks them.
const CHECK_BATCH: usize = 1_024;
/// The namespace the predicates are built on.
const FILTER_NS: &str = "eval_filter";

/// What the measurement reads: the eval's database, index and queries.
pub(super) struct InlineCost<'a> {
    pub db: &'a Arc<AsyncDb>,
    pub config: &'a SemanticSearchConfig,
    pub ivf: &'a NamespaceIvf,
    pub store: &'a DbVectorStore,
    pub frozen: &'a Frozen,
    pub deleted: &'a [bool],
}

/// One predicate test over a scan's documents.
struct Test<'f> {
    name: &'static str,
    filter: Box<dyn DocFilter + 'f>,
}

/// Per `max_probes`, sums over the queries, in nanoseconds or counts.
#[derive(Default)]
struct Sums {
    queries: usize,
    entries: f64,
    keys_ns: Vec<f64>,
    scan_ns: Vec<f64>,
    /// Per test: one thread's total, the pool's wall time one entry at a
    /// time, and in batches.
    check_one_ns: Vec<f64>,
    check_pool_ns: Vec<f64>,
    check_batch_ns: Vec<f64>,
}

impl InlineCost<'_> {
    /// Run the measurement and return its report.
    pub(super) async fn run(&self) -> String {
        let live: Vec<usize> = (0..self.deleted.len()).filter(|&d| !self.deleted[d]).collect();
        let (filter_ns, field) = self.filter_namespace(&live, FILTER_NS).await;
        let coordinator = self.db.coordinator_for_test();
        let rows = |predicate: &str| coordinator.query_filter(filter_ns, predicate).expect("predicate").0;
        let (twenty, sixty): (RowFilter, RowFilter) = (rows("b < 2"), rows("b < 6"));
        let tenth: HashSet<Vec<u8>> = live.iter().filter(|&&d| d % 10 == 0).map(|&d| key(d)).collect();
        let keeps: Vec<bool> = (0..self.deleted.len()).map(|d| !self.deleted[d] && d % 10 < 6).collect();
        let tests = [
            Test {
                name: "free",
                filter: Box::new(|id: &[u8]| keeps[row(id)]),
            },
            Test {
                name: "key set, 10%",
                filter: Box::new(|id: &[u8]| tenth.contains(id)),
            },
            Test {
                name: "row map, 20%",
                filter: Box::new(&twenty),
            },
            Test {
                name: "row map, 60%",
                filter: Box::new(&sixty),
            },
        ];
        let sparse = coordinator.get_store_by_name(&sparse_vectors_ns(NS)).expect("sparse store");

        let mut md = String::new();
        let _ = writeln!(
            md,
            "# What an inline search spends per entry\n\n{} documents, {} postings, field `{field}` on `{FILTER_NS}`. \
             Medians per query; check costs are per entry.\n",
            live.len(),
            self.ivf.postings()
        );
        let _ = writeln!(
            md,
            "| max_probes | entries | keys only ms | keys and codes ms | codes ms | codes ns per entry | {} |",
            tests
                .iter()
                .map(|t| format!("{} ns, one thread / pool / batched", t.name))
                .collect::<Vec<_>>()
                .join(" | ")
        );
        let _ = writeln!(md, "|--:|--:|--:|--:|--:|--:|{}", "--:|".repeat(tests.len()));
        for n in PROBES.into_iter().filter(|&n| n <= self.ivf.postings()) {
            let mut sums = Sums {
                check_one_ns: vec![0.0; tests.len()],
                check_pool_ns: vec![0.0; tests.len()],
                check_batch_ns: vec![0.0; tests.len()],
                ..Sums::default()
            };
            for qi in 0..self.frozen.n_queries() {
                let q = self.frozen.query(qi).to_vec();
                let (ids, _) = select_probes(self.ivf, std::slice::from_ref(&q), &ProbeSettings::fixed(n));
                let set: HashSet<u32> = ids.iter().copied().collect();
                let t = Instant::now();
                let scan = SparseScan::new(sparse.scan_prefixes_batch(&ids).expect("scan"));
                sums.scan_ns.push(t.elapsed().as_nanos() as f64);
                let t = Instant::now();
                let keys = sparse.lsm.scan_prefixes(&set).expect("keys");
                sums.keys_ns.push(t.elapsed().as_nanos() as f64);
                assert_eq!(keys.len(), scan.len(), "the two scans read the same entries");
                let docs: Vec<&[u8]> = (0..scan.len()).filter_map(|i| scan.get(i)).map(|(_, id, _)| id).collect();
                sums.entries += docs.len() as f64;
                sums.queries += 1;
                for (i, test) in tests.iter().enumerate() {
                    let t = Instant::now();
                    let hits = docs.iter().filter(|id| test.filter.contains(id)).count();
                    sums.check_one_ns[i] += t.elapsed().as_nanos() as f64;
                    let t = Instant::now();
                    let pooled = docs.par_iter().with_min_len(TASK_ENTRIES).filter(|id| test.filter.contains(id)).count();
                    sums.check_pool_ns[i] += t.elapsed().as_nanos() as f64;
                    let t = Instant::now();
                    let mut out = vec![false; docs.len()];
                    out.par_chunks_mut(CHECK_BATCH)
                        .zip(docs.par_chunks(CHECK_BATCH))
                        .for_each(|(out, ids)| test.filter.contains_each(ids, out));
                    sums.check_batch_ns[i] += t.elapsed().as_nanos() as f64;
                    assert_eq!(hits, pooled);
                    assert_eq!(hits, out.iter().filter(|m| **m).count());
                }
            }
            let entries = sums.entries / sums.queries as f64;
            let (keys_ms, scan_ms) = (median(&mut sums.keys_ns) / 1e6, median(&mut sums.scan_ns) / 1e6);
            let per_entry = |total: f64| total / sums.entries;
            let checks: Vec<String> = (0..tests.len())
                .map(|i| {
                    format!(
                        "{:.1} / {:.1} / {:.1}",
                        per_entry(sums.check_one_ns[i]),
                        per_entry(sums.check_pool_ns[i]),
                        per_entry(sums.check_batch_ns[i])
                    )
                })
                .collect();
            let _ = writeln!(
                md,
                "| {n} | {entries:.0} | {keys_ms:.2} | {scan_ms:.2} | {:.2} | {:.1} | {} |",
                scan_ms - keys_ms,
                (scan_ms - keys_ms) * 1e6 / entries,
                checks.join(" | ")
            );
            eprintln!("  inline cost at {n} postings done");
        }

        let _ = writeln!(md, "\nA whole fixed-probe search, p50 / p95 ms, with each test:\n");
        let _ = writeln!(md, "| max_probes | free | row map, 60% | difference at p50 |");
        let _ = writeln!(md, "|--:|--:|--:|--:|");
        for n in [64, 256].into_iter().filter(|&n| n <= self.ivf.postings()) {
            let free = self.search_latencies(n, |id: &[u8]| keeps[row(id)]).await;
            let mapped = self.search_latencies(n, &sixty).await;
            let _ = writeln!(
                md,
                "| {n} | {:.2} / {:.2} | {:.2} / {:.2} | {:+.2} |",
                free.0,
                free.1,
                mapped.0,
                mapped.1,
                mapped.0 - free.0
            );
        }
        md
    }

    /// A namespace `name` holding every live document's key, with an `Int`
    /// field `b` = the document's row mod 10, indexed: `b < 2` keeps 20% of the
    /// documents, `b < 6` 60%, spread evenly over the partition. Its row ids
    /// come from a row map, as in a `str`, `uuid` or `u128` store.
    pub(super) async fn filter_namespace(&self, live: &[usize], name: &str) -> (crate::namespace::NamespaceId, &'static str) {
        let ns = self.db.namespace(name.to_string()).await.expect("namespace");
        let coordinator = self.db.coordinator_for_test();
        let field = coordinator.register_index_field(ns.id(), "b", IndexValueType::Int).expect("field");
        let extractor: ExtractorFn = Arc::new(|bytes: &[u8]| Some(IndexValue::Int(i64::from(*bytes.first()?))));
        coordinator
            .activate_field_index(ns.id(), field, IndexValueType::Int, extractor)
            .expect("activate");
        for &d in live {
            ns.put(key(d), vec![(d % 10) as u8]).await.expect("put");
        }
        self.db.sync_field_indexes().await.expect("sync");
        (ns.id(), "b")
    }

    /// A fixed-probe search's p50 and p95 latency, in ms, over every query,
    /// with `check` as its predicate test.
    async fn search_latencies(&self, n: usize, filter: impl DocFilter + Copy) -> (f64, f64) {
        let config = SemanticSearchConfig {
            probe: ProbeSettings::fixed(n),
            ..self.config.clone()
        };
        let mut ms = Vec::new();
        for qi in 0..self.frozen.n_queries() {
            let q = self.frozen.query(qi).to_vec();
            let t = Instant::now();
            search_with_report(&config, NS, self.ivf, std::slice::from_ref(&q), &q, self.store, Some(filter), None)
                .await
                .expect("search");
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        ms.sort_by(f64::total_cmp);
        (ms[ms.len() / 2], ms[ms.len() * 95 / 100])
    }
}

/// The eval's key for document row `d`.
pub(super) fn key(d: usize) -> Vec<u8> {
    (d as u64).to_be_bytes().to_vec()
}

/// The document row a key names.
fn row(id: &[u8]) -> usize {
    u64::from_be_bytes(id.try_into().expect("an eval key")) as usize
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}
