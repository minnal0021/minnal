//! Whether reading only the matches' codes (Part 4a) shows in a whole filtered
//! search, with the codes in memory and with them read from disk, for
//! `Filtered-Search-Design.md` → decision 8 (`MINNAL_BENCH_WHOLE_SEARCH=1`).
//!
//! A prototype of 4a stands in for the store a search reads through
//! ([`Prototype`]): its posting scan reads the postings' keys, checks their
//! documents against the predicate as Pass 1 does (`CHECK_BATCH` at a time on
//! the pool) and reads the codes of the matches alone
//! ([`KVStore::read_scanned_values`]). Each predicate of the Part 5
//! measurement that `auto` searches inline is searched by every query three
//! ways, in an order that turns with the query:
//!
//! 1. **production**: through the eval's store, the predicate checked in
//!    Pass 1, as a search runs today;
//! 2. **today, prototype's hop**: through the prototype reading every code,
//!    the predicate checked in Pass 1: the control, which differs from 1 only
//!    in how the scan reaches its thread (`block_in_place` rather than the
//!    blocking pool);
//! 3. **matches only**: through the prototype reading the matches' codes; Pass
//!    1 is given a test that passes everything, since its scan holds only
//!    matches.
//!
//! The probe is fixed at `max_probes`. An adaptive probe sizes its next wave
//! from the entries a scan returned, which the prototype changes (a built 4a
//! would count the keys it read); with a fixed probe the three ways read the
//! same postings, and their results are compared.
//!
//! On a real disk (`TMPDIR=/var/tmp`, Linux) each search is also timed cold:
//! just before it, the sparse namespace's value-log files are dropped from the
//! page cache (`posix_fadvise(POSIX_FADV_DONTNEED)`), so its codes come from
//! the disk while its keys, the dense codes and everything else stay cached.
//! On tmpfs the page cache is the file, so the cold rows are left out.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use super::inline_cost::InlineCost;
use super::posting_matches::check_keys;
use super::{FIRST_PASS, NS};
use crate::KVError;
use crate::db::indexing::row_filter::RowFilter;
use crate::kv_store::KVStore;
use crate::semantic_search::cluster::ProbeSettings;
use crate::semantic_search::index::vector_index::{ClusterEntries, DocChunkEntries, SparseScan, VectorKvStore};
use crate::semantic_search::service::{FilterPath, FilterPlanInput, SearchOutcome, SemanticSearchConfig, filter_plan, search_filtered_with_report};
use crate::semantic_search::vector_kv::{DbVectorStore, sparse_vectors_ns};

/// `max_probes` measured.
const PROBES: [usize; 2] = [64, 256];
/// Ways a search is run: production, today through the prototype's hop, and
/// matches only.
const WAYS: usize = 3;

/// The eval's store with its posting scan replaced: every code, or (with a
/// `filter`) only the codes of the keys whose documents pass it.
struct Prototype<'a> {
    store: &'a DbVectorStore,
    sparse: &'a KVStore,
    filter: Option<&'a RowFilter>,
}

impl VectorKvStore for Prototype<'_> {
    async fn scan_sparse_cluster(&self, cluster_id: u32) -> Result<ClusterEntries, KVError> {
        self.store.scan_sparse_cluster(cluster_id).await
    }

    async fn get_dense_entry(&self, doc_id_bytes: &[u8]) -> Result<Option<Vec<u8>>, KVError> {
        self.store.get_dense_entry(doc_id_bytes).await
    }

    async fn get_dense_entries_batch(&self, doc_ids: &[Vec<u8>]) -> Result<Vec<Option<Vec<u8>>>, KVError> {
        self.store.get_dense_entries_batch(doc_ids).await
    }

    async fn get_doc_chunks_batch(&self, doc_ids: &[Vec<u8>]) -> Result<Vec<DocChunkEntries>, KVError> {
        self.store.get_doc_chunks_batch(doc_ids).await
    }

    async fn scan_sparse_clusters_batch(&self, cluster_ids: &[u32]) -> Result<SparseScan, KVError> {
        tokio::task::block_in_place(|| {
            let Some(filter) = self.filter else {
                return Ok(SparseScan::new(self.sparse.scan_prefixes_batch(cluster_ids)?));
            };
            let set: HashSet<u32> = cluster_ids.iter().copied().collect();
            let keys = self.sparse.lsm.scan_prefixes(&set)?;
            let (pass, _) = check_keys(filter, &keys);
            Ok(SparseScan::new(self.sparse.read_scanned_values(keys, |i| pass[i])?))
        })
    }
}

/// One predicate's times at one `max_probes` and temperature, ms per search,
/// per way.
#[derive(Default)]
struct Times {
    ms: [Vec<f64>; WAYS],
    /// Searches whose results differed from production's.
    differ: usize,
}

impl InlineCost<'_> {
    /// Run the measurement on the database at `db_path` and return its
    /// report.
    pub(super) async fn whole_search(&self, db_path: &Path) -> String {
        let live: Vec<usize> = (0..self.deleted.len()).filter(|&d| !self.deleted[d]).collect();
        let ns = self.matches_namespace(&live).await;
        let coordinator = self.db.coordinator_for_test();
        let sparse = coordinator.get_store_by_name(&sparse_vectors_ns(NS)).expect("sparse store");
        let value_logs = crate::layout::namespace_value_log_dir(&crate::layout::namespace_data_dir(db_path, &sparse_vectors_ns(NS)));
        let cold = can_evict(&value_logs);

        let mut md = String::new();
        let _ = writeln!(
            md,
            "# A whole filtered search, reading every code or the matches' codes only\n\n{} documents, {} \
             postings, fixed probe, first_pass_top_k {FIRST_PASS}; row-map check. Times are ms per search, from \
             the call to its results, over {} queries. Cold: the sparse namespace's value log dropped from the \
             page cache before each search{}.\n",
            live.len(),
            self.ivf.postings(),
            self.frozen.n_queries(),
            if cold {
                ""
            } else {
                " (not run: the database is on tmpfs or not on Linux)"
            }
        );
        let _ = writeln!(
            md,
            "| predicate | matches | max_probes | cache | production mean | today mean | today p50 / p90 | \
             matches only mean | matches only p50 / p90 | saved | results differ |"
        );
        let _ = writeln!(md, "|---|--:|--:|---|--:|--:|--:|--:|--:|--:|--:|");
        for p in self.predicates() {
            let (filter, outcome) = coordinator.query_filter(ns, &p.query).expect("predicate");
            let matches = outcome.total;
            for n in PROBES {
                let path = filter_plan::plan(&FilterPlanInput {
                    matches,
                    target: FIRST_PASS,
                    total_entries: self.ivf.total_entries(),
                    postings: self.ivf.postings(),
                    max_probes: n,
                    adaptive: true,
                    reads_chunks: self.config.ranks_by_chunks(),
                });
                if path == FilterPath::Exact {
                    continue;
                }
                for evict in [false, true] {
                    if evict && !cold {
                        continue;
                    }
                    let t = self.time_ways(&sparse, &filter, matches, n, evict.then_some(value_logs.as_path())).await;
                    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
                    let (today, only) = (mean(&t.ms[1]), mean(&t.ms[2]));
                    let _ = writeln!(
                        md,
                        "| {} | {matches} | {n} | {} | {:.2} | {today:.2} | {:.2} / {:.2} | {only:.2} | {:.2} / {:.2} | \
                         {:.2} ({:.0}%) | {} |",
                        p.title,
                        if evict { "cold" } else { "warm" },
                        mean(&t.ms[0]),
                        quantile(&t.ms[1], 0.5),
                        quantile(&t.ms[1], 0.9),
                        quantile(&t.ms[2], 0.5),
                        quantile(&t.ms[2], 0.9),
                        today - only,
                        100.0 * (today - only) / today,
                        t.differ,
                    );
                    eprintln!("  whole search: {} at {n}, {} done", p.title, if evict { "cold" } else { "warm" });
                }
            }
        }
        md
    }

    /// Every query's search of `filter` at a fixed probe of `n`, the three
    /// ways; with `evict`, that value-log directory is dropped from the page
    /// cache before each.
    async fn time_ways(&self, sparse: &KVStore, filter: &RowFilter, matches: usize, n: usize, evict: Option<&Path>) -> Times {
        let config = SemanticSearchConfig {
            probe: ProbeSettings::fixed(n),
            first_pass_sparse_search_top_k: FIRST_PASS,
            ..self.config.clone()
        };
        let today = Prototype {
            store: self.store,
            sparse,
            filter: None,
        };
        let matches_only = Prototype {
            store: self.store,
            sparse,
            filter: Some(filter),
        };
        let pass_all = |_: &[u8]| true;
        let mut t = Times::default();
        for qi in 0..self.frozen.n_queries() {
            let q = self.frozen.query(qi).to_vec();
            let qs = std::slice::from_ref(&q);
            let mut results: [Vec<Vec<u8>>; WAYS] = Default::default();
            for way in (0..WAYS).map(|j| (qi + j) % WAYS) {
                if let Some(dir) = evict {
                    evict_dir(dir);
                }
                let start = Instant::now();
                let out = match way {
                    0 => search_filtered_with_report(&config, NS, self.ivf, qs, &q, self.store, filter, matches, None).await,
                    1 => search_filtered_with_report(&config, NS, self.ivf, qs, &q, &today, filter, matches, None).await,
                    _ => search_filtered_with_report(&config, NS, self.ivf, qs, &q, &matches_only, pass_all, matches, None).await,
                };
                t.ms[way].push(start.elapsed().as_secs_f64() * 1e3);
                let out: SearchOutcome = out.expect("search");
                assert!(!out.switched_to_exact, "a fixed probe never hands over");
                assert_eq!(out.probe.postings_read, n.min(self.ivf.postings()), "way {way} reads the fixed probe");
                let mut ids: Vec<Vec<u8>> = out.results.into_iter().map(|r| r.document_id).collect();
                ids.sort_unstable();
                results[way] = ids;
            }
            if results[1] != results[0] || results[2] != results[0] {
                t.differ += 1;
            }
        }
        t
    }
}

/// The `q` quantile of `v`, nearest rank.
fn quantile(v: &[f64], q: f64) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v.get(((v.len() as f64 * q).ceil() as usize).saturating_sub(1)).copied().unwrap_or(0.0)
}

/// Whether files under `dir` can be dropped from the page cache: Linux, and
/// not tmpfs (where the page cache is the file).
#[cfg(target_os = "linux")]
fn can_evict(dir: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    const TMPFS_MAGIC: libc::c_long = 0x0102_1994;
    let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).expect("path");
    let mut fs: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: `path` is a valid C string and `fs` a valid out-parameter.
    let ok = unsafe { libc::statfs(path.as_ptr(), &mut fs) } == 0;
    ok && fs.f_type as libc::c_long != TMPFS_MAGIC
}

#[cfg(not(target_os = "linux"))]
fn can_evict(_dir: &Path) -> bool {
    false
}

/// Drop every file under `dir` from the page cache: write back its dirty
/// pages, then advise the kernel the rest are not needed.
#[cfg(target_os = "linux")]
fn evict_dir(dir: &Path) {
    use std::os::fd::AsRawFd;
    for entry in std::fs::read_dir(dir).expect("value-log directory") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            evict_dir(&path);
            continue;
        }
        let Ok(file) = std::fs::File::open(&path) else {
            continue; // removed meanwhile (a GC pass)
        };
        file.sync_all().expect("write back");
        // SAFETY: the descriptor is open for the call.
        let rc = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        assert_eq!(rc, 0, "posix_fadvise");
    }
}

#[cfg(not(target_os = "linux"))]
fn evict_dir(_dir: &Path) {}
