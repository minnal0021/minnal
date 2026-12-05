//! How long a write waits for the row map while filtered searches read it, for
//! `Filtered-Search-Design.md` → Part 4b (`MINNAL_BENCH_ROW_MAP_WAIT=1`).
//!
//! In a store whose row ids come from a row map (`str`, `uuid` and `u128`
//! keys), every put resolves its key's row id under the map's write lock
//! (`KVStore::resolve_row_id_alloc`), new key or not, and a filtered search's
//! Pass 1 holds the map's read lock for each batch of entries it checks. The
//! measurement runs both at once on the eval's index:
//!
//! - **Writers**: [`WRITERS`] threads, each resolving the row id of an
//!   existing document (an update) and then pausing [`PAUSE`]. Each resolve
//!   is timed whole: the wait for the lock plus one in-memory lookup.
//! - **Searches**: 1, 4 or 16 threads, each running fixed-probe searches at
//!   [`PROBES`] postings back to back with the 60% row-map predicate. The
//!   filter is wrapped to time each hold of the read lock; it can also split
//!   Pass 1's batches of `CHECK_BATCH` entries into smaller holds
//!   ([`BATCHES`]).
//!
//! Each search count is run with the writers on the same store, with the
//! writers on another store whose row map no search reads (the wait a busy
//! machine causes by itself, with no lock shared), and with no writers (what
//! the writes cost the searches). A row with no search gives the writers'
//! own wait.

use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::inline_cost::{InlineCost, key};
use crate::db::indexing::row_filter::RowFilter;
use crate::kv_store::KVStore;
use crate::semantic_search::cluster::ProbeSettings;
use crate::semantic_search::service::{CHECK_BATCH, DocFilter, SemanticSearchConfig, search_with_report};

/// The namespace the predicate is built on (apart from the inline-cost one,
/// so both measurements can run in one eval).
const WAIT_NS: &str = "eval_filter_wait";
/// A second namespace with its own row map, which no search reads.
const OTHER_NS: &str = "eval_filter_other";
/// Writer threads.
const WRITERS: usize = 4;
/// Each writer's pause between writes.
const PAUSE: Duration = Duration::from_micros(250);
/// Searches running at once.
const SEARCHES: [usize; 3] = [1, 4, 16];
/// Entries checked under one hold of the read lock: Pass 1's batch, and a
/// smaller one for comparison.
const BATCHES: [usize; 2] = [CHECK_BATCH, 16];
/// Shards the holds are recorded in, by rayon thread, so recording them
/// takes no lock the scoring threads share.
const SHARDS: usize = 64;
/// Postings each search reads.
const PROBES: usize = 256;
/// How long each run lasts.
const RUN: Duration = Duration::from_secs(5);
/// A wait past this counts as held up.
const HELD_UP_NS: u64 = 5_000;

/// Where the writers write.
#[derive(Clone, Copy, PartialEq)]
enum Writers {
    /// The store the searches' predicate reads.
    Same,
    /// A store no search reads.
    Other,
    /// No writers.
    None,
}

impl Writers {
    fn name(self) -> &'static str {
        match self {
            Writers::Same => "same store",
            Writers::Other => "other store",
            Writers::None => "none",
        }
    }
}

/// The row-map filter, checking each of Pass 1's batches in batches of
/// `batch` (one hold of the read lock each) and recording the longest hold
/// per Pass-1 batch in the calling thread's shard.
#[derive(Clone, Copy)]
struct TimedFilter<'a> {
    inner: &'a RowFilter,
    batch: usize,
    holds: &'a [Mutex<Vec<u64>>],
}

impl DocFilter for TimedFilter<'_> {
    fn contains(&self, doc_id: &[u8]) -> bool {
        self.inner.contains(doc_id)
    }

    fn batched(&self) -> bool {
        true
    }

    fn contains_each(&self, doc_ids: &[&[u8]], out: &mut [bool]) {
        let mut longest = 0;
        for (ids, out) in doc_ids.chunks(self.batch).zip(out.chunks_mut(self.batch)) {
            let t = Instant::now();
            self.inner.contains_each(ids, out);
            longest = longest.max(t.elapsed().as_nanos() as u64);
        }
        let shard = rayon::current_thread_index().unwrap_or(0) % self.holds.len();
        self.holds[shard].lock().push(longest);
    }
}

/// One run's settings and measurements, in nanoseconds.
struct Run {
    searches: usize,
    batch: usize,
    writers: Writers,
    writes: Vec<u64>,
    holds: Vec<u64>,
    search_ns: Vec<u64>,
}

impl InlineCost<'_> {
    /// Run the measurement and return its report.
    pub(super) async fn row_map_wait(&self) -> String {
        let live: Vec<usize> = (0..self.deleted.len()).filter(|&d| !self.deleted[d]).collect();
        let (filter_ns, _) = self.filter_namespace(&live, WAIT_NS).await;
        self.filter_namespace(&live, OTHER_NS).await;
        let coordinator = self.db.coordinator_for_test();
        let sixty = coordinator.query_filter(filter_ns, "b < 6").expect("predicate").0;
        let same = coordinator.get_store_by_name(WAIT_NS).expect("filter store");
        let other = coordinator.get_store_by_name(OTHER_NS).expect("other store");
        let keys: Vec<Vec<u8>> = live.iter().map(|&d| key(d)).collect();

        let mut plan = vec![(0, CHECK_BATCH, Writers::Same)];
        for searches in SEARCHES {
            for batch in BATCHES {
                plan.push((searches, batch, Writers::Same));
            }
            plan.push((searches, CHECK_BATCH, Writers::Other));
            plan.push((searches, CHECK_BATCH, Writers::None));
        }
        let mut runs = Vec::new();
        for (searches, batch, writers) in plan {
            let store: &KVStore = if writers == Writers::Other { &other } else { &same };
            let run = self.run_once(searches, batch, writers, store, &sixty, &keys);
            eprintln!("  row map wait: {searches} searches, batch {batch}, writers {} done", writers.name());
            runs.push(run);
        }
        report(&runs, live.len())
    }

    /// One run: `searches` search threads and the writers, for [`RUN`].
    fn run_once(&self, searches: usize, batch: usize, writers: Writers, store: &KVStore, filter: &RowFilter, keys: &[Vec<u8>]) -> Run {
        let config = SemanticSearchConfig {
            probe: ProbeSettings::fixed(PROBES),
            ..self.config.clone()
        };
        let handle = tokio::runtime::Handle::current();
        let holds: Vec<Mutex<Vec<u64>>> = (0..SHARDS).map(|_| Mutex::new(Vec::new())).collect();
        let filter = TimedFilter {
            inner: filter,
            batch,
            holds: &holds,
        };
        let stop = Instant::now() + RUN;
        let (writes, search_ns) = tokio::task::block_in_place(|| {
            std::thread::scope(|s| {
                let searchers: Vec<_> = (0..searches)
                    .map(|t| {
                        let (config, handle) = (&config, &handle);
                        s.spawn(move || {
                            let mut ns = Vec::new();
                            let mut qi = t * 41;
                            while Instant::now() < stop {
                                let q = self.frozen.query(qi % self.frozen.n_queries()).to_vec();
                                let t0 = Instant::now();
                                let search =
                                    search_with_report(config, super::NS, self.ivf, std::slice::from_ref(&q), &q, self.store, Some(filter), None);
                                handle.block_on(search).expect("search");
                                ns.push(t0.elapsed().as_nanos() as u64);
                                qi += 1;
                            }
                            ns
                        })
                    })
                    .collect();
                let writers: Vec<_> = (0..if writers == Writers::None { 0 } else { WRITERS })
                    .map(|w| {
                        s.spawn(move || {
                            let mut ns = Vec::new();
                            // A fixed stride through the keys, apart per writer.
                            let mut i = w * keys.len() / WRITERS;
                            while Instant::now() < stop {
                                let t0 = Instant::now();
                                std::hint::black_box(store.resolve_row_id_alloc(&keys[i % keys.len()]));
                                ns.push(t0.elapsed().as_nanos() as u64);
                                i += 7_919;
                                std::thread::sleep(PAUSE);
                            }
                            ns
                        })
                    })
                    .collect();
                let writes: Vec<u64> = writers.into_iter().flat_map(|h| h.join().expect("writer")).collect();
                let search_ns: Vec<u64> = searchers.into_iter().flat_map(|h| h.join().expect("searcher")).collect();
                (writes, search_ns)
            })
        });
        Run {
            searches,
            batch,
            writers,
            writes,
            holds: holds.into_iter().flat_map(Mutex::into_inner).collect(),
            search_ns,
        }
    }
}

fn report(runs: &[Run], docs: usize) -> String {
    use std::fmt::Write as _;
    let us = |ns: u64| ns as f64 / 1e3;
    let ms = |ns: u64| ns as f64 / 1e6;
    let mut md = String::new();
    let _ = writeln!(
        md,
        "# How long a write waits for the row map\n\n{docs} documents; {WRITERS} writer threads, each pausing \
         {} µs between writes; searches read {PROBES} postings with the 60% row-map predicate, checked in \
         batches of the given size (one read-lock hold each). {} s per row.\n",
        PAUSE.as_micros(),
        RUN.as_secs()
    );
    let _ = writeln!(md, "A write's resolve (wait for the write lock + one lookup), µs:\n");
    let _ = writeln!(
        md,
        "| searches | batch | writers | writes/s | p50 | p90 | p99 | p99.9 | max | writes over {} µs |",
        HELD_UP_NS / 1_000
    );
    let _ = writeln!(md, "|--:|--:|---|--:|--:|--:|--:|--:|--:|--:|");
    for r in runs.iter().filter(|r| r.writers != Writers::None) {
        let mut w = r.writes.clone();
        w.sort_unstable();
        let over = w.iter().filter(|&&ns| ns > HELD_UP_NS).count();
        let _ = writeln!(
            md,
            "| {} | {} | {} | {:.0} | {:.2} | {:.2} | {:.1} | {:.1} | {:.1} | {:.2}% |",
            r.searches,
            r.batch,
            r.writers.name(),
            w.len() as f64 / RUN.as_secs_f64(),
            us(pct(&w, 0.50)),
            us(pct(&w, 0.90)),
            us(pct(&w, 0.99)),
            us(pct(&w, 0.999)),
            us(*w.last().unwrap_or(&0)),
            100.0 * over as f64 / w.len().max(1) as f64
        );
    }
    let _ = writeln!(
        md,
        "\nThe searches: searches a second, latency in ms, and the longest read-lock hold in each of Pass 1's batches, µs:\n"
    );
    let _ = writeln!(
        md,
        "| searches | batch | writers | searches/s | p50 ms | p95 ms | hold p50 | p99 | p99.9 | max |"
    );
    let _ = writeln!(md, "|--:|--:|---|--:|--:|--:|--:|--:|--:|--:|");
    for r in runs.iter().filter(|r| r.searches > 0) {
        let mut h = r.holds.clone();
        h.sort_unstable();
        let mut s = r.search_ns.clone();
        s.sort_unstable();
        let _ = writeln!(
            md,
            "| {} | {} | {} | {:.0} | {:.2} | {:.2} | {:.1} | {:.1} | {:.1} | {:.1} |",
            r.searches,
            r.batch,
            r.writers.name(),
            s.len() as f64 / RUN.as_secs_f64(),
            ms(pct(&s, 0.50)),
            ms(pct(&s, 0.95)),
            us(pct(&h, 0.50)),
            us(pct(&h, 0.99)),
            us(pct(&h, 0.999)),
            us(*h.last().unwrap_or(&0))
        );
    }
    md
}

/// The `p` quantile of sorted `v` (0 when empty).
fn pct(v: &[u64], p: f64) -> u64 {
    if v.is_empty() {
        return 0;
    }
    v[((v.len() as f64 * p) as usize).min(v.len() - 1)]
}
