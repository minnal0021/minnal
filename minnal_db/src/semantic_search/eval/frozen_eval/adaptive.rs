//! Fixed against adaptive probes, and the ways a predicate is applied, on the
//! frozen eval's index (`Filtered-Search-Design.md` → Parts 2 and 3), run when
//! `MINNAL_BENCH_ADAPTIVE=1`.
//!
//! Every setting runs on the same index, so the comparison needs no other run.
//! Two families:
//!
//! - **Unfiltered**, at several `max_probes`, fixed and adaptive: an adaptive
//!   search reads past them only when their postings hold fewer than
//!   `first_pass_top_k` entries.
//! - **Filtered**, by two kinds of predicate, each matching more documents
//!   than `first_pass_top_k` (fewer always take the exact path). *Spread*
//!   predicates keep every `k`-th document by row, unrelated to topic, so the
//!   matches are spread over every posting, as the planner's estimate
//!   assumes. *Topic* predicates keep one or two of [`TOPICS`] topics (each
//!   document's topic is the nearest of that many evenly spaced documents'
//!   whole-document embeddings), so the matches sit together in a few regions
//!   of the index, and a query about another topic finds them far sparser
//!   near it than the estimate assumes: the case the hand-over is for. Relevance is judged against the
//!   matching relevant documents only, and queries with none are skipped.
//!   Rows: the exact path (`search_exact`, what no index can beat); the inline
//!   path, fixed and adaptive; and `auto`, which takes the steps the doc
//!   store's filtered search takes: the planner's path, the inline search
//!   with its hand-over, and the exact path after a hand-over.
//!
//! Results go to `{stem}.adaptive.md` beside the eval's own.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::time::Instant;

use super::super::beir::{ndcg_at, score};
use super::super::exact::dot;
use super::{FIRST_PASS, NDCG_CUTOFFS, NS};
use crate::semantic_search::NamespaceIvf;
use crate::semantic_search::cluster::ProbeSettings;
use crate::semantic_search::eval::frozen::Frozen;
use crate::semantic_search::service::{
    FilterPath, FilterPlanInput, SemanticSearchConfig, filter_plan, search_exact, search_filtered_with_report, search_with_report,
};
use crate::semantic_search::vector_kv::DbVectorStore;

/// The adaptive probe's ceiling, the production default.
const CEILING: usize = crate::defaults::semantic_search::search_defaults::PROBE_CEILING as usize;
/// `max_probes` swept without a predicate.
const UNFILTERED_PROBES: [usize; 6] = [4, 8, 16, 32, 64, 256];
/// `max_probes` swept with a predicate.
const FILTERED_PROBES: [usize; 3] = [16, 64, 256];
/// A spread predicate keeps every `k`-th document, for each `k` here.
const KEEP_EVERY: [usize; 5] = [2, 5, 10, 20, 40];
/// Topics documents are assigned to for the topic predicates.
const TOPICS: usize = 40;
/// Topic predicates: the topics each keeps, by rank in size from the largest.
pub(super) const TOPIC_SETS: [&[usize]; 3] = [&[0, 1], &[0], &[2]];

/// A predicate over the eval's documents: which rows it keeps.
struct Predicate {
    title: String,
    keeps: Vec<bool>,
    /// A topic predicate (else a spread one).
    topic: bool,
}

impl Predicate {
    /// The rows it keeps, in order.
    fn matches(&self) -> Vec<usize> {
        (0..self.keeps.len()).filter(|&d| self.keeps[d]).collect()
    }

    /// The test on a document id (the row, big-endian).
    fn test(&self) -> impl Fn(&[u8]) -> bool + Sync + '_ {
        |id: &[u8]| {
            self.keeps
                .get(u64::from_be_bytes(id.try_into().unwrap()) as usize)
                .copied()
                .unwrap_or(false)
        }
    }
}

/// What the sweep reads: the eval's index and judgements.
pub(super) struct Sweep<'a> {
    pub config: &'a SemanticSearchConfig,
    pub ivf: &'a NamespaceIvf,
    pub store: &'a DbVectorStore,
    pub frozen: &'a Frozen,
    pub qrels: &'a HashMap<String, HashMap<String, u32>>,
    pub deleted: &'a [bool],
}

/// One setting's means over the judged queries.
#[derive(Default)]
struct Row {
    name: String,
    queries: usize,
    ndcg: [f64; NDCG_CUTOFFS.len()],
    recall100: f64,
    postings: f64,
    entries: f64,
    candidates: f64,
    complete: f64,
    p50_ms: f64,
    p95_ms: f64,
    /// Queries that took the exact path, the inline path, and the inline
    /// path handed over to the exact one.
    paths: [usize; 3],
    /// Whether nDCG and recall mean anything (not for every-query rows).
    judged: bool,
}

impl Sweep<'_> {
    /// Run every setting and return the report.
    pub(super) async fn run(&self) -> String {
        let mut md = String::new();
        let docs = self.deleted.iter().filter(|d| !**d).count();
        let _ = writeln!(
            md,
            "# Probe strategies and filter paths\n\n{docs} documents, {} postings, first_pass_top_k {FIRST_PASS}, ceiling {CEILING}. \
             nDCG at @10 / @20 / @30 / @40 / @50 / @100.\n",
            self.ivf.postings()
        );
        let _ = writeln!(md, "## Without a predicate\n");
        let mut rows = Vec::new();
        let rels = self.rels(None);
        for n in UNFILTERED_PROBES.into_iter().filter(|&n| n <= self.ivf.postings()) {
            for adaptive in [false, true] {
                rows.push(self.indexed(n, adaptive, None, &rels).await);
            }
        }
        table(&mut md, &rows);
        for p in self.predicates() {
            let matches = p.matches();
            if matches.len() <= FIRST_PASS {
                continue;
            }
            let _ = writeln!(md, "\n## {} ({} matches)\n", p.title, matches.len());
            let rels = self.rels(Some(&p));
            let mut rows = vec![self.exact(&matches, &rels).await];
            for n in FILTERED_PROBES.into_iter().filter(|&n| n <= self.ivf.postings()) {
                for adaptive in [false, true] {
                    rows.push(self.indexed(n, adaptive, Some(&p), &rels).await);
                }
                rows.push(self.auto(n, &p, &matches, &rels).await);
            }
            table(&mut md, &rows);
            if p.topic {
                // The judged queries are those with a relevant match: queries
                // about the predicate's topics, whose matches sit near them.
                // Every query, on any topic, shows the hand-over; it can be
                // timed but not judged.
                let _ = writeln!(md, "\nEvery query, on any topic (latency and paths only):\n");
                let every = vec![HashMap::from([(String::new(), 0)]); self.frozen.n_queries()];
                let mut rows = vec![self.exact(&matches, &every).await];
                for n in FILTERED_PROBES.into_iter().filter(|&n| n <= self.ivf.postings()) {
                    rows.push(self.indexed(n, true, Some(&p), &every).await);
                    rows.push(self.auto(n, &p, &matches, &every).await);
                }
                rows.iter_mut().for_each(|r| r.judged = false);
                table(&mut md, &rows);
            }
        }
        md
    }

    /// The spread predicates, then the topic predicates.
    fn predicates(&self) -> Vec<Predicate> {
        let live = |d: usize| !self.deleted[d];
        let mut out: Vec<Predicate> = KEEP_EVERY
            .into_iter()
            .map(|k| Predicate {
                title: format!("Spread: every {k}th document"),
                topic: false,
                keeps: (0..self.deleted.len()).map(|d| d % k == 0 && live(d)).collect(),
            })
            .collect();
        let n = self.deleted.len();
        let (topic, by_size) = topics(self.frozen, self.deleted);
        for set in TOPIC_SETS {
            let chosen: Vec<usize> = set.iter().filter_map(|&r| by_size.get(r).copied()).collect();
            out.push(Predicate {
                title: format!("Topic: {} of {} topics, by size rank {:?}", chosen.len(), by_size.len(), set),
                keeps: (0..n).map(|d| live(d) && chosen.contains(&topic[d])).collect(),
                topic: true,
            });
        }
        out
    }

    /// Each query's judged relevant documents, kept to the matches of
    /// `predicate`.
    fn rels(&self, predicate: Option<&Predicate>) -> Vec<HashMap<String, u32>> {
        let row: HashMap<&str, usize> = self.frozen.manifest.doc_ids.iter().enumerate().map(|(i, d)| (d.as_str(), i)).collect();
        (0..self.frozen.n_queries())
            .map(|qi| {
                self.qrels[&self.frozen.manifest.query_ids[qi]]
                    .iter()
                    .filter(|(doc, _)| match (predicate, row.get(doc.as_str())) {
                        (None, _) => true,
                        (Some(p), Some(&r)) => p.keeps[r],
                        (Some(_), None) => false,
                    })
                    .map(|(d, &g)| (d.clone(), g))
                    .collect()
            })
            .collect()
    }

    /// Fold one query's ranking into `row`.
    fn judge(&self, row: &mut Row, ranked: &[u32], rels: &HashMap<String, u32>) {
        let ids: Vec<&str> = ranked.iter().map(|&d| self.frozen.manifest.doc_ids[d as usize].as_str()).collect();
        for (i, &k) in NDCG_CUTOFFS.iter().enumerate() {
            row.ndcg[i] += ndcg_at(&ids, rels, k);
        }
        row.recall100 += score(&ids, rels).recall;
        row.queries += 1;
    }

    /// The indexed search at `max_probes` = `n`, fixed or adaptive, with or
    /// without a predicate.
    async fn indexed(&self, n: usize, adaptive: bool, predicate: Option<&Predicate>, rels: &[HashMap<String, u32>]) -> Row {
        let config = SemanticSearchConfig {
            probe: if adaptive {
                ProbeSettings::adaptive(n, CEILING)
            } else {
                ProbeSettings::fixed(n)
            },
            first_pass_sparse_search_top_k: FIRST_PASS,
            ..self.config.clone()
        };
        let filter = predicate.map(Predicate::test);
        let mut row = Row {
            name: format!("{} {n}", if adaptive { "adaptive" } else { "fixed" }),
            judged: true,
            ..Row::default()
        };
        let mut latencies = Vec::new();
        for qi in 0..self.frozen.n_queries() {
            let rels = &rels[qi];
            if rels.is_empty() {
                continue;
            }
            let q = self.frozen.query(qi).to_vec();
            let t = Instant::now();
            let out = search_with_report(
                &config,
                NS,
                self.ivf,
                std::slice::from_ref(&q),
                &q,
                self.store,
                filter.as_ref(),
                Some(FIRST_PASS),
            )
            .await
            .expect("search");
            latencies.push(t.elapsed().as_secs_f64() * 1e3);
            let ranked: Vec<u32> = out
                .results
                .iter()
                .map(|r| u64::from_be_bytes(r.document_id[..].try_into().unwrap()) as u32)
                .collect();
            self.judge(&mut row, &ranked, rels);
            row.postings += out.probe.postings_read as f64;
            row.entries += out.probe.entries_read as f64;
            row.candidates += out.probe.candidates as f64;
            row.complete += f64::from(u8::from(out.probe.complete));
            row.paths[1] += 1;
        }
        finish(&mut row, latencies);
        eprintln!(
            "  {:>14} filter {:?}: nDCG@10 {:.4}  postings {:.1}",
            row.name,
            predicate.map(|p| p.title.as_str()),
            row.ndcg[0],
            row.postings
        );
        row
    }

    /// The doc store's `auto` strategy at `max_probes` = `n`, adaptive, for
    /// `predicate`: the planner's path, then the inline search that may hand
    /// over to the exact path.
    async fn auto(&self, n: usize, predicate: &Predicate, matches: &[usize], rels: &[HashMap<String, u32>]) -> Row {
        let config = SemanticSearchConfig {
            probe: ProbeSettings::adaptive(n, CEILING),
            first_pass_sparse_search_top_k: FIRST_PASS,
            ..self.config.clone()
        };
        let path = filter_plan::plan(&FilterPlanInput {
            matches: matches.len(),
            target: FIRST_PASS,
            total_entries: self.ivf.total_entries(),
            postings: self.ivf.postings(),
            max_probes: n,
            adaptive: true,
            reads_chunks: self.config.ranks_by_chunks(),
        });
        let keys: Vec<Vec<u8>> = matches.iter().map(|&d| (d as u64).to_be_bytes().to_vec()).collect();
        let test = predicate.test();
        let mut row = Row {
            name: format!("auto {n}"),
            judged: true,
            ..Row::default()
        };
        let mut latencies = Vec::new();
        for qi in 0..self.frozen.n_queries() {
            let rels = &rels[qi];
            if rels.is_empty() {
                continue;
            }
            let q = self.frozen.query(qi).to_vec();
            let t = Instant::now();
            let mut taken = path;
            let mut results = None;
            if path == FilterPath::Inline {
                let out = search_filtered_with_report(
                    &config,
                    NS,
                    self.ivf,
                    std::slice::from_ref(&q),
                    &q,
                    self.store,
                    &test,
                    matches.len(),
                    Some(FIRST_PASS),
                )
                .await
                .expect("search");
                row.postings += out.probe.postings_read as f64;
                row.entries += out.probe.entries_read as f64;
                row.candidates += out.probe.candidates as f64;
                if out.switched_to_exact {
                    taken = FilterPath::InlineThenExact;
                } else {
                    row.complete += f64::from(u8::from(out.probe.complete));
                    results = Some(out.results);
                }
            }
            let results = match results {
                Some(r) => r,
                None => {
                    row.complete += 1.0;
                    search_exact(&config, NS, self.ivf, &q, self.store, keys.clone(), Some(FIRST_PASS))
                        .await
                        .expect("exact")
                }
            };
            latencies.push(t.elapsed().as_secs_f64() * 1e3);
            row.paths[match taken {
                FilterPath::Exact => 0,
                FilterPath::Inline => 1,
                FilterPath::InlineThenExact => 2,
            }] += 1;
            let ranked: Vec<u32> = results
                .iter()
                .map(|r| u64::from_be_bytes(r.document_id[..].try_into().unwrap()) as u32)
                .collect();
            self.judge(&mut row, &ranked, rels);
        }
        finish(&mut row, latencies);
        eprintln!(
            "  {:>14} {}: nDCG@10 {:.4}  paths {:?}  p50 {:.1} ms",
            row.name, predicate.title, row.ndcg[0], row.paths, row.p50_ms
        );
        row
    }

    /// Every match scored by its whole-document code: the exact path.
    async fn exact(&self, matches: &[usize], rels: &[HashMap<String, u32>]) -> Row {
        let keys: Vec<Vec<u8>> = matches.iter().map(|&d| (d as u64).to_be_bytes().to_vec()).collect();
        let mut row = Row {
            name: "exact".to_owned(),
            judged: true,
            ..Row::default()
        };
        let mut latencies = Vec::new();
        for qi in 0..self.frozen.n_queries() {
            let rels = &rels[qi];
            if rels.is_empty() {
                continue;
            }
            let q = self.frozen.query(qi).to_vec();
            let t = Instant::now();
            let results = search_exact(self.config, NS, self.ivf, &q, self.store, keys.clone(), Some(FIRST_PASS))
                .await
                .expect("exact");
            latencies.push(t.elapsed().as_secs_f64() * 1e3);
            let ranked: Vec<u32> = results
                .iter()
                .map(|r| u64::from_be_bytes(r.document_id[..].try_into().unwrap()) as u32)
                .collect();
            self.judge(&mut row, &ranked, rels);
            row.candidates += matches.len() as f64;
            row.complete += 1.0;
            row.paths[0] += 1;
        }
        finish(&mut row, latencies);
        eprintln!("  {:>14}: nDCG@10 {:.4}", row.name, row.ndcg[0]);
        row
    }
}

/// Turn `row`'s sums into means and take the median latency.
/// Each document's topic: the nearest of [`TOPICS`] evenly spaced live
/// documents' whole-document embeddings. Returns every document's topic and the
/// topics from the largest to the smallest.
pub(super) fn topics(frozen: &Frozen, deleted: &[bool]) -> (Vec<usize>, Vec<usize>) {
    let n = deleted.len();
    let centres: Vec<usize> = (0..TOPICS).map(|t| t * n / TOPICS).filter(|&d| !deleted[d]).collect();
    let topic: Vec<usize> = (0..n)
        .map(|d| {
            let v = frozen.dense(d);
            (0..centres.len())
                .max_by(|&a, &b| dot(v, frozen.dense(centres[a])).total_cmp(&dot(v, frozen.dense(centres[b]))))
                .unwrap_or(0)
        })
        .collect();
    let mut by_size: Vec<(usize, usize)> = (0..centres.len()).map(|t| (topic.iter().filter(|&&x| x == t).count(), t)).collect();
    by_size.sort_by(|a, b| b.cmp(a));
    (topic, by_size.into_iter().map(|(_, t)| t).collect())
}

fn finish(row: &mut Row, mut latencies: Vec<f64>) {
    let n = row.queries.max(1) as f64;
    row.ndcg.iter_mut().for_each(|v| *v /= n);
    row.recall100 /= n;
    row.postings /= n;
    row.entries /= n;
    row.candidates /= n;
    row.complete /= n;
    latencies.sort_by(f64::total_cmp);
    row.p50_ms = latencies.get(latencies.len() / 2).copied().unwrap_or(0.0);
    row.p95_ms = latencies.get(latencies.len() * 95 / 100).copied().unwrap_or(0.0);
}

fn table(md: &mut String, rows: &[Row]) {
    let _ = writeln!(
        md,
        "| setting | queries | nDCG @10 / @20 / @30 / @40 / @50 / @100 | recall@100 | postings read | entries read | Pass-1 candidates | complete | exact / inline / handed over | p50 ms | p95 ms |"
    );
    let _ = writeln!(md, "|---|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|");
    for r in rows {
        let (ndcg, recall) = if r.judged {
            let ndcg: Vec<String> = r.ndcg.iter().map(|v| format!("{v:.4}")).collect();
            (ndcg.join(" / "), format!("{:.4}", r.recall100))
        } else {
            ("—".to_owned(), "—".to_owned())
        };
        let _ = writeln!(
            md,
            "| {} | {} | {} | {} | {:.1} | {:.0} | {:.0} | {:.0}% | {} / {} / {} | {:.1} | {:.1} |",
            r.name,
            r.queries,
            ndcg,
            recall,
            r.postings,
            r.entries,
            r.candidates,
            r.complete * 100.0,
            r.paths[0],
            r.paths[1],
            r.paths[2],
            r.p50_ms,
            r.p95_ms
        );
    }
}
