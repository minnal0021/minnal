//! Fixed against adaptive probes on the frozen eval's index
//! (`Filtered-Search-Design.md` → Part 2), run when `MINNAL_BENCH_ADAPTIVE=1`.
//!
//! Every setting is run twice on the same index, once with each strategy, so
//! the comparison needs no other run. Two families:
//!
//! - **Unfiltered**, at several `max_probes`: an adaptive search reads past
//!   them only when their postings hold fewer than `first_pass_top_k` entries.
//! - **Filtered**, by a predicate keeping every `k`-th document (by row, so
//!   unrelated to topic: the case where matches are spread over every
//!   posting), with `k` chosen so the matches outnumber `first_pass_top_k`
//!   (fewer would take the exact path). Relevance is judged against the
//!   matching relevant documents only, and queries with none are skipped. The
//!   exact row scores every match (`search_exact`): what no index can beat.
//!
//! Results go to `{stem}.adaptive.md` beside the eval's own.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::time::Instant;

use super::super::beir::{ndcg_at, score};
use super::{FIRST_PASS, NDCG_CUTOFFS, NS};
use crate::semantic_search::NamespaceIvf;
use crate::semantic_search::cluster::ProbeSettings;
use crate::semantic_search::eval::frozen::Frozen;
use crate::semantic_search::service::{SemanticSearchConfig, search_exact, search_with_report};
use crate::semantic_search::vector_kv::DbVectorStore;

/// The adaptive probe's ceiling, the production default.
const CEILING: usize = crate::defaults::semantic_search::search_defaults::PROBE_CEILING as usize;
/// `max_probes` swept without a predicate.
const UNFILTERED_PROBES: [usize; 6] = [4, 8, 16, 32, 64, 256];
/// `max_probes` swept with a predicate.
const FILTERED_PROBES: [usize; 3] = [16, 64, 256];
/// A predicate keeps every `k`-th document, for each `k` here.
const KEEP_EVERY: [usize; 3] = [2, 10, 40];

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
}

impl Sweep<'_> {
    /// Run every setting and return the report.
    pub(super) async fn run(&self) -> String {
        let mut md = String::new();
        let docs = self.deleted.iter().filter(|d| !**d).count();
        let _ = writeln!(
            md,
            "# Fixed against adaptive probes\n\n{docs} documents, {} postings, first_pass_top_k {FIRST_PASS}, ceiling {CEILING}. \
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
        for k in KEEP_EVERY {
            let matches: Vec<usize> = (0..self.deleted.len()).filter(|&d| d % k == 0 && !self.deleted[d]).collect();
            if matches.len() <= FIRST_PASS {
                continue;
            }
            let _ = writeln!(md, "\n## A predicate keeping every {k}th document ({} matches)\n", matches.len());
            let rels = self.rels(Some(k));
            let mut rows = vec![self.exact(&matches, &rels).await];
            for n in FILTERED_PROBES.into_iter().filter(|&n| n <= self.ivf.postings()) {
                for adaptive in [false, true] {
                    rows.push(self.indexed(n, adaptive, Some(k), &rels).await);
                }
            }
            table(&mut md, &rows);
        }
        md
    }

    /// Each query's judged relevant documents, kept to the matches of a
    /// predicate keeping every `k`-th row.
    fn rels(&self, keep_every: Option<usize>) -> Vec<HashMap<String, u32>> {
        let row: HashMap<&str, usize> = self.frozen.manifest.doc_ids.iter().enumerate().map(|(i, d)| (d.as_str(), i)).collect();
        (0..self.frozen.n_queries())
            .map(|qi| {
                self.qrels[&self.frozen.manifest.query_ids[qi]]
                    .iter()
                    .filter(|(doc, _)| match (keep_every, row.get(doc.as_str())) {
                        (None, _) => true,
                        (Some(k), Some(&r)) => r % k == 0 && !self.deleted[r],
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
    /// without a predicate keeping every `k`-th row.
    async fn indexed(&self, n: usize, adaptive: bool, keep_every: Option<usize>, rels: &[HashMap<String, u32>]) -> Row {
        let config = SemanticSearchConfig {
            probe: if adaptive {
                ProbeSettings::adaptive(n, CEILING)
            } else {
                ProbeSettings::fixed(n)
            },
            first_pass_sparse_search_top_k: FIRST_PASS,
            ..self.config.clone()
        };
        let filter = keep_every.map(|k| move |id: &[u8]| u64::from_be_bytes(id.try_into().unwrap()) % k as u64 == 0);
        let mut row = Row {
            name: format!("{} {n}", if adaptive { "adaptive" } else { "fixed" }),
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
            let out = search_with_report(&config, NS, self.ivf, std::slice::from_ref(&q), &q, self.store, filter, Some(FIRST_PASS))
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
        }
        finish(&mut row, latencies);
        eprintln!(
            "  {:>14} filter {:?}: nDCG@10 {:.4}  postings {:.1}",
            row.name, keep_every, row.ndcg[0], row.postings
        );
        row
    }

    /// Every match scored by its whole-document code: the exact path.
    async fn exact(&self, matches: &[usize], rels: &[HashMap<String, u32>]) -> Row {
        let keys: Vec<Vec<u8>> = matches.iter().map(|&d| (d as u64).to_be_bytes().to_vec()).collect();
        let mut row = Row {
            name: "exact".to_owned(),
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
        }
        finish(&mut row, latencies);
        eprintln!("  {:>14}: nDCG@10 {:.4}", row.name, row.ndcg[0]);
        row
    }
}

/// Turn `row`'s sums into means and take the median latency.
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
}

fn table(md: &mut String, rows: &[Row]) {
    let _ = writeln!(
        md,
        "| setting | queries | nDCG @10 / @20 / @30 / @40 / @50 / @100 | recall@100 | postings read | entries read | Pass-1 candidates | complete | p50 ms |"
    );
    let _ = writeln!(md, "|---|--:|---|--:|--:|--:|--:|--:|--:|");
    for r in rows {
        let ndcg: Vec<String> = r.ndcg.iter().map(|v| format!("{v:.4}")).collect();
        let _ = writeln!(
            md,
            "| {} | {} | {} | {:.4} | {:.1} | {:.0} | {:.0} | {:.0}% | {:.1} |",
            r.name,
            r.queries,
            ndcg.join(" / "),
            r.recall100,
            r.postings,
            r.entries,
            r.candidates,
            r.complete * 100.0,
            r.p50_ms
        );
    }
}
