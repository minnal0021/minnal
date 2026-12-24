//! The frozen eval's rankings as TREC run files (`MINNAL_BENCH_RUN_DIR`), so
//! that systems evaluated outside this crate, such as a ColBERTv2 baseline,
//! can be scored by the same code on the same queries as minnal's index.
//!
//! One file per probe setting, `{dir}/minnal-p{n_probes}.run`, in the standard
//! six-column format `qid Q0 doc_id rank score tag`: rank counts from 1, and
//! score is the search's estimated dot product (its Pass-2 score).

use std::fmt::Write as _;
use std::path::Path;

/// Writes the ranking of one probe setting. `ranked[q]` and `scores[q]` are
/// query row `q`'s results, best first, as doc rows into `doc_ids`.
pub(super) fn write_run(dir: &Path, n_probes: usize, query_ids: &[String], doc_ids: &[String], ranked: &[Vec<u32>], scores: &[Vec<f32>]) {
    let tag = format!("minnal-p{n_probes}");
    let mut out = String::new();
    for ((qid, docs), scores) in query_ids.iter().zip(ranked).zip(scores) {
        for (rank, (&d, s)) in docs.iter().zip(scores).enumerate() {
            let _ = writeln!(out, "{qid} Q0 {} {} {s} {tag}", doc_ids[d as usize], rank + 1);
        }
    }
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join(format!("{tag}.run"));
    std::fs::write(&path, out).unwrap();
    eprintln!("  run written to {}", path.display());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_one_line_per_result_ranked_from_one() {
        let dir = tempfile::tempdir().unwrap();
        let (qids, docs) = (vec!["q1".to_string(), "q2".to_string()], vec!["a".to_string(), "b".to_string()]);
        write_run(dir.path(), 4, &qids, &docs, &[vec![1, 0], vec![]], &[vec![0.5, 0.25], vec![]]);
        let text = std::fs::read_to_string(dir.path().join("minnal-p4.run")).unwrap();
        assert_eq!(text, "q1 Q0 b 1 0.5 minnal-p4\nq1 Q0 a 2 0.25 minnal-p4\n");
    }
}
