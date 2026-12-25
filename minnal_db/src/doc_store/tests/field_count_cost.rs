//! What each indexed field costs: the measurement behind `MAX_INDICES`.

use std::time::{Duration, Instant};

use serde_json::json;

use super::test_support::*;
use crate::doc_store::*;

/// `name` from the environment, or `default`.
fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Ten fields: strings, numbers, booleans and lists of a few values.
fn specs(n: usize) -> Vec<IndexSpec> {
    (0..n)
        .map(|i| match i % 5 {
            0 => IndexSpec::new(format!("f{i}"), IndexType::Str),
            1 => IndexSpec::new(format!("f{i}"), IndexType::Int),
            2 => IndexSpec::new(format!("f{i}"), IndexType::Bool),
            _ => IndexSpec::list(format!("f{i}"), IndexType::Str),
        })
        .collect()
}

/// About 2 KB of text and all ten fields, whichever are indexed, so every run
/// stores the same documents. One in eight documents lacks a given field.
fn doc(id: u64, round: u64) -> serde_json::Value {
    let mut d = json!({"text": "Interest rates, bond yields and portfolio risk. ".repeat(42)});
    for i in 0..10u64 {
        let r = (id * 31 + round * 17 + i * 7).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
        if r.is_multiple_of(8) {
            continue;
        }
        d[format!("f{i}")] = match i % 5 {
            0 => json!(format!("value-{}", r % 200)),
            1 => json!(r % 50),
            2 => json!(r.is_multiple_of(2)),
            _ => (0..1 + r % 4)
                .map(|k| json!(format!("value-{}", (r >> 8).wrapping_add(k * 13) % 100)))
                .collect(),
        };
    }
    d
}

/// Every document written once by `writers` clients: `(writes per second, median,
/// 99th percentile, time until the indexes had caught up)`.
async fn write_round(store: &Arc<DocStore>, docs: u64, writers: u64, round: u64) -> (f64, Duration, Duration, Duration) {
    let started = Instant::now();
    let mut clients = tokio::task::JoinSet::new();
    for w in 0..writers {
        let store = Arc::clone(store);
        clients.spawn(async move {
            let mut took = Vec::new();
            for id in (w..docs).step_by(writers as usize) {
                let d = doc(id, round);
                let t = Instant::now();
                store.put("docs", DocId::U64(id), d).await.unwrap();
                took.push(t.elapsed());
            }
            took
        });
    }
    let mut took: Vec<Duration> = clients.join_all().await.into_iter().flatten().collect();
    let wrote = started.elapsed();
    let t = Instant::now();
    store.sync_field_indexes().await.unwrap();
    took.sort_unstable();
    (
        docs as f64 / wrote.as_secs_f64(),
        took[took.len() / 2],
        took[took.len() * 99 / 100],
        t.elapsed(),
    )
}

fn dir_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else { return 0 };
    entries
        .flatten()
        .map(|e| {
            if e.path().is_dir() {
                dir_bytes(&e.path())
            } else {
                e.metadata().map_or(0, |m| m.len())
            }
        })
        .sum()
}

/// Write speed, index size, buffered index memory and index build time with 0, 5
/// and 10 indexed fields. Run on a real disk, in release:
///
/// `TMPDIR=/var/tmp cargo test --release -p minnal_db --features doc-store --lib field_count_cost -- --ignored --nocapture`
///
/// `MINNAL_COST_DOCS` and `MINNAL_COST_WRITERS` override the numbers of documents
/// and of clients. With 16 clients a write waits mostly for its fsync; with 256 the
/// fsyncs are shared widely enough for the work per write to show.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn cost_of_five_and_ten_indexed_fields() {
    let (docs, writers) = (setting("MINNAL_COST_DOCS", 50_000), setting("MINNAL_COST_WRITERS", 16));
    for run in 0..3 {
        // A different order each run, so no setting always goes first.
        let mut order = [0usize, 5, 10];
        order.rotate_left(run);
        for n in order {
            let dir = TempDir::new().unwrap();
            let open = || open_with(dir.path(), |b| b.db_config(crate::DbConfig::default()));
            let store = open().await;
            store.create(make_schema("docs", specs(n))).await.unwrap();
            for (round, what) in ["insert", "update"].into_iter().enumerate() {
                let (rate, p50, p99, caught_up) = write_round(&store, docs, writers, round as u64).await;
                eprintln!("run {run} fields {n:>2} {what}: {rate:>7.0}/s  p50 {p50:.2?}  p99 {p99:.2?}  index lag {caught_up:.1?}");
            }
            let peak = store.db.index_overlay_stats().peak_bytes;
            store.db.checkpoint_index().await.unwrap();
            let size = dir_bytes(&crate::layout::index_root(dir.path()));
            eprintln!(
                "run {run} fields {n:>2} index files {:.1} MiB, peak buffer {:.1} MiB",
                size as f64 / 1048576.0,
                peak as f64 / 1048576.0
            );
            store.shutdown().await.unwrap();
        }
        // The builds, over the same documents.
        let dir = TempDir::new().unwrap();
        let store = open_with(dir.path(), |b| b.db_config(crate::DbConfig::default())).await;
        store.create(make_schema("docs", vec![])).await.unwrap();
        write_round(&store, docs, writers, 0).await;
        let t = Instant::now();
        for (i, spec) in specs(10).into_iter().enumerate() {
            store.add_index("docs", spec).await.unwrap();
            wait_for_jobs(&store, "docs").await;
            if i == 4 || i == 9 {
                eprintln!("run {run} built {} indexes over {docs} documents in {:.2?}", i + 1, t.elapsed());
            }
        }
        store.shutdown().await.unwrap();
    }
}
