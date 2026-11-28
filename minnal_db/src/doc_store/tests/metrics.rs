//! The metrics history end to end: operations timed by the doc store, sampled
//! by the recorder into `system_metrics`, and read back as rates.

use std::time::Duration;

use super::test_support::*;
use crate::doc_store::*;
use crate::metrics::{MetricsConfig, Scope};

/// Samples every 50 ms, so a test sees several in a fraction of a second.
fn fast_metrics(b: DocStoreBuilder) -> DocStoreBuilder {
    b.metrics(MetricsConfig {
        sample_interval: Duration::from_millis(50),
        retention: Duration::from_secs(3600),
    })
}

/// Write `n` documents to `films` and read each back.
async fn write_and_read(store: &DocStore, n: u64) {
    for i in 0..n {
        store.put("films", DocId::U64(i), serde_json::json!({ "n": i })).await.unwrap();
        assert!(store.get("films", DocId::U64(i)).await.unwrap().is_some());
    }
}

const WINDOW: Duration = Duration::from_secs(5);

#[tokio::test]
async fn a_stores_writes_and_reads_come_back_as_rates_and_latencies() {
    let db_dir = TempDir::new().unwrap();
    let store = open_with(db_dir.path(), fast_metrics).await;
    store.create(make_schema("films", vec![])).await.unwrap();
    // After a sample, so the writes fall between two of them.
    tokio::time::sleep(Duration::from_millis(120)).await;
    write_and_read(&store, 20).await;
    tokio::time::sleep(Duration::from_millis(250)).await;

    let h = store.metrics_history(Scope::Store("films".into()), WINDOW).await.unwrap();
    assert_eq!(h.series.runs.len(), 1, "one run: {:?}", h.series.runs);
    assert_eq!(h.series.runs[0].started_at_ms, store.started_at_ms());
    assert!(h.series.at_ms.len() >= 3, "{} points", h.series.at_ms.len());
    let ops = &h.series.operations;
    for op in ["put", "get"] {
        let s = ops.get(op).unwrap_or_else(|| panic!("no {op} series in {:?}", ops.keys()));
        let total: f64 = s.per_second.iter().zip(&h.series.span_ms).map(|(r, ms)| r * *ms as f64 / 1000.0).sum();
        assert!((total - 20.0).abs() < 0.5, "{op}: {total} operations, want 20");
        assert!(s.p99_ms.iter().flatten().all(|ms| *ms > 0.0));
        assert!(s.errors_per_second.iter().all(|r| *r == 0.0));
    }
    assert!(
        h.series.rates.contains_key("puts"),
        "engine counters summed into the store: {:?}",
        h.series.rates.keys()
    );

    let engine = store.metrics_history(Scope::Engine, WINDOW).await.unwrap();
    assert!(engine.series.operations.contains_key("put"));
    assert_eq!(engine.series.gauges["stores"].last(), Some(&Some(1)));

    let missing = store.metrics_history(Scope::Store("nope".into()), WINDOW).await;
    assert!(matches!(missing, Err(DocStoreError::NotFound { .. })));
    store.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_failed_operation_counts_as_an_error() {
    let db_dir = TempDir::new().unwrap();
    let store = open_with(db_dir.path(), fast_metrics).await;
    store.create(make_schema("films", vec![])).await.unwrap();
    // A u64 store refuses a string id.
    let bad = store.put("films", DocId::Str(StrKey::new("x").unwrap()), serde_json::json!({})).await;
    assert!(bad.is_err());
    let metrics = store.operation_metrics("films");
    let put = metrics.get(crate::metrics::Operation::Put);
    assert_eq!((put.latency.count, put.errors), (1, 1));
    store.shutdown().await.unwrap();
}

#[tokio::test]
async fn the_history_survives_a_restart_as_two_runs() {
    let db_dir = TempDir::new().unwrap();
    let first_start = {
        let store = open_with(db_dir.path(), fast_metrics).await;
        store.create(make_schema("films", vec![])).await.unwrap();
        tokio::time::sleep(Duration::from_millis(120)).await;
        write_and_read(&store, 5).await;
        tokio::time::sleep(Duration::from_millis(120)).await;
        store.shutdown().await.unwrap();
        store.started_at_ms()
    };
    // The next run must start at a later millisecond to be told apart.
    tokio::time::sleep(Duration::from_millis(5)).await;
    let store = open_with(db_dir.path(), fast_metrics).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    let h = store.metrics_history(Scope::Store("films".into()), WINDOW).await.unwrap();
    let starts: Vec<u64> = h.series.runs.iter().map(|r| r.started_at_ms).collect();
    assert_eq!(starts, vec![first_start, store.started_at_ms()]);
    // No point spans the restart.
    let restart = h.series.runs[1].first_sample_ms;
    for (at, span) in h.series.at_ms.iter().zip(&h.series.span_ms) {
        assert!(*at <= h.series.runs[0].last_sample_ms || at - span >= restart);
    }
    store.shutdown().await.unwrap();
}
