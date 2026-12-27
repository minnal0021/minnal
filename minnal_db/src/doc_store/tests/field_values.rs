//! `DocStore::field_values`, checked against counting the values in the
//! documents themselves.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use super::test_support::*;
use crate::IndexValue;
use crate::doc_store::*;

type Docs = BTreeMap<u64, Value>;

fn specs() -> Vec<IndexSpec> {
    vec![
        IndexSpec::list("tags", IndexType::Str),
        IndexSpec::new("level", IndexType::Int),
        IndexSpec::new("open", IndexType::Bool),
    ]
}

/// Values shared by many documents, one of its own, and some left out.
fn doc(seed: u64) -> Value {
    let mut d = json!({});
    match seed % 7 {
        0 => {}
        1 => d["tags"] = json!([]),
        k => d["tags"] = json!([format!("tag{}", seed % k), format!("tag{}", seed % 3), format!("own{seed}")]),
    }
    if seed % 3 > 0 {
        d["level"] = json!(seed as i64 % 5 - 2);
    }
    if seed % 4 > 0 {
        d["open"] = json!(seed % 4 == 1);
    }
    d
}

/// The values of `field` and their number of documents, read from `docs`.
fn expected(docs: &Docs, field: &str) -> Vec<(IndexValue, usize)> {
    let mut counts: BTreeMap<IndexValue, usize> = BTreeMap::new();
    for value in docs.values().filter_map(|d| d.get(field)) {
        let scalar = |v: &Value| match v {
            Value::Bool(b) => IndexValue::Bool(*b),
            Value::String(s) => IndexValue::Str(s.clone()),
            n => IndexValue::Int(n.as_i64().unwrap()),
        };
        let mut values: Vec<IndexValue> = match value {
            Value::Array(list) => list.iter().map(scalar).collect(),
            one => vec![scalar(one)],
        };
        values.sort();
        values.dedup();
        for v in values {
            *counts.entry(v).or_default() += 1;
        }
    }
    counts.into_iter().collect()
}

/// Every page of `field`, `limit` values at a time.
async fn listed(store: &DocStore, field: &str, limit: usize) -> Vec<(IndexValue, usize)> {
    let mut all = Vec::new();
    let mut after = None;
    loop {
        let page = store.field_values("docs", field, after, limit).await.unwrap();
        assert!(!page.degraded && page.values.len() <= limit);
        all.extend(page.values.into_iter().map(|v| (v.value, v.docs)));
        after = page.next;
        if after.is_none() {
            return all;
        }
    }
}

async fn assert_lists(store: &DocStore, docs: &Docs, what: &str) {
    store.sync_field_indexes().await.unwrap();
    for field in ["tags", "level", "open"] {
        let want = expected(docs, field);
        // Pages that end inside, at and beyond the batches the index is read in.
        for limit in [1, 64, 100, 10_000] {
            assert_eq!(listed(store, field, limit).await, want, "{what}: {field}, {limit} a page");
        }
    }
}

async fn churn(store: &DocStore, docs: &mut Docs, seeds: std::ops::Range<u64>) {
    for seed in seeds {
        let id = seed * 31 % 150;
        if seed % 6 == 5 {
            store.delete("docs", DocId::U64(id)).await.unwrap();
            docs.remove(&id);
        } else {
            store.put("docs", DocId::U64(id), doc(seed)).await.unwrap();
            docs.insert(id, doc(seed));
        }
    }
}

#[tokio::test]
async fn the_values_and_counts_are_those_of_the_documents() {
    let dir = TempDir::new().unwrap();
    let mut docs = Docs::new();
    let store = open_fresh(dir.path()).await;
    store.create(make_schema("docs", specs())).await.unwrap();
    assert_lists(&store, &docs, "empty store").await;
    churn(&store, &mut docs, 0..300).await;
    assert_lists(&store, &docs, "in memory").await;

    // On disk, and then on disk with newer changes in memory over it.
    store.db.checkpoint_index().await.unwrap();
    assert_lists(&store, &docs, "after a checkpoint").await;
    churn(&store, &mut docs, 300..400).await;
    assert_lists(&store, &docs, "with changes over the checkpoint").await;
    drop(store);
    let store = open_fresh(dir.path()).await;
    assert_lists(&store, &docs, "after a reopen").await;
}

#[tokio::test]
async fn only_an_indexed_field_can_be_listed() {
    let dir = TempDir::new().unwrap();
    let store = open_fresh(dir.path()).await;
    store.create(make_schema("docs", specs())).await.unwrap();
    let err = store.field_values("docs", "colour", None, 10).await.unwrap_err();
    assert!(matches!(err, DocStoreError::IndexNotFound { .. }), "{err}");

    store.put("docs", DocId::U64(1), json!({"level": 1})).await.unwrap();
    store.drop_index("docs", "level").await.unwrap();
    wait_for_jobs(&store, "docs").await;
    let err = store.field_values("docs", "level", None, 10).await.unwrap_err();
    assert!(matches!(err, DocStoreError::IndexNotFound { .. }), "{err}");
}
