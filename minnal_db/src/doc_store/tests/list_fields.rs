//! List fields through the document store, checked against a scan of the
//! documents: whatever was written, deleted, rebuilt or reopened, every query
//! answers as reading each document would.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use super::test_support::*;
use crate::doc_store::*;

type Docs = BTreeMap<u64, Value>;

fn specs() -> Vec<IndexSpec> {
    vec![
        IndexSpec::list("tags", IndexType::Str).with_description("Topics the document names"),
        IndexSpec::list("years", IndexType::Int),
        IndexSpec::new("level", IndexType::Int),
    ]
}

/// A document that may lack, null or empty each field.
fn doc(seed: u64) -> Value {
    let pick = |n: u64| seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(n as u32 * 7) >> 40;
    let mut d = json!({"n": seed});
    match pick(1) % 5 {
        0 => {}
        1 => d["tags"] = json!([]),
        k => {
            d["tags"] = (0..k)
                .map(|i| json!(["a", "b", "c", "d"][((pick(2) + i * pick(3)) % 4) as usize]))
                .collect()
        }
    }
    match pick(4) % 4 {
        0 => {}
        1 => d["years"] = Value::Null,
        k => d["years"] = (0..k).map(|i| json!((pick(5) + i) % 3)).collect(),
    }
    if pick(6) % 3 > 0 {
        d["level"] = json!(pick(6) % 3);
    }
    d
}

/// Whether `d[field]` holds `v`; `None` when the document does not say.
fn holds(d: &Value, field: &str, v: &Value) -> Option<bool> {
    d.get(field)?.as_array().map(|l| l.contains(v))
}

fn missing(d: &Value, field: &str) -> bool {
    d.get(field).is_none_or(Value::is_null)
}

type Want = fn(&Value) -> bool;

const QUERIES: &[(&str, Want)] = &[
    ("tags CONTAINS 'a'", |d| holds(d, "tags", &json!("a")) == Some(true)),
    ("NOT tags CONTAINS 'a'", |d| holds(d, "tags", &json!("a")) == Some(false)),
    ("tags CONTAINS ANY ('a', 'b')", |d| {
        holds(d, "tags", &json!("a")) == Some(true) || holds(d, "tags", &json!("b")) == Some(true)
    }),
    ("tags CONTAINS ALL ('a', 'b')", |d| {
        holds(d, "tags", &json!("a")) == Some(true) && holds(d, "tags", &json!("b")) == Some(true)
    }),
    ("tags IS MISSING", |d| missing(d, "tags")),
    ("NOT tags IS MISSING", |d| !missing(d, "tags")),
    ("years CONTAINS 1 AND NOT years CONTAINS 2", |d| {
        holds(d, "years", &json!(1)) == Some(true) && holds(d, "years", &json!(2)) == Some(false)
    }),
    ("years IS MISSING AND level = 1", |d| missing(d, "years") && d["level"] == json!(1)),
    ("level IS MISSING", |d| missing(d, "level")),
    ("NOT level = 1", |d| !missing(d, "level") && d["level"] != json!(1)),
];

async fn ids(store: &DocStore, query: &str) -> Vec<u64> {
    let all = Pagination {
        page_no: 1,
        page_size: 10_000,
    };
    let page = store.query("docs", query, all).await.unwrap();
    assert!(page.degraded_fields.is_empty(), "{query}: {:?}", page.degraded_fields);
    let mut ids: Vec<u64> = page
        .results
        .iter()
        .map(|(id, _)| match id {
            DocId::U64(v) => *v,
            other => panic!("a u64 id, got {other:?}"),
        })
        .collect();
    ids.sort_unstable();
    ids
}

async fn assert_answers(store: &DocStore, docs: &Docs, what: &str) {
    store.sync_field_indexes().await.unwrap();
    for (query, want) in QUERIES {
        let want: Vec<u64> = docs.iter().filter(|(_, d)| want(d)).map(|(id, _)| *id).collect();
        assert_eq!(ids(store, query).await, want, "{what}: {query}");
    }
}

/// Puts, replacements and deletes of a few dozen keys, mirrored in `docs`.
async fn churn(store: &DocStore, docs: &mut Docs, seeds: std::ops::Range<u64>) {
    for seed in seeds {
        let id = seed.wrapping_mul(31) % 60;
        if seed % 5 == 4 {
            store.delete("docs", DocId::U64(id)).await.unwrap();
            docs.remove(&id);
        } else {
            let d = doc(seed);
            store.put("docs", DocId::U64(id), d.clone()).await.unwrap();
            docs.insert(id, d);
        }
    }
}

#[tokio::test]
async fn queries_answer_as_a_scan_of_the_documents_does() {
    let dir = TempDir::new().unwrap();
    let mut docs = Docs::new();
    let store = open_fresh(dir.path()).await;
    store.create(make_schema("docs", specs())).await.unwrap();
    churn(&store, &mut docs, 0..300).await;
    assert_answers(&store, &docs, "after writes").await;

    store.db.checkpoint_index().await.unwrap();
    churn(&store, &mut docs, 300..400).await;
    drop(store);
    let store = open_fresh(dir.path()).await;
    assert_answers(&store, &docs, "after a reopen").await;

    churn(&store, &mut docs, 400..500).await;
    store.reindex_all_attribute_indices("docs").await.unwrap();
    assert_answers(&store, &docs, "after reindex-all").await;
    let schema = store.get_schema("docs").unwrap();
    let tags = schema.indices.iter().find(|s| s.field == "tags").unwrap();
    assert!(
        tags.list && tags.description.is_some(),
        "the rebuilt index keeps its declaration: {tags:?}"
    );
}

/// An index added to a store that already has documents is built from them,
/// absent fields included. A value the index cannot hold counts as absent.
#[tokio::test]
async fn an_index_built_over_existing_documents_answers_the_same() {
    let dir = TempDir::new().unwrap();
    let mut docs = Docs::new();
    let store = open_fresh(dir.path()).await;
    store.create(make_schema("docs", vec![])).await.unwrap();
    churn(&store, &mut docs, 0..200).await;
    for spec in specs() {
        store.add_index("docs", spec).await.unwrap();
        wait_for_jobs(&store, "docs").await;
    }
    assert_answers(&store, &docs, "after the builds").await;

    store.drop_index("docs", "tags").await.unwrap();
    wait_for_jobs(&store, "docs").await;
    let schema = store.get_schema("docs").unwrap();
    let left = schema.attributes.iter().find(|a| a.name == "tags").unwrap();
    assert!(left.list, "a dropped index leaves a list attribute");
    assert_eq!(left.description.as_deref(), Some("Topics the document names"));
}

/// The dropped field's id is used again, so its old index files must not be.
#[tokio::test]
async fn a_dropped_field_comes_back_as_a_list() {
    let dir = TempDir::new().unwrap();
    let store = open_fresh(dir.path()).await;
    store
        .create(make_schema("docs", vec![IndexSpec::new("tags", IndexType::Str)]))
        .await
        .unwrap();
    store.put("docs", DocId::U64(1), json!({"tags": "a"})).await.unwrap();
    store.drop_index("docs", "tags").await.unwrap();
    wait_for_jobs(&store, "docs").await;
    store.remove_attribute("docs", "tags").await.unwrap();
    store.put("docs", DocId::U64(2), json!({"tags": ["a", "b"]})).await.unwrap();
    store.add_index("docs", IndexSpec::list("tags", IndexType::Str)).await.unwrap();
    wait_for_jobs(&store, "docs").await;
    store.sync_field_indexes().await.unwrap();
    assert_eq!(ids(&store, "tags CONTAINS 'a'").await, vec![2]);
    assert_eq!(ids(&store, "tags IS MISSING").await, vec![1], "a string is not a list");
    drop(store);
    let store = open_fresh(dir.path()).await;
    assert_eq!(ids(&store, "tags CONTAINS 'b'").await, vec![2]);
}
