//! A write that leaves the embedding text as it was does not embed it again,
//! unless something shows its vectors may not be complete.

use super::*;
use serde_json::json;

const KEY: &[u8] = b"x";

async fn put(store: &DocStore, text: &str) {
    store.kv_put("sem_kv", &json!("x"), &json!(text)).await.unwrap();
}

async fn queued(store: &DocStore) -> Option<vector_kv::QueueEntry> {
    vector_kv::get_queue_entry(&store.db, "sem_kv", KEY).await.unwrap()
}

/// The worker's steps for the queued entry.
async fn embed(store: &DocStore) {
    let entry = queued(store).await.expect("an entry to embed");
    vector_kv::finish_embed(&store.db, &entry, &race_vectors()).await.unwrap();
    assert!(queued(store).await.is_none());
}

#[tokio::test]
async fn only_a_changed_text_is_queued() {
    let dir = TempDir::new().unwrap();
    let store = open_kv_semantic(&dir).await;
    put(&store, "one").await;
    embed(&store).await;
    put(&store, "one").await;
    assert!(queued(&store).await.is_none(), "the same text was queued again");
    put(&store, "two").await;
    assert_eq!(queued(&store).await.unwrap().text, "two");
    // Back to the embedded text while the other is pending: queued, or the
    // pending entry would embed the wrong one.
    put(&store, "one").await;
    assert_eq!(queued(&store).await.unwrap().text, "one");
}

/// The text's hash is on disk before the vectors are durable, so vectors a crash
/// cut short look finished but for their queue entry. A write of the same text
/// must leave one.
#[tokio::test]
async fn an_embed_not_completed_stays_queued() {
    let dir = TempDir::new().unwrap();
    let store = open_kv_semantic(&dir).await;
    put(&store, "one").await;
    vector_kv::upsert_vectors(&store.db, "sem_kv", KEY, "one", &race_vectors()).await.unwrap();
    put(&store, "one").await;
    assert_eq!(queued(&store).await.unwrap().text, "one");
}

#[tokio::test]
async fn a_document_written_again_after_its_delete_is_embedded() {
    let dir = TempDir::new().unwrap();
    let store = open_kv_semantic(&dir).await;
    put(&store, "one").await;
    embed(&store).await;
    store.kv_delete("sem_kv", "x").await.unwrap();
    put(&store, "one").await;
    assert_eq!(queued(&store).await.unwrap().text, "one");
}

/// An explicit reindex always embeds.
#[tokio::test]
async fn a_reindex_of_an_unchanged_document_is_queued() {
    let dir = TempDir::new().unwrap();
    let store = open_kv_semantic(&dir).await;
    put(&store, "one").await;
    embed(&store).await;
    store.kv_reindex_doc_vector("sem_kv", "x").await.unwrap();
    assert!(queued(&store).await.is_some());
}

/// The case the rule is for: another field of the document is filled in.
#[tokio::test]
async fn a_change_to_another_field_queues_nothing() {
    let dir = TempDir::new().unwrap();
    let store = open_without_vector_worker(dir.path()).await;
    create_semantic_schema(&store, "docs").await;
    let (id, key) = (DocId::U64(1), DocId::U64(1).to_bytes());
    store.put("docs", id, json!({"title": "one"})).await.unwrap();
    let entry = vector_kv::get_queue_entry(&store.db, "docs", &key).await.unwrap().unwrap();
    vector_kv::finish_embed(&store.db, &entry, &race_vectors()).await.unwrap();
    store.put("docs", id, json!({"title": "one", "tags": ["a"]})).await.unwrap();
    store.put_no_wal("docs", id, json!({"title": "one", "tags": ["b"]})).await.unwrap();
    assert!(vector_kv::get_queue_entry(&store.db, "docs", &key).await.unwrap().is_none());
    assert_eq!(store.get("docs", id).await.unwrap().unwrap()["tags"], json!(["b"]));
    store.put("docs", id, json!({"title": "two"})).await.unwrap();
    assert!(vector_kv::get_queue_entry(&store.db, "docs", &key).await.unwrap().is_some());
}
