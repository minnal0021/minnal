//! Document CRUD: `put`, `put_no_wal`, `delete`, `get`.

use super::*;

/// Reject a write whose ID is not of the store's [`KeyType`].
///
/// Every read decodes stored keys by the schema's key type, so one key of the
/// wrong shape — a `U64` (8 bytes) in a `u128` store — made every scan page and
/// query result containing it fail to decode, and a `Str` of exactly 8 bytes in
/// a `u64` store would silently alias a numeric ID. The REST layer always
/// builds IDs from the schema, so only library callers could reach this. Checked
/// on writes only: a mismatched `get`/`delete` just finds nothing.
fn check_id_type(namespace: &str, id: DocId, schema: &DocStoreSchema) -> Result<(), DocStoreError> {
    if id.key_type() == schema.key_type {
        return Ok(());
    }
    Err(DocStoreError::InvalidId(format!(
        "store '{namespace}' has {:?} keys, but the id is {:?}",
        schema.key_type,
        id.key_type()
    )))
}

impl DocStore {
    // ── CRUD ──────────────────────────────────────────────────────────────
    //
    // Vector-index writes are decoupled from the write path.  When semantic
    // search is configured (`self.notify` is Some) and the namespace schema
    // has `semantic_search_enabled = true`, a pending-embed queue entry is
    // written before the document, with the document marked as being written
    // (`InFlightWrites`) — the background VecIndexWorker processes it
    // asynchronously (see `vector_kv`'s *Queue first*).

    /// Insert or replace a document.
    ///
    /// The `id` must match the store's [`KeyType`].  The `doc` is serialized
    /// to JSON bytes before storage.
    ///
    /// When semantic search is configured and the namespace has
    /// `semantic_search_enabled = true`, a pending embedding queue entry is
    /// enqueued first, then the document is written, unless the document's
    /// vectors were already made from the same text.  The background
    /// `VecIndexWorker` processes the queue entry asynchronously — the vector
    /// index is eventually consistent with the document store.  A crash between
    /// the two writes leaves a queue entry for text the store never received;
    /// the worker compares the entry with the document and embeds what the
    /// document holds.
    pub async fn put(&self, namespace: &str, id: DocId, doc: serde_json::Value) -> Result<(), DocStoreError> {
        self.timed(namespace, crate::metrics::Operation::Put, async {
            debug!("put namespace='{}' id={:?}", namespace, id);
            let _write = self.enter_write(namespace)?;
            let schema = self.load_schema(namespace)?;
            check_id_type(namespace, id, &schema)?;
            schema.validate_doc(&doc)?;

            let key = id.to_bytes();
            let value = serde_json::to_vec(&doc).map_err(|e| DocStoreError::InvalidId(e.to_string()))?;

            #[cfg(feature = "semantic-search")]
            if self.notify.is_some() && schema.is_semantic_search_enabled() {
                let text = build_embedding_text(&doc, &schema.embedding_fields);
                let ns = self.store_ns(namespace).await?;
                // The queue op first, then the document, as separate single ops
                // (no cross-namespace atomicity needed: the worker checks the entry
                // against the document once this write is no longer in progress).
                let _writing = self.begin_vector_write(namespace, &key);
                if text.is_empty() {
                    // No embedding text any more: drop the vectors, and any pending
                    // embed, of the document's older text.
                    self.clear_doc_vectors_if_any(namespace, &key).await?;
                } else {
                    vector_kv::enqueue_embed_if_changed(&self.db, namespace, &key, &text).await?;
                }
                ns.put(key.clone(), value).await?;
                return Ok(());
            }

            let ns = self.store_ns(namespace).await?;
            ns.put(key, value).await?;
            Ok(())
        })
        .await
    }

    /// Store a document without writing to the WAL (bulk-load path).
    ///
    /// The document write skips the WAL for throughput.  When semantic search
    /// is configured, the pending embedding queue entry is **WAL-backed** even
    /// on this path and written first, so after a crash the worker finds it and
    /// indexes what the store holds: the document if it survived the no-WAL
    /// write, nothing if it did not.
    pub async fn put_no_wal(&self, namespace: &str, id: DocId, doc: serde_json::Value) -> Result<(), DocStoreError> {
        self.timed(namespace, crate::metrics::Operation::Put, async {
            let _write = self.enter_write(namespace)?;
            let schema = self.load_schema(namespace)?;
            check_id_type(namespace, id, &schema)?;
            schema.validate_doc(&doc)?;

            let key = id.to_bytes();
            let value = serde_json::to_vec(&doc).map_err(|e| DocStoreError::InvalidId(e.to_string()))?;

            let ns = self.store_ns(namespace).await?;

            #[cfg(feature = "semantic-search")]
            if self.notify.is_some() && schema.is_semantic_search_enabled() {
                let text = build_embedding_text(&doc, &schema.embedding_fields);
                // As in `put`: the queue op first, then the document.
                let _writing = self.begin_vector_write(namespace, &key);
                if text.is_empty() {
                    self.clear_doc_vectors_if_any(namespace, &key).await?;
                } else {
                    vector_kv::enqueue_embed_if_changed(&self.db, namespace, &key, &text).await?;
                }
                ns.put_no_wal(key, value).await?;
                return Ok(());
            }

            ns.put_no_wal(key, value).await?;
            Ok(())
        })
        .await
    }

    /// Delete a document by ID.  No-op if the document does not exist.
    ///
    /// When semantic search is configured and the namespace has
    /// `semantic_search_enabled = true`, the document is removed from the vector
    /// index first (a `Clear` tombstone in the queue, then the vectors — see
    /// `DocStore::clear_doc_vectors`), then the document is deleted.  Each is a
    /// separate single-op write, with the document marked as being written; ordering derived
    /// data before the document means a crash between them leaves a document with
    /// a `Clear` tombstone, never an orphaned vector. The worker compares the
    /// tombstone with the document, finds it still there, and re-embeds it.
    pub async fn delete(&self, namespace: &str, id: DocId) -> Result<(), DocStoreError> {
        self.timed(namespace, crate::metrics::Operation::Delete, async {
            debug!("delete namespace='{}' id={:?}", namespace, id);
            let _write = self.enter_write(namespace)?;
            let key = id.to_bytes();

            #[cfg(feature = "semantic-search")]
            let schema = self.load_schema(namespace)?;
            #[cfg(feature = "semantic-search")]
            if schema.is_semantic_search_enabled() {
                let _writing = self.begin_vector_write(namespace, &key);
                self.clear_doc_vectors(namespace, &key).await?;
                let ns = self.store_ns(namespace).await?;
                ns.delete(key).await?;
                return Ok(());
            }

            let ns = self.store_ns(namespace).await?;
            ns.delete(key).await?;
            Ok(())
        })
        .await
    }

    /// Retrieve a single document by its primary key.
    ///
    /// Returns `None` if no document with that ID exists.
    pub async fn get(&self, namespace: &str, id: DocId) -> Result<Option<serde_json::Value>, DocStoreError> {
        self.timed(namespace, crate::metrics::Operation::Get, async {
            let ns = self.store_ns(namespace).await?;
            match ns.get(id.to_bytes()).await? {
                None => Ok(None),
                Some(bytes) => {
                    let doc = serde_json::from_slice(&bytes).map_err(|e| DocStoreError::InvalidId(e.to_string()))?;
                    Ok(Some(doc))
                }
            }
        })
        .await
    }

    /// Read several documents of `namespace` by id in one batch, in the order
    /// asked; `None` for an id with no document.
    ///
    /// This is how a search's results are read. It is not counted as gets in
    /// the store's metrics: the reads belong to the search that asked for them.
    pub async fn get_documents(&self, namespace: &str, ids: &[DocId]) -> Result<Vec<Option<serde_json::Value>>, DocStoreError> {
        let ns = self.store_ns(namespace).await?;
        let values = ns.get_multiple(ids.iter().map(|id| id.to_bytes()).collect()).await?;
        values
            .into_iter()
            .map(|v| {
                v.map(|bytes| serde_json::from_slice(&bytes).map_err(|e| DocStoreError::InvalidId(e.to_string())))
                    .transpose()
            })
            .collect()
    }

    /// Make every document write that has returned visible to field queries
    /// ([`query`](Self::query) and filtered search).
    ///
    /// A write's field-index changes are applied by a background worker
    /// after a short delay (`scheduled_tasks.index_apply_delay_ms`, 20 ms by
    /// default, so a burst of writes is applied at once), and queries read only what it has
    /// applied, so a query straight after a write may not see it yet (as with
    /// semantic search, which waits for embedding). This applies everything
    /// queued so far, in every store, and returns how many changes it applied.
    /// For a caller that needs read-your-writes; queries never wait for it.
    pub async fn sync_field_indexes(&self) -> Result<usize, DocStoreError> {
        Ok(self.db.sync_field_indexes().await?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::doc_store::tests::test_support::*;

    // ── CRUD ────────────────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_put_and_find_by_id() {
        let db_dir = TempDir::new().unwrap();
        let store = open_fresh(db_dir.path()).await;
        store.create(make_schema("docs", vec![])).await.unwrap();

        let id = DocId::U64(42);
        let doc = serde_json::json!({"name": "Alice", "age": 30});
        store.put("docs", id, doc.clone()).await.unwrap();

        let found = store.get("docs", id).await.unwrap();
        assert_eq!(found, Some(doc));
    }

    #[tokio::test]
    async fn test_find_by_id_missing_returns_none() {
        let db_dir = TempDir::new().unwrap();
        let store = open_fresh(db_dir.path()).await;
        store.create(make_schema("docs", vec![])).await.unwrap();

        let found = store.get("docs", DocId::U64(99)).await.unwrap();
        assert_eq!(found, None);
    }

    /// A write whose ID does not match the store's key type must be refused:
    /// stored, its key would fail to decode in every scan page that holds it.
    #[tokio::test]
    async fn test_put_rejects_an_id_of_the_wrong_key_type() {
        let db_dir = TempDir::new().unwrap();
        let store = open_fresh(db_dir.path()).await;
        store.create(make_schema("docs", vec![])).await.unwrap(); // u64 keys

        for wrong in [DocId::U128(1), DocId::Uuid(1)] {
            assert!(matches!(
                store.put("docs", wrong, serde_json::json!({})).await,
                Err(DocStoreError::InvalidId(_))
            ));
            assert!(matches!(
                store.put_no_wal("docs", wrong, serde_json::json!({})).await,
                Err(DocStoreError::InvalidId(_))
            ));
        }
        store.put("docs", DocId::U64(1), serde_json::json!({"x": 1})).await.unwrap();
        let page = store.scan_range("docs", DocId::U64(0), None, None, 10).await.unwrap();
        assert_eq!(page.results.len(), 1, "only the correctly typed document was stored");
    }

    #[tokio::test]
    async fn test_delete_removes_document() {
        let db_dir = TempDir::new().unwrap();
        let store = open_fresh(db_dir.path()).await;
        store.create(make_schema("docs", vec![])).await.unwrap();

        let id = DocId::U64(1);
        store.put("docs", id, serde_json::json!({"x": 1})).await.unwrap();
        store.delete("docs", id).await.unwrap();
        assert_eq!(store.get("docs", id).await.unwrap(), None);
    }
}
