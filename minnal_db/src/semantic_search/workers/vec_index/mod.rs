//! Background worker that processes the async vector-index queue.
//!
//! Every document write that targets a semantic-search-enabled namespace
//! enqueues a `(namespace, doc_id, text)` entry in the
//! [`PENDING_VEC_INDEX_NS`] KV namespace instead of calling the embedding
//! service inline.  This worker picks those entries up, calls the embedding
//! service, quantises the result, and writes the [`VectorIndex`] to the
//! companion `{ns}_sparse_vector`, `{ns}_dense_vector`, and
//! `{ns}_sparse_vector_meta` namespaces, then removes the queue entry.
//!
//! # Completion waits for durability
//!
//! The vector payloads go to the vector index WAL (durable only after its next
//! sync), and the queue removal skips the WAL (durable at the queue's next flush,
//! which can come at any moment), so an entry is completed only after its
//! vectors are synced. A removal a crash loses brings the entry back, and the
//! document is embedded again. Written entries collect in a
//! batch of up to [`COMPLETION_BATCH`]; each batch, and whatever is pending at the
//! end of a pass, is made durable with one fsync of the vector index WAL
//! ([`vector_kv::make_vector_writes_durable`]) and then completed. A crash before
//! that sync leaves the entries queued, and the next pass re-embeds them; writing
//! the same text's vectors again is harmless. See
//! `vector_kv::make_vector_writes_durable` for what completing first would lose.
//!
//! # Checked against the document
//!
//! Every write queues its entry *before* it writes the document (see
//! `vector_kv`'s *Queue first*), so a crash or error between the two leaves an
//! entry that does not describe the document: an embed of text the store never
//! received, or a `Clear` for a document whose delete never ran. Before acting on
//! an entry the worker reads the document and compares
//! ([`vector_kv::check_entry_against_document`]), but only when no write to the
//! document is in progress ([`InFlightWrites`]; nothing waits on it). An entry
//! whose document has a write in progress is skipped: that write's own entry and
//! wake-up bring it back. Otherwise no write is half done, and an entry that does
//! not describe the document (a write cut short, or a re-index entry from an
//! older snapshot) is rewritten to describe it and carried out on the next pass.
//! That is the whole of crash recovery for the vector index: the worker drains
//! the queue; nothing scans the documents.
//!
//! # Lifecycle
//!
//! [`VecIndexWorker::start`] spawns the task and returns a
//! [`VecIndexWorkerHandle`].  The store holds the handle and exposes
//! [`DocStore::shutdown_vec_index_worker`] for graceful shutdown.  Dropping
//! the handle without calling `shutdown` signals the flag so the task exits
//! on its next iteration — no entries are lost because the queue is durable.
//!
//! # Scheduling
//!
//! The queue is drained in rounds, a page of each namespace's entries per pass
//! (`drain.rs`), never read whole. Within a pass entries are grouped by
//! namespace and processed in **round-robin** order so that a large backlog in
//! one namespace cannot starve others.  Up to
//! [`VectorIndexConfig::concurrency`] embedding calls are in-flight at once
//! via a [`JoinSet`].
//!
//! # Retry / back-off
//!
//! On failure the entry's `retry_count` is incremented and persisted
//! atomically.  The worker logs the namespace, doc-id and error at `WARN`
//! level on every failure.  Once `retry_count` reaches
//! [`VectorIndexConfig::max_retries`] the entry is skipped on each pass
//! (left in the queue for inspection / manual deletion via the admin API).
//! After any failure in a pass the worker sleeps
//! [`VectorIndexConfig::retry_wait_secs`] before re-scanning.
//!
//! # Deduplication
//!
//! The queue key encodes `(namespace, doc_id)`.  Rapid successive writes to
//! the same document overwrite the queue entry — the worker makes exactly one
//! embedding call for the most-recent text.
//!
//! [`PENDING_VEC_INDEX_NS`]: crate::semantic_search::vector_kv::PENDING_VEC_INDEX_NS

mod drain;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::AsyncDb;
use log::{debug, info, warn};
use tokio::sync::Notify;
use tokio::task::JoinSet;

use super::{DocumentText, WorkerError, WorkerHost};
use crate::semantic_search::context::{NamespaceSemantics, SemanticSearchContext};
use crate::semantic_search::vector_kv::{self, QueueEntry, QueueEntryKind};

/// Written embed entries completed per flush of the vector namespaces. Larger
/// batches mean fewer flushes (each makes level-0 files for compaction to merge);
/// smaller ones complete entries sooner. Search is unaffected either way: vectors
/// are readable as soon as they are written.
const COMPLETION_BATCH: usize = 256;

/// What processing one queue entry left to do.
enum Processed {
    /// An embed entry's vectors are written but not yet durable; it is completed
    /// with its batch.
    Written,
    /// Nothing left: a `Clear` entry, whose writes are all WAL-backed, completes
    /// itself.
    Done,
    /// Skipped: the namespace is being dropped, and the drop removes the entry.
    Dropped,
    /// The entry did not describe its document and was rewritten (or replaced
    /// meanwhile); the next pass carries out what is queued now.
    Rewritten,
    /// A write to the document is in progress; skipped, and that write's drop
    /// wakes the worker again.
    InProgress,
}

/// What [`check_entry`] found.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum EntryCheck {
    /// The entry describes its document: carry it out.
    Proceed,
    /// The entry was rewritten to describe its document (or replaced meanwhile).
    Rewritten,
    /// A write to the document is in progress: leave the entry for now.
    InProgress,
    /// The document's store is gone: leave the entry to the drop.
    StoreGone,
}

/// Compare `entry` with what its document holds now (see the module docs),
/// rewriting it when it does not describe the document. The document is read
/// only after the host shows no write to it in progress, so none is half done.
pub(crate) async fn check_entry<H: WorkerHost>(db: &AsyncDb, host: &H, entry: &QueueEntry) -> Result<EntryCheck, WorkerError> {
    if host.write_in_progress(&entry.namespace, &entry.doc_id_bytes) {
        return Ok(EntryCheck::InProgress);
    }
    let current = host.document_text(&entry.namespace, &entry.doc_id_bytes).await?;
    if matches!(current, DocumentText::StoreGone) {
        return Ok(EntryCheck::StoreGone);
    }
    Ok(if vector_kv::check_entry_against_document(db, entry, current.as_text()).await? {
        EntryCheck::Proceed
    } else {
        EntryCheck::Rewritten
    })
}

// ── Config ────────────────────────────────────────────────────────────────────

/// Tuning knobs for the async vector-index background worker.
///
/// Pass this to the store's builder,
/// [`DocStoreBuilder::vector_index_config`](crate::doc_store::DocStoreBuilder::vector_index_config).
/// Defaults are conservative values suitable for most deployments.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorIndexConfig {
    /// Seconds to sleep after a pass that contained at least one failure,
    /// before re-scanning the queue.  Default: 2.
    pub retry_wait_secs: u64,
    /// Maximum number of embedding attempts per queue entry.  Once an entry
    /// reaches this count it is skipped on every subsequent pass and must be
    /// removed manually via the admin API.  Default: 5.
    pub max_retries: u32,
    /// Maximum number of concurrent embedding calls in flight at once.
    /// Default: 6.
    pub concurrency: usize,
}

impl Default for VectorIndexConfig {
    fn default() -> Self {
        Self {
            retry_wait_secs: crate::defaults::vector_index::RETRY_WAIT_SECS,
            max_retries: crate::defaults::vector_index::MAX_RETRIES,
            concurrency: crate::defaults::vector_index::CONCURRENCY,
        }
    }
}

// ── Handle ────────────────────────────────────────────────────────────────────

/// Handle to a running [`VecIndexWorker`] background task.
///
/// Call [`shutdown`] for a clean stop; or simply drop the handle — the `Drop`
/// impl signals the shutdown flag so the task exits on its next iteration.
/// No queue entries are lost in either case.
///
/// [`shutdown`]: VecIndexWorkerHandle::shutdown
pub struct VecIndexWorkerHandle {
    shutdown: Arc<AtomicBool>,
    notify: Arc<Notify>,
    task: Option<tokio::task::JoinHandle<()>>,
    /// The partition maintenance task, which this worker wakes; stopped with it.
    maintenance: Option<super::ivf_maintenance::MaintenanceHandle>,
}

impl VecIndexWorkerHandle {
    /// Signal the worker to stop and await its exit.
    pub async fn shutdown(mut self) {
        self.shutdown.store(true, Ordering::Release);
        self.notify.notify_one();
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
        if let Some(m) = self.maintenance.take() {
            m.shutdown().await;
        }
    }
}

impl Drop for VecIndexWorkerHandle {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        self.notify.notify_one();
        // The JoinHandle is detached here; the task will exit on its next
        // iteration when it sees the shutdown flag.
    }
}

// ── Worker ────────────────────────────────────────────────────────────────────

pub(crate) struct VecIndexWorker<H> {
    db: Arc<AsyncDb>,
    ctx: Arc<SemanticSearchContext>,
    /// The stores above: their settings, and their documents and writes.
    host: Arc<H>,
    notify: Arc<Notify>,
    shutdown: Arc<AtomicBool>,
    config: Arc<VectorIndexConfig>,
}

// By hand: a derive would require `H: Clone`, and only the `Arc` is cloned.
impl<H> Clone for VecIndexWorker<H> {
    fn clone(&self) -> Self {
        Self {
            db: Arc::clone(&self.db),
            ctx: Arc::clone(&self.ctx),
            host: Arc::clone(&self.host),
            notify: Arc::clone(&self.notify),
            shutdown: Arc::clone(&self.shutdown),
            config: Arc::clone(&self.config),
        }
    }
}

impl<H: WorkerHost> VecIndexWorker<H> {
    /// Spawn the worker and return a handle.
    ///
    /// On startup the worker drains any queue entries that survived a crash
    /// (crash recovery).  It then waits on `notify` signals from write
    /// operations and processes new entries as they arrive, with a 30 s
    /// fallback poll as a safety net.
    pub fn start(
        db: Arc<AsyncDb>,
        ctx: Arc<SemanticSearchContext>,
        host: Arc<H>,
        notify: Arc<Notify>,
        config: VectorIndexConfig,
    ) -> VecIndexWorkerHandle {
        let shutdown = Arc::new(AtomicBool::new(false));
        let maintenance = super::ivf_maintenance::start(Arc::clone(&db), Arc::clone(&ctx), Arc::clone(&host));
        let worker = VecIndexWorker {
            db,
            ctx,
            host,
            notify: Arc::clone(&notify),
            shutdown: Arc::clone(&shutdown),
            config: Arc::new(config),
        };
        let task = tokio::spawn(async move { worker.run().await });
        VecIndexWorkerHandle {
            shutdown,
            notify,
            task: Some(task),
            maintenance: Some(maintenance),
        }
    }

    async fn run(self) {
        // Splits a crash interrupted are finished first: nothing may write a
        // namespace's vectors while its journal is unfinished.
        super::ivf_maintenance::recover_all(&self.db, &self.ctx, &*self.host).await;
        info!("vec index worker started — draining queue (crash recovery)");
        self.drain_queue().await;
        info!("vec index worker ready");

        loop {
            tokio::select! {
                _ = self.notify.notified() => {}
                _ = tokio::time::sleep(Duration::from_secs(30)) => {}
            }

            if self.shutdown.load(Ordering::Acquire) {
                info!("vec index worker shutting down");
                break;
            }

            self.drain_queue().await;
        }

        info!("vec index worker stopped");
    }

    /// Carry out one queue entry, after checking it against its document
    /// ([`check_against_document`](Self::check_against_document)).
    ///
    /// **Embed:** embed `text`, quantise it with both multi-bit (single embedding)
    /// and single-bit (chunked embeddings), and write the vectors. The entry is
    /// **not** completed here: it joins the pass's batch, which
    /// [`complete_written`](Self::complete_written) makes durable and then completes
    /// (see the module docs).
    ///
    /// **Clear:** delete the document's vectors and remove the tombstone.
    /// [`process_one`](Self::process_one), with an embed's duration and
    /// outcome recorded in its store's metrics. Only an embed is recorded: an
    /// entry skipped, rewritten or cleared embedded nothing.
    async fn process_timed(&self, entry: &QueueEntry, semantics: Option<&Result<Arc<NamespaceSemantics>, String>>) -> Result<Processed, WorkerError> {
        let started = std::time::Instant::now();
        let result = self.process_one(entry, semantics).await;
        match &result {
            Ok(Processed::Written) => self.host.record_embed(&entry.namespace, started.elapsed(), false),
            Err(_) if entry.kind == QueueEntryKind::Embed => self.host.record_embed(&entry.namespace, started.elapsed(), true),
            _ => {}
        }
        result
    }

    async fn process_one(&self, entry: &QueueEntry, semantics: Option<&Result<Arc<NamespaceSemantics>, String>>) -> Result<Processed, WorkerError> {
        // First, and whatever the namespace's settings: the check needs only the
        // queue and the document.
        if let Some(skip) = self.check_against_document(entry).await? {
            return Ok(skip);
        }
        match entry.kind {
            QueueEntryKind::Embed => {
                let ns = match semantics {
                    Some(Ok(ns)) => ns,
                    Some(Err(e)) => return Err(WorkerError::EmbeddingFailed(e.clone())),
                    None => return Err(WorkerError::EmbeddingFailed(format!("no settings resolved for '{}'", entry.namespace))),
                };
                // The partition was resolved at the start of the pass; a drop
                // since then marks it. No embedding call for a dropped store.
                if ns.partition.is_dropped() {
                    return Ok(Processed::Dropped);
                }
                // The network call runs outside the routing epoch; routing,
                // the write and its count update run inside it, against the
                // snapshot current at that moment (a split may have published a
                // new one while the text was being embedded).
                let (dense, chunks) = crate::semantic_search::service::embed_document_floats(&ns.config, &entry.text)
                    .await
                    .map_err(|e| WorkerError::EmbeddingFailed(e.to_string()))?;
                let _epoch = ns.partition.read_epoch().await;
                // Checked again inside the epoch, which the drop waits out
                // before removing the namespaces: a write after the removal
                // would recreate them.
                if ns.partition.is_dropped() {
                    return Ok(Processed::Dropped);
                }
                let ivf = ns.partition.snapshot();
                let vector_indexes = crate::semantic_search::service::index_embeddings(&ns.config, &*ivf, &dense, &chunks)
                    .map_err(|e| WorkerError::EmbeddingFailed(e.to_string()))?;
                let delta = vector_kv::upsert_vectors(&self.db, &entry.namespace, &entry.doc_id_bytes, &entry.text, &vector_indexes).await?;
                ivf.apply_delta(&delta);
                if ns.partition.needs_maintenance(&delta) {
                    self.ctx.request_maintenance(&entry.namespace);
                }
                Ok(Processed::Written)
            }
            QueueEntryKind::Clear => {
                // As for an embed: a clear must not write to a partition being
                // dropped.
                let partition = match semantics {
                    Some(Ok(ns)) => Some(&ns.partition),
                    _ => None,
                };
                let _epoch = match partition {
                    Some(p) => Some(p.read_epoch().await),
                    None => None,
                };
                if partition.is_some_and(|p| p.is_dropped()) || self.ctx.is_dropping(&entry.namespace) {
                    return Ok(Processed::Dropped);
                }
                let delta = vector_kv::process_clear(&self.db, &entry.namespace, &entry.doc_id_bytes).await?;
                self.ctx.apply_posting_delta(&entry.namespace, &delta);
                Ok(Processed::Done)
            }
        }
    }

    /// [`check_entry`] for the worker: `None` when the entry describes its
    /// document and should be carried out; otherwise what to report instead.
    async fn check_against_document(&self, entry: &QueueEntry) -> Result<Option<Processed>, WorkerError> {
        Ok(match check_entry(&self.db, &*self.host, entry).await? {
            EntryCheck::Proceed => None,
            EntryCheck::Rewritten => Some(Processed::Rewritten),
            EntryCheck::InProgress => Some(Processed::InProgress),
            EntryCheck::StoreGone => Some(Processed::Dropped),
        })
    }

    /// Make a batch of written embed entries durable, then complete each one.
    /// Returns `(completed, failed)`.
    ///
    /// If the sync fails, nothing is completed: every entry stays queued and the
    /// next pass redoes it. Each completion is conditional — the entry comes from
    /// this pass's snapshot, and the document may have been upserted or deleted
    /// since (see `vector_kv`'s conditional queue updates).
    ///
    /// Up to `config.concurrency` completions run at once. A completion can still
    /// wait on the WAL — the cleanup when a document vanished mid-embed, and the
    /// re-queue when it came back — and every WAL write in the database waits on
    /// one lock held across an fsync, so one at a time a batch would hold one
    /// place in that line against every concurrent REST writer. Entries in a
    /// batch are distinct documents (the queue holds one entry per document), so
    /// their completions are independent.
    async fn complete_written(&self, written: Vec<QueueEntry>) -> (usize, usize) {
        if let Err(e) = vector_kv::make_vector_writes_durable(&self.db).await {
            warn!(
                "vec index worker: could not sync the vectors of {} written entr(y/ies); \
                 leaving them queued for the next pass: {e}",
                written.len(),
            );
            return (0, written.len());
        }
        let concurrency = self.config.concurrency.max(1);
        let mut set: JoinSet<(QueueEntry, Result<crate::semantic_search::PostingDelta, crate::KVError>)> = JoinSet::new();
        let mut pending = written.into_iter();
        for entry in (&mut pending).take(concurrency) {
            let db = self.db.clone();
            set.spawn(async move {
                let result = vector_kv::complete_embed(&db, &entry).await;
                (entry, result)
            });
        }
        let (mut done, mut failed) = (0usize, 0usize);
        while let Some(joined) = set.join_next().await {
            if let Some(entry) = pending.next() {
                let db = self.db.clone();
                set.spawn(async move {
                    let result = vector_kv::complete_embed(&db, &entry).await;
                    (entry, result)
                });
            }
            let (entry, result) = match joined {
                Ok(joined) => joined,
                Err(join_err) => {
                    warn!("vec index worker: completion task panicked: {join_err}");
                    failed += 1;
                    continue;
                }
            };
            match result {
                Ok(delta) => {
                    self.ctx.apply_posting_delta(&entry.namespace, &delta);
                    done += 1;
                    debug!(
                        "vec index worker: indexed ns='{}' doc='{}'",
                        entry.namespace,
                        doc_id_display(&entry.doc_id_bytes),
                    );
                }
                Err(e) => {
                    failed += 1;
                    warn!(
                        "vec index worker: completing ns='{}' doc='{}' failed: {e}",
                        entry.namespace,
                        doc_id_display(&entry.doc_id_bytes),
                    );
                    self.increment_retry(&entry, &e.to_string()).await;
                }
            }
        }
        (done, failed)
    }

    /// Increment the retry count and record the last error for a failed queue
    /// entry — only if the entry was not replaced while it was being processed.
    async fn increment_retry(&self, entry: &QueueEntry, error: &str) {
        match vector_kv::record_queue_failure(&self.db, entry, error).await {
            Ok(Some(_)) => {}
            Ok(None) => debug!(
                "vec index worker: ns='{}' doc='{}' was updated or deleted while failing; the newer entry is kept",
                entry.namespace,
                doc_id_display(&entry.doc_id_bytes),
            ),
            Err(e) => warn!(
                "vec index worker: failed to persist retry count for \
                 ns='{}' doc='{}': {e}",
                entry.namespace,
                doc_id_display(&entry.doc_id_bytes),
            ),
        }
    }
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Display a doc-id as a UTF-8 string when possible, otherwise as hex.
fn doc_id_display(bytes: &[u8]) -> String {
    if let Ok(s) = std::str::from_utf8(bytes)
        && s.chars().all(|c| c.is_ascii_graphic() || c == ' ')
    {
        return s.to_owned();
    }
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vector_index_config_defaults() {
        let cfg = VectorIndexConfig::default();
        assert_eq!(cfg.retry_wait_secs, 2);
        assert_eq!(cfg.max_retries, 5);
        assert_eq!(cfg.concurrency, 6);
    }

    #[test]
    fn test_doc_id_display_printable_ascii() {
        assert_eq!(doc_id_display(b"my-doc-id"), "my-doc-id");
    }

    #[test]
    fn test_doc_id_display_ascii_with_space() {
        assert_eq!(doc_id_display(b"hello world"), "hello world");
    }

    #[test]
    fn test_doc_id_display_binary_falls_back_to_hex() {
        // Bytes 0x00–0x1f are not ascii_graphic, so hex path is taken.
        let bytes = [0x00u8, 0x01, 0xFF];
        assert_eq!(doc_id_display(&bytes), "0001ff");
    }

    #[test]
    fn test_doc_id_display_empty_slice() {
        assert_eq!(doc_id_display(&[]), "");
    }

    #[test]
    fn test_doc_id_display_non_utf8_is_hex() {
        // 0xFF 0xFE is not valid UTF-8.
        let bytes = [0xFFu8, 0xFE];
        assert_eq!(doc_id_display(&bytes), "fffe");
    }
}
