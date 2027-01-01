//! The REST API and the web console: every route and the handler module it goes to.

pub mod admin_indices;
pub mod admin_metrics;
pub mod admin_storage;
pub mod admin_stores;
pub mod docs;
pub mod indices;
pub mod jobs;
pub mod kv;
pub mod semantic_search;
pub mod stores;
mod ui;

use axum::{
    Router,
    routing::{delete, get, post},
};

use crate::{AppState, error::AppError};

/// Answer a CRUD request aimed at a key that a static route already claims.
///
/// `/stores/{ns}/docs/prefix` and `/stores/{ns}/kv/prefix` are scan endpoints,
/// so a record keyed `prefix` could be written but never read back. The router
/// matches the static path first, which means `parse_doc_id`'s reserved-key
/// check is never reached over HTTP and axum answers a bare `405` with no body.
/// Registering the other methods on those paths turns that into the 400 that
/// says what is actually wrong.
async fn reserved_key(axum::extract::Path(ns): axum::extract::Path<String>, uri: axum::http::Uri) -> AppError {
    let segment = uri.path().rsplit('/').next().unwrap_or_default().to_owned();
    let err = minnal_db::DocStoreError::InvalidId(format!(
        "'{segment}' is a reserved key: it collides with the /{segment} endpoint, so a record stored under it could not be read back"
    ));
    AppError::from(err).with_ns(&ns).with_id(&segment)
}

/// Encode an opaque scan cursor (raw key bytes) as a hex string for round-trip
/// through a request query parameter.
pub(crate) fn encode_cursor(key: &[u8]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(key.len() * 2);
    for b in key {
        let _ = write!(s, "{:02x}", b);
    }
    s
}

/// Decode a hex scan cursor (as produced by [`encode_cursor`]) back into raw key
/// bytes. Returns a 400-class error on malformed input.
pub(crate) fn decode_cursor(s: &str) -> Result<Vec<u8>, AppError> {
    // Byte-level decode (`hex_to_bytes`): slicing the `str` at byte offsets
    // panicked on multi-byte input, and the server aborts on panic.
    minnal_db::hex_to_bytes(s).ok_or_else(|| minnal_db::DocStoreError::InvalidId("cursor must be an even-length string of hex digits".into()).into())
}

/// Every route of the REST API, over `state`, and the web console at `/ui/`.
pub fn router(state: AppState) -> Router {
    Router::new()
        // ── Admin / storage diagnostics (read) ───────────────────────────────
        .route("/admin/storage/health", get(admin_storage::health))
        .route("/admin/storage/stats", get(admin_storage::stats))
        .route("/admin/storage/ops-metrics", get(admin_storage::ops_metrics))
        .route("/admin/storage/ops-metrics/by-namespace", get(admin_storage::ops_metrics_by_namespace))
        .route("/admin/storage/stores/{ns}/ops-metrics", get(admin_storage::ops_metrics_ns))
        .route("/admin/storage/wal", get(admin_storage::wal))
        // ── Metrics history (rates and latencies from system_metrics) ────────
        .route("/admin/metrics/history", get(admin_metrics::engine_history))
        .route("/admin/metrics/stores/{ns}/history", get(admin_metrics::store_history))
        .route("/admin/storage/vector-index-wal", get(admin_storage::vector_index_wal))
        .route("/admin/storage/lsm", get(admin_storage::lsm))
        .route("/admin/storage/value-log", get(admin_storage::value_log))
        .route("/admin/storage/value-log/{ns}/segments", get(admin_storage::value_log_segments))
        .route("/admin/storage/namespaces", get(admin_storage::namespaces))
        .route("/admin/storage/namespaces/physical", get(admin_storage::physical_namespaces))
        // Admin / storage — per-namespace engine metadata (doc or KV, unified)
        .route("/admin/storage/stores/{ns}/kv-meta", get(admin_storage::store_kv_meta))
        // Admin / storage — system namespace
        .route("/admin/storage/system/stores", get(admin_storage::system_stores))
        .route("/admin/storage/system/stores/{ns}/meta", get(admin_storage::system_store_meta))
        .route("/admin/storage/index-waste", get(admin_storage::index_waste))
        // Admin / storage — operations (write)
        .route("/admin/storage/gc", post(admin_storage::trigger_gc))
        .route("/admin/storage/gc/wal", post(admin_storage::trigger_gc_wal))
        .route("/admin/storage/compact", post(admin_storage::trigger_compact))
        .route("/admin/storage/index-checkpoint", post(admin_storage::trigger_index_checkpoint))
        // ── Admin / indices — global monitoring ──────────────────────────────
        .route("/admin/indices/progress", get(admin_indices::progress_all))
        .route("/admin/indices/vector/queue/summary", get(admin_indices::vector_queue_summary))
        .route("/admin/indices/vector/queue/retried", get(admin_indices::vector_queue_retried))
        .route("/admin/indices/vector/query-cache", delete(admin_indices::vector_query_cache_clear))
        .route("/admin/indices/vector/corruption-metrics", get(admin_indices::vector_corruption_metrics))
        .route("/admin/indices/vector/settings", get(admin_indices::vector_server_settings))
        // Admin / indices — per-namespace monitoring & operations
        .route("/admin/indices/{ns}/progress", get(admin_indices::progress_ns))
        .route(
            "/admin/indices/{ns}/vector/corruption-metrics",
            get(admin_indices::vector_corruption_metrics_ns),
        )
        .route("/admin/indices/{ns}/attribute/reindex-all", post(admin_indices::attribute_reindex_all))
        .route("/admin/indices/{ns}/attribute/drop-all", delete(admin_indices::attribute_drop_all))
        .route(
            "/admin/indices/{ns}/attribute/{field}/reindex/{doc_id}",
            post(admin_indices::attribute_reindex_doc),
        )
        .route("/admin/indices/{ns}/{field}/blob-stats", get(admin_indices::field_blob_stats))
        // Admin / indices — field-index health and repair
        .route("/admin/indices/{ns}/health", get(admin_indices::index_health))
        .route("/admin/indices/{ns}/rowmap", get(admin_indices::rowmap_stats))
        .route("/admin/indices/{ns}/attribute/{field}/repair", post(admin_indices::attribute_repair))
        .route("/admin/indices/{ns}/vector/reindex-all", post(admin_indices::vector_reindex_all))
        .route("/admin/indices/{ns}/vector/reindex/{doc_id}", post(admin_indices::vector_reindex_doc))
        .route("/admin/indices/{ns}/vector/reindex-failed", post(admin_indices::vector_reindex_failed))
        .route("/admin/indices/{ns}/vector/drop-all", delete(admin_indices::vector_drop_all))
        // Admin / indices — vector partition and its health
        .route("/admin/indices/{ns}/vector/partition", get(admin_indices::vector_partition))
        .route("/admin/indices/{ns}/vector/postings", get(admin_indices::vector_postings))
        .route("/admin/indices/{ns}/vector/centres", get(admin_indices::vector_centres))
        .route("/admin/indices/{ns}/vector/rebuild", post(admin_indices::vector_rebuild))
        .route("/admin/indices/{ns}/vector/recall-check", get(admin_indices::vector_recall_check))
        .route("/admin/indices/{ns}/vector/probe-trace", get(admin_indices::vector_probe_trace))
        .route("/admin/indices/{ns}/vector/history", get(admin_indices::vector_history))
        // Admin / indices — vector queue inspection
        .route("/admin/indices/{ns}/vector/queue", get(admin_indices::vector_queue_by_namespace))
        .route(
            "/admin/indices/{ns}/vector/queue/retried",
            get(admin_indices::vector_queue_retried_by_namespace),
        )
        .route(
            "/admin/indices/{ns}/vector/queue/{doc_id}",
            get(admin_indices::vector_queue_get_entry).delete(admin_indices::vector_queue_delete_entry),
        )
        .route(
            "/admin/indices/{ns}/vector/queue/{doc_id}/retry",
            post(admin_indices::vector_queue_retry_entry),
        )
        // ── Index jobs and the lifecycle audit log ────────────────────────────
        .route("/admin/jobs", get(jobs::live_jobs))
        .route("/admin/stores/{ns}/jobs", get(jobs::store_jobs))
        .route("/admin/stores/{ns}/jobs/{job}", delete(jobs::cancel_job))
        .route("/admin/lifecycle/audit", get(jobs::lifecycle_audit))
        // ── Admin / store schema & data management ────────────────────────────
        .route("/admin/stores/{ns}/schema/export", get(admin_stores::export_schema))
        .route("/admin/stores/import", post(admin_stores::import_schema))
        .route("/admin/stores/{ns}/row-count", get(admin_stores::row_count))
        // ── Store lifecycle (unified: doc + KV, dispatched on store_type) ──────
        .route("/stores", get(stores::list).post(stores::create))
        .route("/stores/{ns}", delete(stores::drop_store))
        .route("/stores/{ns}/schema", get(stores::get_schema).patch(stores::amend_schema))
        // ── Index management (doc stores) ─────────────────────────────────────
        .route("/stores/{ns}/indices", get(indices::list_indices).post(indices::add_index))
        .route("/stores/{ns}/indices/vector", delete(indices::drop_vector_index))
        .route("/stores/{ns}/indices/{field}", delete(indices::drop_index))
        // ── Document CRUD (doc stores) ────────────────────────────────────────
        .route("/stores/{ns}/docs/{id}", get(docs::get_doc).put(docs::put_doc).delete(docs::delete_doc))
        .route("/stores/{ns}/docs", get(docs::range_query))
        // `prefix` is a reserved key for str stores — see `reserved_key`.
        .route("/stores/{ns}/docs/prefix", get(docs::prefix_scan).put(reserved_key).delete(reserved_key))
        .route("/stores/{ns}/query", post(docs::index_query))
        // ── Semantic search (doc stores) ──────────────────────────────────────
        .route("/stores/{ns}/semantic-search", post(semantic_search::query))
        .route("/stores/{ns}/semantic-search/filtered", post(semantic_search::query_filtered))
        // ── KV CRUD (KV stores) ───────────────────────────────────────────────
        .route("/stores/{ns}/kv/{key}", get(kv::get_kv).put(kv::put_kv).delete(kv::delete_kv))
        .route("/stores/{ns}/kv", get(kv::range_kv))
        // `prefix` and `semantic-search` are reserved keys — see `reserved_key`.
        .route("/stores/{ns}/kv/prefix", get(kv::prefix_scan_kv).put(reserved_key).delete(reserved_key))
        // ── KV semantic search (KV stores) ────────────────────────────────────
        .route(
            "/stores/{ns}/kv/semantic-search",
            post(kv::search_kv_semantic).get(reserved_key).put(reserved_key).delete(reserved_key),
        )
        // ── The web console ───────────────────────────────────────────────────
        .merge(ui::router())
        .with_state(state)
}

#[cfg(test)]
mod cursor_tests {
    use super::*;

    /// A cursor is request input, so malformed ones must be a 400, never a panic
    /// — the release profile aborts the whole server on panic. Byte-slicing the
    /// `str` panicked on `aéb` (even length, but `é` is two bytes).
    #[test]
    fn a_malformed_cursor_is_an_error_not_a_panic() {
        for bad in ["aéb", "éé", "+f+f", "zz", "abc"] {
            assert!(decode_cursor(bad).is_err(), "'{bad}' must be rejected");
        }
        assert_eq!(decode_cursor("00ff").unwrap(), vec![0x00, 0xff]);
        assert_eq!(decode_cursor(&encode_cursor(b"key\x01")).unwrap(), b"key\x01".to_vec());
    }
}
