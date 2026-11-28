//! The stored metrics history: rates, operation latencies and gauges over a
//! window, read from the samples the metrics recorder keeps in
//! `system_metrics`.
//!
//! ```text
//! GET /admin/metrics/history                → the whole engine (?window_s=)
//! GET /admin/metrics/stores/{ns}/history    → one store, its vector companions included (?window_s=)
//! ```
//!
//! `window_s` is how far back to read, in seconds (default 3,600, at most the
//! retention). The answer holds one list per metric, each with a value per
//! point; `at_ms` says when each point ends and `span_ms` how long it covers.
//! A point spans at least `step_ms`, which grows with the window so that a
//! window comes back as at most a few hundred points. `runs` lists each run of
//! the server in the window: a restart starts a new one, and no point spans it.

use std::time::Duration;

use axum::{
    Json,
    extract::{Path, Query, State},
};
use minnal_db::metrics::Scope;
use serde::Deserialize;

use crate::{AppState, error::AppError};

/// The window read when none is given.
const DEFAULT_WINDOW_S: u64 = 3600;

/// `?window_s=`.
#[derive(Debug, Deserialize)]
pub struct HistoryParams {
    /// How far back to read, in seconds.
    #[serde(default)]
    window_s: Option<u64>,
}

impl HistoryParams {
    fn window(&self) -> Duration {
        Duration::from_secs(self.window_s.unwrap_or(DEFAULT_WINDOW_S).max(1))
    }
}

/// `GET /admin/metrics/history` — the engine's history.
pub async fn engine_history(State(state): State<AppState>, Query(params): Query<HistoryParams>) -> Result<Json<minnal_db::MetricsHistory>, AppError> {
    Ok(Json(state.store.metrics_history(Scope::Engine, params.window()).await?))
}

/// `GET /admin/metrics/stores/{ns}/history` — one store's history.
pub async fn store_history(
    State(state): State<AppState>,
    Path(ns): Path<String>,
    Query(params): Query<HistoryParams>,
) -> Result<Json<minnal_db::MetricsHistory>, AppError> {
    state
        .store
        .metrics_history(Scope::Store(ns.clone()), params.window())
        .await
        .map(Json)
        .map_err(|e| AppError::from(e).with_ns(&ns))
}
