//! The `minnal_db_api` server: reads the config file, sets up logging, opens
//! the document store with every background worker, serves the REST routes of
//! the `minnal_db_api` library and shuts the store down cleanly on SIGINT or
//! SIGTERM.

mod config;
mod config_report;

use std::sync::Arc;

use config::DocStoreApiConfig;
use minnal_db::DocStore;
use minnal_db_api::{AppState, router};
use tracing::{error, info};

/// jemalloc, not the system allocator: under concurrent load glibc malloc keeps
/// much of the memory it frees resident, and searches ran slower with it
/// (`minnal_db/QUICKSTART.md`, "Choosing a memory allocator").
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (cfg, raw_toml) = load_config();

    let log_dir = cfg.log_dir();
    std::fs::create_dir_all(&log_dir)?;
    let file_appender = tracing_appender::rolling::daily(&log_dir, "minnal_db_api.log");
    let (non_blocking, _guard) = tracing_appender::non_blocking(file_appender);

    // `minnal_db` logs exclusively through the `log` facade (it has no direct
    // `tracing` dependency). Those records only reach the subscriber below via
    // the `log` → `tracing` bridge that `.init()` installs — which exists only
    // because `tracing-subscriber`'s default `tracing-log` feature is enabled.
    // Do NOT disable that feature (e.g. via `default-features = false`) without
    // installing the bridge another way, or all engine logs go silent.
    use tracing_subscriber::prelude::*;
    tracing_subscriber::registry()
        .with(tracing_subscriber::fmt::layer())
        .with(tracing_subscriber::fmt::layer().with_writer(non_blocking).with_ansi(false))
        .with(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| cfg.log_level().parse().unwrap_or_else(|_| "info".parse().unwrap())),
        )
        .init();

    info!(
        db_path    = %cfg.db_path().display(),
        listen     = %cfg.listen_addr(),
        "starting minnal_db_api",
    );

    // Dump the effective configuration (with per-value source) so a deployment can be
    // debugged from the log without guessing which knob actually took effect.
    config_report::log_config_table(&cfg, raw_toml.as_ref());

    let service = cfg.file.semantic_search_config();
    let supported = cfg.file.semantic_search.supported_models();
    info!(
        models = %if supported.is_empty() {
            "any the embedding service serves".to_string()
        } else {
            supported.iter().map(|(m, d)| format!("{m} ({d}-d)")).collect::<Vec<_>>().join(", ")
        },
        "semantic search enabled",
    );

    // The same open as an embedded store's: every worker, the vector worker
    // and the lifecycle governor start here, and the governor finishes
    // whatever a crash left part-way. Each namespace picks its model and
    // grows its own partition; the server only lists the allowed models, if
    // any.
    let store = DocStore::builder(cfg.db_path()).config_file(&cfg.file).open().await?;
    info!(
        "loaded {} store schema(s) from {}",
        store.schemas().len(),
        minnal_db::doc_store::SCHEMA_NAMESPACE
    );

    let app = router(AppState::new(Arc::clone(&store), Some(service)));
    let listener = tokio::net::TcpListener::bind(cfg.listen_addr()).await?;
    info!("listening on http://{}", cfg.listen_addr());

    axum::serve(listener, app).with_graceful_shutdown(shutdown_signal()).await?;

    // Index jobs still running stop with the process; the governor resumes
    // them at the next start, from their records.
    // Stop all background workers (vec-index, GC, WAL GC, LSM compaction,
    // index checkpoint, TTL) and flush all in-memory state to disk.
    if let Err(e) = store.shutdown().await {
        error!("error during store shutdown: {e}");
    }

    info!("shutdown complete");
    Ok(())
}

/// Resolves on SIGINT (Ctrl-C) or SIGTERM.
async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c().await.expect("failed to install Ctrl-C handler");
    };

    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to install SIGTERM handler")
            .recv()
            .await;
    };

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }

    info!("shutdown signal received — draining connections (Ctrl-C again to force exit)");

    // The handler stays installed, so without this a second Ctrl-C would be
    // swallowed while a slow shutdown runs. Forcing exit is crash-equivalent:
    // WAL-backed writes replay at the next start, and vector work not yet
    // completed is still queued and is redone by the vector worker.
    tokio::spawn(async {
        if tokio::signal::ctrl_c().await.is_ok() {
            error!("second Ctrl-C — exiting without a clean shutdown");
            std::process::exit(130);
        }
    });
}

/// Resolve and load configuration.
///
/// Priority:
/// 1. First positional CLI argument: `minnal_db_api /path/to/config.toml`
/// 2. `MINNAL_CONFIG_FILE` environment variable
/// 3. All built-in defaults (no file required)
///
/// Returns the resolved config plus the file parsed as a plain [`toml::Table`] (the
/// second element is `None` when no file was given, or if the raw re-parse fails),
/// used by [`config_report`] to report each value's source.
fn load_config() -> (DocStoreApiConfig, Option<toml::Table>) {
    let config_path = std::env::args().nth(1).or_else(|| std::env::var("MINNAL_CONFIG_FILE").ok());

    match config_path {
        Some(path) => {
            let p = std::path::Path::new(&path);
            match DocStoreApiConfig::from_file(p) {
                Ok(cfg) => {
                    info!("loaded config from '{path}'");
                    // Re-parse the raw file to a plain table so the startup report can
                    // tell which keys were actually set vs left at their default.
                    let raw = std::fs::read_to_string(p).ok().and_then(|s| toml::from_str::<toml::Table>(&s).ok());
                    (cfg, raw)
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
        }
        None => {
            info!("no config file specified — using built-in defaults");
            (DocStoreApiConfig::default(), None)
        }
    }
}
