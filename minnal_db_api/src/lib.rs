//! minnal's REST API and its web console as an axum [`Router`](axum::Router), over
//! a store that is already open.
//!
//! The `minnal_db_api` program serves it. A program that embeds `minnal_db` can
//! serve it too, which gives the console, and tools that speak the REST API, access
//! to a database that only one program at a time can open. Here the API is under
//! `/engine` and the console at `/engine/ui/`:
//!
//! ```no_run
//! # async fn f() -> Result<(), Box<dyn std::error::Error>> {
//! use minnal_db::{DocStore, config_file::ConfigFile};
//! use minnal_db_api::{AppState, router};
//!
//! let config = ConfigFile::default();
//! let store = DocStore::builder(config.db_path()).config_file(&config).open().await?;
//! let api = router(AppState::new(store.clone(), Some(config.semantic_search_config())));
//! let app = axum::Router::new().nest("/engine", api);
//!
//! let listener = tokio::net::TcpListener::bind("127.0.0.1:8080").await?;
//! axum::serve(listener, app).await?;
//! store.shutdown().await?;
//! # Ok(()) }
//! ```
//!
//! **The API has no authentication, and can delete documents and stores.** The
//! program that serves it decides who can reach it.

mod error;
mod id;
mod limits;
mod routes;
mod state;

pub use routes::router;
pub use state::AppState;
