//! The vector index as stores describe it. `vector_settings` holds each store's
//! settings and `search_strategy` the strategies its search settings name. A
//! store's schema carries them with or without semantic search compiled, so
//! they sit outside `semantic_search`, which runs on them.

pub mod search_strategy;
pub mod vector_settings;
