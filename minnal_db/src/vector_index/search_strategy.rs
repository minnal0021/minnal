//! How a search reads the vector index: the strategies a namespace's search
//! settings name ([`SearchSpec`](super::vector_settings::SearchSpec)), each
//! with its name as the schema and the config file write it.

use crate::defaults;
use serde::{Deserialize, Serialize};

/// How far a search reads (`Filtered-Search-Design.md` → Part 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProbeStrategy {
    /// Read the `max_probes` nearest postings and stop.
    Fixed,
    /// Read the `max_probes` nearest postings, then keep reading, nearest
    /// first, until Pass 1 has `first_pass_top_k` documents (matching ones,
    /// with a predicate) or has read `probe_ceiling` postings.
    Adaptive,
}

impl ProbeStrategy {
    /// The strategy named `name` (`"fixed"` or `"adaptive"`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "fixed" => Some(Self::Fixed),
            "adaptive" => Some(Self::Adaptive),
            _ => None,
        }
    }

    /// The strategy's name, as the schema and the config file write it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Adaptive => "adaptive",
        }
    }
}

impl Default for ProbeStrategy {
    fn default() -> Self {
        Self::from_name(defaults::semantic_search::search_defaults::PROBE_STRATEGY).expect("the default probe strategy is a valid name")
    }
}

impl std::fmt::Display for ProbeStrategy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}
