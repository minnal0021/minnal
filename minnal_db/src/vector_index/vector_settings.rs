//! A namespace's vector-index settings: the embedding model and dimension, how
//! documents are chunked, the code widths, and the search defaults.
//!
//! They live in the store's schema (`vector_index` in [`DocStoreSchema`] and
//! [`KvStoreSchema`]) rather than in the engine config, so each namespace
//! describes its own index. Two types:
//!
//! - [`VectorIndexSpec`] is what a schema file or a request carries: every field
//!   optional, unknown keys rejected (a misspelt key fails rather than being
//!   ignored).
//! - [`VectorIndexSettings`] is the resolved, validated form the engine uses.
//!
//! When semantic search is first enabled, omitted fields are filled with the
//! built-in defaults and the filled-in spec is what is saved, so a schema read
//! back always shows the values in force and a later change of default never
//! changes an existing namespace.
//!
//! Mutability, once a namespace has settings:
//!
//! | Fields | Rule |
//! |---|---|
//! | `embedding_model`, `embedding_dim`, `chunking.*` | fixed: they decide what the stored vectors are |
//! | `quantisation.*` | read-only: only the current value is accepted |
//! | `search.*` | changeable at any time; also overridable per request |
//! | `maintenance.*` | changeable at any time (later splits and merges use the new values) |
//!
//! The defaults filled in at enable time are the built-in ones below unless the
//! server configures others ([`IndexDefaults`], from the TOML's
//! `[semantic_search.maintenance]` and `[semantic_search.search_defaults]`).
//!
//! [`DocStoreSchema`]: crate::doc_store::DocStoreSchema
//! [`KvStoreSchema`]: crate::doc_store::schema::kv::KvStoreSchema

use crate::defaults;
use serde::{Deserialize, Serialize};

pub use super::search_strategy::{FilterStrategy, ProbeStrategy};

/// A vector-index setting that was rejected. The document store reports these
/// as the matching [`SchemaError`](crate::doc_store::error::SchemaError) variants.
#[derive(Debug, thiserror::Error)]
pub enum VectorSettingsError {
    /// A `vector_index` setting is out of range or malformed.
    #[error("vector_index.{field} {reason}")]
    Invalid { field: &'static str, reason: String },

    /// A request tried to change a vector-index setting that is fixed for the
    /// namespace's life (model, dimension, chunking) or read-only (code widths).
    #[error("vector_index.{field} is {current} for this namespace and cannot be changed (requested {requested})")]
    Fixed {
        field: &'static str,
        current: String,
        requested: String,
    },

    /// The namespace has never had semantic search enabled, so it has no
    /// vector-index settings to update.
    #[error("namespace '{namespace}' has no vector index settings; enable semantic search first")]
    NotConfigured { namespace: String },
}

/// Longest accepted model name.
pub const MAX_EMBEDDING_MODEL_LEN: usize = 64;
/// Smallest dimension the rotation supports.
pub const MIN_EMBEDDING_DIM: u32 = 8;
/// Largest accepted dimension.
pub const MAX_EMBEDDING_DIM: u32 = 4096;
/// Largest accepted chunk window, in sentences.
pub const MAX_WINDOW_SIZE: u32 = 64;
/// The Pass-1 code widths a namespace can choose when it first enables semantic
/// search; fixed for the namespace's life after that, like the chunking.
pub const PASS1_WIDTHS: [u8; 3] = [1, 2, 4];
/// Code width of Pass-2 (whole-document) codes. Read-only.
pub const PASS2_BITS: u8 = defaults::schema_vector_index::PASS2_BITS;
/// What Pass-2 codes are encoded against. Read-only: only the zero centre
/// (`Dynamic-RaBitQ-Index-Design.md` → M2c).
pub const PASS2_CENTRE: &str = "zero";
/// Largest accepted `min_probes` / `max_probes`. A search probes at most the
/// namespace's posting count, so this is a ceiling, not tied to any centroid
/// file.
pub const MAX_PROBES: u32 = 4096;
/// Largest accepted Pass-1 cut.
pub const MAX_FIRST_PASS_TOP_K: u32 = 10_000;
/// Largest accepted result count (the API's result-limit cap).
pub const MAX_TOP_K: u32 = 1000;
/// Accepted `target_posting_size` range.
pub const MIN_TARGET_POSTING_SIZE: u32 = 16;
/// Accepted `target_posting_size` range.
pub const MAX_TARGET_POSTING_SIZE: u32 = 65_536;
/// Largest accepted `reassign_range`.
pub const MAX_REASSIGN_RANGE: u32 = 1024;

/// A real-valued setting (a share or a factor). Compared by bit pattern so the
/// settings can stay `Eq`; validation keeps it finite.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Ratio(pub f64);

impl PartialEq for Ratio {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for Ratio {}

impl std::fmt::Display for Ratio {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

// ── Spec: what a schema or a request carries ─────────────────────────────────

/// A namespace's vector-index settings as written in a schema or a request.
/// Every field is optional; see the [module docs](self) for defaults and rules.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VectorIndexSpec {
    /// Embedding model the service is asked for. Lower-cased on save.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_model: Option<String>,
    /// Embedding dimension (the `dimensions` sent to the service).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_dim: Option<u32>,
    /// How documents are split into Pass-1 chunks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunking: Option<ChunkingSpec>,
    /// Code widths (read-only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantisation: Option<QuantisationSpec>,
    /// Search defaults.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search: Option<SearchSpec>,
    /// How the namespace's partition is maintained (splits, reassignment, merges).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub maintenance: Option<MaintenanceSpec>,
}

/// Document chunking: sentence windows of `window_size`, advancing by
/// `sliding_size`. Queries are not chunked.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChunkingSpec {
    /// Sentences per chunk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_size: Option<u32>,
    /// Sentences the window advances by.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sliding_size: Option<u32>,
}

/// Code widths of the two passes. `pass1_bits` is chosen when semantic search is
/// first enabled and fixed after that; `pass2_bits` is read-only.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantisationSpec {
    /// Bits per dimension of Pass-1 (chunk) codes: 1 (default), 2 or 4. Fixed once
    /// set; changing it needs a new store (or namespace), since every chunk would
    /// have to be embedded again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pass1_bits: Option<u8>,
    /// Bits per dimension of Pass-2 (whole-document) codes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pass2_bits: Option<u8>,
    /// Seed of the rotation codes are computed in, as a hex string
    /// (`"0x6d696e6e616c0001"`; a JSON number would lose precision above 2^53).
    /// Fixed once set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation_seed: Option<String>,
    /// What Pass-2 (whole-document) codes are encoded against: `"zero"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pass2_centre: Option<String>,
}

/// Search settings: the namespace's defaults, or one request's overrides.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchSpec {
    /// Floor on the postings (clusters) a query probes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_probes: Option<u32>,
    /// Postings (clusters) a query probes: its nearest this many, or every
    /// posting of a namespace with fewer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_probes: Option<u32>,
    /// Candidates Pass 1 hands to Pass 2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_pass_top_k: Option<u32>,
    /// Results returned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// Whether a search may read past `max_probes` to find enough candidates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe_strategy: Option<ProbeStrategy>,
    /// The most postings an adaptive search reads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe_ceiling: Option<u32>,
    /// How a search with a predicate applies it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_strategy: Option<FilterStrategy>,
    /// Share of the final score taken from a document's best chunk (0 to 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk_weight: Option<Ratio>,
}

/// How a namespace's partition is maintained: the split and merge limits, the
/// reassignment range, and SPTAG's balanced 2-means parameters
/// (`Dynamic-RaBitQ-Index-Design.md` → M3, *M3 split algorithm (LIRE)*).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaintenanceSpec {
    /// Target posting size in chunks: a posting splits above twice this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_posting_size: Option<u32>,
    /// Nearest postings re-checked after a split (0 = only the split posting).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reassign_range: Option<u32>,
    /// A posting merges at `round(2 · target · merge_ratio)` chunks or fewer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merge_ratio: Option<Ratio>,
    /// Move a chunk only when its code shows it is clearly closer to the new
    /// posting: the estimated gain must exceed the code's error bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skip_uncertain_moves: Option<bool>,
    /// Balanced 2-means: members sampled per iteration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_samples: Option<u32>,
    /// Balanced 2-means: random starting pairs tried.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_init_trials: Option<u32>,
    /// Balanced 2-means: iteration cap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_max_iters: Option<u32>,
    /// Balanced 2-means: the balance weight is at most `1 / (factor · samples)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_lambda_factor: Option<Ratio>,
}

// ── Settings: resolved and validated ─────────────────────────────────────────

/// Resolved, validated vector-index settings of one namespace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorIndexSettings {
    /// Lower-cased embedding model name.
    pub embedding_model: String,
    /// Embedding dimension.
    pub embedding_dim: u32,
    /// Sentences per document chunk.
    pub window_size: u32,
    /// Sentences the chunk window advances by.
    pub sliding_size: u32,
    /// Pass-1 code width, one of [`PASS1_WIDTHS`]; fixed once set.
    pub pass1_bits: u8,
    /// Pass-2 code width (always [`PASS2_BITS`]).
    pub pass2_bits: u8,
    /// Seed of the rotation codes are computed in.
    pub rotation_seed: u64,
    /// What Pass-2 codes are encoded against (always [`PASS2_CENTRE`]).
    pub pass2_centre: String,
    /// Search defaults.
    pub search: SearchSettings,
    /// Partition maintenance.
    pub maintenance: MaintenanceSettings,
}

/// Resolved partition-maintenance settings (see [`MaintenanceSpec`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaintenanceSettings {
    /// Target posting size in chunks.
    pub target_posting_size: u32,
    /// Nearest postings re-checked after a split.
    pub reassign_range: u32,
    /// Merge limit as a share of the split limit.
    pub merge_ratio: Ratio,
    /// Skip moves whose gain is within the code's error bound.
    pub skip_uncertain_moves: bool,
    /// Balanced 2-means: members sampled per iteration.
    pub split_samples: u32,
    /// Balanced 2-means: random starting pairs tried.
    pub split_init_trials: u32,
    /// Balanced 2-means: iteration cap.
    pub split_max_iters: u32,
    /// Balanced 2-means: balance factor.
    pub split_lambda_factor: Ratio,
}

impl Default for MaintenanceSettings {
    fn default() -> Self {
        Self {
            target_posting_size: defaults::semantic_search::maintenance::TARGET_POSTING_SIZE,
            reassign_range: defaults::semantic_search::maintenance::REASSIGN_RANGE,
            merge_ratio: Ratio(defaults::semantic_search::maintenance::MERGE_RATIO),
            skip_uncertain_moves: defaults::semantic_search::maintenance::SKIP_UNCERTAIN_MOVES,
            split_samples: defaults::semantic_search::maintenance::SPLIT_SAMPLES,
            split_init_trials: defaults::semantic_search::maintenance::SPLIT_INIT_TRIALS,
            split_max_iters: defaults::semantic_search::maintenance::SPLIT_MAX_ITERS,
            split_lambda_factor: Ratio(defaults::semantic_search::maintenance::SPLIT_LAMBDA_FACTOR),
        }
    }
}

impl MaintenanceSettings {
    /// A posting holding more chunks than this splits.
    pub fn split_limit(&self) -> u32 {
        2 * self.target_posting_size
    }

    /// A posting holding this many chunks or fewer merges.
    pub fn merge_limit(&self) -> u32 {
        (f64::from(self.split_limit()) * self.merge_ratio.0).round() as u32
    }

    /// What the partition's maintenance runs with.
    #[cfg(feature = "semantic-search")]
    pub fn ops(&self) -> crate::semantic_search::ivf_split::MaintenanceOps {
        crate::semantic_search::ivf_split::MaintenanceOps {
            split_limit: u64::from(self.split_limit()),
            merge_limit: u64::from(self.merge_limit()),
            reassign_range: self.reassign_range as usize,
            skip_uncertain_moves: self.skip_uncertain_moves,
            params: crate::semantic_search::cluster::split::SplitParams {
                samples: self.split_samples as usize,
                init_trials: self.split_init_trials as usize,
                max_iters: self.split_max_iters as usize,
                lambda_factor: self.split_lambda_factor.0,
            },
        }
    }

    /// Check every range.
    pub fn validate(&self) -> Result<(), VectorSettingsError> {
        check_range(
            "maintenance.target_posting_size",
            self.target_posting_size,
            MIN_TARGET_POSTING_SIZE,
            MAX_TARGET_POSTING_SIZE,
        )?;
        check_range("maintenance.reassign_range", self.reassign_range, 0, MAX_REASSIGN_RANGE)?;
        let r = self.merge_ratio.0;
        if !(r.is_finite() && r > 0.0 && r < 0.5) {
            return Err(invalid(
                "maintenance.merge_ratio",
                format!("must be greater than 0 and below 0.5 (a merged posting must stay under the split limit), got {r}"),
            ));
        }
        check_range("maintenance.split_samples", self.split_samples, 2, 1_000_000)?;
        check_range("maintenance.split_init_trials", self.split_init_trials, 1, 100)?;
        check_range("maintenance.split_max_iters", self.split_max_iters, 1, 10_000)?;
        let f = self.split_lambda_factor.0;
        if !(f.is_finite() && f > 0.0) {
            return Err(invalid("maintenance.split_lambda_factor", format!("must be greater than 0, got {f}")));
        }
        Ok(())
    }
}

impl MaintenanceSpec {
    /// Apply these values over `base` (unset fields keep `base`'s) and validate.
    pub fn apply(&self, base: MaintenanceSettings) -> Result<MaintenanceSettings, VectorSettingsError> {
        let m = MaintenanceSettings {
            target_posting_size: self.target_posting_size.unwrap_or(base.target_posting_size),
            reassign_range: self.reassign_range.unwrap_or(base.reassign_range),
            merge_ratio: self.merge_ratio.unwrap_or(base.merge_ratio),
            skip_uncertain_moves: self.skip_uncertain_moves.unwrap_or(base.skip_uncertain_moves),
            split_samples: self.split_samples.unwrap_or(base.split_samples),
            split_init_trials: self.split_init_trials.unwrap_or(base.split_init_trials),
            split_max_iters: self.split_max_iters.unwrap_or(base.split_max_iters),
            split_lambda_factor: self.split_lambda_factor.unwrap_or(base.split_lambda_factor),
        };
        m.validate()?;
        Ok(m)
    }

    /// `true` when no field is set.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// The defaults a namespace's settings are filled with when it first enables
/// semantic search. Built-in unless the server configures others; after that
/// the namespace owns its values, so a later change of default never changes
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IndexDefaults {
    /// Search defaults.
    pub search: SearchSettings,
    /// Maintenance defaults.
    pub maintenance: MaintenanceSettings,
}

impl IndexDefaults {
    /// Check both halves.
    pub fn validate(&self) -> Result<(), VectorSettingsError> {
        self.search.validate()?;
        self.maintenance.validate()
    }
}

/// Resolved search settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchSettings {
    /// Floor on the postings a query probes.
    pub min_probes: u32,
    /// Postings a query probes (its nearest).
    pub max_probes: u32,
    /// Candidates Pass 1 hands to Pass 2.
    pub first_pass_top_k: u32,
    /// Results returned.
    pub top_k: u32,
    /// Whether a search may read past `max_probes`.
    pub probe_strategy: ProbeStrategy,
    /// The most postings an adaptive search reads; at least `max_probes`.
    pub probe_ceiling: u32,
    /// How a search with a predicate applies it.
    pub filter_strategy: FilterStrategy,
    /// Share of the final score taken from a document's best chunk; the rest
    /// is its whole-document score. 0 ranks by the whole document alone.
    pub chunk_weight: Ratio,
}

impl Default for SearchSettings {
    fn default() -> Self {
        Self {
            min_probes: defaults::semantic_search::search_defaults::MIN_PROBES,
            max_probes: defaults::semantic_search::search_defaults::MAX_PROBES,
            first_pass_top_k: defaults::semantic_search::search_defaults::FIRST_PASS_TOP_K,
            top_k: defaults::semantic_search::search_defaults::TOP_K,
            probe_strategy: ProbeStrategy::default(),
            probe_ceiling: defaults::semantic_search::search_defaults::PROBE_CEILING,
            filter_strategy: FilterStrategy::default(),
            chunk_weight: Ratio(defaults::semantic_search::search_defaults::CHUNK_WEIGHT),
        }
    }
}

fn invalid(field: &'static str, reason: impl Into<String>) -> VectorSettingsError {
    VectorSettingsError::Invalid {
        field,
        reason: reason.into(),
    }
}

fn check_range(field: &'static str, value: u32, min: u32, max: u32) -> Result<(), VectorSettingsError> {
    if value < min || value > max {
        return Err(invalid(field, format!("must be between {min} and {max}, got {value}")));
    }
    Ok(())
}

/// Lower-case and check a model name.
fn normalise_model(model: &str) -> Result<String, VectorSettingsError> {
    let m = model.trim().to_lowercase();
    if m.is_empty() {
        return Err(invalid("embedding_model", "must not be empty"));
    }
    if m.len() > MAX_EMBEDDING_MODEL_LEN {
        return Err(invalid(
            "embedding_model",
            format!("must be at most {MAX_EMBEDDING_MODEL_LEN} characters, got {}", m.len()),
        ));
    }
    if let Some(c) = m
        .chars()
        .find(|c| !(c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-')))
    {
        return Err(invalid(
            "embedding_model",
            format!("may only contain a-z, 0-9, '.', '_' and '-', got {c:?} in {model:?}"),
        ));
    }
    Ok(m)
}

fn check_dim(dim: u32) -> Result<(), VectorSettingsError> {
    check_range("embedding_dim", dim, MIN_EMBEDDING_DIM, MAX_EMBEDDING_DIM)?;
    if !dim.is_multiple_of(2) {
        return Err(invalid("embedding_dim", format!("must be even (the rotation needs it), got {dim}")));
    }
    Ok(())
}

fn check_chunking(window: u32, sliding: u32) -> Result<(), VectorSettingsError> {
    check_range("chunking.window_size", window, 1, MAX_WINDOW_SIZE)?;
    if sliding < 1 || sliding > window {
        return Err(invalid(
            "chunking.sliding_size",
            format!("must be between 1 and window_size ({window}), got {sliding}; a larger step would skip sentences"),
        ));
    }
    Ok(())
}

/// Parse a `"0x…"` hex seed (1 to 16 hex digits).
fn parse_seed(s: &str) -> Result<u64, VectorSettingsError> {
    let digits = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).ok_or_else(|| {
        invalid(
            "quantisation.rotation_seed",
            format!("must be a hex string like \"0x6d696e6e616c0001\", got {s:?}"),
        )
    })?;
    if digits.is_empty() || digits.len() > 16 {
        return Err(invalid("quantisation.rotation_seed", format!("must have 1 to 16 hex digits, got {s:?}")));
    }
    u64::from_str_radix(digits, 16).map_err(|_| invalid("quantisation.rotation_seed", format!("is not hex: {s:?}")))
}

/// A seed as the schema writes it.
pub fn format_seed(seed: u64) -> String {
    format!("0x{seed:016x}")
}

fn check_bits(pass1: u8, pass2: u8) -> Result<(), VectorSettingsError> {
    if !PASS1_WIDTHS.contains(&pass1) {
        return Err(invalid(
            "quantisation.pass1_bits",
            format!("must be one of {PASS1_WIDTHS:?}, got {pass1}"),
        ));
    }
    if pass2 != PASS2_BITS {
        return Err(invalid(
            "quantisation.pass2_bits",
            format!("is read-only and must be {PASS2_BITS}, got {pass2}"),
        ));
    }
    Ok(())
}

impl SearchSettings {
    /// Check every range, `min_probes ≤ max_probes ≤ probe_ceiling` and
    /// `top_k ≤ first_pass_top_k`.
    pub fn validate(&self) -> Result<(), VectorSettingsError> {
        // max first: an omitted min_probes is derived from it (see `resolve`).
        check_range("search.max_probes", self.max_probes, 1, MAX_PROBES)?;
        check_range("search.min_probes", self.min_probes, 1, MAX_PROBES)?;
        if self.min_probes > self.max_probes {
            return Err(invalid(
                "search.min_probes",
                format!("must be at most max_probes ({}), got {}", self.max_probes, self.min_probes),
            ));
        }
        check_range("search.first_pass_top_k", self.first_pass_top_k, 1, MAX_FIRST_PASS_TOP_K)?;
        check_range("search.top_k", self.top_k, 1, MAX_TOP_K)?;
        if self.top_k > self.first_pass_top_k {
            return Err(invalid(
                "search.top_k",
                format!(
                    "must be at most first_pass_top_k ({}), got {}; Pass 2 can only return what Pass 1 hands it",
                    self.first_pass_top_k, self.top_k
                ),
            ));
        }
        check_range("search.probe_ceiling", self.probe_ceiling, 1, MAX_PROBES)?;
        if self.probe_ceiling < self.max_probes {
            return Err(invalid(
                "search.probe_ceiling",
                format!("must be at least max_probes ({}), got {}", self.max_probes, self.probe_ceiling),
            ));
        }
        // Written so that NaN fails too.
        if !(0.0..=1.0).contains(&self.chunk_weight.0) {
            return Err(invalid(
                "search.chunk_weight",
                format!("must be between 0 and 1, got {}", self.chunk_weight),
            ));
        }
        Ok(())
    }
}

impl SearchSpec {
    /// Apply these values over `base` (unset fields keep `base`'s) and validate
    /// the result. Used for `UpdateVectorSearch` and for per-request overrides.
    ///
    /// An omitted `probe_ceiling` is raised to a `max_probes` set above it, so
    /// raising `max_probes` alone never makes a request invalid.
    pub fn apply(&self, base: SearchSettings) -> Result<SearchSettings, VectorSettingsError> {
        let max_probes = self.max_probes.unwrap_or(base.max_probes);
        let s = SearchSettings {
            min_probes: self.min_probes.unwrap_or(base.min_probes),
            max_probes,
            first_pass_top_k: self.first_pass_top_k.unwrap_or(base.first_pass_top_k),
            top_k: self.top_k.unwrap_or(base.top_k),
            probe_strategy: self.probe_strategy.unwrap_or(base.probe_strategy),
            probe_ceiling: self.probe_ceiling.unwrap_or(base.probe_ceiling.max(max_probes)),
            filter_strategy: self.filter_strategy.unwrap_or(base.filter_strategy),
            chunk_weight: self.chunk_weight.unwrap_or(base.chunk_weight),
        };
        s.validate()?;
        Ok(s)
    }

    /// `true` when no field is set.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

impl VectorIndexSpec {
    /// Fill omitted fields with the built-in defaults and validate.
    pub fn resolve(&self) -> Result<VectorIndexSettings, VectorSettingsError> {
        self.resolve_with(&IndexDefaults::default())
    }

    /// Fill omitted fields with `defaults` (and the built-in model, dimension,
    /// chunking and code widths) and validate.
    pub fn resolve_with(&self, defaults: &IndexDefaults) -> Result<VectorIndexSettings, VectorSettingsError> {
        let d = &defaults.search;
        let chunking = self.chunking.unwrap_or_default();
        let quantisation = self.quantisation.clone().unwrap_or_default();
        let search = self.search.unwrap_or_default();
        // A default never makes a valid request invalid: an omitted slide,
        // result count or probe bound is held to its partner field (window 1
        // alone is window 1 slide 1; a cut of 50 alone returns at most 50;
        // max_probes 4 alone probes at least 1, min_probes 2000 alone at most
        // 2000; the probe ceiling is at least max_probes). Values the caller
        // gives are checked as given.
        let window_size = chunking.window_size.unwrap_or(defaults::schema_vector_index::WINDOW_SIZE);
        let first_pass_top_k = search.first_pass_top_k.unwrap_or(d.first_pass_top_k);
        let (min_probes, max_probes) = match (search.min_probes, search.max_probes) {
            (Some(min), Some(max)) => (min, max),
            (Some(min), None) => (min, d.max_probes.max(min)),
            (None, Some(max)) => (d.min_probes.min(max), max),
            (None, None) => (d.min_probes, d.max_probes),
        };
        let settings = VectorIndexSettings {
            embedding_model: normalise_model(self.embedding_model.as_deref().unwrap_or(defaults::schema_vector_index::EMBEDDING_MODEL))?,
            embedding_dim: self.embedding_dim.unwrap_or(defaults::schema_vector_index::EMBEDDING_DIM),
            window_size,
            sliding_size: chunking
                .sliding_size
                .unwrap_or(defaults::schema_vector_index::SLIDING_SIZE.min(window_size)),
            pass1_bits: quantisation.pass1_bits.unwrap_or(defaults::schema_vector_index::PASS1_BITS),
            pass2_bits: quantisation.pass2_bits.unwrap_or(PASS2_BITS),
            rotation_seed: match &quantisation.rotation_seed {
                Some(s) => parse_seed(s)?,
                None => defaults::schema_vector_index::ROTATION_SEED,
            },
            pass2_centre: quantisation.pass2_centre.clone().unwrap_or_else(|| PASS2_CENTRE.to_string()),
            search: SearchSettings {
                min_probes,
                max_probes,
                first_pass_top_k,
                top_k: search.top_k.unwrap_or(d.top_k.min(first_pass_top_k)),
                probe_strategy: search.probe_strategy.unwrap_or(d.probe_strategy),
                probe_ceiling: search.probe_ceiling.unwrap_or(d.probe_ceiling.max(max_probes)),
                filter_strategy: search.filter_strategy.unwrap_or(d.filter_strategy),
                chunk_weight: search.chunk_weight.unwrap_or(d.chunk_weight),
            },
            maintenance: self.maintenance.unwrap_or_default().apply(defaults.maintenance)?,
        };
        settings.validate()?;
        Ok(settings)
    }

    /// Combine this request with settings a namespace already has: a fixed or
    /// read-only field may be omitted or repeated but not changed; search
    /// fields may change. Returns the resulting settings.
    pub fn merge_onto(&self, current: &VectorIndexSettings) -> Result<VectorIndexSettings, VectorSettingsError> {
        fn fixed<T: PartialEq + std::fmt::Display>(field: &'static str, requested: Option<T>, current: T) -> Result<(), VectorSettingsError> {
            match requested {
                Some(r) if r != current => Err(VectorSettingsError::Fixed {
                    field,
                    current: current.to_string(),
                    requested: r.to_string(),
                }),
                _ => Ok(()),
            }
        }
        if let Some(m) = &self.embedding_model {
            fixed("embedding_model", Some(normalise_model(m)?), current.embedding_model.clone())?;
        }
        fixed("embedding_dim", self.embedding_dim, current.embedding_dim)?;
        let chunking = self.chunking.unwrap_or_default();
        fixed("chunking.window_size", chunking.window_size, current.window_size)?;
        fixed("chunking.sliding_size", chunking.sliding_size, current.sliding_size)?;
        let quantisation = self.quantisation.clone().unwrap_or_default();
        fixed("quantisation.pass1_bits", quantisation.pass1_bits, current.pass1_bits)?;
        fixed("quantisation.pass2_bits", quantisation.pass2_bits, current.pass2_bits)?;
        fixed(
            "quantisation.pass2_centre",
            quantisation.pass2_centre.clone(),
            current.pass2_centre.clone(),
        )?;
        if let Some(seed) = &quantisation.rotation_seed {
            let seed = parse_seed(seed)?;
            if seed != current.rotation_seed {
                return Err(VectorSettingsError::Fixed {
                    field: "quantisation.rotation_seed",
                    current: format_seed(current.rotation_seed),
                    requested: format_seed(seed),
                });
            }
        }
        Ok(VectorIndexSettings {
            search: self.search.unwrap_or_default().apply(current.search)?,
            maintenance: self.maintenance.unwrap_or_default().apply(current.maintenance)?,
            ..current.clone()
        })
    }
}

impl VectorIndexSettings {
    /// Check every field and the cross-field rules.
    pub fn validate(&self) -> Result<(), VectorSettingsError> {
        normalise_model(&self.embedding_model)?;
        check_dim(self.embedding_dim)?;
        check_chunking(self.window_size, self.sliding_size)?;
        check_bits(self.pass1_bits, self.pass2_bits)?;
        if self.pass2_centre != PASS2_CENTRE {
            return Err(invalid(
                "quantisation.pass2_centre",
                format!("is read-only and must be \"{PASS2_CENTRE}\", got {:?}", self.pass2_centre),
            ));
        }
        self.search.validate()?;
        self.maintenance.validate()
    }

    /// The fully filled-in spec, as saved in a schema.
    pub fn to_spec(&self) -> VectorIndexSpec {
        VectorIndexSpec {
            embedding_model: Some(self.embedding_model.clone()),
            embedding_dim: Some(self.embedding_dim),
            chunking: Some(ChunkingSpec {
                window_size: Some(self.window_size),
                sliding_size: Some(self.sliding_size),
            }),
            quantisation: Some(QuantisationSpec {
                pass1_bits: Some(self.pass1_bits),
                pass2_bits: Some(self.pass2_bits),
                rotation_seed: Some(format_seed(self.rotation_seed)),
                pass2_centre: Some(self.pass2_centre.clone()),
            }),
            search: Some(SearchSpec {
                min_probes: Some(self.search.min_probes),
                max_probes: Some(self.search.max_probes),
                first_pass_top_k: Some(self.search.first_pass_top_k),
                top_k: Some(self.search.top_k),
                probe_strategy: Some(self.search.probe_strategy),
                probe_ceiling: Some(self.search.probe_ceiling),
                filter_strategy: Some(self.search.filter_strategy),
                chunk_weight: Some(self.search.chunk_weight),
            }),
            maintenance: Some(MaintenanceSpec {
                target_posting_size: Some(self.maintenance.target_posting_size),
                reassign_range: Some(self.maintenance.reassign_range),
                merge_ratio: Some(self.maintenance.merge_ratio),
                skip_uncertain_moves: Some(self.maintenance.skip_uncertain_moves),
                split_samples: Some(self.maintenance.split_samples),
                split_init_trials: Some(self.maintenance.split_init_trials),
                split_max_iters: Some(self.maintenance.split_max_iters),
                split_lambda_factor: Some(self.maintenance.split_lambda_factor),
            }),
        }
    }
}

/// The settings a schema's `vector_index` resolves to, or the defaults when it
/// has none.
pub(crate) fn resolve_or_default(spec: Option<&VectorIndexSpec>) -> Result<VectorIndexSettings, VectorSettingsError> {
    spec.cloned().unwrap_or_default().resolve()
}

/// The `vector_index` to save when semantic search is (first) enabled with
/// `requested`: merged onto what the schema already holds, or resolved from
/// the defaults when it holds nothing yet.
pub(crate) fn settle(
    existing: Option<&VectorIndexSpec>,
    requested: Option<&VectorIndexSpec>,
    defaults: &IndexDefaults,
) -> Result<VectorIndexSpec, VectorSettingsError> {
    let requested = requested.cloned().unwrap_or_default();
    let settings = match existing {
        Some(e) => requested.merge_onto(&e.resolve()?)?,
        None => requested.resolve_with(defaults)?,
    };
    Ok(settings.to_spec())
}

/// The `vector_index` to save after an `UpdateVectorSearch`: `search` and
/// `maintenance` applied over the namespace's current settings, everything else
/// unchanged.
pub(crate) fn update_search(
    existing: Option<&VectorIndexSpec>,
    namespace: &str,
    search: &SearchSpec,
    maintenance: Option<&MaintenanceSpec>,
) -> Result<VectorIndexSpec, VectorSettingsError> {
    let current = existing
        .ok_or_else(|| VectorSettingsError::NotConfigured {
            namespace: namespace.to_owned(),
        })?
        .resolve()?;
    let maintenance = maintenance.copied().unwrap_or_default();
    if search.is_empty() && maintenance.is_empty() {
        return Err(invalid(
            "search",
            "update must set at least one search or maintenance setting (for example max_probes or target_posting_size)",
        ));
    }
    Ok(VectorIndexSettings {
        search: search.apply(current.search)?,
        maintenance: maintenance.apply(current.maintenance)?,
        ..current
    }
    .to_spec())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(json: &str) -> VectorIndexSpec {
        serde_json::from_str(json).unwrap()
    }

    fn err_field(r: Result<VectorIndexSettings, VectorSettingsError>) -> &'static str {
        match r.unwrap_err() {
            VectorSettingsError::Invalid { field, .. } | VectorSettingsError::Fixed { field, .. } => field,
            other => panic!("unexpected error {other:?}"),
        }
    }

    #[test]
    fn rotation_seed_is_hex_fixed_and_defaults_to_the_pinned_value() {
        let s = VectorIndexSpec::default().resolve().unwrap();
        assert_eq!(s.rotation_seed, defaults::schema_vector_index::ROTATION_SEED);
        let filled = s.to_spec();
        assert_eq!(filled.quantisation.as_ref().unwrap().rotation_seed.as_deref(), Some("0x6d696e6e616c0001"));
        assert_eq!(filled.resolve().unwrap().rotation_seed, defaults::schema_vector_index::ROTATION_SEED);
        assert_eq!(spec(r#"{"quantisation":{"rotation_seed":"0X1F"}}"#).resolve().unwrap().rotation_seed, 31);
        for bad in [r#""31""#, r#""0x""#, r#""0xZZ""#, r#""0x11112222333344445""#] {
            assert_eq!(
                err_field(spec(&format!(r#"{{"quantisation":{{"rotation_seed":{bad}}}}}"#)).resolve()),
                "quantisation.rotation_seed",
                "{bad}"
            );
        }
        assert_eq!(
            err_field(spec(r#"{"quantisation":{"rotation_seed":"0x2"}}"#).merge_onto(&s)),
            "quantisation.rotation_seed"
        );
        assert!(spec(r#"{"quantisation":{"rotation_seed":"0x6D696E6E616C0001"}}"#).merge_onto(&s).is_ok());
    }

    #[test]
    fn pass2_centre_is_read_only_zero() {
        let s = VectorIndexSpec::default().resolve().unwrap();
        assert_eq!(s.pass2_centre, "zero");
        assert_eq!(s.to_spec().quantisation.unwrap().pass2_centre.as_deref(), Some("zero"));
        assert!(spec(r#"{"quantisation":{"pass2_centre":"zero"}}"#).resolve().is_ok());
        assert_eq!(
            err_field(spec(r#"{"quantisation":{"pass2_centre":"nearest"}}"#).resolve()),
            "quantisation.pass2_centre"
        );
        assert_eq!(
            err_field(spec(r#"{"quantisation":{"pass2_centre":"nearest"}}"#).merge_onto(&s)),
            "quantisation.pass2_centre"
        );
        assert!(spec(r#"{"quantisation":{"pass2_centre":"zero"}}"#).merge_onto(&s).is_ok());
    }

    #[test]
    fn empty_spec_resolves_to_the_defaults() {
        let s = VectorIndexSpec::default().resolve().unwrap();
        assert_eq!(s.embedding_model, "gemma");
        assert_eq!(s.embedding_dim, 768);
        assert_eq!((s.window_size, s.sliding_size), (4, 2));
        assert_eq!((s.pass1_bits, s.pass2_bits), (1, 8));
        assert_eq!(
            s.search,
            SearchSettings {
                min_probes: 1,
                max_probes: 256,
                first_pass_top_k: 1000,
                top_k: 100,
                probe_strategy: ProbeStrategy::Adaptive,
                probe_ceiling: 4096,
                filter_strategy: FilterStrategy::Auto,
                chunk_weight: Ratio(0.0),
            }
        );
    }

    #[test]
    fn to_spec_round_trips_and_fills_every_field() {
        let s = spec(r#"{"embedding_model":"Qwen","chunking":{"window_size":6}}"#).resolve().unwrap();
        let filled = s.to_spec();
        assert_eq!(filled.embedding_model.as_deref(), Some("qwen"));
        assert_eq!(filled.chunking.unwrap().sliding_size, Some(2));
        assert_eq!(filled.search.unwrap().top_k, Some(100));
        assert_eq!(filled.resolve().unwrap(), s);
        let json = serde_json::to_string(&filled).unwrap();
        assert_eq!(serde_json::from_str::<VectorIndexSpec>(&json).unwrap(), filled);
    }

    #[test]
    fn unknown_keys_are_rejected() {
        assert!(serde_json::from_str::<VectorIndexSpec>(r#"{"embeding_model":"gemma"}"#).is_err());
        assert!(serde_json::from_str::<VectorIndexSpec>(r#"{"chunking":{"windowsize":4}}"#).is_err());
        assert!(serde_json::from_str::<VectorIndexSpec>(r#"{"search":{"nprobes":4}}"#).is_err());
        assert!(serde_json::from_str::<VectorIndexSpec>(r#"{"embedding_dim":-8}"#).is_err());
    }

    #[test]
    fn model_rules() {
        assert_eq!(
            spec(r#"{"embedding_model":"  E5-Large.v2_x "}"#).resolve().unwrap().embedding_model,
            "e5-large.v2_x"
        );
        for bad in [r#""""#, r#""   ""#, r#""gem ma""#, r#""gemma/x""#, r#""gémma""#] {
            assert_eq!(
                err_field(spec(&format!(r#"{{"embedding_model":{bad}}}"#)).resolve()),
                "embedding_model",
                "{bad}"
            );
        }
        let long = "a".repeat(MAX_EMBEDDING_MODEL_LEN + 1);
        assert_eq!(
            err_field(spec(&format!(r#"{{"embedding_model":"{long}"}}"#)).resolve()),
            "embedding_model"
        );
        let ok = "a".repeat(MAX_EMBEDDING_MODEL_LEN);
        assert!(spec(&format!(r#"{{"embedding_model":"{ok}"}}"#)).resolve().is_ok());
    }

    #[test]
    fn dimension_rules_at_the_edges() {
        for ok in [8, 10, 768, 4096] {
            assert!(spec(&format!(r#"{{"embedding_dim":{ok}}}"#)).resolve().is_ok(), "{ok}");
        }
        for bad in [0, 6, 7, 9, 767, 4097, 4098] {
            assert_eq!(
                err_field(spec(&format!(r#"{{"embedding_dim":{bad}}}"#)).resolve()),
                "embedding_dim",
                "{bad}"
            );
        }
    }

    #[test]
    fn chunking_rules_at_the_edges() {
        let c = |w: u32, s: u32| spec(&format!(r#"{{"chunking":{{"window_size":{w},"sliding_size":{s}}}}}"#)).resolve();
        assert!(c(1, 1).is_ok());
        assert!(c(64, 64).is_ok());
        assert!(c(4, 4).is_ok());
        assert_eq!(err_field(c(0, 1)), "chunking.window_size");
        assert_eq!(err_field(c(65, 2)), "chunking.window_size");
        assert_eq!(err_field(c(4, 0)), "chunking.sliding_size");
        assert_eq!(err_field(c(4, 5)), "chunking.sliding_size");
        // An omitted slide defaults to at most the window.
        assert_eq!(spec(r#"{"chunking":{"window_size":1}}"#).resolve().unwrap().sliding_size, 1);
        assert_eq!(spec(r#"{"chunking":{"window_size":3}}"#).resolve().unwrap().sliding_size, 2);
    }

    #[test]
    fn pass1_bits_take_the_supported_widths_and_pass2_bits_are_read_only() {
        assert!(spec(r#"{"quantisation":{"pass1_bits":1,"pass2_bits":8}}"#).resolve().is_ok());
        for bits in PASS1_WIDTHS {
            let s = spec(&format!(r#"{{"quantisation":{{"pass1_bits":{bits}}}}}"#)).resolve().unwrap();
            assert_eq!(s.pass1_bits, bits);
        }
        for bits in [0, 3, 5, 8] {
            assert_eq!(
                err_field(spec(&format!(r#"{{"quantisation":{{"pass1_bits":{bits}}}}}"#)).resolve()),
                "quantisation.pass1_bits",
                "{bits}"
            );
        }
        assert_eq!(
            err_field(spec(r#"{"quantisation":{"pass2_bits":4}}"#).resolve()),
            "quantisation.pass2_bits"
        );
    }

    #[test]
    fn search_rules_at_the_edges() {
        let s = |n: u32, f: u32, k: u32| spec(&format!(r#"{{"search":{{"max_probes":{n},"first_pass_top_k":{f},"top_k":{k}}}}}"#)).resolve();
        assert!(s(1, 1, 1).is_ok());
        assert!(s(MAX_PROBES, MAX_FIRST_PASS_TOP_K, MAX_TOP_K).is_ok());
        assert!(s(64, 100, 100).is_ok());
        assert_eq!(err_field(s(0, 1000, 100)), "search.max_probes");
        assert_eq!(err_field(s(MAX_PROBES + 1, 1000, 100)), "search.max_probes");
        assert_eq!(err_field(s(64, 1000, 0)), "search.top_k");
        assert_eq!(err_field(s(64, 2000, MAX_TOP_K + 1)), "search.top_k");
        assert_eq!(err_field(s(64, 0, 1)), "search.first_pass_top_k");
        assert_eq!(err_field(s(64, MAX_FIRST_PASS_TOP_K + 1, 100)), "search.first_pass_top_k");
        assert_eq!(err_field(s(64, 50, 100)), "search.top_k");
        // An omitted top_k defaults to at most the cut; an explicit one is checked.
        assert_eq!(spec(r#"{"search":{"first_pass_top_k":50}}"#).resolve().unwrap().search.top_k, 50);
        assert_eq!(
            err_field(spec(r#"{"search":{"first_pass_top_k":0}}"#).resolve()),
            "search.first_pass_top_k"
        );
    }

    #[test]
    fn merge_keeps_fixed_and_read_only_fields() {
        let current = spec(r#"{"embedding_model":"qwen","chunking":{"window_size":6,"sliding_size":3}}"#)
            .resolve()
            .unwrap();
        // Omitted or repeated (any case) is fine.
        assert_eq!(VectorIndexSpec::default().merge_onto(&current).unwrap(), current);
        assert_eq!(
            spec(r#"{"embedding_model":"QWEN","embedding_dim":768}"#).merge_onto(&current).unwrap(),
            current
        );
        // Any change is rejected and names the field.
        for (json, field) in [
            (r#"{"embedding_model":"gemma"}"#, "embedding_model"),
            (r#"{"embedding_dim":1024}"#, "embedding_dim"),
            (r#"{"chunking":{"window_size":4}}"#, "chunking.window_size"),
            (r#"{"chunking":{"sliding_size":2}}"#, "chunking.sliding_size"),
            (r#"{"quantisation":{"pass2_bits":4}}"#, "quantisation.pass2_bits"),
            (r#"{"quantisation":{"pass1_bits":2}}"#, "quantisation.pass1_bits"),
        ] {
            assert_eq!(err_field(spec(json).merge_onto(&current)), field, "{json}");
        }
        // Search settings change, and are still validated.
        let merged = spec(r#"{"search":{"max_probes":64}}"#).merge_onto(&current).unwrap();
        assert_eq!(merged.search.max_probes, 64);
        assert_eq!(merged.window_size, 6);
        assert_eq!(err_field(spec(r#"{"search":{"top_k":2000}}"#).merge_onto(&current)), "search.top_k");
    }

    #[test]
    fn a_fixed_field_error_says_what_and_why() {
        let current = VectorIndexSpec::default().resolve().unwrap();
        let e = spec(r#"{"chunking":{"window_size":8}}"#).merge_onto(&current).unwrap_err().to_string();
        assert!(e.contains("chunking.window_size") && e.contains('4') && e.contains('8'), "{e}");
        let e = spec(r#"{"chunking":{"window_size":4,"sliding_size":6}}"#)
            .resolve()
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("chunking.sliding_size") && e.contains("window_size (4)") && e.contains('6'),
            "{e}"
        );
    }

    #[test]
    fn probe_rules_at_the_edges() {
        let search = |json: &str| spec(&format!(r#"{{"search":{json}}}"#)).resolve().map(|s| s.search);
        let probes = |json: &str| search(json).map(|s| (s.min_probes, s.max_probes));
        assert_eq!(err_field(spec(r#"{"search":{"max_probes":0}}"#).resolve()), "search.max_probes");
        assert_eq!(
            err_field(spec(&format!(r#"{{"search":{{"max_probes":{}}}}}"#, MAX_PROBES + 1)).resolve()),
            "search.max_probes"
        );
        assert_eq!(search(r#"{"max_probes":1}"#).unwrap().max_probes, 1);
        assert_eq!(err_field(spec(r#"{"search":{"min_probes":0}}"#).resolve()), "search.min_probes");
        assert_eq!(probes(r#"{"min_probes":8,"max_probes":8}"#).unwrap(), (8, 8));
        assert_eq!(
            err_field(spec(r#"{"search":{"min_probes":9,"max_probes":8}}"#).resolve()),
            "search.min_probes"
        );
        // An omitted bound is held to the given one; given ones are checked as given.
        assert_eq!(probes(r#"{"min_probes":2000}"#).unwrap(), (2000, 2000));
        assert_eq!(probes(r#"{"max_probes":4}"#).unwrap(), (1, 4));
        // Overrides are checked on the values in effect.
        let base = SearchSettings::default();
        let over = |min, max| {
            SearchSpec {
                min_probes: min,
                max_probes: max,
                ..Default::default()
            }
            .apply(base)
        };
        assert!(over(Some(2000), None).is_err());
        assert_eq!(over(Some(64), Some(64)).unwrap().min_probes, 64);
        // Unknown search fields fail to parse.
        for field in ["n_probes", "probe_budget_entries", "probe_budget_fraction", "probe_budget_floor"] {
            assert!(serde_json::from_str::<VectorIndexSpec>(&format!(r#"{{"search":{{"{field}":64}}}}"#)).is_err());
        }
    }

    /// The best chunk's share is 0 unless set, lies in [0, 1], and a request's
    /// value replaces the namespace's.
    #[test]
    fn chunk_weight_rules() {
        let weight = |json: &str| spec(&format!(r#"{{"search":{json}}}"#)).resolve().map(|s| s.search.chunk_weight.0);
        assert_eq!(weight("{}").unwrap(), 0.0);
        for ok in [0.0, 0.5, 1.0] {
            assert_eq!(weight(&format!(r#"{{"chunk_weight":{ok}}}"#)).unwrap(), ok);
        }
        for bad in ["-0.1", "1.1"] {
            let e = weight(&format!(r#"{{"chunk_weight":{bad}}}"#)).unwrap_err().to_string();
            assert!(e.contains("search.chunk_weight"), "{e}");
        }
        let set = |w: Option<f64>, base: f64| {
            let base = SearchSettings {
                chunk_weight: Ratio(base),
                ..SearchSettings::default()
            };
            SearchSpec {
                chunk_weight: w.map(Ratio),
                ..Default::default()
            }
            .apply(base)
            .map(|s| s.chunk_weight.0)
        };
        assert_eq!(set(None, 0.5).unwrap(), 0.5);
        assert_eq!(set(Some(0.0), 0.5).unwrap(), 0.0);
        assert!(set(Some(f64::NAN), 0.5).is_err());
    }

    /// The strategy is adaptive by default and names parse both ways; the
    /// ceiling lies in [1, MAX_PROBES] and is at least `max_probes`, and one
    /// left out is raised to a `max_probes` above it, never made an error.
    #[test]
    fn probe_strategy_and_ceiling_rules() {
        let search = |json: &str| spec(&format!(r#"{{"search":{json}}}"#)).resolve().map(|s| s.search);
        let d = search("{}").unwrap();
        assert_eq!((d.probe_strategy, d.probe_ceiling), (ProbeStrategy::Adaptive, 4096));
        assert_eq!(search(r#"{"probe_strategy":"fixed"}"#).unwrap().probe_strategy, ProbeStrategy::Fixed);
        assert!(serde_json::from_str::<VectorIndexSpec>(r#"{"search":{"probe_strategy":"wide"}}"#).is_err());
        assert_eq!(d.filter_strategy, FilterStrategy::Auto);
        assert_eq!(search(r#"{"filter_strategy":"exact"}"#).unwrap().filter_strategy, FilterStrategy::Exact);
        assert!(serde_json::from_str::<VectorIndexSpec>(r#"{"search":{"filter_strategy":"post"}}"#).is_err());
        for s in [FilterStrategy::Auto, FilterStrategy::Exact, FilterStrategy::Inline] {
            assert_eq!(FilterStrategy::from_name(s.name()), Some(s));
        }
        for s in [ProbeStrategy::Fixed, ProbeStrategy::Adaptive] {
            assert_eq!(ProbeStrategy::from_name(s.name()), Some(s));
        }
        assert_eq!(err_field(spec(r#"{"search":{"probe_ceiling":0}}"#).resolve()), "search.probe_ceiling");
        assert_eq!(
            err_field(spec(&format!(r#"{{"search":{{"probe_ceiling":{}}}}}"#, MAX_PROBES + 1)).resolve()),
            "search.probe_ceiling"
        );
        assert_eq!(
            err_field(spec(r#"{"search":{"max_probes":64,"probe_ceiling":32}}"#).resolve()),
            "search.probe_ceiling"
        );
        assert_eq!(search(r#"{"max_probes":64,"probe_ceiling":64}"#).unwrap().probe_ceiling, 64);
        // An override of the ceiling alone is checked against max_probes in effect.
        let base = SearchSettings::default();
        let over = |max_probes, probe_ceiling| {
            SearchSpec {
                max_probes,
                probe_ceiling,
                ..Default::default()
            }
            .apply(base)
        };
        assert!(over(None, Some(100)).is_err(), "below the default max_probes of 256");
        assert_eq!(over(Some(64), Some(100)).unwrap().probe_ceiling, 100);
        // A namespace whose ceiling is below a requested max_probes takes the
        // request's max_probes as its ceiling.
        let low = SearchSettings { probe_ceiling: 300, ..base };
        let raised = SearchSpec {
            max_probes: Some(1000),
            ..Default::default()
        }
        .apply(low)
        .unwrap();
        assert_eq!(raised.probe_ceiling, 1000);
    }

    #[test]
    fn search_spec_apply_overrides_only_what_it_sets() {
        let base = SearchSettings::default();
        assert_eq!(SearchSpec::default().apply(base).unwrap(), base);
        let s = SearchSpec {
            max_probes: Some(16),
            ..Default::default()
        }
        .apply(base)
        .unwrap();
        assert_eq!(s, SearchSettings { max_probes: 16, ..base });
        // The cross-field rule is checked on the values in effect.
        assert!(
            SearchSpec {
                first_pass_top_k: Some(10),
                ..Default::default()
            }
            .apply(base)
            .is_err()
        );
        assert!(
            SearchSpec {
                first_pass_top_k: Some(10),
                top_k: Some(10),
                ..Default::default()
            }
            .apply(base)
            .is_ok()
        );
    }

    #[test]
    fn update_search_changes_only_search_and_needs_settings() {
        let current = settle(None, Some(&spec(r#"{"embedding_model":"qwen"}"#)), &IndexDefaults::default()).unwrap();
        let updated = update_search(
            Some(&current),
            "ns",
            &SearchSpec {
                top_k: Some(10),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let (a, b) = (current.resolve().unwrap(), updated.resolve().unwrap());
        assert_eq!(b.search, SearchSettings { top_k: 10, ..a.search });
        assert_eq!(b.embedding_model, a.embedding_model);
        assert!(matches!(
            update_search(
                None,
                "ns",
                &SearchSpec {
                    top_k: Some(10),
                    ..Default::default()
                },
                None
            ),
            Err(VectorSettingsError::NotConfigured { .. })
        ));
        assert!(update_search(Some(&current), "ns", &SearchSpec::default(), None).is_err());
        assert!(
            update_search(
                Some(&current),
                "ns",
                &SearchSpec {
                    max_probes: Some(0),
                    ..Default::default()
                },
                None
            )
            .is_err()
        );
    }

    #[test]
    fn settle_fills_defaults_first_time_and_merges_after() {
        let first = settle(None, Some(&spec(r#"{"embedding_model":"qwen"}"#)), &IndexDefaults::default()).unwrap();
        assert_eq!(first.chunking.unwrap().window_size, Some(4));
        // A later enable may omit everything, or change only search settings.
        assert_eq!(settle(Some(&first), None, &IndexDefaults::default()).unwrap(), first);
        let again = settle(Some(&first), Some(&spec(r#"{"search":{"max_probes":4}}"#)), &IndexDefaults::default()).unwrap();
        assert_eq!(again.search.unwrap().max_probes, Some(4));
        assert!(settle(Some(&first), Some(&spec(r#"{"embedding_model":"gemma"}"#)), &IndexDefaults::default()).is_err());
    }

    #[test]
    fn configured_defaults_fill_a_new_namespace_and_are_then_owned_by_it() {
        let defaults = IndexDefaults {
            search: SearchSettings {
                max_probes: 200,
                ..SearchSettings::default()
            },
            maintenance: MaintenanceSettings {
                target_posting_size: 256,
                skip_uncertain_moves: true,
                ..MaintenanceSettings::default()
            },
        };
        let saved = settle(None, None, &defaults).unwrap();
        let s = saved.resolve().unwrap();
        assert_eq!(s.search.max_probes, 200);
        assert_eq!((s.maintenance.target_posting_size, s.maintenance.skip_uncertain_moves), (256, true));
        // Later defaults never change a namespace that has settings.
        let again = settle(Some(&saved), None, &IndexDefaults::default()).unwrap();
        assert_eq!(again.resolve().unwrap(), s);
        // A request's own values win over the defaults.
        let req = spec(r#"{"maintenance":{"target_posting_size":64},"search":{"max_probes":90}}"#);
        let r = settle(None, Some(&req), &defaults).unwrap().resolve().unwrap();
        assert_eq!((r.maintenance.target_posting_size, r.search.max_probes), (64, 90));
    }

    #[test]
    fn maintenance_limits_follow_the_target_and_ratio() {
        let m = MaintenanceSettings::default();
        assert_eq!((m.split_limit(), m.merge_limit()), (256, 22));
        let m = MaintenanceSettings {
            target_posting_size: 256,
            ..m
        };
        assert_eq!((m.split_limit(), m.merge_limit()), (512, 43));
    }

    #[test]
    fn maintenance_values_are_validated() {
        for (json, field) in [
            (r#"{"maintenance":{"target_posting_size":8}}"#, "maintenance.target_posting_size"),
            (r#"{"maintenance":{"reassign_range":5000}}"#, "maintenance.reassign_range"),
            (r#"{"maintenance":{"merge_ratio":0.5}}"#, "maintenance.merge_ratio"),
            (r#"{"maintenance":{"merge_ratio":0}}"#, "maintenance.merge_ratio"),
            (r#"{"maintenance":{"split_samples":1}}"#, "maintenance.split_samples"),
            (r#"{"maintenance":{"split_init_trials":0}}"#, "maintenance.split_init_trials"),
            (r#"{"maintenance":{"split_max_iters":0}}"#, "maintenance.split_max_iters"),
            (r#"{"maintenance":{"split_lambda_factor":0}}"#, "maintenance.split_lambda_factor"),
        ] {
            assert_eq!(err_field(spec(json).resolve()), field, "{json}");
        }
        assert!(serde_json::from_str::<VectorIndexSpec>(r#"{"maintenance":{"targetsize":1}}"#).is_err());
    }

    #[test]
    fn maintenance_can_be_updated_alone() {
        let current = settle(None, None, &IndexDefaults::default()).unwrap();
        let m = MaintenanceSpec {
            target_posting_size: Some(256),
            ..Default::default()
        };
        let updated = update_search(Some(&current), "ns", &SearchSpec::default(), Some(&m)).unwrap();
        let (a, b) = (current.resolve().unwrap(), updated.resolve().unwrap());
        assert_eq!(b.maintenance.target_posting_size, 256);
        assert_eq!(b.search, a.search);
    }
}
