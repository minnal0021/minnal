//! The names and stored ids of every metric outside the engine's counters:
//! the operations whose latency is timed, the counters kept beside them, and
//! the gauges a sample reads.
//!
//! An id is what the stored history (`system_metrics`) keeps in place of a
//! name, so a sample stays small. Ids are never reused or changed; a new
//! metric takes the next free one. The engine's counters number themselves
//! in [`engine`](super::engine) and stay below [`OTHER_COUNTERS_START`].

use super::engine::EngineMetricsSnapshot;

/// The first counter id that is not an engine counter.
pub const OTHER_COUNTERS_START: u16 = 200;

/// Pass-1 entries search skipped because they did not deserialize.
pub const VECTOR_SPARSE_CORRUPT_SKIPPED: u16 = 200;
/// Pass-2 entries search skipped because they did not deserialize.
pub const VECTOR_DENSE_CORRUPT_SKIPPED: u16 = 201;

/// Counters that are not engine counters, by id.
const OTHER_COUNTERS: &[(u16, &str)] = &[
    (VECTOR_SPARSE_CORRUPT_SKIPPED, "vector_sparse_corrupt_skipped"),
    (VECTOR_DENSE_CORRUPT_SKIPPED, "vector_dense_corrupt_skipped"),
];

/// The name of counter `id`, `None` for an id this build does not know (a
/// sample written by another version).
pub fn counter_name(id: u16) -> Option<&'static str> {
    EngineMetricsSnapshot::COUNTERS
        .iter()
        .chain(OTHER_COUNTERS)
        .find(|(i, _)| *i == id)
        .map(|(_, name)| *name)
}

/// A value read at the moment of a sample (not a running total).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u16)]
pub enum Gauge {
    /// Documents waiting in the embed queue.
    VectorQueueDepth = 1,
    /// Bytes held by field-index write buffers (engine only).
    IndexOverlayBytes = 2,
    /// User stores open (engine only).
    Stores = 3,
    /// Field-index changes queued and not yet applied.
    FieldIndexPending = 4,
}

impl Gauge {
    /// Every gauge.
    pub const ALL: [Gauge; 4] = [Gauge::VectorQueueDepth, Gauge::IndexOverlayBytes, Gauge::Stores, Gauge::FieldIndexPending];

    /// Its stored id.
    pub fn id(self) -> u16 {
        self as u16
    }

    /// The gauge stored under `id`.
    pub fn from_id(id: u16) -> Option<Gauge> {
        Self::ALL.into_iter().find(|g| g.id() == id)
    }

    /// Its name in the REST API.
    pub fn name(self) -> &'static str {
        match self {
            Gauge::VectorQueueDepth => "vector_queue_depth",
            Gauge::IndexOverlayBytes => "index_overlay_bytes",
            Gauge::Stores => "stores",
            Gauge::FieldIndexPending => "field_index_pending",
        }
    }
}

/// An operation whose count, errors and latency are recorded per store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Operation {
    /// Read one document or KV value by key.
    Get = 1,
    /// Write one document or KV value.
    Put = 2,
    /// Delete one document or KV value.
    Delete = 3,
    /// Read a page of a range or prefix scan.
    Scan = 4,
    /// A field-index query (`POST /stores/{ns}/query`).
    Query = 5,
    /// A semantic search.
    Search = 6,
    /// A semantic search with a field filter.
    FilteredSearch = 7,
    /// The vector worker embedding one queued document: the embedding call,
    /// quantisation and writing its vectors.
    Embed = 8,
}

impl Operation {
    /// Every operation, in id order.
    pub const ALL: [Operation; 8] = [
        Operation::Get,
        Operation::Put,
        Operation::Delete,
        Operation::Scan,
        Operation::Query,
        Operation::Search,
        Operation::FilteredSearch,
        Operation::Embed,
    ];

    /// How many there are.
    pub const COUNT: usize = Self::ALL.len();

    /// Its stored id.
    pub fn id(self) -> u8 {
        self as u8
    }

    /// The operation stored under `id`.
    pub fn from_id(id: u8) -> Option<Operation> {
        Self::ALL.into_iter().find(|o| o.id() == id)
    }

    /// Its position in a per-operation array.
    #[cfg(feature = "doc-store")]
    pub(crate) fn index(self) -> usize {
        self as usize - 1
    }

    /// Its name in the REST API.
    pub fn name(self) -> &'static str {
        match self {
            Operation::Get => "get",
            Operation::Put => "put",
            Operation::Delete => "delete",
            Operation::Scan => "scan",
            Operation::Query => "query",
            Operation::Search => "search",
            Operation::FilteredSearch => "filtered_search",
            Operation::Embed => "embed",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_id_names_one_metric() {
        for (id, name) in EngineMetricsSnapshot::COUNTERS.iter().chain(OTHER_COUNTERS) {
            assert_eq!(counter_name(*id), Some(*name));
        }
        assert!(OTHER_COUNTERS.iter().all(|(id, _)| *id >= OTHER_COUNTERS_START));
        for op in Operation::ALL {
            assert_eq!(Operation::from_id(op.id()), Some(op));
        }
        for g in Gauge::ALL {
            assert_eq!(Gauge::from_id(g.id()), Some(g));
        }
    }
}
