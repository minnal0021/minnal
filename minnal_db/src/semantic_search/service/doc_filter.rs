//! A filtered search's test on documents: Pass 1 skips an entry whose document
//! fails it, before scoring (a pre-filter). Any `Fn(&[u8]) -> bool` is one,
//! checked entry by entry as Pass 1 scores. The doc store passes its
//! predicate's `RowFilter`, which Pass 1 checks a batch at a time, taking its
//! row map's lock once per batch (`Filtered-Search-Design.md` →
//! Part 4b).

#[cfg(feature = "doc-store")]
use crate::db::indexing::row_filter::RowFilter;

/// Whether a document matches a filtered search's predicate.
pub trait DocFilter: Sync {
    /// Whether the document `doc_id` matches.
    fn contains(&self, doc_id: &[u8]) -> bool;

    /// Whether Pass 1 should check entries a batch at a time through
    /// [`contains_each`](Self::contains_each), each batch just before scoring
    /// it, rather than one at a time: worth it for a test that takes a lock
    /// (once per batch, not per entry), and nothing gained for one that does
    /// not.
    fn batched(&self) -> bool {
        false
    }

    /// [`contains`](Self::contains) for each of `doc_ids`, into `out` (as long
    /// as `doc_ids`). Pass 1 checks its entries this way, a bounded batch at a
    /// time, when the test is [`batched`](Self::batched).
    fn contains_each(&self, doc_ids: &[&[u8]], out: &mut [bool]) {
        for (id, matches) in doc_ids.iter().zip(out) {
            *matches = self.contains(id);
        }
    }
}

impl<F: Fn(&[u8]) -> bool + Sync> DocFilter for F {
    fn contains(&self, doc_id: &[u8]) -> bool {
        self(doc_id)
    }
}

/// By reference, so the doc store keeps its filter for the exact path a search
/// may hand over to.
#[cfg(feature = "doc-store")]
impl DocFilter for &RowFilter {
    fn contains(&self, doc_id: &[u8]) -> bool {
        RowFilter::contains(self, doc_id)
    }

    fn batched(&self) -> bool {
        true
    }

    fn contains_each(&self, doc_ids: &[&[u8]], out: &mut [bool]) {
        RowFilter::contains_each(self, doc_ids, out);
    }
}
