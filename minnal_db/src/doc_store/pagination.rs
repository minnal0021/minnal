//! Paging of query and scan results: page-number pagination for queries
//! ([`Pagination`]) and the cursor clamp for cursor-paginated scans.

/// Pagination parameters for query endpoints.
///
/// `page_no` is 1-based; `page_size` controls how many results are returned.
#[derive(Debug, Clone, Copy)]
pub struct Pagination {
    /// The page to return, from 1.
    pub page_no: usize,
    /// Results per page.
    pub page_size: usize,
}

impl Default for Pagination {
    fn default() -> Self {
        Self { page_no: 1, page_size: 20 }
    }
}

impl Pagination {
    pub fn new(page_no: usize, page_size: usize) -> Self {
        Self {
            page_no: page_no.max(1),
            page_size: page_size.max(1),
        }
    }

    /// Items to skip to reach this page. Saturates: `page_no` comes straight from
    /// the caller, and an absurd one (2^62 pages of 1,000) overflowed — a wrapped,
    /// meaningless offset in release builds, a panic in debug. A saturated offset
    /// is simply past the end, so the page is empty.
    pub fn offset(self) -> usize {
        (self.page_no - 1).saturating_mul(self.page_size)
    }
}

/// A single page of query results with the total match count before pagination.
#[derive(Debug)]
pub struct Page<T> {
    pub results: Vec<T>,
    pub page_no: usize,
    pub page_size: usize,
    /// Total number of matching records across all pages.
    pub total: usize,
    /// Names of indexed fields this query touched that are known to be
    /// **incomplete**, so these results may be missing documents. Empty for a
    /// healthy index, and always empty for scans (which read documents directly
    /// rather than through an index).
    ///
    /// A degraded index stays queryable, but the answer has to say so: a
    /// complete-looking result over an incomplete index would be a silent wrong
    /// answer.
    pub degraded_fields: Vec<String>,
    /// How a semantic search answered: how far it read the index and, with a
    /// predicate, which path it took. `None` for every other query.
    #[cfg(feature = "semantic-search")]
    pub search: Option<crate::doc_store::semantic_search::SearchReport>,
}

impl<T> Page<T> {
    /// Slice `all` according to `pagination` and record the pre-slice total.
    pub fn from_vec(all: Vec<T>, pagination: Pagination) -> Self {
        let total = all.len();
        let results = all.into_iter().skip(pagination.offset()).take(pagination.page_size).collect();
        Self {
            results,
            page_no: pagination.page_no,
            page_size: pagination.page_size,
            total,
            degraded_fields: Vec::new(),
            #[cfg(feature = "semantic-search")]
            search: None,
        }
    }

    /// Wrap a pre-sliced vec when the total is known separately.
    pub fn from_slice(results: Vec<T>, pagination: Pagination, total: usize) -> Self {
        Self {
            results,
            page_no: pagination.page_no,
            page_size: pagination.page_size,
            total,
            degraded_fields: Vec::new(),
            #[cfg(feature = "semantic-search")]
            search: None,
        }
    }

    /// Record that the query behind this page read one or more incomplete
    /// field indices.
    pub fn with_degraded_fields(mut self, fields: Vec<String>) -> Self {
        self.degraded_fields = fields;
        self
    }

    /// Record how the semantic search behind this page answered.
    #[cfg(feature = "semantic-search")]
    pub fn with_search_report(mut self, report: crate::doc_store::semantic_search::SearchReport) -> Self {
        self.search = Some(report);
        self
    }
}

/// A single page of a cursor-paginated scan.
///
/// Unlike [`Page`], this carries no total (an exact count would require a full
/// scan) and no page number. `next_cursor` is the raw key at which the *next*
/// page begins, or `None` when the scan is exhausted. It is opaque key bytes —
/// the transport layer is responsible for encoding it (e.g. hex) for round-trip
/// through a request parameter.
#[derive(Debug)]
pub struct CursorPage<T> {
    pub results: Vec<T>,
    pub next_cursor: Option<Vec<u8>>,
}

impl<T> CursorPage<T> {
    /// Build a page from already-decoded results and the engine's next cursor.
    pub fn new(results: Vec<T>, next_cursor: Option<Vec<u8>>) -> Self {
        Self { results, next_cursor }
    }
}

/// Where a cursor-paginated scan over `[start, …)` resumes: the caller's cursor,
/// but never before `start`.
///
/// A cursor is opaque client input. One from a different query (another
/// prefix), a stale one, or a hand-edited one, taken as-is, would start the scan
/// below `start` and return keys outside the requested range (for a prefix
/// scan, keys that do not even have the prefix). The end bound is enforced by
/// the scan; this enforces the start.
pub fn clamp_cursor(cursor: Option<Vec<u8>>, start: Vec<u8>) -> Vec<u8> {
    match cursor {
        Some(c) if c > start => c,
        _ => start,
    }
}

#[cfg(test)]
mod offset_tests {
    use super::*;

    /// `page_no` is caller-supplied; an absurd one must give an empty page, not
    /// an overflow (a panic in debug builds, a wrapped offset in release).
    #[test]
    fn a_huge_page_number_is_past_the_end_not_an_overflow() {
        let p = Pagination::new(usize::MAX / 2, 1_000);
        assert_eq!(p.offset(), usize::MAX);
        assert!(Page::from_vec(vec![1, 2, 3], p).results.is_empty());
    }
}
