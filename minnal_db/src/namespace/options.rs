//! `NamespaceOptions`: how a namespace is created, and the rule for its bucket
//! count.
//!
//! A namespace's keys are spread over **buckets**, each with its own LSM file
//! and value log, by hashing the key's first 8 bytes. A bucket holds two files
//! open for as long as its namespace is open, so the count is a cost in file
//! descriptors as well as the namespace's write and scan parallelism. It is
//! chosen when the namespace is created and kept in its catalog record: a key's
//! bucket depends on the count, so opening the namespace with another would
//! look every key up in the wrong bucket.

use std::time::Duration;

/// The bucket count of a small namespace (see [`NamespaceOptions::small`]),
/// and of the engine's own `system` and `system_catalog` namespaces.
pub const SMALL_NAMESPACE_BUCKETS: usize = 1;

/// Whether `n` can be a bucket count: at least 1, and at most `u32::MAX + 1`,
/// since a value pointer stores its bucket as a `u32`.
pub(crate) fn bucket_count_problem(n: usize) -> Option<String> {
    (n == 0 || n > u32::MAX as usize + 1).then(|| format!("a bucket count must be between 1 and 2^32, got {n}"))
}

/// How [`AsyncDb::namespace_with`](crate::AsyncDb::namespace_with) gets or
/// creates a namespace.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NamespaceOptions {
    /// The bucket count of a namespace this call creates. `None` is the
    /// database's default (`[sharding] num_buckets`). For a namespace that
    /// exists, `Some` must match its count (the call fails otherwise) and
    /// `None` accepts whatever it has.
    pub buckets: Option<usize>,
    /// Expire the namespace's records after this long, capped at the second
    /// value's deletes per pass of the TTL worker. Unlike the bucket count it
    /// applies to an existing namespace too: the call records it if it differs.
    pub ttl: Option<(Duration, usize)>,
}

impl NamespaceOptions {
    /// For a namespace holding little data, written rarely or by one task: one
    /// bucket, so it holds two files open instead of two per default bucket.
    /// Its writes share one value-log lock and its scans run on one thread.
    pub const fn small() -> Self {
        Self {
            buckets: Some(SMALL_NAMESPACE_BUCKETS),
            ttl: None,
        }
    }

    /// These options, with the namespace's records expiring after `ttl`, at
    /// most `max_deletes_per_run` of them per pass of the TTL worker.
    pub const fn with_ttl(self, ttl: Duration, max_deletes_per_run: usize) -> Self {
        Self {
            ttl: Some((ttl, max_deletes_per_run)),
            ..self
        }
    }
}
