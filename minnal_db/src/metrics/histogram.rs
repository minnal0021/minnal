//! Latency histograms: how long an operation took, counted into fixed
//! buckets so two snapshots can be subtracted and the difference read as the
//! latency distribution of the time between them.
//!
//! Buckets are in microseconds: one each for 0 to 3 µs, then four per
//! doubling (4–5, 5–6, 6–7, 7–8, 8–10, …), up to about 4 minutes; anything slower
//! lands in the last bucket. A bucket is at most a quarter of its lower bound
//! wide, so a percentile read from it is within about 25% of the true value
//! (interpolated linearly inside the bucket). Recording is three `Relaxed`
//! atomic adds.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Buckets per histogram.
pub const BUCKETS: usize = 108;

/// The bucket a duration of `us` microseconds is counted in.
pub fn bucket_of(us: u64) -> usize {
    if us < 4 {
        return us as usize;
    }
    let exp = 63 - us.leading_zeros() as usize; // ≥ 2
    let sub = ((us >> (exp - 2)) & 3) as usize;
    (4 * (exp - 1) + sub).min(BUCKETS - 1)
}

/// The lowest duration (µs) bucket `idx` holds, and the lowest of the next.
pub fn bucket_bounds(idx: usize) -> (u64, u64) {
    if idx < 4 {
        return (idx as u64, idx as u64 + 1);
    }
    let exp = idx / 4 + 1;
    let sub = (idx % 4) as u64;
    let lower = (4 + sub) << (exp - 2);
    (lower, lower + (1u64 << (exp - 2)))
}

/// A latency histogram of one operation, recorded concurrently.
#[derive(Debug)]
pub struct LatencyHistogram {
    buckets: [AtomicU64; BUCKETS],
    count: AtomicU64,
    sum_us: AtomicU64,
}

impl Default for LatencyHistogram {
    fn default() -> Self {
        Self {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            count: AtomicU64::new(0),
            sum_us: AtomicU64::new(0),
        }
    }
}

impl LatencyHistogram {
    /// Count one operation that took `elapsed`.
    #[inline]
    pub fn record(&self, elapsed: Duration) {
        let us = u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX);
        self.buckets[bucket_of(us)].fetch_add(1, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_us.fetch_add(us, Ordering::Relaxed);
    }

    /// Read every bucket. Concurrent records may land between the reads, so
    /// `count` can differ from the buckets' sum by the few in flight.
    pub fn snapshot(&self) -> HistogramSnapshot {
        HistogramSnapshot {
            buckets: std::array::from_fn(|i| self.buckets[i].load(Ordering::Relaxed)),
            count: self.count.load(Ordering::Relaxed),
            sum_us: self.sum_us.load(Ordering::Relaxed),
        }
    }
}

/// A point-in-time copy of a [`LatencyHistogram`]: cumulative counts since
/// the process started.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistogramSnapshot {
    /// Operations counted in each bucket.
    pub buckets: [u64; BUCKETS],
    /// Operations counted.
    pub count: u64,
    /// Their total duration, in microseconds.
    pub sum_us: u64,
}

impl Default for HistogramSnapshot {
    fn default() -> Self {
        Self {
            buckets: [0; BUCKETS],
            count: 0,
            sum_us: 0,
        }
    }
}

impl HistogramSnapshot {
    /// Add `o` into `self` (the engine-wide histogram sums every store's).
    pub fn accumulate(&mut self, o: &HistogramSnapshot) {
        for (a, b) in self.buckets.iter_mut().zip(o.buckets.iter()) {
            *a += b;
        }
        self.count += o.count;
        self.sum_us += o.sum_us;
    }

    /// What was recorded after `earlier` and up to `self`, or `None` if any
    /// bucket went down (the counters were reset: a restart).
    pub fn since(&self, earlier: &HistogramSnapshot) -> Option<HistogramSnapshot> {
        let mut out = HistogramSnapshot::default();
        for i in 0..BUCKETS {
            out.buckets[i] = self.buckets[i].checked_sub(earlier.buckets[i])?;
        }
        out.count = self.count.checked_sub(earlier.count)?;
        out.sum_us = self.sum_us.checked_sub(earlier.sum_us)?;
        Some(out)
    }

    /// The duration below which a fraction `q` (0 to 1) of the operations
    /// fell, in milliseconds, interpolated inside its bucket. `None` when
    /// nothing was recorded.
    pub fn quantile_ms(&self, q: f64) -> Option<f64> {
        let total: u64 = self.buckets.iter().sum();
        if total == 0 {
            return None;
        }
        let rank = (q.clamp(0.0, 1.0) * total as f64).max(1.0);
        let mut below = 0u64;
        for (idx, &n) in self.buckets.iter().enumerate() {
            if n == 0 {
                continue;
            }
            if (below + n) as f64 >= rank {
                let (lo, hi) = bucket_bounds(idx);
                let within = (rank - below as f64) / n as f64;
                return Some((lo as f64 + within * (hi - lo) as f64) / 1000.0);
            }
            below += n;
        }
        let (lo, _) = bucket_bounds(BUCKETS - 1);
        Some(lo as f64 / 1000.0)
    }

    /// The mean duration in milliseconds, `None` when nothing was recorded.
    pub fn mean_ms(&self) -> Option<f64> {
        (self.count > 0).then_some(self.sum_us as f64 / self.count as f64 / 1000.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_are_contiguous_and_each_value_falls_in_its_own() {
        for idx in 0..BUCKETS - 1 {
            let (lo, hi) = bucket_bounds(idx);
            assert_eq!(bucket_bounds(idx + 1).0, hi, "gap after bucket {idx}");
            assert_eq!(bucket_of(lo), idx);
            assert_eq!(bucket_of(hi - 1), idx);
            assert!(idx < 4 || (hi - lo) * 4 <= lo, "bucket {idx} wider than a quarter of its lower bound");
        }
        assert_eq!(bucket_of(u64::MAX), BUCKETS - 1);
        // The last bucket starts past two minutes.
        assert!(bucket_bounds(BUCKETS - 1).0 > 120_000_000);
    }

    #[test]
    fn quantiles_of_a_known_distribution_are_close() {
        let h = LatencyHistogram::default();
        // 1,000 operations at 1 ms .. 1,000 ms (one per ms).
        for ms in 1..=1000u64 {
            h.record(Duration::from_millis(ms));
        }
        let s = h.snapshot();
        for (q, want) in [(0.5, 500.0), (0.95, 950.0), (0.99, 990.0)] {
            let got = s.quantile_ms(q).unwrap();
            assert!((got - want).abs() / want < 0.25, "p{q}: {got} ms, want about {want} ms");
        }
        assert!((s.mean_ms().unwrap() - 500.5).abs() < 0.01);
    }

    #[test]
    fn since_subtracts_and_detects_a_reset() {
        let h = LatencyHistogram::default();
        h.record(Duration::from_micros(10));
        let a = h.snapshot();
        h.record(Duration::from_millis(5));
        h.record(Duration::from_millis(5));
        let b = h.snapshot();
        let d = b.since(&a).unwrap();
        assert_eq!(d.count, 2);
        assert!((d.quantile_ms(0.5).unwrap() - 5.0).abs() < 1.25);
        assert!(a.since(&b).is_none(), "going down is a reset");
        assert!(HistogramSnapshot::default().quantile_ms(0.5).is_none());
    }
}
