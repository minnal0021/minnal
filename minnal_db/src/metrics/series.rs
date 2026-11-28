//! Turning a scope's stored samples into time series: per-second rates of
//! every counter, each operation's throughput and latency percentiles, gauge
//! values, and the runs of the process the samples came from.
//!
//! Samples are fed oldest first ([`SeriesBuilder::push`]), so a long window is
//! read a page at a time. A point covers the time from one sample to a later
//! one: at least `step` apart, so a wide window comes back as a bounded number
//! of points. Counters are running totals since the process started, so two
//! samples subtract only within one run: a sample whose `started_at_ms`
//! differs, or with any counter lower than the one before, starts a new run
//! and no point spans the restart.

use std::collections::BTreeMap;

use serde::Serialize;

use super::catalog::{Gauge, Operation, counter_name};
use super::histogram::HistogramSnapshot;
use super::operations::OperationsSnapshot;
use super::sample::Sample;

/// A scope's metrics over a window, one value per point in every list.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Series {
    /// The shortest time a point covers, in milliseconds.
    pub step_ms: u64,
    /// When each point ends (Unix epoch milliseconds).
    pub at_ms: Vec<u64>,
    /// How long each point covers, in milliseconds.
    pub span_ms: Vec<u64>,
    /// Each counter's rate per second, for counters that moved in the window.
    pub rates: BTreeMap<&'static str, Vec<f64>>,
    /// Each gauge's value at the end of each point.
    pub gauges: BTreeMap<&'static str, Vec<Option<u64>>>,
    /// Each operation that ran in the window.
    pub operations: BTreeMap<&'static str, OperationSeries>,
    /// The runs of the process the window's samples came from, oldest first.
    pub runs: Vec<Run>,
}

/// One operation over a window, one value per point.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct OperationSeries {
    /// Operations per second.
    pub per_second: Vec<f64>,
    /// Failed operations per second.
    pub errors_per_second: Vec<f64>,
    /// Mean latency in milliseconds (`None`: nothing ran in that point).
    pub mean_ms: Vec<Option<f64>>,
    /// Median latency in milliseconds.
    pub p50_ms: Vec<Option<f64>>,
    /// 95th-percentile latency in milliseconds.
    pub p95_ms: Vec<Option<f64>>,
    /// 99th-percentile latency in milliseconds.
    pub p99_ms: Vec<Option<f64>>,
    /// The whole window at once: every point's operations together.
    pub window: OperationSummary,
}

/// One operation over a whole window.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct OperationSummary {
    /// How many ran.
    pub count: u64,
    /// How many failed.
    pub errors: u64,
    /// Mean latency in milliseconds (`None`: nothing ran).
    pub mean_ms: Option<f64>,
    /// Median latency in milliseconds.
    pub p50_ms: Option<f64>,
    /// 95th-percentile latency in milliseconds.
    pub p95_ms: Option<f64>,
    /// 99th-percentile latency in milliseconds.
    pub p99_ms: Option<f64>,
}

/// A stretch of samples from one run of the process.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Run {
    /// When the process started (Unix epoch milliseconds).
    pub started_at_ms: u64,
    /// Its first sample in the window.
    pub first_sample_ms: u64,
    /// Its last sample in the window.
    pub last_sample_ms: u64,
}

/// The last sample read and what is kept of it.
struct Anchor {
    sample: Sample,
    ops: OperationsSnapshot,
}

/// Builds a [`Series`] from samples fed oldest first.
pub struct SeriesBuilder {
    series: Series,
    /// The sample the next point starts from.
    anchor: Option<Anchor>,
    /// Counters seen in the window, by id: each point appends to them.
    rates: BTreeMap<u16, Vec<f64>>,
    gauges: BTreeMap<u16, Vec<Option<u64>>>,
    ops: BTreeMap<Operation, OperationSeries>,
    /// Each operation's latency and errors summed over every point.
    window: BTreeMap<Operation, (HistogramSnapshot, u64)>,
    points: usize,
}

impl SeriesBuilder {
    /// A builder whose points each cover at least `step_ms`.
    pub fn new(step_ms: u64) -> Self {
        Self {
            series: Series {
                step_ms,
                ..Series::default()
            },
            anchor: None,
            rates: BTreeMap::new(),
            gauges: BTreeMap::new(),
            ops: BTreeMap::new(),
            window: BTreeMap::new(),
            points: 0,
        }
    }

    /// Feed the next sample (later than every one fed before).
    pub fn push(&mut self, sample: Sample) {
        let ops = sample.operations();
        let continues = self
            .anchor
            .as_ref()
            .is_some_and(|a| same_run(&a.sample, &sample) && ops_continue(&a.ops, &ops));
        if !continues {
            self.start_run(&sample);
            self.anchor = Some(Anchor { sample, ops });
            return;
        }
        if let Some(run) = self.series.runs.last_mut() {
            run.last_sample_ms = sample.at_ms;
        }
        let anchor = self.anchor.take().expect("a run continues from its anchor");
        if sample.at_ms.saturating_sub(anchor.sample.at_ms) < self.series.step_ms {
            self.anchor = Some(anchor);
            return;
        }
        self.add_point(&anchor.sample, &anchor.ops, &sample, &ops);
        self.anchor = Some(Anchor { sample, ops });
    }

    /// The series of every sample fed.
    pub fn finish(mut self) -> Series {
        self.series.rates = self
            .rates
            .into_iter()
            .filter(|(_, v)| v.iter().any(|r| *r > 0.0))
            .filter_map(|(id, v)| counter_name(id).map(|n| (n, v)))
            .collect();
        self.series.gauges = self
            .gauges
            .into_iter()
            .filter_map(|(id, v)| Gauge::from_id(id).map(|g| (g.name(), v)))
            .collect();
        let mut window = self.window;
        self.series.operations = self
            .ops
            .into_iter()
            .filter(|(_, s)| s.per_second.iter().any(|r| *r > 0.0))
            .map(|(op, mut s)| {
                if let Some((latency, errors)) = window.remove(&op) {
                    s.window = OperationSummary {
                        count: latency.count,
                        errors,
                        mean_ms: latency.mean_ms(),
                        p50_ms: latency.quantile_ms(0.50),
                        p95_ms: latency.quantile_ms(0.95),
                        p99_ms: latency.quantile_ms(0.99),
                    };
                }
                (op.name(), s)
            })
            .collect();
        self.series
    }

    fn start_run(&mut self, sample: &Sample) {
        self.series.runs.push(Run {
            started_at_ms: sample.started_at_ms,
            first_sample_ms: sample.at_ms,
            last_sample_ms: sample.at_ms,
        });
    }

    fn add_point(&mut self, from: &Sample, from_ops: &OperationsSnapshot, to: &Sample, to_ops: &OperationsSnapshot) {
        let span_ms = to.at_ms - from.at_ms;
        let secs = span_ms as f64 / 1000.0;
        let n = self.points;
        self.series.at_ms.push(to.at_ms);
        self.series.span_ms.push(span_ms);

        for &(id, total) in &to.counters {
            let rate = total.saturating_sub(from.counter(id)) as f64 / secs;
            self.rates.entry(id).or_insert_with(|| vec![0.0; n]).push(rate);
        }
        for v in self.rates.values_mut() {
            v.resize(n + 1, 0.0);
        }
        for &(id, value) in &to.gauges {
            self.gauges.entry(id).or_insert_with(|| vec![None; n]).push(Some(value));
        }
        for v in self.gauges.values_mut() {
            v.resize(n + 1, None);
        }
        for (op, now) in to_ops.iter() {
            let before = from_ops.get(op);
            let Some(d) = now.latency.since(&before.latency) else { continue };
            if d.count == 0 && !self.ops.contains_key(&op) {
                continue;
            }
            let errors = now.errors.saturating_sub(before.errors);
            let (sum, sum_errors) = self.window.entry(op).or_default();
            sum.accumulate(&d);
            *sum_errors += errors;
            let s = self.ops.entry(op).or_insert_with(|| OperationSeries {
                per_second: vec![0.0; n],
                errors_per_second: vec![0.0; n],
                mean_ms: vec![None; n],
                p50_ms: vec![None; n],
                p95_ms: vec![None; n],
                p99_ms: vec![None; n],
                window: OperationSummary::default(),
            });
            s.per_second.push(d.count as f64 / secs);
            s.errors_per_second.push(errors as f64 / secs);
            s.mean_ms.push(d.mean_ms());
            s.p50_ms.push(d.quantile_ms(0.50));
            s.p95_ms.push(d.quantile_ms(0.95));
            s.p99_ms.push(d.quantile_ms(0.99));
        }
        for s in self.ops.values_mut() {
            s.per_second.resize(n + 1, 0.0);
            s.errors_per_second.resize(n + 1, 0.0);
            s.mean_ms.resize(n + 1, None);
            s.p50_ms.resize(n + 1, None);
            s.p95_ms.resize(n + 1, None);
            s.p99_ms.resize(n + 1, None);
        }
        self.points += 1;
    }
}

/// Whether `later` continues `earlier`'s run: the same process, and no
/// counter went down (a store dropped and re-created starts from zero).
fn same_run(earlier: &Sample, later: &Sample) -> bool {
    earlier.started_at_ms == later.started_at_ms && earlier.counters.iter().all(|&(id, v)| later.counter(id) >= v)
}

/// Whether no operation's count went down from `earlier` to `later`.
fn ops_continue(earlier: &OperationsSnapshot, later: &OperationsSnapshot) -> bool {
    later.iter().all(|(op, s)| s.latency.count >= earlier.get(op).latency.count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::sample::OpSample;

    fn sample(at_s: u64, started: u64, puts: u64, searches: u64) -> Sample {
        Sample {
            at_ms: at_s * 1000,
            started_at_ms: started,
            counters: vec![(13, puts)],
            gauges: vec![(Gauge::VectorQueueDepth.id(), at_s)],
            ops: vec![OpSample {
                op: Operation::Search.id(),
                count: searches,
                errors: 0,
                sum_us: searches * 2000,
                // Every search took 2 ms (bucket of 2,000 µs).
                buckets: vec![(crate::metrics::histogram::bucket_of(2000) as u8, searches)],
            }],
        }
    }

    #[test]
    fn rates_and_percentiles_come_from_the_difference_between_samples() {
        let mut b = SeriesBuilder::new(10_000);
        for (i, at) in [0u64, 10, 20, 30].iter().enumerate() {
            b.push(sample(*at, 1, 100 * i as u64, 50 * i as u64));
        }
        let s = b.finish();
        assert_eq!(s.at_ms, vec![10_000, 20_000, 30_000]);
        assert_eq!(s.rates["puts"], vec![10.0, 10.0, 10.0]);
        let search = &s.operations["search"];
        assert_eq!(search.per_second, vec![5.0, 5.0, 5.0]);
        assert!((search.p99_ms[0].unwrap() - 2.0).abs() < 0.5);
        assert_eq!((search.window.count, search.window.errors), (150, 0));
        assert!((search.window.p50_ms.unwrap() - 2.0).abs() < 0.5);
        assert_eq!(s.gauges["vector_queue_depth"], vec![Some(10), Some(20), Some(30)]);
        assert_eq!(s.runs.len(), 1);
    }

    #[test]
    fn a_restart_starts_a_new_run_and_no_point_spans_it() {
        let mut b = SeriesBuilder::new(10_000);
        b.push(sample(0, 1, 0, 0));
        b.push(sample(10, 1, 100, 0));
        // Restarted: counters back near zero, another start time.
        b.push(sample(20, 2, 5, 0));
        b.push(sample(30, 2, 105, 0));
        let s = b.finish();
        assert_eq!(s.at_ms, vec![10_000, 30_000]);
        assert_eq!(s.rates["puts"], vec![10.0, 10.0]);
        assert_eq!(s.runs.len(), 2);
        assert_eq!(s.runs[1].started_at_ms, 2);
        // A counter going down within one process is a reset too.
        let mut b = SeriesBuilder::new(10_000);
        b.push(sample(0, 1, 50, 0));
        b.push(sample(10, 1, 10, 0));
        assert_eq!(b.finish().runs.len(), 2);
    }

    #[test]
    fn a_wider_step_merges_samples_into_one_point() {
        let mut b = SeriesBuilder::new(30_000);
        for at in 0..=6u64 {
            b.push(sample(at * 10, 1, at * 100, 0));
        }
        let s = b.finish();
        assert_eq!(s.at_ms, vec![30_000, 60_000]);
        assert_eq!(s.span_ms, vec![30_000, 30_000]);
        assert_eq!(s.rates["puts"], vec![10.0, 10.0]);
        // Nothing searched: no search series.
        assert!(!s.operations.contains_key("search"));
    }
}
