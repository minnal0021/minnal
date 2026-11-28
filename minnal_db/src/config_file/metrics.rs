//! `[metrics]`: how often the metrics recorder samples, and how long its
//! history is kept.

use serde::Deserialize;

use crate::defaults;

/// `[metrics]`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MetricsSection {
    /// Seconds between two samples of every scope; at least 1.
    pub sample_interval_secs: u64,
    /// Hours a sample is kept; at least 1.
    pub retention_hours: u64,
}

impl Default for MetricsSection {
    fn default() -> Self {
        Self {
            sample_interval_secs: defaults::metrics::SAMPLE_INTERVAL.as_secs(),
            retention_hours: defaults::metrics::RETENTION.as_secs() / 3600,
        }
    }
}

impl MetricsSection {
    /// Check what a typed value cannot rule out.
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.sample_interval_secs == 0 {
            return Err("metrics.sample_interval_secs must be at least 1".into());
        }
        if self.retention_hours == 0 {
            return Err("metrics.retention_hours must be at least 1".into());
        }
        if self.sample_interval_secs >= self.retention_hours * 3600 {
            return Err("metrics.sample_interval_secs must be shorter than metrics.retention_hours".into());
        }
        Ok(())
    }
}

impl super::ConfigFile {
    /// The metrics recorder's configuration.
    pub fn metrics_config(&self) -> crate::metrics::MetricsConfig {
        crate::metrics::MetricsConfig {
            sample_interval: std::time::Duration::from_secs(self.metrics.sample_interval_secs),
            retention: std::time::Duration::from_secs(self.metrics.retention_hours * 3600),
        }
    }
}
