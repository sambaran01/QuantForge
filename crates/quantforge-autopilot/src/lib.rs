//! Constraint definitions and candidate selection policy for QuantForge.

pub mod comparison;
pub mod config;
pub mod lifecycle;
pub mod scheduler;

/// Default maximum runnable artifact size: 256 MiB.
pub const DEFAULT_MAX_ARTIFACT_BYTES: u64 = 268_435_456;

/// Default maximum absolute accuracy loss: one percentage point for metrics in [0, 1].
pub const DEFAULT_MAX_ACCURACY_LOSS: f64 = 0.01;

/// Hard constraints applied to a fully evaluated candidate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Constraints {
    pub max_artifact_bytes: u64,
    pub max_accuracy_loss: f64,
}

/// Auditable result of applying hard candidate constraints to full measurements.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConstraintDecision {
    Feasible,
    RejectedArtifactSize {
        actual_bytes: u64,
        maximum_bytes: u64,
    },
    RejectedAccuracy {
        actual: f64,
        minimum: f64,
    },
    InconclusiveAccuracyUnavailable,
    InconclusiveInvalidConstraints,
}

impl Default for Constraints {
    fn default() -> Self {
        Self {
            max_artifact_bytes: DEFAULT_MAX_ARTIFACT_BYTES,
            max_accuracy_loss: DEFAULT_MAX_ACCURACY_LOSS,
        }
    }
}

impl Constraints {
    /// Returns a reasoned constraint result. Missing or invalid accuracy is inconclusive,
    /// never feasible; invalid constraints are inconclusive too. Artifact size is checked
    /// before accuracy because it is a hard gate.
    pub fn evaluate(
        self,
        baseline_accuracy: Option<f64>,
        candidate_accuracy: Option<f64>,
        artifact_bytes: u64,
    ) -> ConstraintDecision {
        if !self.max_accuracy_loss.is_finite() || !(0.0..=1.0).contains(&self.max_accuracy_loss) {
            return ConstraintDecision::InconclusiveInvalidConstraints;
        }
        if artifact_bytes > self.max_artifact_bytes {
            return ConstraintDecision::RejectedArtifactSize {
                actual_bytes: artifact_bytes,
                maximum_bytes: self.max_artifact_bytes,
            };
        }
        let (Some(baseline), Some(candidate)) = (baseline_accuracy, candidate_accuracy) else {
            return ConstraintDecision::InconclusiveAccuracyUnavailable;
        };
        if !baseline.is_finite()
            || !candidate.is_finite()
            || !(0.0..=1.0).contains(&baseline)
            || !(0.0..=1.0).contains(&candidate)
        {
            return ConstraintDecision::InconclusiveAccuracyUnavailable;
        }
        let minimum = baseline - self.max_accuracy_loss;
        if candidate < minimum {
            ConstraintDecision::RejectedAccuracy {
                actual: candidate,
                minimum,
            }
        } else {
            ConstraintDecision::Feasible
        }
    }

    /// Returns whether measured candidate values satisfy these constraints.
    ///
    /// Accuracy values are fractions in [0, 1]; loss is an absolute difference,
    /// not a relative percentage. Callers must only use fully validated accuracy.
    pub fn accepts(
        self,
        baseline_accuracy: f64,
        candidate_accuracy: f64,
        artifact_bytes: u64,
    ) -> bool {
        self.evaluate(
            Some(baseline_accuracy),
            Some(candidate_accuracy),
            artifact_bytes,
        ) == ConstraintDecision::Feasible
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ConstraintDecision, Constraints, DEFAULT_MAX_ACCURACY_LOSS, DEFAULT_MAX_ARTIFACT_BYTES,
    };

    #[test]
    fn defaults_use_mib_and_percentage_points() {
        let constraints = Constraints::default();
        assert_eq!(constraints.max_artifact_bytes, 268_435_456);
        assert_eq!(constraints.max_artifact_bytes, DEFAULT_MAX_ARTIFACT_BYTES);
        assert_eq!(constraints.max_accuracy_loss, 0.01);
        assert_eq!(constraints.max_accuracy_loss, DEFAULT_MAX_ACCURACY_LOSS);
    }

    #[test]
    fn accepts_accuracy_at_absolute_threshold_and_size_limit() {
        let constraints = Constraints::default();
        assert!(constraints.accepts(0.96, 0.95, DEFAULT_MAX_ARTIFACT_BYTES));
    }

    #[test]
    fn rejects_accuracy_or_size_beyond_limit() {
        let constraints = Constraints::default();
        assert!(!constraints.accepts(0.96, 0.949, 1));
        assert!(!constraints.accepts(0.96, 0.96, DEFAULT_MAX_ARTIFACT_BYTES + 1));
    }

    #[test]
    fn rejects_non_finite_or_out_of_range_accuracy() {
        let constraints = Constraints::default();
        assert!(!constraints.accepts(f64::NAN, 0.96, 1));
        assert!(!constraints.accepts(0.96, f64::INFINITY, 1));
        assert!(!constraints.accepts(1.01, 0.96, 1));
    }

    #[test]
    fn reports_reasoned_constraint_outcomes_without_accepting_missing_accuracy() {
        let constraints = Constraints::default();
        assert_eq!(
            constraints.evaluate(None, Some(0.99), 1),
            ConstraintDecision::InconclusiveAccuracyUnavailable
        );
        assert_eq!(
            constraints.evaluate(Some(0.96), Some(0.949), 1),
            ConstraintDecision::RejectedAccuracy {
                actual: 0.949,
                minimum: 0.95,
            }
        );
        assert_eq!(
            constraints.evaluate(Some(0.96), Some(0.95), DEFAULT_MAX_ARTIFACT_BYTES + 1),
            ConstraintDecision::RejectedArtifactSize {
                actual_bytes: DEFAULT_MAX_ARTIFACT_BYTES + 1,
                maximum_bytes: DEFAULT_MAX_ARTIFACT_BYTES,
            }
        );
        assert_eq!(
            constraints.evaluate(Some(0.96), Some(0.95), DEFAULT_MAX_ARTIFACT_BYTES),
            ConstraintDecision::Feasible
        );
        assert_eq!(
            Constraints {
                max_accuracy_loss: f64::NAN,
                ..constraints
            }
            .evaluate(Some(0.96), Some(0.96), 1),
            ConstraintDecision::InconclusiveInvalidConstraints
        );
    }
}
