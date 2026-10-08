//! Candidate evaluation lifecycle and transition validation.

use std::error::Error;
use std::fmt::{self, Display, Formatter};

/// Why a candidate was rejected by a correctness or hard-constraint gate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RejectionReason {
    InvalidArtifact,
    ArtifactTooLarge,
    ScreeningFailed,
    AccuracyBelowThreshold,
}

/// Why evaluation could not reach a reliable feasible/rejected result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InconclusiveReason {
    ScreeningBorderline,
    AccuracyBorderline,
    BenchmarkUncertain,
}

/// A terminal worker or evaluation failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FailureReason {
    BuildFailed,
    ValidationFailed,
    EvaluationFailed,
    BenchmarkFailed,
}

/// A candidate's recorded evaluation state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CandidateStatus {
    Generated,
    Built,
    Validated,
    SizeChecked,
    Screened,
    FullAccuracy,
    Benchmarked,
    Feasible,
    Rejected(RejectionReason),
    Inconclusive(InconclusiveReason),
    Unsupported,
    Failed(FailureReason),
}

impl CandidateStatus {
    /// Returns true when the candidate must not advance further.
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Feasible
                | Self::Rejected(_)
                | Self::Inconclusive(_)
                | Self::Unsupported
                | Self::Failed(_)
        )
    }
}

/// Tracks a candidate and accepts only transitions permitted by the evaluation plan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CandidateLifecycle {
    status: CandidateStatus,
}

impl Default for CandidateLifecycle {
    fn default() -> Self {
        Self::new()
    }
}

impl CandidateLifecycle {
    /// Starts a new candidate in the generated state.
    pub const fn new() -> Self {
        Self {
            status: CandidateStatus::Generated,
        }
    }

    /// Returns the current state.
    pub const fn status(self) -> CandidateStatus {
        self.status
    }

    /// Advances the candidate when `next` is valid for its current evaluation stage.
    pub fn transition(&mut self, next: CandidateStatus) -> Result<(), InvalidTransition> {
        if is_allowed(self.status, next) {
            self.status = next;
            Ok(())
        } else {
            Err(InvalidTransition {
                current: self.status,
                requested: next,
            })
        }
    }
}

/// A rejected lifecycle transition, including both states for diagnostics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InvalidTransition {
    pub current: CandidateStatus,
    pub requested: CandidateStatus,
}

impl Display for InvalidTransition {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "candidate cannot transition from {:?} to {:?}",
            self.current, self.requested
        )
    }
}

impl Error for InvalidTransition {}

fn is_allowed(current: CandidateStatus, next: CandidateStatus) -> bool {
    use CandidateStatus as Status;
    match (current, next) {
        (Status::Generated, Status::Built)
        | (Status::Built, Status::Validated)
        | (Status::Validated, Status::SizeChecked)
        | (Status::SizeChecked, Status::Screened)
        | (Status::Screened, Status::FullAccuracy)
        | (Status::FullAccuracy, Status::Benchmarked)
        | (Status::Benchmarked, Status::Feasible) => true,
        (Status::Built, Status::Rejected(RejectionReason::InvalidArtifact))
        | (Status::SizeChecked, Status::Rejected(RejectionReason::ArtifactTooLarge))
        | (Status::Screened, Status::Rejected(RejectionReason::ScreeningFailed))
        | (Status::FullAccuracy, Status::Rejected(RejectionReason::AccuracyBelowThreshold)) => true,
        (Status::Screened, Status::Inconclusive(InconclusiveReason::ScreeningBorderline))
        | (Status::FullAccuracy, Status::Inconclusive(InconclusiveReason::AccuracyBorderline))
        | (Status::Benchmarked, Status::Inconclusive(InconclusiveReason::BenchmarkUncertain)) => {
            true
        }
        (Status::Generated | Status::Built, Status::Unsupported) => true,
        (status, Status::Failed(_)) if !status.is_terminal() => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CandidateLifecycle, CandidateStatus as Status, FailureReason, InconclusiveReason,
        RejectionReason,
    };

    #[test]
    fn only_a_fully_evaluated_candidate_can_be_feasible() {
        let mut candidate = CandidateLifecycle::new();
        for status in [
            Status::Built,
            Status::Validated,
            Status::SizeChecked,
            Status::Screened,
            Status::FullAccuracy,
            Status::Benchmarked,
            Status::Feasible,
        ] {
            candidate.transition(status).expect("transition is valid");
        }

        assert_eq!(candidate.status(), Status::Feasible);
        assert!(candidate.status().is_terminal());
    }

    #[test]
    fn rejects_skipping_full_accuracy_before_benchmarking() {
        let mut candidate = CandidateLifecycle::new();
        candidate.transition(Status::Built).expect("built");
        candidate.transition(Status::Validated).expect("validated");
        candidate
            .transition(Status::SizeChecked)
            .expect("size checked");
        candidate.transition(Status::Screened).expect("screened");

        let error = candidate
            .transition(Status::Benchmarked)
            .expect_err("screening does not prove feasibility");
        assert_eq!(error.current, Status::Screened);
        assert_eq!(candidate.status(), Status::Screened);
    }

    #[test]
    fn records_oversize_candidate_as_rejected_at_size_gate() {
        let mut candidate = CandidateLifecycle::new();
        candidate.transition(Status::Built).expect("built");
        candidate.transition(Status::Validated).expect("validated");
        candidate
            .transition(Status::SizeChecked)
            .expect("size checked");
        candidate
            .transition(Status::Rejected(RejectionReason::ArtifactTooLarge))
            .expect("oversize rejection is valid");

        assert!(candidate.status().is_terminal());
    }

    #[test]
    fn records_borderline_screening_as_inconclusive() {
        let mut candidate = CandidateLifecycle::new();
        for status in [
            Status::Built,
            Status::Validated,
            Status::SizeChecked,
            Status::Screened,
        ] {
            candidate.transition(status).expect("transition is valid");
        }
        candidate
            .transition(Status::Inconclusive(
                InconclusiveReason::ScreeningBorderline,
            ))
            .expect("borderline screen is inconclusive");

        assert!(candidate.status().is_terminal());
    }

    #[test]
    fn failed_worker_is_terminal_and_cannot_be_recovered_as_feasible() {
        let mut candidate = CandidateLifecycle::new();
        candidate
            .transition(Status::Failed(FailureReason::BuildFailed))
            .expect("build failure can be recorded from any active state");
        assert!(candidate.transition(Status::Built).is_err());
    }
}
