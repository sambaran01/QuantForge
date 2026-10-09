//! Deterministic candidate evidence validation and latency ranking.

use crate::{ConstraintDecision, Constraints};
use quantforge_core::store::{ExperimentStore, StoreError};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

/// Persisted lifecycle state used by candidate comparison reports.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateState {
    Pending,
    Running,
    Validated,
    Feasible,
    Rejected,
    /// The requested transformation is not supported for this model/runtime.
    Unsupported,
    Failed,
    Cancelled,
    TimedOut,
}

/// Hardware identity captured alongside a benchmark; performance is machine-specific.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HardwareProfile {
    pub cpu_vendor: String,
    pub cpu_model: String,
    pub logical_processors: u32,
    pub instruction_sets: Vec<String>,
    pub operating_system: String,
    pub onnxruntime_version: String,
    pub execution_provider: String,
    #[serde(default)]
    pub available_execution_providers: Vec<String>,
    /// Additive host details; defaults keep earlier snapshots readable.
    #[serde(default)]
    pub physical_cores: Option<u32>,
    #[serde(default)]
    pub installed_memory_bytes: Option<u64>,
    #[serde(default)]
    pub available_memory_bytes: Option<u64>,
    #[serde(default)]
    pub windows_version: Option<String>,
    #[serde(default)]
    pub avx2: bool,
    #[serde(default)]
    pub avx512: Vec<String>,
    #[serde(default)]
    pub vnni: Vec<String>,
}

/// Reproducible settings under which the serial benchmark ran.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkConfiguration {
    pub intra_op_threads: u32,
    pub warmup_count: u32,
    pub round_count: u32,
    pub runs_per_round: u32,
    pub input_workload_sha256: String,
    #[serde(default)]
    pub graph_optimization_level: String,
}

/// Full evaluation record consumed by candidate comparison.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateRecord {
    pub candidate_id: String,
    pub parent_model_id: String,
    pub transformation_configuration: String,
    pub artifact_sha256: Option<String>,
    pub artifact_bytes: Option<u64>,
    pub artifact_size_complete: bool,
    pub baseline_accuracy: Option<f64>,
    pub accuracy: Option<f64>,
    /// Absolute loss in [0,1], computed as baseline minus candidate accuracy.
    pub accuracy_degradation: Option<f64>,
    pub median_latency_us: Option<f64>,
    pub p95_latency_us: Option<f64>,
    #[serde(default)]
    pub benchmark_sample_count: Option<usize>,
    /// Additional serial benchmark cycles collected after finalist screening.
    #[serde(default)]
    pub finalist_remeasurement_count: u32,
    pub benchmark_configuration: Option<BenchmarkConfiguration>,
    pub hardware_profile: Option<HardwareProfile>,
    pub constraint_outcomes: Vec<String>,
    pub rejection_reasons: Vec<String>,
    pub state: CandidateState,
}

/// Persists the current evidence snapshot for every candidate in an experiment.
/// The store uses the candidate ID as a stable key, so replaying a comparison pass
/// updates records deterministically without duplicating rows.
pub fn persist_candidate_records(
    store: &ExperimentStore,
    experiment_id: &str,
    candidates: &[CandidateRecord],
) -> Result<(), StoreError> {
    for candidate in candidates {
        let record = serde_json::to_value(candidate).map_err(StoreError::Serialization)?;
        store.save_candidate_record(experiment_id, &candidate.candidate_id, &record)?;
    }
    Ok(())
}

/// Ranking and required finalist work for one comparison pass.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ComparisonReport {
    /// Feasible candidate IDs ordered by median latency, artifact size, then ID.
    pub ranked_candidate_ids: Vec<String>,
    /// Candidate IDs close enough to the fastest result to require more serial rounds.
    pub finalists_requiring_rebenchmark: Vec<String>,
    /// Set only when the fastest candidate is outside the configured near-tie band.
    pub selected_candidate_id: Option<String>,
}

/// Classifies validated records and deterministically ranks feasible candidates.
/// Incomplete evidence is rejected conservatively. Near-tied results have no winner
/// until the caller adds finalist measurements and compares again.
pub fn compare_candidates(
    candidates: &mut [CandidateRecord],
    constraints: Constraints,
    near_tie_fraction: f64,
) -> ComparisonReport {
    let tie_band_valid = near_tie_fraction.is_finite() && (0.0..=1.0).contains(&near_tie_fraction);
    for candidate in candidates.iter_mut() {
        if candidate.state != CandidateState::Validated {
            continue;
        }
        candidate.constraint_outcomes.clear();
        candidate.rejection_reasons.clear();
        let Some(reason) = incomplete_evidence_reason(candidate, tie_band_valid) else {
            let baseline = candidate.baseline_accuracy.expect("evidence checked");
            let accuracy = candidate.accuracy.expect("evidence checked");
            let bytes = candidate.artifact_bytes.expect("evidence checked");
            candidate.accuracy_degradation = Some(baseline - accuracy);
            match constraints.evaluate(Some(baseline), Some(accuracy), bytes) {
                ConstraintDecision::Feasible => {
                    candidate.constraint_outcomes.push("feasible".to_owned());
                    candidate.state = CandidateState::Feasible;
                }
                ConstraintDecision::RejectedArtifactSize {
                    actual_bytes,
                    maximum_bytes,
                } => {
                    candidate
                        .constraint_outcomes
                        .push("rejected_artifact_size".to_owned());
                    candidate.rejection_reasons.push(format!(
                        "artifact size {actual_bytes} bytes exceeds {maximum_bytes} bytes"
                    ));
                    candidate.state = CandidateState::Rejected;
                }
                ConstraintDecision::RejectedAccuracy { actual, minimum } => {
                    candidate
                        .constraint_outcomes
                        .push("rejected_accuracy".to_owned());
                    candidate.rejection_reasons.push(format!(
                        "accuracy {actual:.8} is below required minimum {minimum:.8}"
                    ));
                    candidate.state = CandidateState::Rejected;
                }
                ConstraintDecision::InconclusiveAccuracyUnavailable => {
                    reject_incomplete(candidate, "accuracy measurement is unavailable or invalid")
                }
                ConstraintDecision::InconclusiveInvalidConstraints => {
                    reject_incomplete(candidate, "configured constraints are invalid")
                }
            }
            continue;
        };
        reject_incomplete(candidate, reason);
    }

    let mut feasible: Vec<&CandidateRecord> = candidates
        .iter()
        .filter(|candidate| candidate.state == CandidateState::Feasible)
        .collect();
    feasible.sort_by(|left, right| compare_rank(left, right));
    let ranked_candidate_ids = feasible
        .iter()
        .map(|candidate| candidate.candidate_id.clone())
        .collect();
    let fastest = feasible.first();
    let near_tied: Vec<&CandidateRecord> = match fastest {
        Some(best) if tie_band_valid => {
            let best_latency = best
                .median_latency_us
                .expect("feasible candidate has latency");
            feasible
                .iter()
                .take_while(|candidate| {
                    candidate
                        .median_latency_us
                        .expect("feasible candidate has latency")
                        <= best_latency * (1.0 + near_tie_fraction)
                })
                .copied()
                .collect()
        }
        _ => Vec::new(),
    };
    let finalists_requiring_rebenchmark = if near_tied.len() > 1
        && near_tied
            .iter()
            .any(|candidate| candidate.finalist_remeasurement_count == 0)
    {
        near_tied
            .iter()
            .map(|candidate| candidate.candidate_id.clone())
            .collect()
    } else {
        Vec::new()
    };
    let selected_candidate_id = if finalists_requiring_rebenchmark.is_empty() {
        fastest.map(|candidate| candidate.candidate_id.clone())
    } else {
        None
    };
    ComparisonReport {
        ranked_candidate_ids,
        finalists_requiring_rebenchmark,
        selected_candidate_id,
    }
}

fn reject_incomplete(candidate: &mut CandidateRecord, reason: &str) {
    candidate
        .constraint_outcomes
        .push("rejected_incomplete_evidence".to_owned());
    candidate.rejection_reasons.push(reason.to_owned());
    candidate.state = CandidateState::Rejected;
}

fn incomplete_evidence_reason(
    candidate: &CandidateRecord,
    tie_band_valid: bool,
) -> Option<&'static str> {
    if candidate.candidate_id.trim().is_empty()
        || candidate.parent_model_id.trim().is_empty()
        || candidate.transformation_configuration.trim().is_empty()
    {
        return Some("candidate identity or transformation configuration is missing");
    }
    if !candidate.artifact_size_complete || candidate.artifact_bytes.is_none() {
        return Some("complete artifact size is unavailable");
    }
    if !candidate.artifact_sha256.as_deref().is_some_and(is_sha256) {
        return Some("artifact SHA-256 is missing or invalid");
    }
    if !candidate.baseline_accuracy.is_some_and(valid_accuracy)
        || !candidate.accuracy.is_some_and(valid_accuracy)
    {
        return Some("full baseline or candidate accuracy is unavailable or invalid");
    }
    if !candidate
        .median_latency_us
        .is_some_and(|value| value.is_finite() && value > 0.0)
        || !candidate
            .p95_latency_us
            .is_some_and(|value| value.is_finite() && value > 0.0)
        || candidate.p95_latency_us < candidate.median_latency_us
    {
        return Some("median or P95 latency measurement is missing or invalid");
    }
    let Some(configuration) = &candidate.benchmark_configuration else {
        return Some("benchmark configuration is unavailable");
    };
    if configuration.intra_op_threads == 0
        || configuration.round_count == 0
        || configuration.runs_per_round == 0
        || !is_sha256(&configuration.input_workload_sha256)
    {
        return Some("benchmark configuration is incomplete or invalid");
    }
    let expected_samples = configuration
        .round_count
        .checked_mul(configuration.runs_per_round)
        .and_then(|count| usize::try_from(count).ok());
    if candidate.benchmark_sample_count.is_none()
        || candidate.benchmark_sample_count != expected_samples
    {
        return Some("benchmark sample count is missing or inconsistent with the configuration");
    }
    let Some(hardware) = &candidate.hardware_profile else {
        return Some("hardware profile is unavailable");
    };
    if hardware.cpu_vendor.is_empty()
        || hardware.cpu_model.is_empty()
        || hardware.logical_processors == 0
        || hardware.operating_system.is_empty()
        || hardware.onnxruntime_version.is_empty()
        || hardware.execution_provider != "CPUExecutionProvider"
    {
        return Some("CPU hardware/runtime profile is incomplete or unsupported");
    }
    if !tie_band_valid {
        return Some("near-tie fraction must be finite and between zero and one");
    }
    None
}

fn valid_accuracy(value: f64) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}
fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn compare_rank(left: &CandidateRecord, right: &CandidateRecord) -> Ordering {
    left.median_latency_us
        .unwrap()
        .total_cmp(&right.median_latency_us.unwrap())
        .then_with(|| left.artifact_bytes.cmp(&right.artifact_bytes))
        .then_with(|| left.candidate_id.cmp(&right.candidate_id))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(id: &str, latency: f64, bytes: u64) -> CandidateRecord {
        CandidateRecord {
            candidate_id: id.into(),
            parent_model_id: "baseline".into(),
            transformation_configuration: "{\"version\":1}".into(),
            artifact_sha256: Some("a".repeat(64)),
            artifact_bytes: Some(bytes),
            artifact_size_complete: true,
            baseline_accuracy: Some(0.96),
            accuracy: Some(0.95),
            accuracy_degradation: None,
            median_latency_us: Some(latency),
            p95_latency_us: Some(latency * 1.2),
            benchmark_sample_count: Some(500),
            finalist_remeasurement_count: 0,
            benchmark_configuration: Some(BenchmarkConfiguration {
                intra_op_threads: 1,
                warmup_count: 5,
                round_count: 5,
                runs_per_round: 100,
                input_workload_sha256: "b".repeat(64),
                graph_optimization_level: "disable".into(),
            }),
            hardware_profile: Some(HardwareProfile {
                cpu_vendor: "GenuineIntel".into(),
                cpu_model: "test CPU".into(),
                logical_processors: 8,
                instruction_sets: vec!["AVX2".into()],
                operating_system: "Windows 11 x64".into(),
                onnxruntime_version: "1.30.0".into(),
                execution_provider: "CPUExecutionProvider".into(),
                available_execution_providers: vec!["CPUExecutionProvider".into()],
                physical_cores: Some(4),
                installed_memory_bytes: None,
                available_memory_bytes: None,
                windows_version: Some("Windows fixture".into()),
                avx2: true,
                avx512: Vec::new(),
                vnni: Vec::new(),
            }),
            constraint_outcomes: Vec::new(),
            rejection_reasons: Vec::new(),
            state: CandidateState::Validated,
        }
    }

    #[test]
    fn ranks_only_feasible_candidates_and_uses_deterministic_ties() {
        let mut values = vec![
            candidate("z", 100.0, 900),
            candidate("b", 100.0, 800),
            candidate("a", 80.0, 1200),
        ];
        values[0].accuracy = Some(0.94);
        let report = compare_candidates(&mut values, Constraints::default(), 0.0);
        assert_eq!(values[0].state, CandidateState::Rejected);
        assert_eq!(report.ranked_candidate_ids, ["a", "b"]);
        assert_eq!(report.selected_candidate_id.as_deref(), Some("a"));
        assert_eq!(values[1].accuracy_degradation, Some(0.010000000000000009));
    }

    #[test]
    fn missing_size_accuracy_or_benchmark_provenance_cannot_become_feasible() {
        let mut value = candidate("incomplete", 10.0, 100);
        value.artifact_size_complete = false;
        let report = compare_candidates(
            std::slice::from_mut(&mut value),
            Constraints::default(),
            0.02,
        );
        assert!(report.ranked_candidate_ids.is_empty());
        assert_eq!(value.state, CandidateState::Rejected);
        assert!(value.rejection_reasons[0].contains("artifact size"));
    }

    #[test]
    fn near_tied_finalists_withhold_winner_until_rebenchmark() {
        let mut values = vec![
            candidate("slightly-faster", 99.0, 900),
            candidate("smaller", 100.0, 700),
            candidate("slow", 140.0, 600),
        ];
        let report = compare_candidates(&mut values, Constraints::default(), 0.02);
        assert_eq!(
            report.finalists_requiring_rebenchmark,
            ["slightly-faster", "smaller"]
        );
        assert_eq!(report.selected_candidate_id, None);
        assert_eq!(
            report.ranked_candidate_ids,
            ["slightly-faster", "smaller", "slow"]
        );
        for candidate in &mut values[..2] {
            candidate.finalist_remeasurement_count = 3;
            candidate.benchmark_sample_count = Some(2_000);
            let configuration = candidate.benchmark_configuration.as_mut().unwrap();
            configuration.round_count = 20;
        }
        values[0].median_latency_us = Some(101.0);
        values[0].p95_latency_us = Some(122.0);
        values[1].median_latency_us = Some(99.0);
        values[1].p95_latency_us = Some(119.0);
        let final_report = compare_candidates(&mut values, Constraints::default(), 0.02);
        assert!(final_report.finalists_requiring_rebenchmark.is_empty());
        assert_eq!(
            final_report.selected_candidate_id.as_deref(),
            Some("smaller")
        );
    }

    #[test]
    fn a_single_feasible_candidate_does_not_need_finalist_remeasurement() {
        let mut value = candidate("only", 42.0, 100);
        let report = compare_candidates(
            std::slice::from_mut(&mut value),
            Constraints::default(),
            0.02,
        );
        assert!(report.finalists_requiring_rebenchmark.is_empty());
        assert_eq!(report.selected_candidate_id.as_deref(), Some("only"));
    }

    #[test]
    fn hardware_profile_reads_snapshots_without_additive_host_fields() {
        let profile: HardwareProfile = serde_json::from_value(serde_json::json!({
            "cpu_vendor":"GenuineIntel",
            "cpu_model":"older CPU",
            "logical_processors":8,
            "instruction_sets":[],
            "operating_system":"Windows x64",
            "onnxruntime_version":"1.30.0",
            "execution_provider":"CPUExecutionProvider"
        }))
        .expect("legacy snapshot remains readable");
        assert_eq!(profile.physical_cores, None);
        assert_eq!(profile.installed_memory_bytes, None);
        assert!(!profile.avx2);
        assert!(profile.avx512.is_empty());
    }

    #[test]
    fn pending_failed_and_cancelled_candidates_are_never_selected() {
        let mut values = vec![
            candidate("feasible", 90.0, 900),
            candidate("pending", 1.0, 1),
            candidate("failed", 2.0, 1),
            candidate("cancelled", 3.0, 1),
            candidate("unsupported", 4.0, 1),
            candidate("timed-out", 5.0, 1),
        ];
        values[1].state = CandidateState::Pending;
        values[2].state = CandidateState::Failed;
        values[3].state = CandidateState::Cancelled;
        values[4].state = CandidateState::Unsupported;
        values[5].state = CandidateState::TimedOut;
        let report = compare_candidates(&mut values, Constraints::default(), 0.0);
        assert_eq!(report.selected_candidate_id.as_deref(), Some("feasible"));
        assert_eq!(report.ranked_candidate_ids, ["feasible"]);
        assert_eq!(values[4].state, CandidateState::Unsupported);
        assert_eq!(values[5].state, CandidateState::TimedOut);
    }

    #[test]
    fn comparison_records_roundtrip_through_experiment_store() {
        use quantforge_core::store::{ExperimentSpec, ExperimentStore};
        use serde_json::json;

        let path = std::env::temp_dir().join(format!(
            "quantforge-comparison-{}-{}.sqlite",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = ExperimentStore::open(&path).expect("store");
        store
            .create(&ExperimentSpec {
                id: "comparison-run".into(),
                configuration: json!({"objective":"median_latency"}),
                source_model_sha256: "a".repeat(64),
                validation_manifest_sha256: "b".repeat(64),
                calibration_manifest_sha256: None,
            })
            .expect("experiment");
        let values = vec![candidate("candidate-a", 10.0, 500)];
        persist_candidate_records(&store, "comparison-run", &values).expect("persist");
        let decoded: CandidateRecord = serde_json::from_value(
            store
                .candidate_records("comparison-run")
                .expect("load")
                .remove(0),
        )
        .expect("decode");
        assert_eq!(decoded, values[0]);
        drop(store);
        let _ = std::fs::remove_file(path);
    }
}
