//! Deterministic evaluation for the explicitly versioned UCI Optdigits adapter.

use crate::protocol::{JsonObject, WorkerRequest, WorkerResponse};
use crate::worker::{run_protocol_worker, CancellationToken, WorkerSpec};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

const PIXELS_PER_SAMPLE: usize = 28 * 28;
const MAX_DATASET_BYTES: u64 = 4 * 1024 * 1024;
const MAX_SAMPLES: usize = 100_000;
const PREPROCESSING_ID: &str = "uci-optdigits8-to-mnist28-v1";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Top1Report {
    pub schema_version: String,
    pub product: String,
    pub task: String,
    pub metric: String,
    pub evaluation_scope: String,
    pub uncertainty_method: String,
    pub dataset_id: String,
    pub dataset_split: String,
    pub dataset_sha256: String,
    pub preprocessing_id: String,
    pub preprocessing_sha256: String,
    pub model_sha256: String,
    pub onnx_file_bytes: u64,
    pub external_tensor_data_bytes: u64,
    pub external_tensor_data: Vec<crate::onnx_artifact::ExternalDataFile>,
    pub artifact_size_method: String,
    pub artifact_size_complete: bool,
    pub sample_count: usize,
    pub correct_count: usize,
    pub top1_accuracy: f64,
    pub execution_provider: String,
    pub runtime_version: String,
    pub benchmark: BenchmarkSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub streaming_evidence: Option<serde_json::Value>,
}

/// Reproducible top-1 measurements for the manifest-backed float32 tensor adapter.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TensorTop1Report {
    pub schema_version: String,
    pub task: String,
    pub metric: String,
    pub dataset_id: String,
    pub dataset_partition: String,
    pub dataset_manifest_sha256: String,
    pub input_contract_sha256: String,
    pub preprocessing_id: String,
    pub model_sha256: String,
    pub onnx_file_bytes: u64,
    pub external_tensor_data_bytes: u64,
    pub external_tensor_data: Vec<crate::onnx_artifact::ExternalDataFile>,
    pub artifact_size_method: String,
    pub artifact_bytes: u64,
    pub artifact_size_complete: bool,
    pub input_name: String,
    pub input_sample_shape: Vec<usize>,
    pub sample_count: usize,
    pub correct_count: usize,
    pub top1_accuracy: f64,
    pub execution_provider: String,
    pub runtime_version: String,
    pub benchmark: BenchmarkSummary,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkSummary {
    pub runtime_version: String,
    pub execution_provider: String,
    #[serde(default)]
    pub available_execution_providers: Vec<String>,
    #[serde(default)]
    pub graph_optimization_level: String,
    pub os: String,
    pub cpu: String,
    pub logical_processors: u32,
    pub intra_op_threads: usize,
    pub batch_size: usize,
    pub workload_sample_count: usize,
    pub warmup_runs: usize,
    pub rounds: usize,
    pub runs_per_round: usize,
    pub sample_count: usize,
    pub load_duration_ms: f64,
    pub p50_latency_ms: f64,
    pub p95_latency_ms: f64,
    pub p99_latency_ms: f64,
    pub throughput_items_per_second: f64,
    pub round_latencies_ms: Vec<Vec<f64>>,
}

/// Cancellation and wall-clock worker bound for one evaluation-plus-benchmark run.
#[derive(Clone, Copy, Debug)]
pub struct EvaluationControl<'a> {
    pub cancellation: &'a CancellationToken,
    pub timeout: Duration,
    pub intra_op_threads: usize,
    pub graph_optimization_level: &'a str,
}

pub struct ManifestEvaluationContext<'a> {
    pub dataset_or_input_root: &'a Path,
    pub preprocessing_document: &'a Path,
    pub manifest: &'a crate::dataset::DatasetManifest,
    pub worker: &'a Path,
    pub working_directory: &'a Path,
    pub control: EvaluationControl<'a>,
}

/// Evaluates UCI Optical Digits test CSV rows against a single-input float32 classifier.
/// This is a named cross-domain adapter, not the ONNX Zoo model's MNIST validation result.
pub fn evaluate_uci_optdigits_top1(
    model: &Path,
    dataset: &Path,
    preprocessing: &Path,
    worker: &Path,
    working_directory: &Path,
) -> Result<Top1Report, EvaluationError> {
    evaluate_uci_optdigits_top1_controlled(
        model,
        dataset,
        preprocessing,
        worker,
        working_directory,
        EvaluationControl {
            cancellation: &CancellationToken::default(),
            timeout: Duration::from_secs(300),
            intra_op_threads: 1,
            graph_optimization_level: "disable",
        },
    )
}

/// Runs the baseline evaluation and benchmark under the caller's cancellation token and limit.
pub fn evaluate_uci_optdigits_top1_controlled(
    model: &Path,
    dataset: &Path,
    preprocessing: &Path,
    worker: &Path,
    working_directory: &Path,
    control: EvaluationControl<'_>,
) -> Result<Top1Report, EvaluationError> {
    evaluate_uci_optdigits_top1_internal(
        model,
        dataset,
        preprocessing,
        worker,
        working_directory,
        None,
        control,
    )
}

/// Evaluates a manifest of already-preprocessed float32 samples against a generic classifier.
/// The input contract must declare an empty preprocessing operation list and map labels directly
/// from `manifest_label`; unsupported preprocessing is rejected before launching the worker.
pub fn evaluate_tensor_manifest_top1_controlled(
    model: &Path,
    manifest: &crate::dataset::DatasetManifest,
    contract: &crate::input_contract::InputContractV1,
    input_root: &Path,
    worker: &Path,
    working_directory: &Path,
    control: EvaluationControl<'_>,
) -> Result<TensorTop1Report, EvaluationError> {
    use crate::input_contract::{FeatureOrder, MissingValuePolicy};
    if contract.target.as_ref().map_or(true, |target| {
        target.source != "manifest_label" || !target.label_mapping.is_empty()
    }) || contract.feature_order == FeatureOrder::Named
        || contract.missing_values != MissingValuePolicy::Reject
        || !contract.categorical_encodings.is_empty()
    {
        return Err(EvaluationError::UnsupportedTensorContract(
            "the tensor evaluator requires direct manifest labels, row/column order, and reject-missing semantics".into(),
        ));
    }
    fs::create_dir_all(working_directory).map_err(EvaluationError::Io)?;
    let tensor_path = working_directory.join(format!(
        "tensor-evaluation-{}-{}.f32",
        std::process::id(),
        unique_suffix()
    ));
    let prepared = crate::tensor_dataset::prepare_float32_dataset(
        manifest,
        contract,
        input_root,
        &tensor_path,
    )
    .map_err(EvaluationError::TensorDataset)?;
    let tensor_path = TemporaryFile(tensor_path);
    let model = model.canonicalize().map_err(EvaluationError::Io)?;
    if !fs::metadata(&model).map_err(EvaluationError::Io)?.is_file() {
        return Err(EvaluationError::InvalidModelPath);
    }
    let artifact = crate::onnx_artifact::inspect_onnx_artifact(&model)
        .map_err(EvaluationError::ArtifactFootprint)?;
    if fs::metadata(&model).map_err(EvaluationError::Io)?.len() != artifact.model_bytes {
        return Err(EvaluationError::ArtifactFootprint(
            crate::onnx_artifact::OnnxArtifactError::ExternalDataChanged,
        ));
    }
    let model_sha256 = hash_file(&model)?;
    let model_text = model.to_str().ok_or(EvaluationError::InvalidModelPath)?;
    let tensor_text = tensor_path
        .0
        .to_str()
        .ok_or(EvaluationError::InvalidTensorPath)?;
    let mut shape = Vec::with_capacity(prepared.sample_shape.len() + 1);
    shape.push(1usize);
    shape.extend_from_slice(&prepared.sample_shape);
    let inputs = JsonObject::from([
        ("model_path".to_owned(), model_text.into()),
        ("input_file_path".to_owned(), tensor_text.into()),
        ("input_name".to_owned(), prepared.input_name.clone().into()),
        ("sample_count".to_owned(), prepared.labels.len().into()),
        (
            "sample_shape".to_owned(),
            serde_json::to_value(shape).map_err(|_| EvaluationError::InvalidWorkerResponse)?,
        ),
    ]);
    let timeout_seconds = control.timeout.as_secs().max(1);
    let request = WorkerRequest::new(
        format!("tensor-evaluate-{}", std::process::id()),
        "evaluate_top1",
        inputs.clone(),
        JsonObject::from([(
            "graph_optimization_level".to_owned(),
            control.graph_optimization_level.into(),
        )]),
        timeout_seconds,
        "runs/tensor-evaluation",
    )
    .map_err(EvaluationError::Protocol)?;
    let spec = WorkerSpec::new(worker, working_directory).timeout(control.timeout);
    let evaluation = run_protocol_worker(&spec, &request, control.cancellation)
        .map_err(EvaluationError::Worker)?;
    let result = match evaluation.response {
        WorkerResponse::Ok { result, .. } => result,
        WorkerResponse::Error { error, .. } => {
            return Err(EvaluationError::WorkerRejected(error.message))
        }
        WorkerResponse::Cancelled { .. } => return Err(EvaluationError::WorkerCancelled),
    };
    if result
        .get("execution_provider")
        .and_then(serde_json::Value::as_str)
        != Some("CPUExecutionProvider")
    {
        return Err(EvaluationError::InvalidWorkerResponse);
    }
    let runtime_version = result
        .get("runtime_version")
        .and_then(serde_json::Value::as_str)
        .ok_or(EvaluationError::InvalidWorkerResponse)?
        .to_owned();
    let class_count = result
        .get("class_count")
        .and_then(serde_json::Value::as_u64)
        .filter(|count| (2..=u64::from(u32::MAX)).contains(count))
        .ok_or(EvaluationError::InvalidWorkerResponse)? as u32;
    let predictions = result
        .get("predictions")
        .and_then(serde_json::Value::as_array)
        .ok_or(EvaluationError::InvalidWorkerResponse)?;
    if predictions.len() != prepared.labels.len() {
        return Err(EvaluationError::PredictionCountMismatch {
            expected: prepared.labels.len(),
            actual: predictions.len(),
        });
    }
    if prepared.labels.iter().any(|label| *label >= class_count) {
        return Err(EvaluationError::LabelOutsideClassRange {
            classes: class_count,
        });
    }
    let mut correct_count = 0usize;
    for (prediction, label) in predictions.iter().zip(&prepared.labels) {
        let predicted = prediction
            .as_u64()
            .filter(|value| *value < u64::from(class_count))
            .ok_or(EvaluationError::InvalidWorkerResponse)?;
        if predicted == u64::from(*label) {
            correct_count += 1;
        }
    }
    let benchmark_request = WorkerRequest::new(
        format!("tensor-benchmark-{}", std::process::id()),
        "benchmark_file",
        inputs,
        JsonObject::from([
            ("warmup_runs".to_owned(), 50.into()),
            ("rounds".to_owned(), 5.into()),
            ("runs_per_round".to_owned(), 100.into()),
            (
                "intra_op_threads".to_owned(),
                control.intra_op_threads.into(),
            ),
            (
                "graph_optimization_level".to_owned(),
                control.graph_optimization_level.into(),
            ),
        ]),
        timeout_seconds,
        "runs/tensor-evaluation",
    )
    .map_err(EvaluationError::Protocol)?;
    let benchmark_output = run_protocol_worker(&spec, &benchmark_request, control.cancellation)
        .map_err(EvaluationError::Worker)?;
    let benchmark_value = match benchmark_output.response {
        WorkerResponse::Ok { result, .. } => {
            serde_json::to_value(result).map_err(|_| EvaluationError::InvalidWorkerResponse)?
        }
        WorkerResponse::Error { error, .. } => {
            return Err(EvaluationError::WorkerRejected(error.message))
        }
        WorkerResponse::Cancelled { .. } => return Err(EvaluationError::WorkerCancelled),
    };
    let benchmark: BenchmarkSummary = serde_json::from_value(benchmark_value)
        .map_err(|_| EvaluationError::InvalidWorkerResponse)?;
    if benchmark.runtime_version != runtime_version
        || benchmark.execution_provider != "CPUExecutionProvider"
        || !benchmark
            .available_execution_providers
            .iter()
            .any(|provider| provider == "CPUExecutionProvider")
        || benchmark.os != "Windows"
        || benchmark.intra_op_threads != control.intra_op_threads
        || benchmark.graph_optimization_level != control.graph_optimization_level
        || benchmark.workload_sample_count != prepared.labels.len()
        || benchmark.sample_count != benchmark.rounds * benchmark.runs_per_round
        || benchmark.round_latencies_ms.len() != benchmark.rounds
        || benchmark
            .round_latencies_ms
            .iter()
            .any(|round| round.len() != benchmark.runs_per_round)
        || benchmark.p50_latency_ms > benchmark.p95_latency_ms
        || benchmark.p95_latency_ms > benchmark.p99_latency_ms
        || !benchmark.p50_latency_ms.is_finite()
        || !benchmark.p95_latency_ms.is_finite()
    {
        return Err(EvaluationError::InvalidWorkerResponse);
    }
    let contract_sha256 = format!(
        "{:x}",
        Sha256::digest(
            serde_json::to_vec(contract).map_err(|_| EvaluationError::InvalidWorkerResponse)?
        )
    );
    if hash_file(&model)? != model_sha256 {
        return Err(EvaluationError::ArtifactFootprint(
            crate::onnx_artifact::OnnxArtifactError::ExternalDataChanged,
        ));
    }
    Ok(TensorTop1Report {
        schema_version: "1.0".into(),
        task: "single-label classification".into(),
        metric: "top1-accuracy".into(),
        dataset_id: manifest.dataset_id.clone(),
        dataset_partition: manifest.split.clone(),
        dataset_manifest_sha256: prepared.manifest_sha256,
        input_contract_sha256: contract_sha256,
        preprocessing_id: contract.preprocessing.id.clone(),
        model_sha256,
        onnx_file_bytes: artifact.model_bytes,
        external_tensor_data_bytes: artifact.total_bytes - artifact.model_bytes,
        external_tensor_data: artifact.external_data_files.clone(),
        artifact_size_method: artifact.method.to_owned(),
        artifact_bytes: artifact.total_bytes,
        artifact_size_complete: true,
        input_name: prepared.input_name,
        input_sample_shape: prepared.sample_shape,
        sample_count: prepared.labels.len(),
        correct_count,
        top1_accuracy: correct_count as f64 / prepared.labels.len() as f64,
        execution_provider: "CPUExecutionProvider".into(),
        runtime_version,
        benchmark,
    })
}

/// Selects the existing UCI adapter or the narrow manifest-backed float32 tensor adapter based
/// on the preprocessing document. The returned report preserves the common comparison fields.
pub fn evaluate_supported_manifest_top1_controlled(
    model: &Path,
    baseline_model: Option<&Path>,
    context: ManifestEvaluationContext<'_>,
) -> Result<Top1Report, EvaluationError> {
    let document = read_limited(context.preprocessing_document, 1024 * 1024)?;
    if let Ok(contract) =
        serde_json::from_slice::<crate::input_contract::TensorContractV2>(&document)
    {
        contract
            .validate()
            .map_err(|error| EvaluationError::UnsupportedTensorContract(error.to_string()))?;
        let root = context
            .preprocessing_document
            .parent()
            .unwrap_or(context.dataset_or_input_root);
        let model = model.canonicalize().map_err(EvaluationError::Io)?;
        let model_sha256_before = hash_file(&model)?;
        let benchmark_settings = JsonObject::from([
            ("warmup_runs".into(), 50.into()),
            ("rounds".into(), 5.into()),
            ("runs_per_round".into(), 100.into()),
            (
                "intra_op_threads".into(),
                context.control.intra_op_threads.into(),
            ),
            (
                "graph_optimization_level".into(),
                context.control.graph_optimization_level.into(),
            ),
        ]);
        let evaluated = crate::typed_inference::evaluate_manifest(
            crate::typed_inference::TypedDatasetEvaluationContext {
                model: &model,
                contract: &contract,
                manifest: context.manifest,
                input_root: root,
                worker: context.worker,
                working_directory: context.working_directory,
                timeout: context.control.timeout,
                requested_batch_size: 0,
                benchmark_settings: Some(&benchmark_settings),
                cancellation: Some(context.control.cancellation),
            },
        )
        .map_err(|error| EvaluationError::UnsupportedTensorContract(error.to_string()))?;
        let benchmark_value = evaluated
            .benchmark
            .ok_or(EvaluationError::InvalidWorkerResponse)?;
        let benchmark: BenchmarkSummary = serde_json::from_value(benchmark_value)
            .map_err(|_| EvaluationError::InvalidWorkerResponse)?;
        if benchmark.runtime_version.is_empty()
            || benchmark.execution_provider != "CPUExecutionProvider"
            || benchmark.sample_count != benchmark.rounds.saturating_mul(benchmark.runs_per_round)
            || benchmark.round_latencies_ms.len() != benchmark.rounds
            || benchmark
                .round_latencies_ms
                .iter()
                .any(|round| round.len() != benchmark.runs_per_round)
            || benchmark.os != "Windows"
            || benchmark.intra_op_threads != context.control.intra_op_threads
            || benchmark.graph_optimization_level != context.control.graph_optimization_level
            || !benchmark.p50_latency_ms.is_finite()
            || !benchmark.p95_latency_ms.is_finite()
            || !benchmark.p99_latency_ms.is_finite()
        {
            return Err(EvaluationError::InvalidWorkerResponse);
        }
        let artifact = crate::onnx_artifact::inspect_onnx_artifact(&model)
            .map_err(EvaluationError::ArtifactFootprint)?;
        let model_sha256 = hash_file(&model)?;
        if model_sha256 != model_sha256_before {
            return Err(EvaluationError::ArtifactFootprint(
                crate::onnx_artifact::OnnxArtifactError::ExternalDataChanged,
            ));
        }
        return Ok(Top1Report {
            schema_version: "1.0".into(),
            product: "QuantForge".into(),
            task: "single-label classification".into(),
            metric: "top1-accuracy".into(),
            evaluation_scope: "typed named-tensor manifest using ONNX Runtime protocol v2".into(),
            uncertainty_method:
                "accuracy is an empirical point estimate; latency raw samples retained".into(),
            dataset_id: context.manifest.dataset_id.clone(),
            dataset_split: context.manifest.split.clone(),
            dataset_sha256: evaluated.manifest_sha256,
            preprocessing_id: context.manifest.preprocessing_id.clone(),
            preprocessing_sha256: evaluated.contract_sha256,
            model_sha256,
            onnx_file_bytes: artifact.model_bytes,
            external_tensor_data_bytes: artifact.total_bytes - artifact.model_bytes,
            external_tensor_data: artifact.external_data_files.clone(),
            artifact_size_method: artifact.method.to_owned(),
            artifact_size_complete: true,
            sample_count: evaluated.sample_count,
            correct_count: evaluated.correct_count,
            top1_accuracy: evaluated.top1_accuracy,
            execution_provider: benchmark.execution_provider.clone(),
            runtime_version: benchmark.runtime_version.clone(),
            benchmark,
            streaming_evidence: evaluated.streaming_evidence,
        });
    }
    if let Ok(contract) =
        serde_json::from_slice::<crate::input_contract::InputContractV1>(&document)
    {
        let report = evaluate_tensor_manifest_top1_controlled(
            model,
            context.manifest,
            &contract,
            context.dataset_or_input_root,
            context.worker,
            context.working_directory,
            context.control,
        )?;
        return Ok(Top1Report {
            schema_version: report.schema_version,
            product: "QuantForge".into(),
            task: report.task,
            metric: report.metric,
            evaluation_scope: "manifest-backed already-preprocessed float32 tensor evaluation"
                .into(),
            uncertainty_method: "not estimated; reported accuracy is an empirical point estimate"
                .into(),
            dataset_id: report.dataset_id,
            dataset_split: report.dataset_partition,
            dataset_sha256: report.dataset_manifest_sha256,
            preprocessing_id: report.preprocessing_id,
            preprocessing_sha256: report.input_contract_sha256,
            model_sha256: report.model_sha256,
            onnx_file_bytes: report.onnx_file_bytes,
            external_tensor_data_bytes: report.external_tensor_data_bytes,
            external_tensor_data: report.external_tensor_data,
            artifact_size_method: report.artifact_size_method,
            artifact_size_complete: report.artifact_size_complete,
            sample_count: report.sample_count,
            correct_count: report.correct_count,
            top1_accuracy: report.top1_accuracy,
            execution_provider: report.execution_provider,
            runtime_version: report.runtime_version,
            benchmark: report.benchmark,
            streaming_evidence: None,
        });
    }
    match baseline_model {
        Some(baseline) => evaluate_uci_optdigits_candidate_top1_controlled(
            model,
            baseline,
            context.dataset_or_input_root,
            context.preprocessing_document,
            context.worker,
            context.working_directory,
            context.control,
        ),
        None => evaluate_uci_optdigits_top1_controlled(
            model,
            context.dataset_or_input_root,
            context.preprocessing_document,
            context.worker,
            context.working_directory,
            context.control,
        ),
    }
}

/// Verifies that a held-out manifest fingerprints the exact rows passed to the UCI evaluator.
/// The manifest input hash is the SHA-256 of each canonical UTF-8 CSV row without its line ending.
pub fn validate_uci_optdigits_manifest(
    dataset: &Path,
    manifest: &crate::dataset::DatasetManifest,
) -> Result<(), EvaluationError> {
    manifest
        .validate()
        .map_err(|_| EvaluationError::DatasetManifestMismatch { row: 0 })?;
    let bytes = read_limited(dataset, MAX_DATASET_BYTES as usize)?;
    let text = std::str::from_utf8(&bytes).map_err(|_| EvaluationError::InvalidDatasetEncoding)?;
    let rows: Vec<&str> = text.lines().collect();
    let parsed = parse_optdigits_test_csv(&bytes)?;
    if rows.len() != manifest.samples.len() || parsed.len() != manifest.samples.len() {
        return Err(EvaluationError::DatasetManifestMismatch {
            row: rows.len().min(manifest.samples.len()),
        });
    }
    for (index, ((row, parsed), entry)) in rows
        .iter()
        .zip(parsed.iter())
        .zip(manifest.samples.iter())
        .enumerate()
    {
        if entry.label != u32::from(parsed.label) || entry.input_sha256 != sha256(row.as_bytes()) {
            return Err(EvaluationError::DatasetManifestMismatch { row: index });
        }
    }
    Ok(())
}

/// Evaluates a candidate with the exact adapter and held-out dataset pinned to its baseline.
/// This reports candidate measurements only; callers still need to compare accuracy and size.
pub fn evaluate_uci_optdigits_candidate_top1(
    candidate_model: &Path,
    baseline_model: &Path,
    dataset: &Path,
    preprocessing: &Path,
    worker: &Path,
    working_directory: &Path,
) -> Result<Top1Report, EvaluationError> {
    evaluate_uci_optdigits_candidate_top1_controlled(
        candidate_model,
        baseline_model,
        dataset,
        preprocessing,
        worker,
        working_directory,
        EvaluationControl {
            cancellation: &CancellationToken::default(),
            timeout: Duration::from_secs(300),
            intra_op_threads: 1,
            graph_optimization_level: "disable",
        },
    )
}

/// Runs candidate evaluation and benchmarking with shared cancellation and a worker time cap.
pub fn evaluate_uci_optdigits_candidate_top1_controlled(
    candidate_model: &Path,
    baseline_model: &Path,
    dataset: &Path,
    preprocessing: &Path,
    worker: &Path,
    working_directory: &Path,
    control: EvaluationControl<'_>,
) -> Result<Top1Report, EvaluationError> {
    let baseline_model = baseline_model.canonicalize().map_err(EvaluationError::Io)?;
    let baseline_sha256 = hash_file(&baseline_model)?;
    evaluate_uci_optdigits_top1_internal(
        candidate_model,
        dataset,
        preprocessing,
        worker,
        working_directory,
        Some(&baseline_sha256),
        control,
    )
}

fn evaluate_uci_optdigits_top1_internal(
    model: &Path,
    dataset: &Path,
    preprocessing: &Path,
    worker: &Path,
    working_directory: &Path,
    baseline_model_sha256: Option<&str>,
    control: EvaluationControl<'_>,
) -> Result<Top1Report, EvaluationError> {
    let preprocessing_bytes = read_limited(preprocessing, 64 * 1024)?;
    let spec: PreprocessingSpec = serde_json::from_slice(&preprocessing_bytes)
        .map_err(EvaluationError::InvalidPreprocessing)?;
    if spec.id != PREPROCESSING_ID
        || spec.dataset_id != "uci-optical-recognition-of-handwritten-digits"
        || spec.source_shape != [8, 8]
        || spec.target_shape != [28, 28]
        || spec.source_min != 0
        || spec.source_max != 16
        || spec.normalization != "divide-by-16"
        || spec.resize != "half-pixel-bilinear-edge-clamp"
        || spec
            .input_contract
            .as_ref()
            .is_some_and(|contract| !valid_uci_input_contract(contract, &spec.input_name, &spec.id))
    {
        return Err(EvaluationError::UnsupportedPreprocessing);
    }

    let dataset_bytes = read_limited(dataset, MAX_DATASET_BYTES as usize)?;
    let samples = parse_optdigits_test_csv(&dataset_bytes)?;
    if samples.is_empty() {
        return Err(EvaluationError::EmptyDataset);
    }
    if samples.len() > MAX_SAMPLES {
        return Err(EvaluationError::TooManySamples(samples.len()));
    }
    let model = model.canonicalize().map_err(EvaluationError::Io)?;
    let model_metadata = fs::metadata(&model).map_err(EvaluationError::Io)?;
    if !model_metadata.is_file() {
        return Err(EvaluationError::InvalidModelPath);
    }
    let artifact_footprint = crate::onnx_artifact::inspect_onnx_artifact(&model)
        .map_err(EvaluationError::ArtifactFootprint)?;
    if artifact_footprint.model_bytes != model_metadata.len() {
        return Err(EvaluationError::ArtifactFootprint(
            crate::onnx_artifact::OnnxArtifactError::ExternalDataChanged,
        ));
    }
    let preprocessing_sha256 = sha256(&preprocessing_bytes);
    let model_sha256 = hash_file(&model)?;
    let expected_baseline_sha256 = baseline_model_sha256.unwrap_or(&spec.model_sha256);
    if !is_sha256(&spec.model_sha256)
        || !is_sha256(expected_baseline_sha256)
        || spec.model_sha256 != expected_baseline_sha256
        || (baseline_model_sha256.is_none() && model_sha256 != spec.model_sha256)
    {
        return Err(EvaluationError::UnsupportedModelHash);
    }
    let dataset_sha256 = sha256(&dataset_bytes);

    let tensor_path = TemporaryFile(create_tensor_file(&samples)?);
    let tensor_path_text = tensor_path
        .0
        .to_str()
        .ok_or(EvaluationError::InvalidTensorPath)?;
    let model_path_text = model.to_str().ok_or(EvaluationError::InvalidModelPath)?;
    let inputs = JsonObject::from([
        ("model_path".to_owned(), model_path_text.into()),
        ("input_file_path".to_owned(), tensor_path_text.into()),
        ("input_name".to_owned(), spec.input_name.into()),
        ("sample_count".to_owned(), samples.len().into()),
        ("sample_shape".to_owned(), serde_json::json!([1, 1, 28, 28])),
    ]);
    let worker_timeout_seconds = control.timeout.as_secs().max(1);
    let request = WorkerRequest::new(
        format!("evaluate-{}", std::process::id()),
        "evaluate_top1",
        inputs.clone(),
        JsonObject::from([(
            "graph_optimization_level".to_owned(),
            control.graph_optimization_level.into(),
        )]),
        worker_timeout_seconds,
        "runs/baseline",
    )
    .map_err(EvaluationError::Protocol)?;
    let specification = WorkerSpec::new(worker, working_directory).timeout(control.timeout);
    let output = run_protocol_worker(&specification, &request, control.cancellation)
        .map_err(EvaluationError::Worker)?;
    let benchmark_request = WorkerRequest::new(
        format!("benchmark-{}", std::process::id()),
        "benchmark_file",
        inputs,
        JsonObject::from([
            ("warmup_runs".to_owned(), 50.into()),
            ("rounds".to_owned(), 5.into()),
            ("runs_per_round".to_owned(), 100.into()),
            (
                "intra_op_threads".to_owned(),
                control.intra_op_threads.into(),
            ),
            (
                "graph_optimization_level".to_owned(),
                control.graph_optimization_level.into(),
            ),
        ]),
        worker_timeout_seconds,
        "runs/baseline",
    )
    .map_err(EvaluationError::Protocol)?;
    let benchmark_output =
        run_protocol_worker(&specification, &benchmark_request, control.cancellation)
            .map_err(EvaluationError::Worker)?;
    let benchmark_value = match benchmark_output.response {
        WorkerResponse::Ok { result, .. } => {
            serde_json::to_value(result).map_err(|_| EvaluationError::InvalidWorkerResponse)?
        }
        WorkerResponse::Error { error, .. } => {
            return Err(EvaluationError::WorkerRejected(error.message));
        }
        WorkerResponse::Cancelled { .. } => return Err(EvaluationError::WorkerCancelled),
    };
    let benchmark: BenchmarkSummary = serde_json::from_value(benchmark_value)
        .map_err(|_| EvaluationError::InvalidWorkerResponse)?;
    if benchmark.sample_count != benchmark.rounds * benchmark.runs_per_round
        || benchmark.round_latencies_ms.len() != benchmark.rounds
        || benchmark
            .round_latencies_ms
            .iter()
            .any(|round| round.len() != benchmark.runs_per_round)
        || benchmark.batch_size != 1
        || benchmark.workload_sample_count != samples.len()
        || benchmark.p50_latency_ms > benchmark.p95_latency_ms
        || benchmark.p95_latency_ms > benchmark.p99_latency_ms
    {
        return Err(EvaluationError::InvalidWorkerResponse);
    }
    let (result, runtime_version) = match output.response {
        WorkerResponse::Ok { result, .. } => {
            let runtime = result
                .get("runtime_version")
                .and_then(serde_json::Value::as_str)
                .ok_or(EvaluationError::InvalidWorkerResponse)?
                .to_owned();
            (result, runtime)
        }
        WorkerResponse::Error { error, .. } => {
            return Err(EvaluationError::WorkerRejected(error.message));
        }
        WorkerResponse::Cancelled { .. } => return Err(EvaluationError::WorkerCancelled),
    };
    if benchmark.runtime_version != runtime_version
        || benchmark.execution_provider != "CPUExecutionProvider"
        || !benchmark
            .available_execution_providers
            .iter()
            .any(|provider| provider == "CPUExecutionProvider")
        || benchmark.os != "Windows"
        || benchmark.cpu.is_empty()
        || !benchmark.load_duration_ms.is_finite()
        || !benchmark.p50_latency_ms.is_finite()
        || !benchmark.p95_latency_ms.is_finite()
        || !benchmark.p99_latency_ms.is_finite()
        || !benchmark.throughput_items_per_second.is_finite()
    {
        return Err(EvaluationError::InvalidWorkerResponse);
    }
    let predictions = result
        .get("predictions")
        .and_then(serde_json::Value::as_array)
        .ok_or(EvaluationError::InvalidWorkerResponse)?;
    if predictions.len() != samples.len() {
        return Err(EvaluationError::PredictionCountMismatch {
            expected: samples.len(),
            actual: predictions.len(),
        });
    }
    let mut correct_count = 0;
    for (prediction, sample) in predictions.iter().zip(&samples) {
        let prediction = prediction
            .as_u64()
            .filter(|value| *value <= 9)
            .ok_or(EvaluationError::InvalidWorkerResponse)? as u8;
        if prediction == sample.label {
            correct_count += 1;
        }
    }
    let external_tensor_data_bytes =
        artifact_footprint.total_bytes - artifact_footprint.model_bytes;
    Ok(Top1Report {
        schema_version: "1.0".to_owned(),
        product: "QuantForge".to_owned(),
        task: "single-label handwritten digit classification".to_owned(),
        metric: "top1-accuracy".to_owned(),
        evaluation_scope: "cross-domain UCI Optdigits-to-MNIST input adaptation; not the model's original MNIST score".to_owned(),
        uncertainty_method: "not estimated; reported accuracy is an empirical point estimate".to_owned(),
        dataset_id: spec.dataset_id,
        dataset_split: "test".to_owned(),
        dataset_sha256,
        preprocessing_id: spec.id,
        preprocessing_sha256,
        model_sha256,
        onnx_file_bytes: model_metadata.len(),
        external_tensor_data_bytes,
        external_tensor_data: artifact_footprint.external_data_files,
        artifact_size_method: artifact_footprint.method.to_owned(),
        artifact_size_complete: true,
        sample_count: samples.len(),
        correct_count,
        top1_accuracy: correct_count as f64 / samples.len() as f64,
        execution_provider: "CPUExecutionProvider".to_owned(),
        runtime_version,
        benchmark,
        streaming_evidence: None,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PreprocessingSpec {
    id: String,
    dataset_id: String,
    model_sha256: String,
    input_name: String,
    source_shape: [usize; 2],
    target_shape: [usize; 2],
    source_min: u8,
    source_max: u8,
    normalization: String,
    resize: String,
    #[serde(default)]
    input_contract: Option<crate::input_contract::InputContractV1>,
}

fn valid_uci_input_contract(
    contract: &crate::input_contract::InputContractV1,
    input_name: &str,
    preprocessing_id: &str,
) -> bool {
    use crate::input_contract::{
        FeatureOrder, MissingValuePolicy, PreprocessingOperation, TensorDimension,
        TensorElementType,
    };
    let expected_operations = vec![
        PreprocessingOperation::ResizeBilinear {
            source_shape: [8, 8],
            target_shape: [28, 28],
            coordinate_mode: "half_pixel".into(),
            border_mode: "edge_clamp".into(),
        },
        PreprocessingOperation::Scale {
            multiplier: 0.0625,
            offset: 0.0,
        },
    ];
    contract.validate().is_ok()
        && contract.schema_version == 1
        && contract.dataset_id == "uci-optical-recognition-of-handwritten-digits"
        && contract.partition == "validation"
        && contract.tensors.len() == 1
        && contract.tensors[0].name == input_name
        && contract.tensors[0].element_type == TensorElementType::Float32
        && contract.tensors[0].shape
            == [
                TensorDimension::Fixed(1),
                TensorDimension::Fixed(1),
                TensorDimension::Fixed(28),
                TensorDimension::Fixed(28),
            ]
        && contract.feature_order == FeatureOrder::RowMajor
        && contract.preprocessing.id == preprocessing_id
        && contract.preprocessing.operations == expected_operations
        && contract.missing_values == MissingValuePolicy::Reject
        && contract.categorical_encodings.is_empty()
        && contract.target.as_ref().is_some_and(|target| {
            target.source == "last_csv_column" && target.label_mapping.is_empty()
        })
}

struct Sample {
    label: u8,
    pixels: [u8; 64],
}

fn parse_optdigits_test_csv(bytes: &[u8]) -> Result<Vec<Sample>, EvaluationError> {
    let text = std::str::from_utf8(bytes).map_err(|_| EvaluationError::InvalidDatasetEncoding)?;
    let mut samples = Vec::new();
    for (line_index, line) in text.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            return Err(EvaluationError::InvalidDatasetRow(line_index + 1));
        }
        let mut values = line.split(',');
        let mut pixels = [0_u8; 64];
        for pixel in &mut pixels {
            *pixel = parse_digit(values.next(), line_index + 1)?;
            if *pixel > 16 {
                return Err(EvaluationError::PixelOutOfRange(line_index + 1));
            }
        }
        let label = parse_digit(values.next(), line_index + 1)?;
        if label > 9 || values.next().is_some() {
            return Err(EvaluationError::InvalidDatasetRow(line_index + 1));
        }
        samples.push(Sample { label, pixels });
    }
    Ok(samples)
}

fn parse_digit(value: Option<&str>, row: usize) -> Result<u8, EvaluationError> {
    value
        .ok_or(EvaluationError::InvalidDatasetRow(row))?
        .parse::<u8>()
        .map_err(|_| EvaluationError::InvalidDatasetRow(row))
}

fn create_tensor_file(samples: &[Sample]) -> Result<PathBuf, EvaluationError> {
    let mut path = std::env::temp_dir();
    path.push(format!(
        "quantforge-eval-{}-{}.f32",
        std::process::id(),
        unique_suffix()
    ));
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        let mut tensor = Vec::with_capacity(PIXELS_PER_SAMPLE * 4);
        for sample in samples {
            let resized = resize_8_to_28(&sample.pixels);
            tensor.clear();
            for value in resized {
                tensor.extend_from_slice(&value.to_le_bytes());
            }
            file.write_all(&tensor)?;
        }
        file.flush()?;
        Ok::<(), io::Error>(())
    })();
    if let Err(error) = result {
        let _ = fs::remove_file(&path);
        return Err(EvaluationError::Io(error));
    }
    Ok(path)
}

fn resize_8_to_28(source: &[u8; 64]) -> [f32; PIXELS_PER_SAMPLE] {
    let mut target = [0.0_f32; PIXELS_PER_SAMPLE];
    for y in 0..28 {
        let sy = (((y as f32 + 0.5) * (8.0 / 28.0)) - 0.5).clamp(0.0, 7.0);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(7);
        let fy = sy - y0 as f32;
        for x in 0..28 {
            let sx = (((x as f32 + 0.5) * (8.0 / 28.0)) - 0.5).clamp(0.0, 7.0);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(7);
            let fx = sx - x0 as f32;
            let a = source[y0 * 8 + x0] as f32;
            let b = source[y0 * 8 + x1] as f32;
            let c = source[y1 * 8 + x0] as f32;
            let d = source[y1 * 8 + x1] as f32;
            let top = a + (b - a) * fx;
            let bottom = c + (d - c) * fx;
            target[y * 28 + x] = (top + (bottom - top) * fy) / 16.0;
        }
    }
    target
}

fn read_limited(path: &Path, maximum: usize) -> Result<Vec<u8>, EvaluationError> {
    let metadata = fs::metadata(path).map_err(EvaluationError::Io)?;
    if !metadata.is_file() || metadata.len() > maximum as u64 {
        return Err(EvaluationError::FileTooLarge(maximum));
    }
    fs::read(path).map_err(EvaluationError::Io)
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn hash_file(path: &Path) -> Result<String, EvaluationError> {
    let mut file = fs::File::open(path).map_err(EvaluationError::Io)?;
    let mut hasher = Sha256::new();
    io::copy(&mut file, &mut hasher).map_err(EvaluationError::Io)?;
    Ok(format!("{:x}", hasher.finalize()))
}

fn unique_suffix() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
}

struct TemporaryFile(PathBuf);

impl Drop for TemporaryFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[derive(Debug)]
pub enum EvaluationError {
    Io(io::Error),
    ArtifactFootprint(crate::onnx_artifact::OnnxArtifactError),
    InvalidPreprocessing(serde_json::Error),
    UnsupportedPreprocessing,
    InvalidDatasetEncoding,
    InvalidDatasetRow(usize),
    PixelOutOfRange(usize),
    EmptyDataset,
    TooManySamples(usize),
    FileTooLarge(usize),
    InvalidModelPath,
    UnsupportedModelHash,
    InvalidTensorPath,
    Protocol(crate::protocol::ProtocolViolation),
    Worker(crate::worker::ProtocolWorkerError),
    WorkerRejected(String),
    WorkerCancelled,
    InvalidWorkerResponse,
    PredictionCountMismatch { expected: usize, actual: usize },
    DatasetManifestMismatch { row: usize },
    TensorDataset(crate::tensor_dataset::TensorDatasetError),
    UnsupportedTensorContract(String),
    LabelOutsideClassRange { classes: u32 },
}

impl std::fmt::Display for EvaluationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "evaluation file error: {error}"),
            Self::ArtifactFootprint(error) => write!(formatter, "could not account for ONNX external data: {error}"),
            Self::InvalidPreprocessing(error) => {
                write!(formatter, "invalid preprocessing specification: {error}")
            }
            Self::UnsupportedPreprocessing => formatter.write_str(
                "preprocessing specification is not the supported UCI Optdigits v1 adapter",
            ),
            Self::InvalidDatasetEncoding => formatter.write_str("dataset is not valid UTF-8 CSV"),
            Self::InvalidDatasetRow(row) => write!(
                formatter,
                "invalid Optdigits CSV row {row}; expected 64 pixel integers followed by one label"
            ),
            Self::PixelOutOfRange(row) => write!(
                formatter,
                "pixel value on Optdigits CSV row {row} is outside 0..=16"
            ),
            Self::EmptyDataset => formatter.write_str("evaluation dataset has no samples"),
            Self::TooManySamples(count) => write!(
                formatter,
                "evaluation dataset has {count} samples; limit is {MAX_SAMPLES}"
            ),
            Self::FileTooLarge(limit) => {
                write!(formatter, "evaluation file exceeds the {limit}-byte limit")
            }
            Self::InvalidModelPath => {
                formatter.write_str("model path must identify a regular Unicode path")
            }
            Self::UnsupportedModelHash => formatter.write_str(
                "model SHA-256 does not match the single-file model pinned by this preprocessing adapter",
            ),
            Self::InvalidTensorPath => {
                formatter.write_str("temporary tensor path must be valid Unicode")
            }
            Self::Protocol(error) => write!(
                formatter,
                "could not construct evaluation worker request: {error}"
            ),
            Self::Worker(error) => write!(formatter, "evaluation worker failed: {error}"),
            Self::WorkerRejected(message) => write!(
                formatter,
                "evaluation worker rejected the model or inputs: {message}"
            ),
            Self::WorkerCancelled => formatter.write_str("evaluation worker was cancelled"),
            Self::InvalidWorkerResponse => {
                formatter.write_str("evaluation worker response was incomplete or invalid")
            }
            Self::PredictionCountMismatch { expected, actual } => write!(
                formatter,
                "worker returned {actual} predictions for {expected} evaluation samples"
            ),
            Self::DatasetManifestMismatch { row } => write!(
                formatter,
                "held-out manifest does not match the dataset rows, labels, and hashes (first mismatch at row {row})"
            ),
            Self::TensorDataset(error) => write!(formatter, "tensor dataset preparation failed: {error}"),
            Self::UnsupportedTensorContract(reason) => write!(formatter, "unsupported tensor evaluation contract: {reason}"),
            Self::LabelOutsideClassRange { classes } => write!(formatter, "manifest label is outside model class range 0..{classes}"),
        }
    }
}

impl std::error::Error for EvaluationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::ArtifactFootprint(error) => Some(error),
            Self::TensorDataset(error) => Some(error),
            Self::InvalidPreprocessing(error) => Some(error),
            Self::Protocol(error) => Some(error),
            Self::Worker(error) => Some(error),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{is_sha256, parse_optdigits_test_csv, resize_8_to_28};
    use crate::dataset::{DatasetManifest, DatasetSample};

    fn valid_row() -> String {
        let mut columns = vec!["0"; 64];
        columns.push("9");
        format!("{}\n", columns.join(","))
    }

    #[test]
    fn heldout_manifest_is_bound_to_exact_csv_rows_labels_and_hashes() {
        let row = valid_row();
        let path = std::env::temp_dir().join(format!(
            "quantforge-heldout-manifest-{}-{}.csv",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, &row).expect("write row");
        let manifest = DatasetManifest {
            schema_version: 1,
            dataset_id: "uci-test".into(),
            split: "test".into(),
            preprocessing_id: "preprocess-v1".into(),
            samples: vec![DatasetSample {
                id: "test-row-1".into(),
                label: 9,
                input_path: "rows/0.csv".into(),
                input_sha256: super::sha256(row.trim_end().as_bytes()),
                inputs: None,
            }],
            stream: None,
        };
        assert!(super::validate_uci_optdigits_manifest(&path, &manifest).is_ok());
        let mut changed_label = manifest.clone();
        changed_label.samples[0].label = 8;
        assert!(super::validate_uci_optdigits_manifest(&path, &changed_label).is_err());
        let mut changed_hash = manifest;
        changed_hash.samples[0].input_sha256 = "a".repeat(64);
        assert!(super::validate_uci_optdigits_manifest(&path, &changed_hash).is_err());
        std::fs::remove_file(path).expect("remove fixture");
    }

    #[test]
    fn parses_well_formed_optdigits_row() {
        let row = valid_row();
        let samples = parse_optdigits_test_csv(row.as_bytes()).expect("valid row");
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].label, 9);
    }

    #[test]
    fn rejects_bad_column_counts_and_pixel_ranges() {
        assert!(parse_optdigits_test_csv(b"1,2,3\n").is_err());
        let row = format!("{}9\n", vec!["17,"; 64].concat());
        assert!(parse_optdigits_test_csv(row.as_bytes()).is_err());
    }

    #[test]
    fn resize_preserves_uniform_intensity_and_finite_range() {
        let resized = resize_8_to_28(&[16; 64]);
        assert!(resized.iter().all(|value| *value == 1.0));
        let zeros = resize_8_to_28(&[0; 64]);
        assert!(zeros.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn resize_places_source_values_in_a_bounded_normalized_range() {
        let mut pixels = [0; 64];
        pixels[0] = 16;
        let resized = resize_8_to_28(&pixels);
        assert!(resized.iter().all(|value| (0.0..=1.0).contains(value)));
        assert!(resized[0] > 0.0);
        assert!(resized[27 * 28 + 27] == 0.0);
    }

    #[test]
    fn accepts_only_lowercase_sha256_fingerprints() {
        assert!(is_sha256(
            "5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd"
        ));
        assert!(!is_sha256("ABC"));
        assert!(!is_sha256(
            "5C688690F8BACF667D4C2074AF5AD0646CA328D7AB03ECCF944A65B320171BDD"
        ));
    }

    #[test]
    fn documented_uci_preprocessing_uses_the_shared_tensor_contract() {
        let spec: super::PreprocessingSpec = serde_json::from_str(include_str!(
            "../../../docs/datasets/uci-optdigits8-to-mnist28-v1.json"
        ))
        .expect("documented preprocessing schema");
        let contract = spec.input_contract.as_ref().expect("shared contract");
        assert!(super::valid_uci_input_contract(
            contract,
            &spec.input_name,
            &spec.id
        ));
        let mut changed = contract.clone();
        changed.preprocessing.operations[1] =
            crate::input_contract::PreprocessingOperation::Scale {
                multiplier: 0.1,
                offset: 0.0,
            };
        assert!(!super::valid_uci_input_contract(
            &changed,
            &spec.input_name,
            &spec.id
        ));
    }
}
