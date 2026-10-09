//! Rust orchestration boundary for isolated ONNX Runtime quantization workers.

use crate::artifacts::{fingerprint_file, ArtifactError};
use crate::protocol::{JsonObject, WorkerRequest, WorkerResponse};
use crate::worker::{run_protocol_worker, CancellationToken, ProtocolWorkerError, WorkerSpec};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Deterministic dynamic INT8 options. Static calibration is a separate operation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DynamicQuantizationSettings {
    pub per_channel: bool,
    pub reduce_range: bool,
    pub op_types_to_quantize: Vec<String>,
    pub nodes_to_exclude: Vec<String>,
}

impl Default for DynamicQuantizationSettings {
    fn default() -> Self {
        Self {
            per_channel: false,
            reduce_range: false,
            op_types_to_quantize: vec!["MatMul".to_owned(), "Gemm".to_owned()],
            nodes_to_exclude: Vec::new(),
        }
    }
}

impl DynamicQuantizationSettings {
    pub fn validate(&self) -> Result<(), QuantizationError> {
        validate_names(&self.op_types_to_quantize, 64)?;
        validate_names(&self.nodes_to_exclude, 256)
    }
}

/// A worker-confirmed and locally rehashed dynamic INT8 artifact.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DynamicQuantizationResult {
    pub method: String,
    pub runtime_version: String,
    pub python_version: String,
    pub source_model_sha256: String,
    pub source_model_bytes: u64,
    pub model_path: PathBuf,
    pub model_sha256: String,
    pub model_bytes: u64,
    pub requested_operator_types: Vec<String>,
    pub quantized_operator_count: usize,
    pub quantized_node_types: Vec<String>,
    pub excluded_node_count: usize,
    pub validated_onnx: bool,
}

/// Supported ONNX Runtime 1.30 static calibration options.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StaticQuantizationSettings {
    pub quant_format: String,
    pub calibration_method: String,
    pub per_channel: bool,
    pub reduce_range: bool,
    pub op_types_to_quantize: Vec<String>,
}

impl Default for StaticQuantizationSettings {
    fn default() -> Self {
        Self {
            quant_format: "QDQ".into(),
            calibration_method: "MinMax".into(),
            per_channel: false,
            reduce_range: false,
            op_types_to_quantize: vec!["MatMul".into(), "Gemm".into()],
        }
    }
}

impl StaticQuantizationSettings {
    pub fn validate(&self) -> Result<(), QuantizationError> {
        if !["QDQ", "QOperator"].contains(&self.quant_format.as_str())
            || !["MinMax", "Entropy", "Percentile"].contains(&self.calibration_method.as_str())
        {
            return Err(QuantizationError::InvalidSettings);
        }
        validate_names(&self.op_types_to_quantize, 64)
    }
}

/// Verified static INT8 artifact and calibration provenance returned by the worker.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StaticQuantizationResult {
    pub method: String,
    pub runtime_version: String,
    pub python_version: String,
    pub source_model_sha256: String,
    pub source_model_bytes: u64,
    pub model_path: PathBuf,
    pub model_sha256: String,
    pub model_bytes: u64,
    pub quant_format: String,
    pub calibration_method: String,
    pub calibration_sample_count: usize,
    pub calibration_contract_sha256: String,
    pub calibration_dataset_id: String,
    pub calibration_split: String,
    pub preprocessing_id: String,
    pub quantized_node_types: Vec<String>,
    pub validated_onnx: bool,
}

/// Runs static INT8 using a versioned calibration input contract and verifies the output bytes.
pub fn run_static_quantization(
    worker: &WorkerSpec,
    cancellation: &CancellationToken,
    model_path: &Path,
    calibration_contract_path: &Path,
    validation_manifest_path: &Path,
    output_directory: &Path,
    settings: &StaticQuantizationSettings,
) -> Result<StaticQuantizationResult, QuantizationError> {
    settings.validate()?;
    let model_path = model_path.canonicalize().map_err(QuantizationError::Io)?;
    let contract_path = calibration_contract_path
        .canonicalize()
        .map_err(QuantizationError::Io)?;
    let calibration_contract: Value =
        serde_json::from_slice(&std::fs::read(&contract_path).map_err(QuantizationError::Io)?)
            .map_err(QuantizationError::Serialization)?;
    validate_shared_input_contract(&calibration_contract)?;
    validate_calibration_split(&calibration_contract, validation_manifest_path)?;
    let (source_sha256, source_model_bytes) =
        fingerprint_file(&model_path).map_err(QuantizationError::Artifact)?;
    let contract_sha256 = fingerprint_file(&contract_path)
        .map_err(QuantizationError::Artifact)?
        .0;
    let contract_sample_count = calibration_contract
        .get("samples")
        .and_then(Value::as_array)
        .map(Vec::len)
        .ok_or(QuantizationError::InvalidCalibrationContract)?;
    let contract_preprocessing_id = calibration_contract
        .get("preprocessing")
        .and_then(|value| value.get("id"))
        .and_then(Value::as_str)
        .ok_or(QuantizationError::InvalidCalibrationContract)?;
    let contract_dataset_id = calibration_contract
        .get("dataset_id")
        .and_then(Value::as_str)
        .ok_or(QuantizationError::InvalidCalibrationContract)?;
    let contract_split = calibration_contract
        .get("split")
        .and_then(Value::as_str)
        .ok_or(QuantizationError::InvalidCalibrationContract)?;
    let output_directory = output_directory
        .canonicalize()
        .map_err(QuantizationError::Io)?;
    if !output_directory.is_dir() {
        return Err(QuantizationError::InvalidOutputDirectory);
    }
    let text = |path: &Path| {
        path.to_str()
            .map(str::to_owned)
            .ok_or(QuantizationError::NonUnicodePath)
    };
    let inputs = JsonObject::from([
        ("model_path".into(), Value::String(text(&model_path)?)),
        ("model_sha256".into(), Value::String(source_sha256.clone())),
        (
            "calibration_contract_path".into(),
            Value::String(text(&contract_path)?),
        ),
    ]);
    let expected_format = settings.quant_format.clone();
    let expected_calibration_method = settings.calibration_method.clone();
    let settings = serde_json::json!({
        "quant_format": settings.quant_format, "calibration_method": settings.calibration_method,
        "per_channel": settings.per_channel, "reduce_range": settings.reduce_range,
        "op_types_to_quantize": settings.op_types_to_quantize,
    })
    .as_object()
    .ok_or(QuantizationError::InvalidWorkerResponse)?
    .clone()
    .into_iter()
    .collect();
    let output_text = text(&output_directory)?;
    let request = WorkerRequest::new(
        format!(
            "quantize-static-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ),
        "quantize_static",
        inputs,
        settings,
        3600,
        &output_text,
    )
    .map_err(QuantizationError::Protocol)?;
    let output = run_protocol_worker(
        &worker.clone().timeout(Duration::from_secs(3600)),
        &request,
        cancellation,
    )
    .map_err(QuantizationError::Worker)?;
    let value = match &output.response {
        WorkerResponse::Ok { result, .. } => {
            serde_json::to_value(result).map_err(QuantizationError::Serialization)?
        }
        WorkerResponse::Error { error, .. } => {
            return Err(QuantizationError::WorkerRejected {
                code: error.code,
                message: error.message.clone(),
            })
        }
        WorkerResponse::Cancelled { .. } => return Err(QuantizationError::WorkerCancelled),
    };
    let result: StaticQuantizationResult =
        serde_json::from_value(value).map_err(QuantizationError::Serialization)?;
    if result.method != "static_int8"
        || result.runtime_version.is_empty()
        || result.python_version.is_empty()
        || result.source_model_sha256 != source_sha256
        || result.source_model_bytes != source_model_bytes
        || result.calibration_contract_sha256 != contract_sha256
        || result.calibration_sample_count != contract_sample_count
        || result.calibration_dataset_id != contract_dataset_id
        || result.calibration_split != contract_split
        || result.preprocessing_id != contract_preprocessing_id
        || result.quant_format != expected_format
        || result.calibration_method != expected_calibration_method
        || result.quantized_node_types.is_empty()
        || !result.validated_onnx
    {
        return Err(QuantizationError::InvalidWorkerResponse);
    }
    let expected = output_directory.join("quantized.onnx");
    let reported = result
        .model_path
        .canonicalize()
        .map_err(QuantizationError::Io)?;
    if reported != expected {
        return Err(QuantizationError::OutputPathMismatch);
    }
    let (digest, size) = fingerprint_file(&reported).map_err(QuantizationError::Artifact)?;
    if digest != result.model_sha256 || size != result.model_bytes {
        return Err(QuantizationError::OutputIntegrityMismatch);
    }
    Ok(result)
}

fn validate_shared_input_contract(contract: &Value) -> Result<(), QuantizationError> {
    let Some(value) = contract.get("input_contract") else {
        // Version-1 calibration documents remain readable during the migration period.
        return Ok(());
    };
    let shared: crate::input_contract::InputContractV1 =
        serde_json::from_value(value.clone()).map_err(QuantizationError::Serialization)?;
    shared
        .validate()
        .map_err(|_| QuantizationError::InvalidCalibrationContract)?;
    let preprocessing_id = contract
        .get("preprocessing")
        .and_then(|item| item.get("id"))
        .and_then(Value::as_str)
        .ok_or(QuantizationError::InvalidCalibrationContract)?;
    if shared.preprocessing.id != preprocessing_id
        || contract.get("dataset_id").and_then(Value::as_str) != Some(&shared.dataset_id)
        || contract.get("split").and_then(Value::as_str) != Some(&shared.partition)
    {
        return Err(QuantizationError::InvalidCalibrationContract);
    }
    let legacy_tensors = contract
        .get("tensors")
        .and_then(Value::as_array)
        .ok_or(QuantizationError::InvalidCalibrationContract)?;
    if legacy_tensors.len() != shared.tensors.len() {
        return Err(QuantizationError::InvalidCalibrationContract);
    }
    for tensor in &shared.tensors {
        let matching = legacy_tensors.iter().any(|legacy| {
            legacy.get("name").and_then(Value::as_str) == Some(tensor.name.as_str())
                && legacy.get("dtype").and_then(Value::as_str) == Some("float32")
                && tensor.element_type == crate::input_contract::TensorElementType::Float32
                && legacy
                    .get("shape")
                    .and_then(Value::as_array)
                    .is_some_and(|shape| {
                        shape.len() == tensor.shape.len()
                            && shape.iter().zip(&tensor.shape).all(|(value, dimension)| {
                                value.as_u64().and_then(|value| u32::try_from(value).ok())
                                    == match dimension {
                                        crate::input_contract::TensorDimension::Fixed(size) => {
                                            Some(*size)
                                        }
                                        crate::input_contract::TensorDimension::Dynamic(_) => None,
                                    }
                            })
                    })
        });
        if !matching {
            return Err(QuantizationError::InvalidCalibrationContract);
        }
    }
    Ok(())
}

fn validate_calibration_split(
    contract: &Value,
    validation_path: &Path,
) -> Result<(), QuantizationError> {
    let required_text = |key: &str| {
        contract
            .get(key)
            .and_then(Value::as_str)
            .ok_or(QuantizationError::InvalidCalibrationContract)
    };
    let validation = crate::dataset::DatasetManifest::read(validation_path)
        .map_err(QuantizationError::Dataset)?;
    let rows = contract
        .get("samples")
        .and_then(Value::as_array)
        .ok_or(QuantizationError::InvalidCalibrationContract)?;
    let samples = rows
        .iter()
        .map(|row| {
            let id = row
                .get("id")
                .and_then(Value::as_str)
                .ok_or(QuantizationError::InvalidCalibrationContract)?;
            let digest = row
                .get("input_sha256")
                .and_then(Value::as_str)
                .ok_or(QuantizationError::InvalidCalibrationContract)?;
            Ok(crate::dataset::DatasetSample {
                id: id.to_owned(),
                label: 0,
                input_path: format!("calibration/{id}.bin"),
                input_sha256: digest.to_owned(),
            })
        })
        .collect::<Result<Vec<_>, QuantizationError>>()?;
    let preprocessing_id = contract
        .get("preprocessing")
        .and_then(|value| value.get("id"))
        .and_then(Value::as_str)
        .ok_or(QuantizationError::InvalidCalibrationContract)?;
    let calibration = crate::dataset::DatasetManifest {
        schema_version: 1,
        dataset_id: required_text("dataset_id")?.to_owned(),
        split: required_text("split")?.to_owned(),
        preprocessing_id: preprocessing_id.to_owned(),
        samples,
    };
    crate::dataset::ensure_disjoint_splits(&calibration, &validation)
        .map_err(QuantizationError::Dataset)
}

/// Runs dynamic INT8 quantization in a supervised worker process and verifies its output.
pub fn run_dynamic_quantization(
    worker: &WorkerSpec,
    cancellation: &CancellationToken,
    model_path: &Path,
    output_directory: &Path,
    settings: &DynamicQuantizationSettings,
) -> Result<DynamicQuantizationResult, QuantizationError> {
    settings.validate()?;
    let model_path = model_path.canonicalize().map_err(QuantizationError::Io)?;
    let (source_sha256, source_model_bytes) =
        fingerprint_file(&model_path).map_err(QuantizationError::Artifact)?;
    let output_directory = output_directory
        .canonicalize()
        .map_err(QuantizationError::Io)?;
    if !output_directory.is_dir() {
        return Err(QuantizationError::InvalidOutputDirectory);
    }
    let model_path_text = model_path
        .to_str()
        .ok_or(QuantizationError::NonUnicodePath)?;
    let output_directory_text = output_directory
        .to_str()
        .ok_or(QuantizationError::NonUnicodePath)?;
    let inputs = JsonObject::from([
        (
            "model_path".to_owned(),
            Value::String(model_path_text.to_owned()),
        ),
        (
            "model_sha256".to_owned(),
            Value::String(source_sha256.clone()),
        ),
    ]);
    let settings_value = serde_json::json!({
        "per_channel": settings.per_channel,
        "reduce_range": settings.reduce_range,
        "op_types_to_quantize": settings.op_types_to_quantize,
        "nodes_to_exclude": settings.nodes_to_exclude,
    });
    let settings_object = settings_value
        .as_object()
        .ok_or(QuantizationError::InvalidWorkerResponse)?
        .iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let request = WorkerRequest::new(
        format!(
            "quantize-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ),
        "quantize_dynamic",
        inputs,
        settings_object,
        3600,
        output_directory_text,
    )
    .map_err(QuantizationError::Protocol)?;
    let specification = worker.clone().timeout(Duration::from_secs(3600));
    let output = run_protocol_worker(&specification, &request, cancellation)
        .map_err(QuantizationError::Worker)?;
    let result_value = match &output.response {
        WorkerResponse::Ok { result, .. } => {
            serde_json::to_value(result).map_err(QuantizationError::Serialization)?
        }
        WorkerResponse::Error { error, .. } => {
            return Err(QuantizationError::WorkerRejected {
                code: error.code,
                message: error.message.clone(),
            });
        }
        WorkerResponse::Cancelled { .. } => return Err(QuantizationError::WorkerCancelled),
    };
    let result: DynamicQuantizationResult =
        serde_json::from_value(result_value).map_err(QuantizationError::Serialization)?;
    if result.method != "dynamic_int8"
        || result.runtime_version.is_empty()
        || result.python_version.is_empty()
        || result.source_model_sha256 != source_sha256
        || result.source_model_bytes != source_model_bytes
        || result.quantized_operator_count == 0
        || result.quantized_node_types.is_empty()
        || !result.validated_onnx
        || result.requested_operator_types
            != (if settings.op_types_to_quantize.is_empty() {
                vec!["MatMul".to_owned(), "Gemm".to_owned()]
            } else {
                settings.op_types_to_quantize.clone()
            })
        || result.excluded_node_count != settings.nodes_to_exclude.len()
        || result.quantized_node_types.iter().any(|name| {
            ![
                "ConvInteger",
                "MatMulInteger",
                "QLinearConv",
                "QLinearMatMul",
            ]
            .contains(&name.as_str())
        })
    {
        return Err(QuantizationError::InvalidWorkerResponse);
    }
    let expected_path = output_directory.join("quantized.onnx");
    let reported_path = result
        .model_path
        .canonicalize()
        .map_err(QuantizationError::Io)?;
    if reported_path != expected_path {
        return Err(QuantizationError::OutputPathMismatch);
    }
    let (actual_digest, actual_size) =
        fingerprint_file(&reported_path).map_err(QuantizationError::Artifact)?;
    if actual_digest != result.model_sha256 || actual_size != result.model_bytes {
        return Err(QuantizationError::OutputIntegrityMismatch);
    }
    Ok(result)
}

fn validate_names(values: &[String], maximum_length: usize) -> Result<(), QuantizationError> {
    if values.len() > 256
        || values.iter().any(|value| {
            value.is_empty()
                || value.len() > maximum_length
                || value.contains('\0')
                || value.contains('\n')
        })
    {
        return Err(QuantizationError::InvalidSettings);
    }
    let mut unique = values.to_vec();
    unique.sort_unstable();
    unique.dedup();
    if unique.len() != values.len() {
        return Err(QuantizationError::InvalidSettings);
    }
    Ok(())
}

#[derive(Debug)]
pub enum QuantizationError {
    Io(std::io::Error),
    Artifact(ArtifactError),
    Protocol(crate::protocol::ProtocolViolation),
    Worker(ProtocolWorkerError),
    Serialization(serde_json::Error),
    WorkerRejected {
        code: crate::protocol::WorkerErrorCode,
        message: String,
    },
    WorkerCancelled,
    InvalidSettings,
    InvalidCalibrationContract,
    Dataset(crate::dataset::DatasetManifestError),
    InvalidOutputDirectory,
    NonUnicodePath,
    InvalidWorkerResponse,
    OutputPathMismatch,
    OutputIntegrityMismatch,
}

impl std::fmt::Display for QuantizationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "quantization path error: {error}"),
            Self::Artifact(error) => write!(formatter, "quantization artifact error: {error}"),
            Self::Protocol(error) => {
                write!(formatter, "invalid quantization worker request: {error}")
            }
            Self::Worker(error) => write!(formatter, "quantization worker process failed: {error}"),
            Self::Serialization(error) => {
                write!(formatter, "invalid quantization worker response: {error}")
            }
            Self::WorkerRejected { code, message } => write!(
                formatter,
                "quantization worker rejected the model ({code:?}): {message}"
            ),
            Self::WorkerCancelled => formatter.write_str("quantization worker was cancelled"),
            Self::InvalidSettings => formatter
                .write_str("quantization settings are invalid, unsupported, or contain duplicate names"),
            Self::InvalidCalibrationContract => formatter.write_str("static calibration contract lacks dataset, split, preprocessing, or sample provenance"),
            Self::Dataset(error) => write!(formatter, "calibration/validation split check failed: {error}"),
            Self::InvalidOutputDirectory => {
                formatter.write_str("quantization output directory must be an existing directory")
            }
            Self::NonUnicodePath => {
                formatter.write_str("quantization worker paths must be valid Unicode")
            }
            Self::InvalidWorkerResponse => formatter.write_str(
                "quantization worker response did not confirm a validated dynamic INT8 artifact",
            ),
            Self::OutputPathMismatch => formatter.write_str(
                "quantization worker output path was outside the requested output directory",
            ),
            Self::OutputIntegrityMismatch => formatter.write_str(
                "quantization output SHA-256 or byte size did not match the worker response",
            ),
        }
    }
}

impl std::error::Error for QuantizationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Artifact(error) => Some(error),
            Self::Dataset(error) => Some(error),
            Self::Protocol(error) => Some(error),
            Self::Worker(error) => Some(error),
            Self::Serialization(error) => Some(error),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{validate_names, DynamicQuantizationSettings, QuantizationError};
    use serde_json::json;

    #[test]
    fn dynamic_options_are_deterministic_and_duplicate_free() {
        assert_eq!(
            DynamicQuantizationSettings::default().op_types_to_quantize,
            ["MatMul", "Gemm"]
        );
        assert!(validate_names(&["MatMul".to_owned(), "Conv".to_owned()], 64).is_ok());
        assert!(matches!(
            validate_names(&["MatMul".to_owned(), "MatMul".to_owned()], 64),
            Err(QuantizationError::InvalidSettings)
        ));
        assert!(matches!(
            validate_names(&["unsafe\nname".to_owned()], 64),
            Err(QuantizationError::InvalidSettings)
        ));
    }

    #[test]
    fn shared_calibration_contract_must_match_float32_tensor_metadata_and_preprocessing() {
        let base = json!({
            "dataset_id":"digits", "split":"calibration",
            "preprocessing":{"id":"pixels-v1"},
            "tensors":[{"name":"input","shape":[1,3],"dtype":"float32"}],
            "input_contract":{
                "schema_version":1,
                "dataset_id":"digits", "partition":"calibration", "manifest_sha256":null,
                "tensors":[{"name":"input","element_type":"float32","shape":[1,3]}],
                "feature_order":"row_major",
                "preprocessing":{"id":"pixels-v1","operations":[]},
                "missing_values":"reject","categorical_encodings":{}
            }
        });
        assert!(super::validate_shared_input_contract(&base).is_ok());
        let mut wrong_dtype = base.clone();
        wrong_dtype["input_contract"]["tensors"][0]["element_type"] = "int32".into();
        assert!(matches!(
            super::validate_shared_input_contract(&wrong_dtype),
            Err(QuantizationError::InvalidCalibrationContract)
        ));
        let mut wrong_shape = base.clone();
        wrong_shape["input_contract"]["tensors"][0]["shape"] = json!([1, 4]);
        assert!(matches!(
            super::validate_shared_input_contract(&wrong_shape),
            Err(QuantizationError::InvalidCalibrationContract)
        ));
        let mut wrong_preprocess = base;
        wrong_preprocess["input_contract"]["preprocessing"]["id"] = "other-v1".into();
        assert!(matches!(
            super::validate_shared_input_contract(&wrong_preprocess),
            Err(QuantizationError::InvalidCalibrationContract)
        ));
    }

    #[test]
    fn static_calibration_contract_requires_disjoint_validation_samples() {
        let validation_path = std::env::temp_dir().join(format!(
            "quantforge-static-validation-{}-{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let validation = crate::dataset::DatasetManifest {
            schema_version: 1,
            dataset_id: "digits".into(),
            split: "validation".into(),
            preprocessing_id: "pixels-v1".into(),
            samples: vec![crate::dataset::DatasetSample {
                id: "held-out".into(),
                label: 1,
                input_path: "inputs/held-out.f32".into(),
                input_sha256: "a".repeat(64),
            }],
        };
        std::fs::write(&validation_path, serde_json::to_vec(&validation).unwrap()).unwrap();
        let contract = json!({"dataset_id":"digits", "split":"calibration", "preprocessing":{"id":"pixels-v1"},
            "samples":[{"id":"cal-1", "input_sha256":"b".repeat(64)}]});
        assert!(super::validate_calibration_split(&contract, &validation_path).is_ok());
        let overlapping = json!({"dataset_id":"digits", "split":"calibration", "preprocessing":{"id":"pixels-v1"},
            "samples":[{"id":"held-out", "input_sha256":"a".repeat(64)}]});
        assert!(matches!(
            super::validate_calibration_split(&overlapping, &validation_path),
            Err(QuantizationError::Dataset(
                crate::dataset::DatasetManifestError::OverlappingSamples(_)
            ))
        ));
        std::fs::remove_file(validation_path).unwrap();
    }
}
