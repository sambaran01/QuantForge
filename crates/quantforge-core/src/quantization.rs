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
                .write_str("dynamic quantization settings are invalid or contain duplicate names"),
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
}
