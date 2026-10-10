//! Versioned JSON messages exchanged with isolated worker processes.

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{self, Display, Formatter};

/// Current worker protocol version.
pub const WORKER_PROTOCOL_VERSION: u32 = 1;
pub const TYPED_WORKER_PROTOCOL_VERSION: u32 = 2;

/// A JSON object used for operation-specific worker input and output values.
pub type JsonObject = BTreeMap<String, Value>;

/// A validated request sent as one newline-delimited JSON message.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerRequest {
    pub protocol_version: u32,
    pub request_id: String,
    pub operation: String,
    pub inputs: JsonObject,
    pub settings: JsonObject,
    pub limits: WorkerLimits,
    pub output_dir: String,
}

impl WorkerRequest {
    /// Builds a request and validates its protocol-level fields.
    pub fn new(
        request_id: impl Into<String>,
        operation: impl Into<String>,
        inputs: JsonObject,
        settings: JsonObject,
        timeout_seconds: u64,
        output_dir: impl Into<String>,
    ) -> Result<Self, ProtocolViolation> {
        Self::new_versioned(
            WORKER_PROTOCOL_VERSION,
            request_id,
            operation,
            inputs,
            settings,
            timeout_seconds,
            output_dir,
        )
    }

    /// Builds an explicitly versioned request. Protocol v2 is reserved for
    /// typed tensor inference; all existing operations remain on v1.
    pub fn new_versioned(
        protocol_version: u32,
        request_id: impl Into<String>,
        operation: impl Into<String>,
        inputs: JsonObject,
        settings: JsonObject,
        timeout_seconds: u64,
        output_dir: impl Into<String>,
    ) -> Result<Self, ProtocolViolation> {
        let request = Self {
            protocol_version,
            request_id: request_id.into(),
            operation: operation.into(),
            inputs,
            settings,
            limits: WorkerLimits { timeout_seconds },
            output_dir: output_dir.into(),
        };
        request.validate()?;
        Ok(request)
    }

    /// Checks fields shared by all v1 worker requests.
    pub fn validate(&self) -> Result<(), ProtocolViolation> {
        validate_common(self.protocol_version, &self.request_id)?;
        if self.operation.is_empty() {
            return Err(ProtocolViolation::EmptyOperation);
        }
        if self.protocol_version == TYPED_WORKER_PROTOCOL_VERSION
            && !matches!(
                self.operation.as_str(),
                "typed_infer" | "typed_benchmark" | "typed_profile" | "typed_stream_eval"
            )
        {
            return Err(ProtocolViolation::OperationNotSupportedByVersion);
        }
        if self.protocol_version == TYPED_WORKER_PROTOCOL_VERSION
            && self.operation == "typed_infer"
            && !self.settings.is_empty()
        {
            return Err(ProtocolViolation::OperationNotSupportedByVersion);
        }
        if matches!(
            self.operation.as_str(),
            "typed_infer" | "typed_benchmark" | "typed_profile" | "typed_stream_eval"
        ) && self.protocol_version != TYPED_WORKER_PROTOCOL_VERSION
        {
            return Err(ProtocolViolation::OperationNotSupportedByVersion);
        }
        if self.output_dir.is_empty() {
            return Err(ProtocolViolation::EmptyOutputDirectory);
        }
        if self.limits.timeout_seconds == 0 {
            return Err(ProtocolViolation::ZeroTimeout);
        }
        Ok(())
    }

    /// Validates a response and confirms it belongs to this request.
    pub fn validate_response(&self, response: &WorkerResponse) -> Result<(), ProtocolViolation> {
        self.validate()?;
        response.validate()?;
        if self.request_id != response.request_id() {
            return Err(ProtocolViolation::RequestIdMismatch);
        }
        let response_version = match response {
            WorkerResponse::Ok {
                protocol_version, ..
            }
            | WorkerResponse::Error {
                protocol_version, ..
            }
            | WorkerResponse::Cancelled {
                protocol_version, ..
            } => *protocol_version,
        };
        if self.protocol_version != response_version {
            return Err(ProtocolViolation::UnsupportedVersion(response_version));
        }
        Ok(())
    }

    /// Serializes the request as one NDJSON line with a trailing newline.
    pub fn to_json_line(&self) -> Result<Vec<u8>, ProtocolCodecError> {
        self.validate()?;
        serialize_line(self)
    }

    /// Parses one NDJSON request and rejects unknown fields or invalid v1 values.
    pub fn from_json_line(line: &[u8]) -> Result<Self, ProtocolCodecError> {
        let request: Self = serde_json::from_slice(line)?;
        request.validate()?;
        Ok(request)
    }
}

/// Per-request worker resource limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerLimits {
    pub timeout_seconds: u64,
}

/// Stable machine-readable worker error categories.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum WorkerErrorCode {
    InvalidInput,
    UnsupportedModel,
    UnsupportedOperator,
    RuntimeUnavailable,
    Timeout,
    Cancelled,
    ResourceLimit,
    InternalError,
}

/// A structured error returned by a worker.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerError {
    pub code: WorkerErrorCode,
    pub message: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub details: JsonObject,
}

/// A v1 worker result, error, or cancellation response.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "lowercase", deny_unknown_fields)]
pub enum WorkerResponse {
    Ok {
        protocol_version: u32,
        request_id: String,
        result: JsonObject,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "deserialize_non_null_optional_f64"
        )]
        duration_ms: Option<f64>,
    },
    Error {
        protocol_version: u32,
        request_id: String,
        error: WorkerError,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "deserialize_non_null_optional_f64"
        )]
        duration_ms: Option<f64>,
    },
    Cancelled {
        protocol_version: u32,
        request_id: String,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "deserialize_non_null_optional_f64"
        )]
        duration_ms: Option<f64>,
    },
}

impl WorkerResponse {
    /// Returns the request ID echoed by the worker.
    pub fn request_id(&self) -> &str {
        match self {
            Self::Ok { request_id, .. }
            | Self::Error { request_id, .. }
            | Self::Cancelled { request_id, .. } => request_id,
        }
    }

    /// Checks protocol version, request ID, and optional duration validity.
    pub fn validate(&self) -> Result<(), ProtocolViolation> {
        let (version, request_id, duration_ms) = match self {
            Self::Ok {
                protocol_version,
                request_id,
                duration_ms,
                ..
            }
            | Self::Error {
                protocol_version,
                request_id,
                duration_ms,
                ..
            }
            | Self::Cancelled {
                protocol_version,
                request_id,
                duration_ms,
            } => (*protocol_version, request_id.as_str(), *duration_ms),
        };
        validate_common(version, request_id)?;
        if duration_ms.is_some_and(|duration| !duration.is_finite() || duration < 0.0) {
            return Err(ProtocolViolation::InvalidDuration);
        }
        if let Self::Error { error, .. } = self {
            if error.message.is_empty() {
                return Err(ProtocolViolation::EmptyErrorMessage);
            }
        }
        Ok(())
    }

    /// Serializes the response as one NDJSON line with a trailing newline.
    pub fn to_json_line(&self) -> Result<Vec<u8>, ProtocolCodecError> {
        self.validate()?;
        serialize_line(self)
    }

    /// Parses one NDJSON response and rejects unknown fields or invalid v1 values.
    pub fn from_json_line(line: &[u8]) -> Result<Self, ProtocolCodecError> {
        let response: Self = serde_json::from_slice(line)?;
        response.validate()?;
        Ok(response)
    }
}

fn validate_common(version: u32, request_id: &str) -> Result<(), ProtocolViolation> {
    if version != WORKER_PROTOCOL_VERSION && version != TYPED_WORKER_PROTOCOL_VERSION {
        return Err(ProtocolViolation::UnsupportedVersion(version));
    }
    if request_id.is_empty() {
        return Err(ProtocolViolation::EmptyRequestId);
    }
    Ok(())
}

fn serialize_line<T: Serialize>(message: &T) -> Result<Vec<u8>, ProtocolCodecError> {
    let mut line = serde_json::to_vec(message)?;
    line.push(b'\n');
    Ok(line)
}

fn deserialize_non_null_optional_f64<'de, D>(deserializer: D) -> Result<Option<f64>, D::Error>
where
    D: Deserializer<'de>,
{
    f64::deserialize(deserializer)
        .map(Some)
        .map_err(D::Error::custom)
}

/// A protocol-level validation failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProtocolViolation {
    UnsupportedVersion(u32),
    EmptyRequestId,
    EmptyOperation,
    EmptyOutputDirectory,
    ZeroTimeout,
    EmptyErrorMessage,
    InvalidDuration,
    RequestIdMismatch,
    OperationNotSupportedByVersion,
}

impl Display for ProtocolViolation {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedVersion(version) => {
                write!(formatter, "unsupported worker protocol version {version}")
            }
            Self::EmptyRequestId => formatter.write_str("request_id cannot be empty"),
            Self::EmptyOperation => formatter.write_str("operation cannot be empty"),
            Self::EmptyOutputDirectory => formatter.write_str("output_dir cannot be empty"),
            Self::ZeroTimeout => formatter.write_str("timeout_seconds must be greater than zero"),
            Self::EmptyErrorMessage => formatter.write_str("worker error message cannot be empty"),
            Self::InvalidDuration => {
                formatter.write_str("duration_ms must be finite and non-negative")
            }
            Self::RequestIdMismatch => {
                formatter.write_str("worker response request_id does not match request")
            }
            Self::OperationNotSupportedByVersion => {
                formatter.write_str("worker operation is not supported by this protocol version")
            }
        }
    }
}

impl Error for ProtocolViolation {}

/// A JSON parse/serialization failure or protocol validation failure.
#[derive(Debug)]
pub enum ProtocolCodecError {
    Json(serde_json::Error),
    Invalid(ProtocolViolation),
}

impl Display for ProtocolCodecError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(error) => write!(formatter, "invalid worker JSON: {error}"),
            Self::Invalid(error) => Display::fmt(error, formatter),
        }
    }
}

impl Error for ProtocolCodecError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Json(error) => Some(error),
            Self::Invalid(error) => Some(error),
        }
    }
}

impl From<serde_json::Error> for ProtocolCodecError {
    fn from(error: serde_json::Error) -> Self {
        Self::Json(error)
    }
}

impl From<ProtocolViolation> for ProtocolCodecError {
    fn from(error: ProtocolViolation) -> Self {
        Self::Invalid(error)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        JsonObject, ProtocolCodecError, ProtocolViolation, WorkerError, WorkerErrorCode,
        WorkerRequest, WorkerResponse, WORKER_PROTOCOL_VERSION,
    };
    use serde_json::{json, Value};

    const PROTOCOL_SCHEMA: &str = include_str!("../../../schemas/worker-protocol-v1.schema.json");
    const TYPED_PROTOCOL_SCHEMA: &str =
        include_str!("../../../schemas/worker-protocol-v2.schema.json");

    fn schema_validator() -> jsonschema::Validator {
        let schema: Value = serde_json::from_str(PROTOCOL_SCHEMA).expect("valid schema JSON");
        jsonschema::validator_for(&schema).expect("valid worker protocol schema")
    }

    fn typed_schema_validator() -> jsonschema::Validator {
        let schema: Value =
            serde_json::from_str(TYPED_PROTOCOL_SCHEMA).expect("valid v2 schema JSON");
        jsonschema::validator_for(&schema).expect("valid v2 worker protocol schema")
    }

    fn assert_schema_valid(value: &Value) {
        let validator = schema_validator();
        assert!(
            validator.is_valid(value),
            "schema errors: {:?}",
            validator.iter_errors(value).collect::<Vec<_>>()
        );
    }

    #[test]
    fn request_roundtrips_as_ndjson_and_matches_schema() {
        let request = WorkerRequest::new(
            "req-17",
            "benchmark",
            JsonObject::from([("model_path".to_owned(), json!("model.onnx"))]),
            JsonObject::new(),
            300,
            "runs/bench",
        )
        .expect("valid request");
        let line = request.to_json_line().expect("serialize request");
        assert_eq!(line.last(), Some(&b'\n'));

        let decoded = WorkerRequest::from_json_line(&line).expect("parse request");
        assert_eq!(decoded, request);
        assert_schema_valid(&serde_json::from_slice(&line).expect("JSON value"));

        let response = WorkerResponse::Cancelled {
            protocol_version: WORKER_PROTOCOL_VERSION,
            request_id: "req-17".to_owned(),
            duration_ms: Some(0.1),
        };
        assert_eq!(request.validate_response(&response), Ok(()));
        let mismatched = WorkerResponse::Cancelled {
            protocol_version: WORKER_PROTOCOL_VERSION,
            request_id: "other-request".to_owned(),
            duration_ms: None,
        };
        assert_eq!(
            request.validate_response(&mismatched),
            Err(ProtocolViolation::RequestIdMismatch)
        );
    }

    #[test]
    fn responses_match_schema_and_preserve_error_categories() {
        let responses = [
            WorkerResponse::Ok {
                protocol_version: WORKER_PROTOCOL_VERSION,
                request_id: "req-ok".to_owned(),
                result: JsonObject::from([("ready".to_owned(), json!(true))]),
                duration_ms: Some(0.0),
            },
            WorkerResponse::Error {
                protocol_version: WORKER_PROTOCOL_VERSION,
                request_id: "req-error".to_owned(),
                error: WorkerError {
                    code: WorkerErrorCode::UnsupportedOperator,
                    message: "operator is unsupported".to_owned(),
                    details: JsonObject::new(),
                },
                duration_ms: None,
            },
            WorkerResponse::Cancelled {
                protocol_version: WORKER_PROTOCOL_VERSION,
                request_id: "req-cancelled".to_owned(),
                duration_ms: None,
            },
        ];

        for response in responses {
            let line = response.to_json_line().expect("serialize response");
            let decoded = WorkerResponse::from_json_line(&line).expect("parse response");
            assert_eq!(decoded, response);
            assert_schema_valid(&serde_json::from_slice(&line).expect("JSON value"));
        }
    }

    #[test]
    fn rejects_unknown_fields_null_duration_and_wrong_versions() {
        let unknown: Result<WorkerRequest, _> = serde_json::from_str(
            r#"{"protocol_version":1,"request_id":"r","operation":"benchmark","inputs":{},"settings":{},"limits":{"timeout_seconds":1},"output_dir":"out","extra":true}"#,
        );
        assert!(unknown.is_err());

        let null_duration =
            br#"{"protocol_version":1,"request_id":"r","status":"ok","result":{},"duration_ms":null}"#;
        assert!(matches!(
            WorkerResponse::from_json_line(null_duration),
            Err(ProtocolCodecError::Json(_))
        ));

        let wrong_version = WorkerRequest {
            protocol_version: 3,
            request_id: "r".to_owned(),
            operation: "benchmark".to_owned(),
            inputs: JsonObject::new(),
            settings: JsonObject::new(),
            limits: super::WorkerLimits { timeout_seconds: 1 },
            output_dir: "out".to_owned(),
        };
        assert_eq!(
            wrong_version.validate(),
            Err(ProtocolViolation::UnsupportedVersion(3))
        );
        assert_eq!(
            WorkerRequest::new_versioned(
                2,
                "r",
                "benchmark",
                JsonObject::new(),
                JsonObject::new(),
                1,
                "out"
            )
            .unwrap_err(),
            ProtocolViolation::OperationNotSupportedByVersion
        );
        let typed = WorkerRequest::new_versioned(
            2,
            "r",
            "typed_infer",
            JsonObject::new(),
            JsonObject::new(),
            1,
            "out",
        )
        .unwrap();
        assert_eq!(
            WorkerRequest::from_json_line(&typed.to_json_line().unwrap()).unwrap(),
            typed
        );
        let typed_json = json!({"protocol_version":2,"request_id":"typed","operation":"typed_infer","inputs":{"model_path":"model.onnx","tensors":[{"name":"x","element_type":"int64","shape":[1,3],"layout":"nc","data":[1,2,3]}]},"settings":{},"limits":{"timeout_seconds":1},"output_dir":"out"});
        assert!(typed_schema_validator().is_valid(&typed_json));
        let benchmark_json = json!({"protocol_version":2,"request_id":"typed-bench","operation":"typed_benchmark","inputs":{"model_path":"model.onnx","tensors":[{"name":"x","element_type":"float32","shape":[1,1],"layout":"nc","data":[1.0]}]},"settings":{"warmup_runs":2,"rounds":3,"runs_per_round":4,"intra_op_threads":1,"graph_optimization_level":"disable"},"limits":{"timeout_seconds":30},"output_dir":"runs/bench"});
        assert!(typed_schema_validator().is_valid(&benchmark_json));
    }

    #[test]
    fn schema_rejects_mixed_success_and_error_payloads() {
        let invalid = json!({
            "protocol_version": 1,
            "request_id": "r",
            "status": "ok",
            "result": {},
            "error": { "code": "INTERNAL_ERROR", "message": "conflicting result" }
        });
        assert!(!schema_validator().is_valid(&invalid));
        assert!(serde_json::from_value::<WorkerResponse>(invalid).is_err());
    }
}
