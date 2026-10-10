//! Version 2 typed tensor inference over the isolated native ONNX Runtime worker.

use crate::input_contract::{ModelTensorElementType, TensorContractV2, TensorDimension};
use crate::protocol::{JsonObject, WorkerRequest, WorkerResponse, TYPED_WORKER_PROTOCOL_VERSION};
use crate::worker::{run_protocol_worker, CancellationToken, WorkerSpec};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::Digest;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TypedDatasetEvaluation {
    pub sample_count: usize,
    pub correct_count: usize,
    pub top1_accuracy: f64,
    pub top_k: Option<usize>,
    pub top_k_accuracy: Option<f64>,
    pub predictions: Vec<u32>,
    pub manifest_sha256: String,
    pub contract_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub benchmark: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub streaming_evidence: Option<Value>,
}

pub struct TypedDatasetEvaluationContext<'a> {
    pub model: &'a Path,
    pub contract: &'a TensorContractV2,
    pub manifest: &'a crate::dataset::DatasetManifest,
    pub input_root: &'a Path,
    pub worker: &'a Path,
    pub working_directory: &'a Path,
    pub timeout: Duration,
    pub requested_batch_size: usize,
    pub benchmark_settings: Option<&'a JsonObject>,
    pub cancellation: Option<&'a CancellationToken>,
}

/// Evaluates hash-verified named tensor files from a dataset manifest in bounded batches.
/// Every batch invokes the actual protocol-v2 ONNX Runtime worker.
pub fn evaluate_manifest(
    context: TypedDatasetEvaluationContext<'_>,
) -> Result<TypedDatasetEvaluation, TypedInferenceError> {
    let TypedDatasetEvaluationContext {
        model,
        contract,
        manifest,
        input_root,
        worker,
        working_directory,
        timeout,
        requested_batch_size,
        benchmark_settings,
        cancellation,
    } = context;
    contract
        .validate()
        .map_err(|error| TypedInferenceError::Invalid(error.to_string()))?;
    if manifest.stream.is_some() {
        return evaluate_stream_manifest(
            model,
            contract,
            manifest,
            input_root,
            worker,
            working_directory,
            timeout,
            requested_batch_size,
            benchmark_settings,
            cancellation,
        );
    }
    let resolved = manifest
        .verify_typed_inputs(input_root)
        .map_err(|error| TypedInferenceError::Invalid(error.to_string()))?;
    let manifest_digest = manifest
        .sha256()
        .map_err(|error| TypedInferenceError::Invalid(error.to_string()))?;
    let contract_bytes = serde_json::to_vec(contract)
        .map_err(|error| TypedInferenceError::Invalid(error.to_string()))?;
    let contract_digest = format!("{:x}", sha2::Sha256::digest(contract_bytes));
    let fixed_batch = match contract
        .inputs
        .first()
        .and_then(|tensor| tensor.shape.first())
    {
        Some(TensorDimension::Fixed(size)) => Some(*size as usize),
        Some(TensorDimension::Dynamic(_)) => None,
        None => {
            return Err(TypedInferenceError::Invalid(
                "tensor contract has no batch dimension".into(),
            ))
        }
    };
    let batch_size = fixed_batch.unwrap_or(requested_batch_size).clamp(1, 1024);
    if fixed_batch.is_some_and(|size| requested_batch_size != 0 && requested_batch_size != size) {
        return Err(TypedInferenceError::Invalid(
            "requested batch size conflicts with the model's fixed batch dimension".into(),
        ));
    }
    if manifest.samples.len() % batch_size != 0 {
        return Err(TypedInferenceError::Invalid(format!("dataset has {} samples, which cannot be partitioned into fixed batches of {batch_size}", manifest.samples.len())));
    }
    let mut predictions = Vec::with_capacity(manifest.samples.len());
    let mut correct_count = 0usize;
    let mut top_k_correct = 0usize;
    let mut top_k = None;
    let mut benchmark_payload = None;
    for start in (0..manifest.samples.len()).step_by(batch_size) {
        let rows = &manifest.samples[start..start + batch_size];
        let mut tensors = Vec::with_capacity(contract.inputs.len());
        for spec in &contract.inputs {
            let mut shape = Vec::with_capacity(spec.shape.len());
            shape.push(batch_size as u64);
            let first = rows
                .first()
                .ok_or_else(|| TypedInferenceError::Invalid("empty batch".into()))?;
            let first_input = first
                .inputs
                .as_ref()
                .and_then(|inputs| inputs.get(&spec.name))
                .ok_or_else(|| {
                    TypedInferenceError::Invalid(format!(
                        "sample '{}' has no payload for input '{}'",
                        first.id, spec.name
                    ))
                })?;
            if first_input.element_type != spec.element_type
                || first_input.shape.len() + 1 != spec.shape.len()
            {
                return Err(TypedInferenceError::Invalid(format!(
                    "sample '{}' shape or dtype differs from input '{}' contract",
                    first.id, spec.name
                )));
            }
            shape.extend(first_input.shape.iter().copied());
            if shape[1..].iter().zip(&spec.shape[1..]).any(|(actual, expected)| matches!(expected, TensorDimension::Fixed(size) if *actual != u64::from(*size))) {
                return Err(TypedInferenceError::Invalid(format!("sample '{}' shape differs from input '{}' contract", first.id, spec.name)));
            }
            let mut data = Vec::new();
            for (offset, row) in rows.iter().enumerate() {
                let input = row
                    .inputs
                    .as_ref()
                    .and_then(|inputs| inputs.get(&spec.name))
                    .ok_or_else(|| {
                        TypedInferenceError::Invalid(format!(
                            "sample '{}' has no payload for input '{}'",
                            row.id, spec.name
                        ))
                    })?;
                if input.element_type != spec.element_type || input.shape != first_input.shape {
                    return Err(TypedInferenceError::Invalid(format!(
                        "sample '{}' is misaligned or changes shape/dtype for input '{}'",
                        row.id, spec.name
                    )));
                }
                let path = resolved[start + offset].get(&spec.name).ok_or_else(|| {
                    TypedInferenceError::Invalid(format!(
                        "sample '{}' input path is missing",
                        row.id
                    ))
                })?;
                let sample_elements = first_input
                    .shape
                    .iter()
                    .try_fold(1usize, |count, size| {
                        usize::try_from(*size)
                            .ok()
                            .and_then(|size| count.checked_mul(size))
                    })
                    .filter(|count| *count <= 1_048_576 / batch_size)
                    .ok_or_else(|| {
                        TypedInferenceError::Invalid(format!(
                            "input '{}' exceeds the bounded batch tensor size",
                            spec.name
                        ))
                    })?;
                let expected_bytes = sample_elements
                    .checked_mul(dtype_width(spec.element_type))
                    .ok_or_else(|| {
                        TypedInferenceError::Invalid("tensor byte size overflow".into())
                    })?;
                let metadata = std::fs::metadata(path)
                    .map_err(|error| TypedInferenceError::Io(error.to_string()))?;
                if metadata.len() != expected_bytes as u64 {
                    return Err(TypedInferenceError::Invalid(format!("sample '{}' tensor '{}' has an invalid byte count for its declared shape and dtype", row.id, spec.name)));
                }
                let bytes = std::fs::read(path)
                    .map_err(|error| TypedInferenceError::Io(error.to_string()))?;
                data.extend(decode_tensor_bytes(spec.element_type, &bytes)?);
            }
            tensors.push(TypedTensorPayload {
                name: spec.name.clone(),
                element_type: spec.element_type,
                shape,
                layout: layout_name(spec.layout).into(),
                data,
            });
        }
        let labels = rows.iter().map(|row| row.label).collect::<Vec<_>>();
        if benchmark_payload.is_none() {
            benchmark_payload = Some(TypedInferencePayload {
                contract: contract.clone(),
                tensors: tensors.clone(),
                labels: None,
            });
        }
        let result = infer_controlled(
            model,
            &TypedInferencePayload {
                contract: contract.clone(),
                tensors,
                labels: Some(labels.clone()),
            },
            worker,
            working_directory,
            timeout,
            "typed_infer",
            &JsonObject::new(),
            cancellation.unwrap_or(&CancellationToken::default()),
        )?;
        let evaluation = &result["evaluation"];
        let batch_accuracy = evaluation["top1_accuracy"]
            .as_f64()
            .or_else(|| evaluation["accuracy"].as_f64())
            .ok_or_else(|| {
                TypedInferenceError::Worker("typed evaluator omitted top-1 accuracy".into())
            })?;
        correct_count += (batch_accuracy * batch_size as f64).round() as usize;
        if let Some(batch_topk) = evaluation["top_k_accuracy"].as_f64() {
            top_k_correct += (batch_topk * batch_size as f64).round() as usize;
            top_k = evaluation["top_k"].as_u64().map(|value| value as usize);
        }
        let batch_predictions = evaluation["predictions"].as_array().ok_or_else(|| {
            TypedInferenceError::Worker("typed evaluator omitted predictions".into())
        })?;
        let label_names = match &contract.output_adapter {
            crate::input_contract::OutputAdapterV2::Scores { labels, .. }
            | crate::input_contract::OutputAdapterV2::ClassIndex { labels, .. } => Some(labels),
            _ => None,
        };
        predictions.extend(
            batch_predictions
                .iter()
                .map(|value| {
                    if let Some(index) = value.as_u64().and_then(|index| u32::try_from(index).ok())
                    {
                        return Ok(index);
                    }
                    let name = value.as_str().ok_or_else(|| {
                        TypedInferenceError::Worker(
                            "typed evaluator returned an invalid prediction".into(),
                        )
                    })?;
                    label_names
                        .and_then(|labels| labels.iter().position(|label| label == name))
                        .and_then(|index| u32::try_from(index).ok())
                        .ok_or_else(|| {
                            TypedInferenceError::Worker(
                                "prediction label is not present in the configured class mapping"
                                    .into(),
                            )
                        })
                })
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    let count = manifest.samples.len();
    let benchmark =
        if let (Some(payload), Some(settings)) = (benchmark_payload.as_ref(), benchmark_settings) {
            let result = benchmark(
                model,
                payload,
                worker,
                working_directory,
                timeout,
                settings,
                cancellation.unwrap_or(&CancellationToken::default()),
            )?;
            result.get("benchmark").cloned()
        } else {
            None
        };
    Ok(TypedDatasetEvaluation {
        sample_count: count,
        correct_count,
        top1_accuracy: correct_count as f64 / count as f64,
        top_k,
        top_k_accuracy: top_k.map(|_| top_k_correct as f64 / count as f64),
        predictions,
        manifest_sha256: manifest_digest,
        contract_sha256: contract_digest,
        benchmark,
        streaming_evidence: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn evaluate_stream_manifest(
    model: &Path,
    contract: &TensorContractV2,
    manifest: &crate::dataset::DatasetManifest,
    input_root: &Path,
    worker: &Path,
    working_directory: &Path,
    timeout: Duration,
    _requested_batch_size: usize,
    benchmark_settings: Option<&JsonObject>,
    cancellation: Option<&CancellationToken>,
) -> Result<TypedDatasetEvaluation, TypedInferenceError> {
    let stream = manifest
        .stream
        .as_ref()
        .ok_or_else(|| TypedInferenceError::Invalid("missing stream metadata".into()))?;
    if stream.inputs.len() != contract.inputs.len() {
        return Err(TypedInferenceError::Invalid(
            "stream input count differs from model contract".into(),
        ));
    }
    let resolved = manifest
        .verify_stream_storage(input_root)
        .map_err(|error| TypedInferenceError::Invalid(error.to_string()))?;
    let (output_name, adapter_request, stream_top_k) = match &contract.output_adapter {
        crate::input_contract::OutputAdapterV2::Scores {
            tensor,
            class_dimension,
            top_k,
            labels,
            logits,
        } => (
            tensor,
            json!({"kind":"scores","tensor":tensor,"class_dimension":class_dimension,"top_k":top_k,"labels":labels,"logits":logits}),
            Some(*top_k),
        ),
        crate::input_contract::OutputAdapterV2::Binary {
            tensor,
            positive_index,
            threshold,
            logits,
        } => (
            tensor,
            json!({"kind":"binary","tensor":tensor,"positive_index":positive_index,"threshold":threshold,"logits":logits}),
            None,
        ),
        crate::input_contract::OutputAdapterV2::ClassIndex { tensor, labels } => {
            if labels.len() < 2 || labels.iter().any(String::is_empty) {
                return Err(TypedInferenceError::Invalid(
                    "stream class-index adapter requires at least two non-empty labels".into(),
                ));
            }
            (
                tensor,
                json!({"kind":"class_index","tensor":tensor,"label_count":labels.len()}),
                None,
            )
        }
        crate::input_contract::OutputAdapterV2::Raw { .. } => {
            return Err(TypedInferenceError::Invalid("raw outputs cannot produce streaming classification metrics; select scores, binary, or class_index".into()));
        }
    };
    let output_spec = contract
        .outputs
        .iter()
        .find(|output| output.name == *output_name)
        .ok_or_else(|| {
            TypedInferenceError::Invalid(
                "selected streaming output is not declared by the contract".into(),
            )
        })?;
    match &contract.output_adapter {
        crate::input_contract::OutputAdapterV2::Scores {
            class_dimension,
            top_k,
            labels,
            ..
        } => {
            if !matches!(
                output_spec.element_type,
                ModelTensorElementType::Float16
                    | ModelTensorElementType::Float32
                    | ModelTensorElementType::Float64
            ) || output_spec.shape.len() != 2
                || *class_dimension > 1
            {
                return Err(TypedInferenceError::Invalid(
                    "stream scores require a floating rank-two output and class_dimension 0 or 1"
                        .into(),
                ));
            }
            let classes = match output_spec.shape.get(*class_dimension) {
                Some(TensorDimension::Fixed(value)) => *value as usize,
                _ => {
                    return Err(TypedInferenceError::Invalid(
                        "stream score class dimension must be static".into(),
                    ))
                }
            };
            if classes < 2 || *top_k > classes || (!labels.is_empty() && labels.len() != classes) {
                return Err(TypedInferenceError::Invalid(
                    "stream score class count, top-k, and configured labels do not match".into(),
                ));
            }
        }
        crate::input_contract::OutputAdapterV2::Binary { .. } => {
            if !matches!(
                output_spec.element_type,
                ModelTensorElementType::Float16
                    | ModelTensorElementType::Float32
                    | ModelTensorElementType::Float64
            ) || !(output_spec.shape.len() == 1
                || (output_spec.shape.len() == 2
                    && matches!(output_spec.shape[1], TensorDimension::Fixed(1 | 2))))
            {
                return Err(TypedInferenceError::Invalid("stream binary outputs require float16/32/64 shape [batch], [batch,1], or [batch,2]".into()));
            }
        }
        crate::input_contract::OutputAdapterV2::ClassIndex { .. } => {
            if !matches!(
                output_spec.element_type,
                ModelTensorElementType::Int32
                    | ModelTensorElementType::Int64
                    | ModelTensorElementType::Uint8
                    | ModelTensorElementType::Int8
            ) || output_spec.shape.len() != 1
            {
                return Err(TypedInferenceError::Invalid(
                    "stream class-index outputs require int32/int64/uint8/int8 shape [batch]"
                        .into(),
                ));
            }
        }
        crate::input_contract::OutputAdapterV2::Raw { .. } => {
            unreachable!("raw adapter rejected above")
        }
    }
    if contract.inputs.len() != stream.inputs.len() {
        return Err(TypedInferenceError::Invalid(
            "stream input count differs from tensor contract".into(),
        ));
    }
    let mut native_tensors = Vec::with_capacity(contract.inputs.len());
    for (index, (spec, streamed)) in contract.inputs.iter().zip(&stream.inputs).enumerate() {
        if spec.name != streamed.name
            || spec.element_type != streamed.element_type
            || spec.shape.len() != streamed.sample_shape.len() + 1
        {
            return Err(TypedInferenceError::Invalid(format!(
                "stream input {} name, dtype, or rank differs from tensor contract",
                spec.name
            )));
        }
        for (dimension, actual) in spec.shape.iter().skip(1).zip(&streamed.sample_shape) {
            if let TensorDimension::Fixed(expected) = dimension {
                if u64::from(*expected) != *actual {
                    return Err(TypedInferenceError::Invalid(format!(
                        "stream input {} sample shape differs from model contract",
                        spec.name
                    )));
                }
            }
        }
        if let Some(TensorDimension::Fixed(fixed)) = spec.shape.first() {
            if u64::from(*fixed) != u64::from(stream.batch_size) {
                return Err(TypedInferenceError::Invalid("fixed-batch stream must use the model's declared batch size; the final partial batch is zero-padded and excluded from metrics".into()));
            }
        }
        let input_path = resolved
            .get(index + 1)
            .ok_or_else(|| TypedInferenceError::Invalid("stream input path is missing".into()))?;
        let input_text = input_path
            .to_str()
            .ok_or_else(|| TypedInferenceError::Invalid("stream path must be Unicode".into()))?;
        native_tensors.push(json!({"name": spec.name, "path": input_text, "element_type": spec.element_type, "sample_shape": streamed.sample_shape}));
    }
    let labels_path = resolved
        .first()
        .ok_or_else(|| TypedInferenceError::Invalid("stream labels path is missing".into()))?;
    let model = model
        .canonicalize()
        .map_err(|error| TypedInferenceError::Io(error.to_string()))?;
    let model_text = model
        .to_str()
        .ok_or_else(|| TypedInferenceError::Invalid("model path must be Unicode".into()))?;
    let labels_text = labels_path
        .to_str()
        .ok_or_else(|| TypedInferenceError::Invalid("labels path must be Unicode".into()))?;
    let settings = benchmark_settings.cloned().unwrap_or_default();
    let request = WorkerRequest::new_versioned(
        TYPED_WORKER_PROTOCOL_VERSION,
        format!("typed-stream-{}", std::process::id()),
        "typed_stream_eval",
        JsonObject::from([
            ("model_path".into(), json!(model_text)),
            ("tensors".into(), json!(native_tensors)),
            ("labels_file_path".into(), json!(labels_text)),
            ("sample_count".into(), json!(stream.sample_count)),
            ("batch_size".into(), json!(stream.batch_size)),
            ("adapter".into(), adapter_request),
        ]),
        settings,
        timeout.as_secs().max(1),
        "runs/typed-stream",
    )
    .map_err(|error| TypedInferenceError::Invalid(error.to_string()))?;
    let response = run_protocol_worker(
        &WorkerSpec::new(worker, working_directory).timeout(timeout),
        &request,
        cancellation.unwrap_or(&CancellationToken::default()),
    )
    .map_err(|error| TypedInferenceError::Worker(error.to_string()))?;
    let result = match response.response {
        WorkerResponse::Ok { result, .. } => Value::Object(result.into_iter().collect()),
        WorkerResponse::Error { error, .. } => {
            return Err(TypedInferenceError::Worker(error.message))
        }
        WorkerResponse::Cancelled { .. } => {
            return Err(TypedInferenceError::Worker(
                "stream evaluation was cancelled".into(),
            ))
        }
    };
    let sample_count = result["sample_count"]
        .as_u64()
        .ok_or_else(|| TypedInferenceError::Worker("stream worker omitted sample_count".into()))?
        as usize;
    let correct_count = result["correct_count"]
        .as_u64()
        .ok_or_else(|| TypedInferenceError::Worker("stream worker omitted correct_count".into()))?
        as usize;
    let top_k_correct_count = result["top_k_correct_count"].as_u64().ok_or_else(|| {
        TypedInferenceError::Worker("stream worker omitted top-k correct count".into())
    })? as usize;
    let top_k_accuracy = result["top_k_accuracy"].as_f64().ok_or_else(|| {
        TypedInferenceError::Worker("stream worker omitted top-k accuracy".into())
    })?;
    let benchmark_result = result.get("benchmark").cloned();
    let streaming_evidence = Some(
        json!({"evaluation_duration_ms": result["evaluation_duration_ms"], "rows_per_second": result["rows_per_second"], "peak_working_set_bytes": result["peak_working_set_bytes"], "native_session_reused": true, "batch_size": stream.batch_size, "memory_bound_bytes": 64 * 1024 * 1024, "top_k": stream_top_k, "top_k_correct_count": top_k_correct_count, "top_k_accuracy": top_k_accuracy}),
    );
    let contract_digest = format!(
        "{:x}",
        sha2::Sha256::digest(
            serde_json::to_vec(contract)
                .map_err(|error| TypedInferenceError::Invalid(error.to_string()))?
        )
    );
    Ok(TypedDatasetEvaluation {
        sample_count,
        correct_count,
        top1_accuracy: correct_count as f64 / sample_count as f64,
        top_k: stream_top_k,
        top_k_accuracy: stream_top_k.map(|_| top_k_accuracy),
        predictions: Vec::new(),
        manifest_sha256: manifest
            .sha256()
            .map_err(|error| TypedInferenceError::Invalid(error.to_string()))?,
        contract_sha256: contract_digest,
        benchmark: benchmark_result,
        streaming_evidence,
    })
}

fn decode_tensor_bytes(
    dtype: ModelTensorElementType,
    bytes: &[u8],
) -> Result<Vec<Value>, TypedInferenceError> {
    let width = dtype_width(dtype);
    if bytes.len() / width > 1_048_576 {
        return Err(TypedInferenceError::Invalid(
            "typed tensor exceeds the bounded element count".into(),
        ));
    }
    if bytes.is_empty() || bytes.len() % width != 0 {
        return Err(TypedInferenceError::Invalid(
            "typed input file has an invalid byte length".into(),
        ));
    }
    let values = bytes
        .chunks_exact(width)
        .map(|chunk| match dtype {
            ModelTensorElementType::Float32 => {
                serde_json::Number::from_f64(f32::from_le_bytes(chunk.try_into().unwrap()) as f64)
                    .map(Value::Number)
            }
            ModelTensorElementType::Float64 => {
                serde_json::Number::from_f64(f64::from_le_bytes(chunk.try_into().unwrap()))
                    .map(Value::Number)
            }
            ModelTensorElementType::Float16 => serde_json::Number::from_f64(f16_to_f32(
                u16::from_le_bytes(chunk.try_into().unwrap()),
            ) as f64)
            .map(Value::Number),
            ModelTensorElementType::Int32 => {
                Some(json!(i32::from_le_bytes(chunk.try_into().unwrap())))
            }
            ModelTensorElementType::Int64 => {
                Some(json!(i64::from_le_bytes(chunk.try_into().unwrap())))
            }
            ModelTensorElementType::Uint8 => Some(json!(chunk[0])),
            ModelTensorElementType::Int8 => Some(json!(chunk[0] as i8)),
            ModelTensorElementType::Bool if chunk[0] <= 1 => Some(json!(chunk[0] != 0)),
            ModelTensorElementType::Bool => None,
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| {
            TypedInferenceError::Invalid("typed bool payload must contain only zero or one".into())
        })?;
    if values
        .iter()
        .any(|value| value.as_f64().is_some_and(|number| !number.is_finite()))
    {
        return Err(TypedInferenceError::Invalid(
            "typed tensor contains NaN or infinity".into(),
        ));
    }
    Ok(values)
}

fn dtype_width(dtype: ModelTensorElementType) -> usize {
    match dtype {
        ModelTensorElementType::Float32 | ModelTensorElementType::Int32 => 4,
        ModelTensorElementType::Float64 | ModelTensorElementType::Int64 => 8,
        ModelTensorElementType::Float16 => 2,
        ModelTensorElementType::Uint8
        | ModelTensorElementType::Int8
        | ModelTensorElementType::Bool => 1,
    }
}

fn f16_to_f32(value: u16) -> f32 {
    let sign = ((value & 0x8000) as u32) << 16;
    let exponent = (value >> 10) & 0x1f;
    let fraction = (value & 0x03ff) as u32;
    let bits = match exponent {
        0 if fraction == 0 => sign,
        0 => {
            let mut fraction = fraction;
            let mut exponent = 113u32;
            while fraction & 0x400 == 0 {
                fraction <<= 1;
                exponent -= 1;
            }
            sign | (exponent << 23) | ((fraction & 0x3ff) << 13)
        }
        31 => sign | 0x7f80_0000 | (fraction << 13),
        _ => sign | (((exponent as u32) + 112) << 23) | (fraction << 13),
    };
    f32::from_bits(bits)
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TypedTensorPayload {
    pub name: String,
    pub element_type: ModelTensorElementType,
    pub shape: Vec<u64>,
    pub layout: String,
    pub data: Vec<Value>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TypedInferencePayload {
    pub contract: TensorContractV2,
    pub tensors: Vec<TypedTensorPayload>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labels: Option<Vec<u32>>,
}

pub fn infer(
    model: &Path,
    payload: &TypedInferencePayload,
    worker: &Path,
    working_directory: &Path,
    timeout: Duration,
) -> Result<Value, TypedInferenceError> {
    infer_controlled(
        model,
        payload,
        worker,
        working_directory,
        timeout,
        "typed_infer",
        &JsonObject::new(),
        &CancellationToken::default(),
    )
}

pub fn benchmark(
    model: &Path,
    payload: &TypedInferencePayload,
    worker: &Path,
    working_directory: &Path,
    timeout: Duration,
    settings: &JsonObject,
    cancellation: &CancellationToken,
) -> Result<Value, TypedInferenceError> {
    infer_controlled(
        model,
        payload,
        worker,
        working_directory,
        timeout,
        "typed_benchmark",
        settings,
        cancellation,
    )
}

/// Captures instrumented ONNX Runtime operator events in a dedicated profiling session.
/// The working directory is used only as the native profiler artifact directory; profiled
/// timings must never be used as official candidate latency evidence.
pub fn profile(
    model: &Path,
    payload: &TypedInferencePayload,
    worker: &Path,
    working_directory: &Path,
    timeout: Duration,
    settings: &JsonObject,
    cancellation: &CancellationToken,
) -> Result<Value, TypedInferenceError> {
    if !working_directory.is_dir() {
        return Err(TypedInferenceError::Invalid(
            "profiling output directory must exist".into(),
        ));
    }
    infer_controlled(
        model,
        payload,
        worker,
        working_directory,
        timeout,
        "typed_profile",
        settings,
        cancellation,
    )
}

#[allow(clippy::too_many_arguments)]
fn infer_controlled(
    model: &Path,
    payload: &TypedInferencePayload,
    worker: &Path,
    working_directory: &Path,
    timeout: Duration,
    operation: &str,
    settings: &JsonObject,
    cancellation: &CancellationToken,
) -> Result<Value, TypedInferenceError> {
    payload
        .contract
        .validate()
        .map_err(|error| TypedInferenceError::Invalid(error.to_string()))?;
    if payload.tensors.len() != payload.contract.inputs.len() {
        return Err(TypedInferenceError::Invalid(
            "payload must provide exactly one tensor for every contract input".into(),
        ));
    }
    let mut request_tensors = Vec::with_capacity(payload.tensors.len());
    let mut symbolic_dimensions = BTreeMap::<&str, u64>::new();
    let mut batch_size = None;
    for (tensor, spec) in payload.tensors.iter().zip(&payload.contract.inputs) {
        if tensor.name != spec.name
            || tensor.element_type != spec.element_type
            || tensor.shape.len() != spec.shape.len()
        {
            return Err(TypedInferenceError::Invalid(format!(
                "input '{}' name, dtype, or rank differs from contract",
                spec.name
            )));
        }
        let mut elements = 1usize;
        for (index, (actual, expected)) in tensor.shape.iter().zip(&spec.shape).enumerate() {
            if *actual == 0
                || *actual > i64::MAX as u64
                || elements > 1_048_576usize / *actual as usize
            {
                return Err(TypedInferenceError::Invalid(format!(
                    "input '{}' exceeds shape or allocation limits",
                    spec.name
                )));
            }
            elements *= *actual as usize;
            if let TensorDimension::Fixed(size) = expected {
                if u64::from(*size) != *actual {
                    return Err(TypedInferenceError::Invalid(format!(
                        "input '{}' dimension {index} differs from contract",
                        spec.name
                    )));
                }
            } else if let TensorDimension::Dynamic(symbol) = expected {
                if symbolic_dimensions
                    .insert(symbol, *actual)
                    .is_some_and(|prior| prior != *actual)
                {
                    return Err(TypedInferenceError::Invalid(format!(
                        "input '{}' symbolic dimension '{symbol}' is not aligned across tensors",
                        spec.name
                    )));
                }
            }
        }
        if let Some(first) = tensor.shape.first() {
            if batch_size
                .replace(*first)
                .is_some_and(|prior| prior != *first)
            {
                return Err(TypedInferenceError::Invalid(
                    "leading batch dimensions must align across named inputs".into(),
                ));
            }
        }
        if tensor.data.len() != elements || tensor.layout != layout_name(spec.layout) {
            return Err(TypedInferenceError::Invalid(format!(
                "input '{}' data length or layout differs from contract",
                spec.name
            )));
        }
        validate_values(&spec.element_type, &tensor.data).map_err(|reason| {
            TypedInferenceError::Invalid(format!("input '{}': {reason}", spec.name))
        })?;
        request_tensors.push(json!({
            "name": tensor.name,
            "element_type": dtype_name(tensor.element_type),
            "shape": tensor.shape,
            "layout": tensor.layout,
            "data": tensor.data,
        }));
    }
    let model = model
        .canonicalize()
        .map_err(|error| TypedInferenceError::Io(error.to_string()))?;
    if !model.is_file() {
        return Err(TypedInferenceError::Invalid(
            "model path must be a regular file".into(),
        ));
    }
    let model_path = model
        .to_str()
        .ok_or_else(|| TypedInferenceError::Invalid("model path must be valid Unicode".into()))?;
    let output_dir = if operation == "typed_profile" {
        working_directory.to_str().ok_or_else(|| {
            TypedInferenceError::Invalid("profiling directory must be valid Unicode".into())
        })?
    } else {
        "runs/typed-inference"
    };
    let request = WorkerRequest::new_versioned(
        TYPED_WORKER_PROTOCOL_VERSION,
        format!("typed-infer-{}", std::process::id()),
        operation,
        JsonObject::from([
            ("model_path".into(), Value::String(model_path.to_owned())),
            ("tensors".into(), Value::Array(request_tensors)),
        ]),
        settings.clone(),
        timeout.as_secs().max(1),
        output_dir,
    )
    .map_err(|error| TypedInferenceError::Invalid(error.to_string()))?;
    let output = run_protocol_worker(
        &WorkerSpec::new(worker, working_directory).timeout(timeout),
        &request,
        cancellation,
    )
    .map_err(|error| TypedInferenceError::Worker(error.to_string()))?;
    let result = match output.response {
        WorkerResponse::Ok { result, .. } => Value::Object(result.into_iter().collect()),
        WorkerResponse::Error { error, .. } => {
            return Err(TypedInferenceError::Worker(error.message))
        }
        WorkerResponse::Cancelled { .. } => {
            return Err(TypedInferenceError::Worker(
                "typed inference was cancelled".into(),
            ))
        }
    };
    validate_outputs(&payload.contract, &result, &symbolic_dimensions)?;
    let mut result = result;
    if let Some(labels) = &payload.labels {
        let evaluation = evaluate_output_adapter(&payload.contract, &result, labels)?;
        result
            .as_object_mut()
            .expect("worker result is object")
            .insert("evaluation".into(), evaluation);
    }
    Ok(result)
}

fn evaluate_output_adapter(
    contract: &TensorContractV2,
    result: &Value,
    labels: &[u32],
) -> Result<Value, TypedInferenceError> {
    use crate::input_contract::OutputAdapterV2;
    let outputs = result["outputs"]
        .as_array()
        .ok_or_else(|| TypedInferenceError::Worker("output list is malformed".into()))?;
    let adapter = &contract.output_adapter;
    let selected_name = match adapter {
        OutputAdapterV2::Raw { tensor }
        | OutputAdapterV2::Scores { tensor, .. }
        | OutputAdapterV2::Binary { tensor, .. }
        | OutputAdapterV2::ClassIndex { tensor, .. } => tensor,
    };
    let output = outputs
        .iter()
        .find(|output| output["name"].as_str() == Some(selected_name))
        .ok_or_else(|| {
            TypedInferenceError::Worker(format!("selected output '{selected_name}' is missing"))
        })?;
    let shape = output["shape"]
        .as_array()
        .ok_or_else(|| TypedInferenceError::Worker("selected output has no shape".into()))?
        .iter()
        .map(|d| {
            d.as_u64().ok_or_else(|| {
                TypedInferenceError::Worker("dynamic output dimension is unresolved".into())
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let values = output["data"]
        .as_array()
        .ok_or_else(|| TypedInferenceError::Worker("selected output has no data".into()))?;
    let batch = match adapter {
        OutputAdapterV2::Scores {
            class_dimension: 0, ..
        } => shape.get(1).copied(),
        _ => shape.first().copied(),
    }
    .unwrap_or(1) as usize;
    if labels.len() != batch {
        return Err(TypedInferenceError::Invalid(
            "label count must match the output batch dimension".into(),
        ));
    }
    let names = match adapter {
        OutputAdapterV2::Scores { labels, .. } | OutputAdapterV2::ClassIndex { labels, .. } => {
            Some(labels)
        }
        _ => None,
    };
    let mut predictions = Vec::with_capacity(batch);
    let mut hits = 0usize;
    let mut topk_hits = 0usize;
    match adapter {
        OutputAdapterV2::Raw { .. } => Err(TypedInferenceError::Invalid(
            "raw output selection has no classification evaluator".into(),
        )),
        OutputAdapterV2::Scores {
            class_dimension,
            top_k,
            ..
        } => {
            if shape.len() != 2
                || *class_dimension > 1
                || shape[1 - *class_dimension] as usize != batch
            {
                return Err(TypedInferenceError::Invalid(
                    "classification scores require a rank-2 output with batch and class dimensions"
                        .into(),
                ));
            }
            let classes = shape[*class_dimension] as usize;
            if classes < 2
                || *top_k > classes
                || names.is_some_and(|n| !n.is_empty() && n.len() != classes)
                || labels.iter().any(|label| *label as usize >= classes)
                || values.len() != batch * classes
            {
                return Err(TypedInferenceError::Invalid(
                    "score output class count, labels, top-k, or data length is inconsistent"
                        .into(),
                ));
            }
            for (sample, label) in labels.iter().enumerate() {
                let mut ranked = (0..classes)
                    .map(|class| {
                        let offset = if *class_dimension == 1 {
                            sample * classes + class
                        } else {
                            class * batch + sample
                        };
                        values[offset]
                            .as_f64()
                            .filter(|x| x.is_finite())
                            .map(|x| (class, x))
                            .ok_or_else(|| {
                                TypedInferenceError::Worker(
                                    "scores contain a non-numeric or non-finite value".into(),
                                )
                            })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                let predicted = ranked[0].0;
                hits += usize::from(predicted == *label as usize);
                topk_hits += usize::from(
                    ranked
                        .iter()
                        .take(*top_k)
                        .any(|(i, _)| *i == *label as usize),
                );
                predictions.push(prediction_label(predicted, names));
            }
            Ok(
                json!({"metric":"top1_accuracy","top1_accuracy":hits as f64 / batch as f64,"top_k":top_k,"top_k_accuracy":topk_hits as f64 / batch as f64,"predictions":predictions}),
            )
        }
        OutputAdapterV2::Binary {
            positive_index,
            threshold,
            logits,
            ..
        } => {
            let classes = if shape.len() == 2 && shape[1] == 2 {
                2
            } else if shape.len() == 1 || shape == [batch as u64, 1] {
                1
            } else {
                return Err(TypedInferenceError::Invalid(
                    "binary output must be [batch], [batch,1], or [batch,2]".into(),
                ));
            };
            if labels.iter().any(|label| *label > 1) || values.len() != batch * classes {
                return Err(TypedInferenceError::Invalid(
                    "binary labels or output length are invalid".into(),
                ));
            }
            for (row, label) in values.chunks_exact(classes).zip(labels) {
                let raw = if classes == 2 {
                    row[*positive_index].as_f64()
                } else {
                    row[0].as_f64()
                }
                .filter(|x| x.is_finite())
                .ok_or_else(|| {
                    TypedInferenceError::Worker("binary output contains a non-finite value".into())
                })?;
                let probability = if *logits {
                    1.0 / (1.0 + (-raw).exp())
                } else {
                    raw
                };
                if !(0.0..=1.0).contains(&probability) {
                    return Err(TypedInferenceError::Invalid(
                        "binary probability is outside [0,1]".into(),
                    ));
                }
                let predicted = usize::from(probability >= *threshold);
                hits += usize::from(predicted == *label as usize);
                predictions.push(prediction_label(predicted, None));
            }
            Ok(
                json!({"metric":"binary_accuracy","threshold":threshold,"accuracy":hits as f64 / batch as f64,"predictions":predictions}),
            )
        }
        OutputAdapterV2::ClassIndex { .. } => {
            if shape.len() != 1 || shape[0] as usize != batch || values.len() != batch {
                return Err(TypedInferenceError::Invalid(
                    "class-index output must have shape [batch]".into(),
                ));
            }
            if labels
                .iter()
                .any(|label| names.is_some_and(|class_names| *label as usize >= class_names.len()))
            {
                return Err(TypedInferenceError::Invalid(
                    "class labels exceed the configured class-label mapping".into(),
                ));
            }
            for (value, label) in values.iter().zip(labels) {
                let predicted = value
                    .as_u64()
                    .filter(|index| *index <= u32::MAX as u64)
                    .ok_or_else(|| {
                        TypedInferenceError::Worker(
                            "class-index output must contain non-negative integers".into(),
                        )
                    })? as usize;
                hits += usize::from(predicted == *label as usize);
                predictions.push(prediction_label(predicted, names));
            }
            Ok(
                json!({"metric":"top1_accuracy","top1_accuracy":hits as f64 / batch as f64,"predictions":predictions}),
            )
        }
    }
}

fn prediction_label(index: usize, names: Option<&Vec<String>>) -> Value {
    names
        .and_then(|labels| labels.get(index))
        .map_or_else(|| json!(index), |label| json!(label))
}

fn validate_outputs(
    contract: &TensorContractV2,
    result: &Value,
    input_symbols: &BTreeMap<&str, u64>,
) -> Result<(), TypedInferenceError> {
    if result.get("execution_provider").and_then(Value::as_str) != Some("CPUExecutionProvider") {
        return Err(TypedInferenceError::Worker(
            "worker did not report CPUExecutionProvider".into(),
        ));
    }
    let values = result
        .get("outputs")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            TypedInferenceError::Worker("worker response has no output tensor list".into())
        })?;
    if values.len() != contract.outputs.len() {
        return Err(TypedInferenceError::Worker(
            "ONNX output count differs from tensor contract".into(),
        ));
    }
    let mut symbols = input_symbols.clone();
    for (value, spec) in values.iter().zip(&contract.outputs) {
        if value.get("name").and_then(Value::as_str) != Some(spec.name.as_str())
            || value.get("element_type").and_then(Value::as_str)
                != Some(dtype_name(spec.element_type))
        {
            return Err(TypedInferenceError::Worker(format!(
                "output '{}' metadata differs from tensor contract",
                spec.name
            )));
        }
        let shape = value
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| TypedInferenceError::Worker("output shape is missing".into()))?;
        if shape.len() != spec.shape.len() {
            return Err(TypedInferenceError::Worker(format!(
                "output '{}' rank differs from tensor contract",
                spec.name
            )));
        }
        for (actual, expected) in shape.iter().zip(&spec.shape) {
            let actual = actual.as_u64().ok_or_else(|| {
                TypedInferenceError::Worker("output dimension is unresolved".into())
            })?;
            match expected {
                TensorDimension::Fixed(size) if actual != u64::from(*size) => return Err(TypedInferenceError::Worker(format!("output '{}' shape differs from tensor contract", spec.name))),
                TensorDimension::Dynamic(symbol) if symbols.insert(symbol, actual).is_some_and(|prior| prior != actual) => return Err(TypedInferenceError::Worker(format!("output '{}' symbolic dimension '{symbol}' is not aligned with inputs or other outputs", spec.name))),
                _ => {}
            }
        }
        let expected_count = shape
            .iter()
            .try_fold(1usize, |count, dimension| {
                count.checked_mul(dimension.as_u64()? as usize)
            })
            .ok_or_else(|| {
                TypedInferenceError::Worker(format!(
                    "output '{}' has unresolved dimensions or overflow",
                    spec.name
                ))
            })?;
        let data = value
            .get("data")
            .and_then(Value::as_array)
            .ok_or_else(|| TypedInferenceError::Worker("output data is missing".into()))?;
        if data.len() != expected_count || data.len() > 50 * 1024 {
            return Err(TypedInferenceError::Worker(format!(
                "output '{}' data length does not match its bounded shape",
                spec.name
            )));
        }
    }
    Ok(())
}

fn validate_values(dtype: &ModelTensorElementType, values: &[Value]) -> Result<(), &'static str> {
    for value in values {
        match dtype {
            ModelTensorElementType::Bool if !value.is_boolean() => {
                return Err("values must be booleans")
            }
            ModelTensorElementType::Float32
            | ModelTensorElementType::Float16
            | ModelTensorElementType::Float64 => {
                let number = value.as_f64().ok_or("values must be finite numbers")?;
                if !number.is_finite() {
                    return Err("values must be finite numbers");
                }
            }
            _ => {
                let number = value
                    .as_i64()
                    .ok_or("integer dtypes require integer values")?;
                let valid = match dtype {
                    ModelTensorElementType::Int8 => i8::try_from(number).is_ok(),
                    ModelTensorElementType::Uint8 => u8::try_from(number).is_ok(),
                    ModelTensorElementType::Int32 => i32::try_from(number).is_ok(),
                    ModelTensorElementType::Int64 => true,
                    _ => true,
                };
                if !valid {
                    return Err("integer value is outside the declared dtype range");
                }
            }
        }
    }
    Ok(())
}

fn dtype_name(dtype: ModelTensorElementType) -> &'static str {
    match dtype {
        ModelTensorElementType::Float32 => "float32",
        ModelTensorElementType::Float16 => "float16",
        ModelTensorElementType::Float64 => "float64",
        ModelTensorElementType::Int32 => "int32",
        ModelTensorElementType::Int64 => "int64",
        ModelTensorElementType::Uint8 => "uint8",
        ModelTensorElementType::Int8 => "int8",
        ModelTensorElementType::Bool => "bool",
    }
}

fn layout_name(layout: crate::input_contract::TensorLayout) -> &'static str {
    match layout {
        crate::input_contract::TensorLayout::Unspecified => "unspecified",
        crate::input_contract::TensorLayout::Scalar => "scalar",
        crate::input_contract::TensorLayout::Nc => "nc",
        crate::input_contract::TensorLayout::Nchw => "nchw",
        crate::input_contract::TensorLayout::Nhwc => "nhwc",
        crate::input_contract::TensorLayout::Explicit => "explicit",
    }
}

#[derive(Debug)]
pub enum TypedInferenceError {
    Invalid(String),
    Io(String),
    Worker(String),
}

impl std::fmt::Display for TypedInferenceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(message) => write!(f, "invalid typed inference input: {message}"),
            Self::Io(message) => write!(f, "typed inference file error: {message}"),
            Self::Worker(message) => write!(f, "typed inference worker failed: {message}"),
        }
    }
}
impl std::error::Error for TypedInferenceError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input_contract::{
        ModelTensorElementType as DType, ModelTensorSpec, OutputAdapterV2, TensorDimension as Dim,
        TensorLayout as Layout,
    };

    fn contract(adapter: OutputAdapterV2, dtype: DType, shape: Vec<Dim>) -> TensorContractV2 {
        TensorContractV2 {
            schema_version: 2,
            inputs: vec![ModelTensorSpec {
                name: "x".into(),
                element_type: DType::Float32,
                shape: vec![Dim::Dynamic("batch".into()), Dim::Fixed(1)],
                layout: Layout::Nc,
                source: None,
            }],
            outputs: vec![ModelTensorSpec {
                name: "y".into(),
                element_type: dtype,
                shape,
                layout: Layout::Explicit,
                source: None,
            }],
            output_adapter: adapter,
        }
    }

    #[test]
    fn score_adapter_supports_class_first_layout_topk_and_label_mapping() {
        let contract = contract(
            OutputAdapterV2::Scores {
                tensor: "y".into(),
                class_dimension: 0,
                labels: vec!["a".into(), "b".into(), "c".into()],
                logits: true,
                top_k: 2,
            },
            DType::Float32,
            vec![Dim::Fixed(3), Dim::Fixed(2)],
        );
        let result =
            json!({"outputs":[{"name":"y","shape":[3,2],"data":[0.2,0.1,0.8,0.7,0.4,0.9]}]});
        let metrics = evaluate_output_adapter(&contract, &result, &[1, 1]).unwrap();
        assert_eq!(metrics["top1_accuracy"], 0.5);
        assert_eq!(metrics["top_k_accuracy"], 1.0);
        assert_eq!(metrics["predictions"], json!(["b", "c"]));
    }

    #[test]
    fn binary_adapter_applies_logit_sigmoid_and_explicit_threshold() {
        let contract = contract(
            OutputAdapterV2::Binary {
                tensor: "y".into(),
                positive_index: 0,
                threshold: 0.7,
                logits: true,
            },
            DType::Float32,
            vec![Dim::Dynamic("batch".into())],
        );
        let result = json!({"outputs":[{"name":"y","shape":[2],"data":[2.0,-2.0]}]});
        let metrics = evaluate_output_adapter(&contract, &result, &[1, 0]).unwrap();
        assert_eq!(metrics["accuracy"], 1.0);
        assert_eq!(metrics["predictions"], json!([1, 0]));
    }

    #[test]
    fn class_index_adapter_validates_integer_predictions_and_label_names() {
        let contract = contract(
            OutputAdapterV2::ClassIndex {
                tensor: "y".into(),
                labels: vec!["cat".into(), "dog".into()],
            },
            DType::Int64,
            vec![Dim::Dynamic("batch".into())],
        );
        let result = json!({"outputs":[{"name":"y","shape":[2],"data":[1,0]}]});
        let metrics = evaluate_output_adapter(&contract, &result, &[1, 0]).unwrap();
        assert_eq!(metrics["top1_accuracy"], 1.0);
        assert_eq!(metrics["predictions"], json!(["dog", "cat"]));
    }
}
