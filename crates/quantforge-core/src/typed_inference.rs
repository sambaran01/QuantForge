//! Version 2 typed tensor inference over the isolated native ONNX Runtime worker.

use crate::input_contract::{ModelTensorElementType, TensorContractV2, TensorDimension};
use crate::protocol::{JsonObject, WorkerRequest, WorkerResponse, TYPED_WORKER_PROTOCOL_VERSION};
use crate::worker::{run_protocol_worker, CancellationToken, WorkerSpec};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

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
    let request = WorkerRequest::new_versioned(
        TYPED_WORKER_PROTOCOL_VERSION,
        format!("typed-infer-{}", std::process::id()),
        "typed_infer",
        JsonObject::from([
            ("model_path".into(), Value::String(model_path.to_owned())),
            ("tensors".into(), Value::Array(request_tensors)),
        ]),
        JsonObject::new(),
        timeout.as_secs().max(1),
        "runs/typed-inference",
    )
    .map_err(|error| TypedInferenceError::Invalid(error.to_string()))?;
    let output = run_protocol_worker(
        &WorkerSpec::new(worker, working_directory).timeout(timeout),
        &request,
        &CancellationToken::default(),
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
