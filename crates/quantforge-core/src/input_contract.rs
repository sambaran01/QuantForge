//! Shared, versioned tensor and preprocessing metadata for calibration and evaluation.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Typed model boundary contract. Version 1 remains the preprocessing/evaluation
/// contract; this version describes the complete model tensor boundary.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TensorContractV2 {
    pub schema_version: u32,
    pub inputs: Vec<ModelTensorSpec>,
    pub outputs: Vec<ModelTensorSpec>,
    pub output_adapter: OutputAdapterV2,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelTensorSpec {
    pub name: String,
    pub element_type: ModelTensorElementType,
    pub shape: Vec<TensorDimension>,
    pub layout: TensorLayout,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelTensorElementType {
    Float32,
    Float16,
    Float64,
    Int32,
    Int64,
    Uint8,
    Int8,
    Bool,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorLayout {
    Unspecified,
    Scalar,
    Nc,
    Nchw,
    Nhwc,
    Explicit,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum OutputAdapterV2 {
    Raw {
        tensor: String,
    },
    Scores {
        tensor: String,
        class_dimension: usize,
        labels: Vec<String>,
        logits: bool,
        top_k: usize,
    },
    Binary {
        tensor: String,
        positive_index: usize,
        threshold: f64,
        logits: bool,
    },
    ClassIndex {
        tensor: String,
        labels: Vec<String>,
    },
}

impl TensorContractV2 {
    pub fn validate(&self) -> Result<(), InputContractError> {
        if self.schema_version != 2 {
            return Err(InputContractError("unsupported tensor contract version"));
        }
        if self.inputs.is_empty()
            || self.inputs.len() > 64
            || self.outputs.is_empty()
            || self.outputs.len() > 64
        {
            return Err(InputContractError(
                "contract must declare 1..=64 inputs and outputs",
            ));
        }
        let mut inputs = BTreeSet::new();
        let mut outputs = BTreeSet::new();
        validate_model_tensor_specs(&self.inputs, &mut inputs)?;
        validate_model_tensor_specs(&self.outputs, &mut outputs)?;
        match &self.output_adapter {
            OutputAdapterV2::Raw { tensor } => {
                if !outputs.contains(tensor.as_str()) {
                    return Err(InputContractError(
                        "raw adapter must select a declared output tensor",
                    ));
                }
            }
            OutputAdapterV2::Scores {
                tensor,
                class_dimension,
                labels,
                top_k,
                ..
            } => {
                let spec = self
                    .outputs
                    .iter()
                    .find(|spec| spec.name == *tensor)
                    .ok_or(InputContractError(
                        "scores adapter must select a declared output",
                    ))?;
                validate_output_selection(tensor, *class_dimension, labels, *top_k, &outputs)?;
                if !matches!(
                    spec.element_type,
                    ModelTensorElementType::Float16
                        | ModelTensorElementType::Float32
                        | ModelTensorElementType::Float64
                ) || *class_dimension >= spec.shape.len()
                    || matches!(spec.shape.get(*class_dimension), Some(TensorDimension::Fixed(classes)) if *classes < 2 || *top_k > *classes as usize || (!labels.is_empty() && labels.len() != *classes as usize))
                {
                    return Err(InputContractError("scores output must be floating point with a valid class dimension and matching class labels"));
                }
            }
            OutputAdapterV2::Binary {
                tensor,
                positive_index,
                threshold,
                ..
            } => {
                let spec = self
                    .outputs
                    .iter()
                    .find(|spec| spec.name == *tensor)
                    .ok_or(InputContractError(
                        "binary adapter must select a declared output",
                    ))?;
                if !outputs.contains(tensor.as_str())
                    || *positive_index > 1
                    || !threshold.is_finite()
                    || !(0.0..=1.0).contains(threshold)
                    || !matches!(
                        spec.element_type,
                        ModelTensorElementType::Float16
                            | ModelTensorElementType::Float32
                            | ModelTensorElementType::Float64
                    )
                    || spec.shape.len() > 2
                {
                    return Err(InputContractError("binary adapter requires a declared output, positive index 0 or 1, and threshold in [0,1]"));
                }
            }
            OutputAdapterV2::ClassIndex { tensor, labels } => {
                let spec = self
                    .outputs
                    .iter()
                    .find(|spec| spec.name == *tensor)
                    .ok_or(InputContractError(
                        "class-index adapter must select a declared output",
                    ))?;
                if !outputs.contains(tensor.as_str())
                    || labels.len() < 2
                    || labels.iter().any(String::is_empty)
                    || !matches!(
                        spec.element_type,
                        ModelTensorElementType::Int32
                            | ModelTensorElementType::Int64
                            | ModelTensorElementType::Uint8
                            | ModelTensorElementType::Int8
                    )
                    || spec.shape.len() != 1
                {
                    return Err(InputContractError("class-index adapter requires a declared output and at least two non-empty labels"));
                }
            }
        }
        Ok(())
    }
}

fn validate_model_tensor_specs<'a>(
    specs: &'a [ModelTensorSpec],
    names: &mut BTreeSet<&'a str>,
) -> Result<(), InputContractError> {
    for spec in specs {
        if !valid_name(&spec.name)
            || !names.insert(spec.name.as_str())
            || spec.shape.is_empty()
            || spec.shape.len() > 16
        {
            return Err(InputContractError(
                "tensor names must be unique and tensor rank must be between 1 and 16",
            ));
        }
        for dimension in &spec.shape {
            match dimension {
                TensorDimension::Fixed(size) if *size == 0 => {
                    return Err(InputContractError(
                        "fixed tensor dimensions must be positive",
                    ))
                }
                TensorDimension::Dynamic(name) if !valid_name(name) => {
                    return Err(InputContractError(
                        "dynamic dimensions require a valid symbolic name",
                    ))
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn validate_output_selection(
    tensor: &str,
    class_dimension: usize,
    labels: &[String],
    top_k: usize,
    outputs: &BTreeSet<&str>,
) -> Result<(), InputContractError> {
    if !outputs.contains(tensor)
        || class_dimension > 15
        || top_k == 0
        || (!labels.is_empty() && (labels.len() < 2 || labels.iter().any(String::is_empty)))
    {
        return Err(InputContractError("scores adapter requires a declared output, valid class dimension, non-zero top-k, and valid optional labels"));
    }
    Ok(())
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct InputContractV1 {
    pub schema_version: u32,
    pub dataset_id: String,
    pub partition: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_sha256: Option<String>,
    pub tensors: Vec<TensorSpec>,
    pub feature_order: FeatureOrder,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feature_names: Option<Vec<String>>,
    pub preprocessing: PreprocessingPipeline,
    pub missing_values: MissingValuePolicy,
    #[serde(default)]
    pub categorical_encodings: BTreeMap<String, BTreeMap<String, i64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<TargetExtraction>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TensorSpec {
    pub name: String,
    pub element_type: TensorElementType,
    pub shape: Vec<TensorDimension>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorElementType {
    Float32,
    Float64,
    Int8,
    Int32,
    Int64,
    Bool,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(untagged)]
pub enum TensorDimension {
    Fixed(u32),
    Dynamic(String),
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureOrder {
    RowMajor,
    ColumnMajor,
    Named,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MissingValuePolicy {
    Reject,
    Impute,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PreprocessingPipeline {
    pub id: String,
    pub operations: Vec<PreprocessingOperation>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum PreprocessingOperation {
    Scale {
        multiplier: f64,
        offset: f64,
    },
    ResizeBilinear {
        source_shape: [u32; 2],
        target_shape: [u32; 2],
        coordinate_mode: String,
        border_mode: String,
    },
    Flatten {
        order: FeatureOrder,
    },
    Impute {
        value: f64,
    },
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TargetExtraction {
    pub source: String,
    #[serde(default)]
    pub label_mapping: BTreeMap<String, i64>,
}

impl InputContractV1 {
    pub fn validate(&self) -> Result<(), InputContractError> {
        if self.schema_version != 1 {
            return Err(InputContractError("unsupported input contract version"));
        }
        if !valid_name(&self.dataset_id)
            || !valid_name(&self.partition)
            || self
                .manifest_sha256
                .as_ref()
                .is_some_and(|digest| !valid_sha256(digest))
        {
            return Err(InputContractError(
                "dataset identity, partition, or manifest digest is invalid",
            ));
        }
        if self.tensors.is_empty() || self.tensors.len() > 64 {
            return Err(InputContractError("contract must contain 1..=64 tensors"));
        }
        let mut tensor_names = BTreeSet::new();
        for tensor in &self.tensors {
            if !valid_name(&tensor.name) || !tensor_names.insert(&tensor.name) {
                return Err(InputContractError("tensor names must be valid and unique"));
            }
            if tensor.shape.is_empty() || tensor.shape.len() > 16 {
                return Err(InputContractError("tensor rank must be between 1 and 16"));
            }
            for dimension in &tensor.shape {
                match dimension {
                    TensorDimension::Fixed(size) if *size == 0 => {
                        return Err(InputContractError(
                            "fixed tensor dimensions must be positive",
                        ));
                    }
                    TensorDimension::Dynamic(name) if !valid_name(name) => {
                        return Err(InputContractError(
                            "dynamic dimensions require a valid symbolic name",
                        ));
                    }
                    _ => {}
                }
            }
        }
        match (self.feature_order, &self.feature_names) {
            (FeatureOrder::Named, Some(names)) if !names.is_empty() => {
                let mut unique = BTreeSet::new();
                if names
                    .iter()
                    .any(|name| !valid_name(name) || !unique.insert(name))
                {
                    return Err(InputContractError("feature names must be valid and unique"));
                }
                if self.tensors.len() != 1 {
                    return Err(InputContractError(
                        "named feature ordering currently requires exactly one tensor",
                    ));
                }
                let feature_count =
                    self.tensors[0]
                        .shape
                        .iter()
                        .skip(1)
                        .try_fold(1_usize, |count, dimension| match dimension {
                            TensorDimension::Fixed(size) => count.checked_mul(*size as usize),
                            TensorDimension::Dynamic(_) => None,
                        });
                if feature_count.is_some_and(|count| count != names.len()) {
                    return Err(InputContractError(
                        "feature_names count does not match the tensor feature shape",
                    ));
                }
            }
            (FeatureOrder::Named, _) => {
                return Err(InputContractError(
                    "named feature order requires feature_names",
                ));
            }
            (_, Some(_)) => {
                return Err(InputContractError(
                    "feature_names are only valid with named ordering",
                ));
            }
            _ => {}
        }
        if !valid_name(&self.preprocessing.id) {
            return Err(InputContractError("preprocessing id must be a valid name"));
        }
        for operation in &self.preprocessing.operations {
            match operation {
                PreprocessingOperation::Scale { multiplier, offset }
                    if !multiplier.is_finite() || !offset.is_finite() =>
                {
                    return Err(InputContractError("scale parameters must be finite"));
                }
                PreprocessingOperation::ResizeBilinear {
                    source_shape,
                    target_shape,
                    coordinate_mode,
                    border_mode,
                } => {
                    if source_shape.contains(&0) || target_shape.contains(&0) {
                        return Err(InputContractError("resize dimensions must be positive"));
                    }
                    if coordinate_mode != "half_pixel" || border_mode != "edge_clamp" {
                        return Err(InputContractError(
                            "unsupported resize coordinate or border mode",
                        ));
                    }
                }
                PreprocessingOperation::Impute { value } if !value.is_finite() => {
                    return Err(InputContractError("imputation value must be finite"));
                }
                _ => {}
            }
        }
        if self.missing_values == MissingValuePolicy::Impute
            && !self
                .preprocessing
                .operations
                .iter()
                .any(|op| matches!(op, PreprocessingOperation::Impute { .. }))
        {
            return Err(InputContractError(
                "imputation policy requires an explicit impute operation",
            ));
        }
        if self.missing_values == MissingValuePolicy::Reject
            && self
                .preprocessing
                .operations
                .iter()
                .any(|op| matches!(op, PreprocessingOperation::Impute { .. }))
        {
            return Err(InputContractError(
                "impute operation conflicts with reject missing-value policy",
            ));
        }
        for (feature, encodings) in &self.categorical_encodings {
            if !valid_name(feature)
                || encodings.is_empty()
                || encodings.keys().any(|category| category.is_empty())
            {
                return Err(InputContractError(
                    "categorical encodings require valid features and non-empty categories",
                ));
            }
            let values: BTreeSet<_> = encodings.values().collect();
            if values.len() != encodings.len() {
                return Err(InputContractError(
                    "categorical encodings must map categories to unique values",
                ));
            }
            if self.feature_order != FeatureOrder::Named
                || !self
                    .feature_names
                    .as_ref()
                    .is_some_and(|names| names.contains(feature))
            {
                return Err(InputContractError(
                    "categorical encoding refers to a feature absent from the named feature order",
                ));
            }
        }
        if let Some(target) = &self.target {
            if target.source.is_empty() || target.label_mapping.keys().any(String::is_empty) {
                return Err(InputContractError(
                    "target extraction source and label keys must be non-empty",
                ));
            }
            let mapped: BTreeSet<_> = target.label_mapping.values().collect();
            if mapped.len() != target.label_mapping.len() {
                return Err(InputContractError(
                    "target label mapping values must be unique",
                ));
            }
        }
        Ok(())
    }
}

fn valid_name(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InputContractError(&'static str);

impl std::fmt::Display for InputContractError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for InputContractError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_contract_roundtrips_multiple_named_inputs_and_output_adapters() {
        let contract = TensorContractV2 {
            schema_version: 2,
            inputs: vec![
                ModelTensorSpec {
                    name: "features".into(),
                    element_type: ModelTensorElementType::Float16,
                    shape: vec![
                        TensorDimension::Dynamic("batch".into()),
                        TensorDimension::Fixed(3),
                    ],
                    layout: TensorLayout::Nc,
                    source: Some("features".into()),
                },
                ModelTensorSpec {
                    name: "token_ids".into(),
                    element_type: ModelTensorElementType::Int64,
                    shape: vec![
                        TensorDimension::Dynamic("batch".into()),
                        TensorDimension::Fixed(1),
                    ],
                    layout: TensorLayout::Explicit,
                    source: Some("token_ids".into()),
                },
            ],
            outputs: vec![ModelTensorSpec {
                name: "scores".into(),
                element_type: ModelTensorElementType::Float32,
                shape: vec![
                    TensorDimension::Dynamic("batch".into()),
                    TensorDimension::Fixed(3),
                ],
                layout: TensorLayout::Nc,
                source: None,
            }],
            output_adapter: OutputAdapterV2::Scores {
                tensor: "scores".into(),
                class_dimension: 1,
                labels: vec!["a".into(), "b".into(), "c".into()],
                logits: true,
                top_k: 2,
            },
        };
        contract.validate().unwrap();
        let encoded = serde_json::to_vec(&contract).unwrap();
        let decoded: TensorContractV2 = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded, contract);
    }

    #[test]
    fn typed_contract_rejects_duplicate_names_bad_output_selection_and_static_shape_errors() {
        let mut contract = TensorContractV2 {
            schema_version: 2,
            inputs: vec![ModelTensorSpec {
                name: "x".into(),
                element_type: ModelTensorElementType::Uint8,
                shape: vec![
                    TensorDimension::Dynamic("batch".into()),
                    TensorDimension::Fixed(2),
                ],
                layout: TensorLayout::Nhwc,
                source: None,
            }],
            outputs: vec![ModelTensorSpec {
                name: "y".into(),
                element_type: ModelTensorElementType::Int32,
                shape: vec![TensorDimension::Dynamic("batch".into())],
                layout: TensorLayout::Explicit,
                source: None,
            }],
            output_adapter: OutputAdapterV2::Raw { tensor: "y".into() },
        };
        contract.validate().unwrap();
        contract.inputs.push(contract.inputs[0].clone());
        assert!(contract.validate().is_err());
        contract.inputs.pop();
        contract.output_adapter = OutputAdapterV2::Binary {
            tensor: "missing".into(),
            positive_index: 0,
            threshold: 0.5,
            logits: false,
        };
        assert!(contract.validate().is_err());
    }

    fn valid_contract() -> InputContractV1 {
        InputContractV1 {
            schema_version: 1,
            dataset_id: "uci-optical-recognition-of-handwritten-digits".into(),
            partition: "validation".into(),
            manifest_sha256: None,
            tensors: vec![TensorSpec {
                name: "Input3".into(),
                element_type: TensorElementType::Float32,
                shape: vec![
                    TensorDimension::Fixed(1),
                    TensorDimension::Fixed(1),
                    TensorDimension::Fixed(28),
                    TensorDimension::Fixed(28),
                ],
            }],
            feature_order: FeatureOrder::RowMajor,
            feature_names: None,
            preprocessing: PreprocessingPipeline {
                id: "uci-optdigits8-to-mnist28-v1".into(),
                operations: vec![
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
                ],
            },
            missing_values: MissingValuePolicy::Reject,
            categorical_encodings: BTreeMap::new(),
            target: Some(TargetExtraction {
                source: "last_csv_column".into(),
                label_mapping: BTreeMap::new(),
            }),
        }
    }

    #[test]
    fn validates_and_roundtrips_the_supported_tensor_contract() {
        let contract = valid_contract();
        contract.validate().expect("valid contract");
        let encoded = serde_json::to_vec(&contract).expect("serialize");
        let decoded: InputContractV1 = serde_json::from_slice(&encoded).expect("deserialize");
        assert_eq!(decoded, contract);
    }

    #[test]
    fn validates_dynamic_dimensions_and_named_feature_order() {
        let mut contract = valid_contract();
        contract.tensors[0].shape[0] = TensorDimension::Dynamic("batch".into());
        contract.feature_order = FeatureOrder::Named;
        contract.tensors[0].shape = vec![TensorDimension::Fixed(1), TensorDimension::Fixed(2)];
        contract.feature_names = Some(vec!["pixel_0".into(), "pixel_1".into()]);
        contract.validate().expect("valid dynamic contract");
        contract.feature_names = Some(vec!["pixel_0".into(), "pixel_0".into()]);
        assert!(contract
            .validate()
            .unwrap_err()
            .to_string()
            .contains("unique"));
        let mut contract = valid_contract();
        contract.feature_order = FeatureOrder::Named;
        contract.tensors[0].shape = vec![TensorDimension::Fixed(1), TensorDimension::Fixed(2)];
        contract.feature_names = Some(vec!["pixel_0".into()]);
        assert!(contract
            .validate()
            .unwrap_err()
            .to_string()
            .contains("feature shape"));
    }

    #[test]
    fn rejects_bad_names_shapes_missing_features_and_preprocessing_modes() {
        let mut contract = valid_contract();
        contract.tensors[0].name = "".into();
        assert!(contract
            .validate()
            .unwrap_err()
            .to_string()
            .contains("tensor names"));
        let mut contract = valid_contract();
        contract.tensors[0].shape[0] = TensorDimension::Fixed(0);
        assert!(contract
            .validate()
            .unwrap_err()
            .to_string()
            .contains("positive"));
        let mut contract = valid_contract();
        contract.feature_order = FeatureOrder::Named;
        assert!(contract
            .validate()
            .unwrap_err()
            .to_string()
            .contains("feature_names"));
        let mut contract = valid_contract();
        contract.preprocessing.operations[0] = PreprocessingOperation::ResizeBilinear {
            source_shape: [8, 8],
            target_shape: [28, 28],
            coordinate_mode: "align_corners".into(),
            border_mode: "edge_clamp".into(),
        };
        assert!(contract
            .validate()
            .unwrap_err()
            .to_string()
            .contains("unsupported resize"));
    }

    #[test]
    fn rejects_invalid_dataset_provenance_digest() {
        let mut contract = valid_contract();
        contract.manifest_sha256 = Some("ABCD".into());
        assert!(contract.validate().is_err());
        contract.manifest_sha256 = Some("a".repeat(64));
        assert!(contract.validate().is_ok());
    }

    #[test]
    fn rejects_dtype_duplicates_and_inconsistent_missing_value_policy() {
        let mut contract = valid_contract();
        contract.tensors[0].element_type = TensorElementType::Int32;
        // The representation preserves explicit types; this combination remains structurally valid.
        contract.validate().expect("valid non-float input contract");
        contract.tensors.push(contract.tensors[0].clone());
        assert!(contract
            .validate()
            .unwrap_err()
            .to_string()
            .contains("unique"));
        let mut contract = valid_contract();
        contract.missing_values = MissingValuePolicy::Impute;
        assert!(contract
            .validate()
            .unwrap_err()
            .to_string()
            .contains("impute operation"));
    }

    #[test]
    fn rejects_unknown_preprocessing_operations_and_feature_order_fields() {
        let value = serde_json::to_value(valid_contract()).expect("encode");
        let mut value = value;
        value["preprocessing"]["operations"][0]["op"] = "arbitrary_script".into();
        assert!(serde_json::from_value::<InputContractV1>(value).is_err());
        let mut contract = valid_contract();
        contract.feature_names = Some(vec!["pixel_0".into()]);
        assert!(contract
            .validate()
            .unwrap_err()
            .to_string()
            .contains("only valid"));
    }
}
