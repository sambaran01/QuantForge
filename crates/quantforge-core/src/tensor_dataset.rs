//! Validates and prepares manifest-backed float32 tensor datasets.

use crate::dataset::DatasetManifest;
use crate::input_contract::{
    InputContractV1, PreprocessingOperation, TensorDimension, TensorElementType,
};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;

const MAX_TENSOR_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedFloat32Dataset {
    pub input_name: String,
    /// Per-sample dimensions, excluding the model's batch dimension.
    pub sample_shape: Vec<usize>,
    pub labels: Vec<u32>,
    pub manifest_sha256: String,
    pub tensor_bytes: u64,
}

/// Concatenates manifest samples into a bounded row-major float32 tensor file.
/// Sample files must contain the final tensor values in little-endian IEEE-754 format.
pub fn prepare_float32_dataset(
    manifest: &DatasetManifest,
    contract: &InputContractV1,
    input_root: &Path,
    output_file: &Path,
) -> Result<PreparedFloat32Dataset, TensorDatasetError> {
    contract
        .validate()
        .map_err(|_| TensorDatasetError::InvalidContract("contract validation failed"))?;
    manifest.validate().map_err(TensorDatasetError::Manifest)?;
    if contract.dataset_id != manifest.dataset_id
        || contract.partition != manifest.split
        || contract.preprocessing.id != manifest.preprocessing_id
        || contract
            .manifest_sha256
            .as_deref()
            .is_some_and(|hash| manifest.sha256().ok().as_deref() != Some(hash))
    {
        return Err(TensorDatasetError::IdentityMismatch);
    }
    if contract.tensors.len() != 1 {
        return Err(TensorDatasetError::Unsupported(
            "exactly one input tensor is supported",
        ));
    }
    let tensor = &contract.tensors[0];
    if tensor.element_type != TensorElementType::Float32 {
        return Err(TensorDatasetError::Unsupported(
            "input element type must be float32",
        ));
    }
    for operation in &contract.preprocessing.operations {
        if !matches!(operation, PreprocessingOperation::Scale { .. }) {
            return Err(TensorDatasetError::Unsupported(
                "only deterministic scale preprocessing is supported",
            ));
        }
    }
    let dimensions = tensor
        .shape
        .iter()
        .enumerate()
        .map(|(index, dimension)| match dimension {
            TensorDimension::Fixed(value) if index > 0 => Ok(*value as usize),
            TensorDimension::Fixed(1) if index == 0 => Ok(1),
            TensorDimension::Dynamic(name) if index == 0 && name == "batch" => Ok(1),
            TensorDimension::Dynamic(_) => Err(TensorDatasetError::Unsupported(
                "only the leading batch dimension may be dynamic",
            )),
            TensorDimension::Fixed(_) => Err(TensorDatasetError::InvalidContract(
                "leading batch dimension must be 1 or dynamic(batch)",
            )),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let sample_shape = dimensions.into_iter().skip(1).collect::<Vec<_>>();
    if sample_shape.is_empty() {
        return Err(TensorDatasetError::InvalidContract(
            "input must include a feature dimension",
        ));
    }
    let values_per_sample = sample_shape
        .iter()
        .try_fold(1usize, |count, dimension| count.checked_mul(*dimension))
        .ok_or(TensorDatasetError::InvalidContract(
            "tensor shape overflows",
        ))?;
    let bytes_per_sample =
        values_per_sample
            .checked_mul(4)
            .ok_or(TensorDatasetError::InvalidContract(
                "tensor byte size overflows",
            ))?;
    let expected_total = (bytes_per_sample as u64)
        .checked_mul(manifest.samples.len() as u64)
        .filter(|total| *total <= MAX_TENSOR_BYTES)
        .ok_or(TensorDatasetError::TooLarge)?;

    let paths = manifest
        .verify_inputs(input_root)
        .map_err(TensorDatasetError::Manifest)?;
    let mut output = File::create(output_file).map_err(TensorDatasetError::Io)?;
    for (sample, path) in manifest.samples.iter().zip(paths) {
        let metadata = fs::metadata(&path).map_err(TensorDatasetError::Io)?;
        if metadata.len() != bytes_per_sample as u64 {
            return Err(TensorDatasetError::SampleShape(sample.id.clone()));
        }
        let mut input = File::open(path).map_err(TensorDatasetError::Io)?;
        let mut bytes = vec![0; bytes_per_sample];
        input
            .read_exact(&mut bytes)
            .map_err(TensorDatasetError::Io)?;
        for chunk in bytes.chunks_exact_mut(4) {
            let mut value = f32::from_le_bytes(chunk.try_into().expect("four-byte chunk"));
            if !value.is_finite() {
                return Err(TensorDatasetError::NonFinite(sample.id.clone()));
            }
            for operation in &contract.preprocessing.operations {
                if let PreprocessingOperation::Scale { multiplier, offset } = operation {
                    value = value * (*multiplier as f32) + (*offset as f32);
                    if !value.is_finite() {
                        return Err(TensorDatasetError::NonFinite(sample.id.clone()));
                    }
                }
            }
            chunk.copy_from_slice(&value.to_le_bytes());
        }
        output.write_all(&bytes).map_err(TensorDatasetError::Io)?;
    }
    output.flush().map_err(TensorDatasetError::Io)?;
    if fs::metadata(output_file)
        .map_err(TensorDatasetError::Io)?
        .len()
        != expected_total
    {
        return Err(TensorDatasetError::OutputSizeMismatch);
    }
    Ok(PreparedFloat32Dataset {
        input_name: tensor.name.clone(),
        sample_shape,
        labels: manifest.samples.iter().map(|sample| sample.label).collect(),
        manifest_sha256: manifest.sha256().map_err(TensorDatasetError::Manifest)?,
        tensor_bytes: expected_total,
    })
}

#[derive(Debug)]
pub enum TensorDatasetError {
    Io(io::Error),
    Manifest(crate::dataset::DatasetManifestError),
    InvalidContract(&'static str),
    IdentityMismatch,
    Unsupported(&'static str),
    TooLarge,
    SampleShape(String),
    NonFinite(String),
    OutputSizeMismatch,
}

impl std::fmt::Display for TensorDatasetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "tensor dataset I/O: {e}"),
            Self::Manifest(e) => write!(f, "invalid dataset manifest: {e}"),
            Self::InvalidContract(message) => write!(f, "invalid tensor contract: {message}"),
            Self::IdentityMismatch => {
                f.write_str("manifest identity does not match input contract")
            }
            Self::Unsupported(message) => write!(f, "unsupported tensor dataset: {message}"),
            Self::TooLarge => f.write_str("prepared tensor dataset exceeds 512 MiB"),
            Self::SampleShape(id) => write!(f, "sample {id} has the wrong tensor byte length"),
            Self::NonFinite(id) => write!(f, "sample {id} contains NaN or infinity"),
            Self::OutputSizeMismatch => f.write_str("prepared tensor file has an unexpected size"),
        }
    }
}

impl std::error::Error for TensorDatasetError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::DatasetSample;
    use crate::input_contract::{
        FeatureOrder, MissingValuePolicy, PreprocessingPipeline, TensorDimension, TensorSpec,
    };
    use sha2::{Digest, Sha256};

    fn fixture() -> (std::path::PathBuf, DatasetManifest, InputContractV1) {
        let root = std::env::temp_dir().join(format!(
            "qf-tensor-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let bytes = [1.0f32.to_le_bytes(), 2.0f32.to_le_bytes()].concat();
        fs::write(root.join("a.bin"), &bytes).unwrap();
        let digest = format!("{:x}", Sha256::digest(&bytes));
        let manifest = DatasetManifest {
            schema_version: 1,
            dataset_id: "demo-data".into(),
            split: "validation".into(),
            preprocessing_id: "raw-v1".into(),
            samples: vec![DatasetSample {
                id: "a".into(),
                label: 1,
                input_path: "a.bin".into(),
                input_sha256: digest,
                inputs: None,
            }],
            stream: None,
        };
        let contract = InputContractV1 {
            schema_version: 1,
            dataset_id: "demo-data".into(),
            partition: "validation".into(),
            manifest_sha256: None,
            tensors: vec![TensorSpec {
                name: "features".into(),
                element_type: TensorElementType::Float32,
                shape: vec![
                    TensorDimension::Dynamic("batch".into()),
                    TensorDimension::Fixed(2),
                ],
            }],
            feature_order: FeatureOrder::RowMajor,
            feature_names: None,
            preprocessing: PreprocessingPipeline {
                id: "raw-v1".into(),
                operations: vec![],
            },
            missing_values: MissingValuePolicy::Reject,
            categorical_encodings: Default::default(),
            target: None,
        };
        (root, manifest, contract)
    }

    #[test]
    fn prepares_hashed_manifest_as_float32_tensor_rows() {
        let (root, manifest, contract) = fixture();
        let output = root.join("prepared.bin");
        let prepared = prepare_float32_dataset(&manifest, &contract, &root, &output).unwrap();
        assert_eq!(prepared.input_name, "features");
        assert_eq!(prepared.sample_shape, [2]);
        assert_eq!(prepared.labels, [1]);
        assert_eq!(prepared.tensor_bytes, 8);
        assert_eq!(
            fs::read(&output).unwrap(),
            fs::read(root.join("a.bin")).unwrap()
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn applies_scale_in_operation_order_and_rejects_unsupported_preprocessing() {
        let (root, manifest, mut contract) = fixture();
        contract.preprocessing.operations.push(
            crate::input_contract::PreprocessingOperation::Scale {
                multiplier: 2.0,
                offset: 1.0,
            },
        );
        let output = root.join("scaled.bin");
        prepare_float32_dataset(&manifest, &contract, &root, &output).unwrap();
        let values: Vec<f32> = fs::read(output)
            .unwrap()
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        assert_eq!(values, [3.0, 5.0]);
        contract.preprocessing.operations.push(
            crate::input_contract::PreprocessingOperation::Flatten {
                order: crate::input_contract::FeatureOrder::RowMajor,
            },
        );
        assert!(matches!(
            prepare_float32_dataset(&manifest, &contract, &root, &root.join("out")),
            Err(TensorDatasetError::Unsupported(_))
        ));
        contract.preprocessing.operations.clear();
        fs::write(root.join("a.bin"), [0u8; 4]).unwrap();
        let changed = DatasetManifest {
            samples: vec![DatasetSample {
                input_sha256: format!("{:x}", Sha256::digest([0u8; 4])),
                inputs: None,
                ..manifest.samples[0].clone()
            }],
            ..manifest
        };
        assert!(matches!(
            prepare_float32_dataset(&changed, &contract, &root, &root.join("out")),
            Err(TensorDatasetError::SampleShape(_))
        ));
        fs::remove_dir_all(root).unwrap();
    }
}
