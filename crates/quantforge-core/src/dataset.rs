//! Strict, path-safe dataset manifests and deterministic calibration sampling.

use crate::resolve_existing_under;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};

const MAX_MANIFEST_BYTES: u64 = 8 * 1024 * 1024;
const MAX_SAMPLES: usize = 100_000;
const MAX_SAMPLE_ID_BYTES: usize = 256;
const MAX_INPUT_FILE_BYTES: u64 = 512 * 1024 * 1024;

/// Portable dataset description. Input paths are relative to a caller-selected root.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct DatasetManifest {
    pub schema_version: u32,
    pub dataset_id: String,
    pub split: String,
    pub preprocessing_id: String,
    pub samples: Vec<DatasetSample>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<StreamDatasetStorage>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct StreamDatasetStorage {
    pub sample_count: u64,
    pub batch_size: u32,
    pub labels_path: String,
    pub labels_sha256: String,
    pub inputs: Vec<StreamTensorFile>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct StreamTensorFile {
    pub name: String,
    pub path: String,
    pub sha256: String,
    pub element_type: crate::input_contract::ModelTensorElementType,
    pub sample_shape: Vec<u64>,
}

/// One labeled sample and its integrity identity.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct DatasetSample {
    pub id: String,
    pub label: u32,
    pub input_path: String,
    pub input_sha256: String,
    /// Optional named typed inputs. Absent in legacy v1 manifests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inputs: Option<BTreeMap<String, DatasetInput>>,
}

/// Hash-bound tensor file for one named model input in a typed dataset sample.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetInput {
    pub path: String,
    pub sha256: String,
    pub element_type: crate::input_contract::ModelTensorElementType,
    pub shape: Vec<u64>,
}

impl DatasetManifest {
    /// Reads a bounded JSON manifest and validates its structure and relative paths.
    pub fn read(path: &Path) -> Result<Self, DatasetManifestError> {
        let metadata = fs::metadata(path).map_err(DatasetManifestError::Io)?;
        if !metadata.is_file() || metadata.len() > MAX_MANIFEST_BYTES {
            return Err(DatasetManifestError::ManifestTooLarge);
        }
        let mut bytes = Vec::with_capacity(metadata.len().min(MAX_MANIFEST_BYTES) as usize);
        fs::File::open(path)
            .map_err(DatasetManifestError::Io)?
            .take(MAX_MANIFEST_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(DatasetManifestError::Io)?;
        if bytes.len() as u64 > MAX_MANIFEST_BYTES {
            return Err(DatasetManifestError::ManifestTooLarge);
        }
        let manifest: Self =
            serde_json::from_slice(&bytes).map_err(DatasetManifestError::InvalidJson)?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Validates identifiers, sample bounds, uniqueness, hashes and path syntax.
    pub fn validate(&self) -> Result<(), DatasetManifestError> {
        if !matches!(self.schema_version, 1..=3) {
            return Err(DatasetManifestError::UnsupportedVersion(
                self.schema_version,
            ));
        }
        if self.dataset_id.trim().is_empty()
            || self.split.trim().is_empty()
            || self.preprocessing_id.trim().is_empty()
        {
            return Err(DatasetManifestError::EmptyMetadata);
        }
        if self.schema_version == 3 {
            let Some(stream) = &self.stream else {
                return Err(DatasetManifestError::EmptyDataset);
            };
            if !self.samples.is_empty()
                || stream.sample_count == 0
                || stream.sample_count > 10_000_000
                || !(1..=1024).contains(&stream.batch_size)
                || stream.inputs.is_empty()
                || stream.inputs.len() > 64
                || !safe_relative_path(&stream.labels_path)
                || !is_sha256(&stream.labels_sha256)
            {
                return Err(DatasetManifestError::InvalidStreamStorage);
            }
            let mut names = BTreeSet::new();
            for input in &stream.inputs {
                if input.name.is_empty()
                    || input.name.len() > 128
                    || !names.insert(input.name.as_str())
                    || !safe_relative_path(&input.path)
                    || !is_sha256(&input.sha256)
                    || input.sample_shape.is_empty()
                    || input.sample_shape.len() > 15
                    || input.sample_shape.contains(&0)
                {
                    return Err(DatasetManifestError::InvalidStreamStorage);
                }
            }
        } else if self.stream.is_some() {
            return Err(DatasetManifestError::InvalidStreamStorage);
        }
        if self.samples.is_empty() && self.schema_version != 3 {
            return Err(DatasetManifestError::EmptyDataset);
        }
        if self.schema_version != 3 && self.samples.len() > MAX_SAMPLES {
            return Err(DatasetManifestError::TooManySamples(self.samples.len()));
        }
        let mut ids = BTreeSet::new();
        for sample in &self.samples {
            if sample.id.trim().is_empty() || sample.id.len() > MAX_SAMPLE_ID_BYTES {
                return Err(DatasetManifestError::InvalidSampleId);
            }
            if !ids.insert(sample.id.as_str()) {
                return Err(DatasetManifestError::DuplicateSampleId(sample.id.clone()));
            }
            let input_path = Path::new(&sample.input_path);
            if sample.input_path.is_empty()
                || sample.input_path.contains('\\')
                || sample.input_path.contains(':')
                || sample.input_path.chars().any(char::is_control)
                || sample
                    .input_path
                    .split('/')
                    .any(|component| component.is_empty() || component == "." || component == "..")
                || input_path
                    .components()
                    .any(|component| !matches!(component, Component::Normal(_)))
            {
                return Err(DatasetManifestError::UnsafeInputPath(sample.id.clone()));
            }
            if !is_sha256(&sample.input_sha256) {
                return Err(DatasetManifestError::InvalidInputHash(sample.id.clone()));
            }
            if let Some(inputs) = &sample.inputs {
                if self.schema_version != 2 || inputs.is_empty() || inputs.len() > 64 {
                    return Err(DatasetManifestError::UnsupportedVersion(
                        self.schema_version,
                    ));
                }
                for (name, input) in inputs {
                    if name.is_empty()
                        || name.len() > 128
                        || input.shape.is_empty()
                        || input.shape.len() > 16
                        || input.shape.contains(&0)
                        || !is_sha256(&input.sha256)
                        || !safe_relative_path(&input.path)
                    {
                        return Err(DatasetManifestError::UnsafeInputPath(sample.id.clone()));
                    }
                }
            }
        }
        Ok(())
    }

    /// Verifies compact streamed tensor payloads once before native batch execution.
    pub fn verify_stream_storage(
        &self,
        authorized_root: &Path,
    ) -> Result<Vec<PathBuf>, DatasetManifestError> {
        self.validate()?;
        let stream = self
            .stream
            .as_ref()
            .ok_or(DatasetManifestError::InvalidStreamStorage)?;
        let mut paths = Vec::with_capacity(stream.inputs.len() + 1);
        let labels = resolve_existing_under(authorized_root, Path::new(&stream.labels_path))
            .map_err(|_| DatasetManifestError::InvalidStreamStorage)?;
        if hash_file(&labels).map_err(DatasetManifestError::Io)? != stream.labels_sha256
            || fs::metadata(&labels)
                .map_err(DatasetManifestError::Io)?
                .len()
                != stream
                    .sample_count
                    .checked_mul(4)
                    .ok_or(DatasetManifestError::InvalidStreamStorage)?
        {
            return Err(DatasetManifestError::InvalidStreamStorage);
        }
        paths.push(labels);
        for input in &stream.inputs {
            let path = resolve_existing_under(authorized_root, Path::new(&input.path))
                .map_err(|_| DatasetManifestError::InvalidStreamStorage)?;
            let elements = input
                .sample_shape
                .iter()
                .try_fold(1u64, |product, value| product.checked_mul(*value))
                .ok_or(DatasetManifestError::InvalidStreamStorage)?;
            let bytes = stream
                .sample_count
                .checked_mul(elements)
                .and_then(|count| count.checked_mul(dtype_width(input.element_type) as u64))
                .ok_or(DatasetManifestError::InvalidStreamStorage)?;
            if fs::metadata(&path).map_err(DatasetManifestError::Io)?.len() != bytes
                || hash_file(&path).map_err(DatasetManifestError::Io)? != input.sha256
            {
                return Err(DatasetManifestError::InvalidStreamStorage);
            }
            paths.push(path);
        }
        Ok(paths)
    }

    /// Resolves and hashes every sample below a trusted root, rejecting escapes and changes.
    pub fn verify_inputs(
        &self,
        authorized_root: &Path,
    ) -> Result<Vec<PathBuf>, DatasetManifestError> {
        self.validate()?;
        self.samples
            .iter()
            .map(|sample| {
                let path = resolve_existing_under(authorized_root, Path::new(&sample.input_path))
                    .map_err(|error| DatasetManifestError::InputResolution {
                    sample_id: sample.id.clone(),
                    source: error,
                })?;
                if fs::metadata(&path).map_err(DatasetManifestError::Io)?.len()
                    > MAX_INPUT_FILE_BYTES
                {
                    return Err(DatasetManifestError::InputTooLarge(sample.id.clone()));
                }
                let actual = hash_file(&path).map_err(DatasetManifestError::Io)?;
                if actual != sample.input_sha256 {
                    return Err(DatasetManifestError::InputHashMismatch(sample.id.clone()));
                }
                Ok(path)
            })
            .collect()
    }

    /// Resolves and verifies named tensor payloads, falling back to the v1 primary input.
    pub fn verify_typed_inputs(
        &self,
        authorized_root: &Path,
    ) -> Result<Vec<BTreeMap<String, PathBuf>>, DatasetManifestError> {
        self.validate()?;
        self.samples
            .iter()
            .map(|sample| {
                let mut resolved = BTreeMap::new();
                if let Some(inputs) = &sample.inputs {
                    for (name, input) in inputs {
                        let path = resolve_existing_under(authorized_root, Path::new(&input.path))
                            .map_err(|source| DatasetManifestError::InputResolution {
                                sample_id: sample.id.clone(),
                                source,
                            })?;
                        if fs::metadata(&path).map_err(DatasetManifestError::Io)?.len()
                            > MAX_INPUT_FILE_BYTES
                        {
                            return Err(DatasetManifestError::InputTooLarge(sample.id.clone()));
                        }
                        if hash_file(&path).map_err(DatasetManifestError::Io)? != input.sha256 {
                            return Err(DatasetManifestError::InputHashMismatch(sample.id.clone()));
                        }
                        resolved.insert(name.clone(), path);
                    }
                } else {
                    let path =
                        resolve_existing_under(authorized_root, Path::new(&sample.input_path))
                            .map_err(|source| DatasetManifestError::InputResolution {
                                sample_id: sample.id.clone(),
                                source,
                            })?;
                    if hash_file(&path).map_err(DatasetManifestError::Io)? != sample.input_sha256 {
                        return Err(DatasetManifestError::InputHashMismatch(sample.id.clone()));
                    }
                    resolved.insert(String::new(), path);
                }
                Ok(resolved)
            })
            .collect()
    }

    /// Returns a canonical serialization digest for experiment provenance.
    pub fn sha256(&self) -> Result<String, DatasetManifestError> {
        self.validate()?;
        let bytes = serde_json::to_vec(self).map_err(DatasetManifestError::InvalidJson)?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }
}

fn dtype_width(dtype: crate::input_contract::ModelTensorElementType) -> usize {
    use crate::input_contract::ModelTensorElementType::*;
    match dtype {
        Float64 | Int64 => 8,
        Float32 | Int32 => 4,
        Float16 => 2,
        Uint8 | Int8 | Bool => 1,
    }
}

fn safe_relative_path(value: &str) -> bool {
    let path = Path::new(value);
    !value.is_empty()
        && !value.contains('\\')
        && !value.contains(':')
        && !value.chars().any(char::is_control)
        && !value
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
        && path
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
}

/// Ensures calibration and validation do not share IDs or identical input bytes.
pub fn ensure_disjoint_splits(
    calibration: &DatasetManifest,
    validation: &DatasetManifest,
) -> Result<(), DatasetManifestError> {
    calibration.validate()?;
    validation.validate()?;
    if calibration.dataset_id != validation.dataset_id
        || calibration.preprocessing_id != validation.preprocessing_id
    {
        return Err(DatasetManifestError::IncompatibleSplits);
    }
    if calibration.split == validation.split {
        return Err(DatasetManifestError::SameSplitName);
    }
    let validation_ids: BTreeSet<_> = validation.samples.iter().map(|sample| &sample.id).collect();
    let validation_hashes: BTreeSet<_> = validation
        .samples
        .iter()
        .map(|sample| &sample.input_sha256)
        .collect();
    let mut overlap = BTreeMap::<String, OverlapKind>::new();
    for sample in &calibration.samples {
        if validation_ids.contains(&sample.id) {
            overlap.insert(sample.id.clone(), OverlapKind::SharedId);
        }
        if validation_hashes.contains(&sample.input_sha256) {
            overlap.insert(sample.id.clone(), OverlapKind::SharedInput);
        }
    }
    if overlap.is_empty() {
        Ok(())
    } else {
        Err(DatasetManifestError::OverlappingSamples(
            overlap.into_iter().collect(),
        ))
    }
}

/// Selects at most `maximum` rows using a stable seeded SHA-256 rank.
/// The selection is independent of process RNG and preserves ranked order.
pub fn deterministic_calibration_sample(
    manifest: &DatasetManifest,
    maximum: usize,
    seed: u64,
) -> Result<Vec<DatasetSample>, DatasetManifestError> {
    manifest.validate()?;
    if maximum == 0 {
        return Err(DatasetManifestError::ZeroCalibrationLimit);
    }
    let mut ranked: Vec<_> = manifest
        .samples
        .iter()
        .map(|sample| {
            let mut hasher = Sha256::new();
            hasher.update(b"quantforge-calibration-selection-v1\0");
            hasher.update(seed.to_le_bytes());
            hasher.update((sample.id.len() as u64).to_le_bytes());
            hasher.update(sample.id.as_bytes());
            hasher.update(sample.input_sha256.as_bytes());
            (hasher.finalize(), sample)
        })
        .collect();
    ranked.sort_by(|(left_hash, left_sample), (right_hash, right_sample)| {
        left_hash
            .cmp(right_hash)
            .then_with(|| left_sample.id.cmp(&right_sample.id))
    });
    Ok(ranked
        .into_iter()
        .take(maximum.min(manifest.samples.len()))
        .map(|(_, sample)| sample.clone())
        .collect())
}

fn hash_file(path: &Path) -> io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    io::copy(&mut file, &mut hasher)?;
    Ok(format!("{:x}", hasher.finalize()))
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OverlapKind {
    SharedId,
    SharedInput,
}

#[derive(Debug)]
pub enum DatasetManifestError {
    Io(io::Error),
    InvalidJson(serde_json::Error),
    ManifestTooLarge,
    UnsupportedVersion(u32),
    EmptyMetadata,
    EmptyDataset,
    InvalidStreamStorage,
    TooManySamples(usize),
    InvalidSampleId,
    DuplicateSampleId(String),
    UnsafeInputPath(String),
    InvalidInputHash(String),
    InputResolution {
        sample_id: String,
        source: io::Error,
    },
    InputHashMismatch(String),
    InputTooLarge(String),
    IncompatibleSplits,
    SameSplitName,
    OverlappingSamples(Vec<(String, OverlapKind)>),
    ZeroCalibrationLimit,
}

impl std::fmt::Display for DatasetManifestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "dataset manifest file error: {error}"),
            Self::InvalidJson(error) => write!(f, "invalid dataset manifest: {error}"),
            Self::ManifestTooLarge => f.write_str("dataset manifest exceeds the 8 MiB limit"),
            Self::UnsupportedVersion(version) => write!(f, "unsupported dataset manifest version {version}"),
            Self::EmptyMetadata => f.write_str("dataset ID, split, and preprocessing ID must be non-empty"),
            Self::EmptyDataset => f.write_str("dataset manifest must contain at least one sample"),
            Self::InvalidStreamStorage => f.write_str("streamed dataset payload metadata, hashes, shapes, or sizes are invalid"),
            Self::TooManySamples(count) => write!(f, "dataset manifest has {count} samples; limit is {MAX_SAMPLES}"),
            Self::InvalidSampleId => f.write_str("sample IDs must be non-empty and at most 256 UTF-8 bytes"),
            Self::DuplicateSampleId(id) => write!(f, "dataset manifest contains duplicate sample ID '{id}'"),
            Self::UnsafeInputPath(id) => write!(f, "sample '{id}' input path must be a non-empty relative path without traversal"),
            Self::InvalidInputHash(id) => write!(f, "sample '{id}' has an invalid lowercase SHA-256 input hash"),
            Self::InputResolution { sample_id, source } => write!(f, "could not safely resolve input for sample '{sample_id}': {source}"),
            Self::InputHashMismatch(id) => write!(f, "input bytes changed for dataset sample '{id}'"),
            Self::InputTooLarge(id) => write!(f, "input for dataset sample '{id}' exceeds the 512 MiB per-file limit"),
            Self::IncompatibleSplits => f.write_str("calibration and validation manifests must use the same dataset and preprocessing IDs"),
            Self::SameSplitName => f.write_str("calibration and validation split names must differ"),
            Self::OverlappingSamples(samples) => write!(f, "calibration and validation overlap by stable ID or input hash ({} calibration entries overlap)", samples.len()),
            Self::ZeroCalibrationLimit => f.write_str("calibration sample limit must be greater than zero"),
        }
    }
}

impl std::error::Error for DatasetManifestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::InvalidJson(error) => Some(error),
            Self::InputResolution { source, .. } => Some(source),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        deterministic_calibration_sample, ensure_disjoint_splits, DatasetInput, DatasetManifest,
        DatasetManifestError, DatasetSample,
    };
    use std::collections::BTreeMap;
    fn manifest(split: &str, samples: Vec<DatasetSample>) -> DatasetManifest {
        DatasetManifest {
            schema_version: 1,
            dataset_id: "digits-v1".to_owned(),
            split: split.to_owned(),
            preprocessing_id: "pixels-v1".to_owned(),
            samples,
            stream: None,
        }
    }

    fn sample(id: &str, content: u8) -> DatasetSample {
        let input_sha256 = format!("{:x}", sha2::Sha256::digest([content]));
        DatasetSample {
            id: id.to_owned(),
            label: 1,
            input_path: format!("inputs/{id}.bin"),
            input_sha256,
            inputs: None,
        }
    }

    use sha2::Digest;
    use std::fs;

    #[test]
    fn rejects_duplicate_ids_and_unsafe_paths() {
        let duplicate = manifest("train", vec![sample("same", 1), sample("same", 2)]);
        assert!(matches!(
            duplicate.validate(),
            Err(DatasetManifestError::DuplicateSampleId(_))
        ));
        for unsafe_path in [
            "../outside.bin",
            "inputs/./sample.bin",
            "inputs//sample.bin",
            "C:/private.bin",
            "inputs\\private.bin",
        ] {
            let mut unsafe_sample = sample("item", 1);
            unsafe_sample.input_path = unsafe_path.to_owned();
            assert!(matches!(
                manifest("train", vec![unsafe_sample]).validate(),
                Err(DatasetManifestError::UnsafeInputPath(_))
            ));
        }
    }

    #[test]
    fn rejects_overlap_by_identifier_or_input_content() {
        let calibration = manifest("calibration", vec![sample("id-a", 1)]);
        let duplicate_id = manifest("validation", vec![sample("id-a", 2)]);
        assert!(matches!(
            ensure_disjoint_splits(&calibration, &duplicate_id),
            Err(DatasetManifestError::OverlappingSamples(_))
        ));
        let duplicate_input = manifest("validation", vec![sample("id-b", 1)]);
        assert!(matches!(
            ensure_disjoint_splits(&calibration, &duplicate_input),
            Err(DatasetManifestError::OverlappingSamples(_))
        ));
    }

    #[test]
    fn calibration_selection_is_seeded_and_bounded() {
        let source = manifest(
            "train",
            (0..20)
                .map(|index| sample(&format!("item-{index}"), index))
                .collect(),
        );
        let first = deterministic_calibration_sample(&source, 6, 42).expect("sample");
        let replay = deterministic_calibration_sample(&source, 6, 42).expect("replay");
        assert_eq!(first, replay);
        assert_eq!(first.len(), 6);
        assert_eq!(
            deterministic_calibration_sample(&source, 25, 42)
                .expect("all rows")
                .len(),
            20
        );
        assert!(matches!(
            deterministic_calibration_sample(&source, 0, 42),
            Err(DatasetManifestError::ZeroCalibrationLimit)
        ));
    }

    #[test]
    fn manifests_reject_mismatched_task_contracts() {
        let calibration = manifest("calibration", vec![sample("a", 1)]);
        let mut validation = manifest("validation", vec![sample("b", 2)]);
        validation.preprocessing_id = "other".to_owned();
        assert!(matches!(
            ensure_disjoint_splits(&calibration, &validation),
            Err(DatasetManifestError::IncompatibleSplits)
        ));
    }

    #[test]
    fn verifies_relative_inputs_against_their_hashes() {
        let root = std::env::temp_dir().join(format!("quantforge-dataset-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("inputs")).expect("create input directory");
        fs::write(root.join("inputs/sample.bin"), b"sample bytes").expect("write input");
        let input_sha256 = format!("{:x}", sha2::Sha256::digest(b"sample bytes"));
        let data = manifest(
            "validation",
            vec![DatasetSample {
                id: "sample-1".to_owned(),
                label: 4,
                input_path: "inputs/sample.bin".to_owned(),
                input_sha256,
                inputs: None,
            }],
        );
        let paths = data.verify_inputs(&root).expect("verified input");
        assert_eq!(paths.len(), 1);
        fs::write(root.join("inputs/sample.bin"), b"changed bytes").expect("replace input");
        assert!(matches!(
            data.verify_inputs(&root),
            Err(DatasetManifestError::InputHashMismatch(_))
        ));
        fs::remove_dir_all(root).expect("remove fixture");
    }

    #[test]
    fn verifies_aligned_named_inputs_and_keeps_legacy_manifest_shape() {
        let root =
            std::env::temp_dir().join(format!("quantforge-multi-input-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("inputs")).expect("create input directory");
        let floats = [1.5f32.to_le_bytes(), 2.5f32.to_le_bytes()].concat();
        let integers = [7i64.to_le_bytes(), 9i64.to_le_bytes()].concat();
        fs::write(root.join("inputs/features.bin"), &floats).expect("write float input");
        fs::write(root.join("inputs/indices.bin"), &integers).expect("write integer input");
        let digest = |bytes: &[u8]| format!("{:x}", sha2::Sha256::digest(bytes));
        let manifest = DatasetManifest {
            schema_version: 2,
            dataset_id: "multi-demo".into(),
            split: "validation".into(),
            preprocessing_id: "raw-v2".into(),
            samples: vec![DatasetSample {
                id: "row-0".into(),
                label: 1,
                input_path: "inputs/features.bin".into(),
                input_sha256: digest(&floats),
                inputs: Some(BTreeMap::from([
                    (
                        "features".into(),
                        DatasetInput {
                            path: "inputs/features.bin".into(),
                            sha256: digest(&floats),
                            element_type: crate::input_contract::ModelTensorElementType::Float32,
                            shape: vec![2],
                        },
                    ),
                    (
                        "indices".into(),
                        DatasetInput {
                            path: "inputs/indices.bin".into(),
                            sha256: digest(&integers),
                            element_type: crate::input_contract::ModelTensorElementType::Int64,
                            shape: vec![2],
                        },
                    ),
                ])),
            }],
            stream: None,
        };
        let mapped = manifest
            .verify_typed_inputs(&root)
            .expect("verified named inputs");
        assert_eq!(
            mapped[0].keys().map(String::as_str).collect::<Vec<_>>(),
            ["features", "indices"]
        );
        assert_eq!(
            mapped[0]["indices"],
            root.join("inputs/indices.bin").canonicalize().unwrap()
        );

        // Legacy manifests remain strict; optional typed fields do not alter their decoding.
        let bytes = serde_json::to_vec(&serde_json::json!({"schema_version":1,"dataset_id":"old","split":"test","preprocessing_id":"p","samples":[{"id":"a","label":0,"input_path":"a.bin","input_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]})).unwrap();
        let decoded: DatasetManifest = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(decoded.schema_version, 1);
        assert!(decoded.samples[0].inputs.is_none());
        fs::remove_dir_all(root).expect("remove fixture");
    }

    #[test]
    fn manifest_hash_is_stable_for_identical_content() {
        let original = manifest("validation", vec![sample("sample-a", 1)]);
        let same = manifest("validation", vec![sample("sample-a", 1)]);
        assert_eq!(
            original.sha256().expect("hash"),
            same.sha256().expect("hash")
        );
    }
}
