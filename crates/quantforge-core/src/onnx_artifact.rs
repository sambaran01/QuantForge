//! Bounded ONNX protobuf metadata scan and safe external-tensor footprint accounting.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

const MAX_MODEL_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const MAX_EXTERNAL_REFERENCES: usize = 100_000;
const MAX_PROTO_DEPTH: usize = 64;
const MAX_METADATA_STRING_BYTES: u64 = 64 * 1024;

/// Size evidence for an ONNX model and all required external tensor files.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OnnxArtifactFootprint {
    pub model_path: PathBuf,
    pub model_bytes: u64,
    pub external_data_files: Vec<ExternalDataFile>,
    pub total_bytes: u64,
    pub method: &'static str,
}

/// One unique external tensor data file referenced by the ONNX graph.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalDataFile {
    /// Canonical local path for internal resolution; reports should use `location`.
    #[serde(skip)]
    pub path: PathBuf,
    /// Safe model-relative ONNX external-data location.
    pub location: String,
    pub bytes: u64,
    pub sha256: String,
    pub reference_count: usize,
}

#[derive(Debug)]
struct ExternalReference {
    location: String,
    offset: u64,
    length: Option<u64>,
}

#[derive(Clone, Copy)]
enum MessageKind {
    Model,
    Graph,
    Node,
    Attribute,
    SparseTensor,
    Tensor,
    ExternalEntry,
    TrainingInfo,
    Function,
}

/// Scans ONNX protobuf structure without loading raw tensor payloads into memory.
/// External locations must resolve to regular files beneath the model directory.
pub fn inspect_onnx_artifact(
    model_path: &Path,
) -> Result<OnnxArtifactFootprint, OnnxArtifactError> {
    let model_path = model_path.canonicalize().map_err(OnnxArtifactError::Io)?;
    let metadata = fs::metadata(&model_path).map_err(OnnxArtifactError::Io)?;
    if !metadata.is_file() || metadata.len() == 0 || metadata.len() > MAX_MODEL_BYTES {
        return Err(OnnxArtifactError::InvalidModelSize);
    }
    let mut file = File::open(&model_path).map_err(OnnxArtifactError::Io)?;
    let mut references = Vec::new();
    scan_message(
        &mut file,
        metadata.len(),
        MessageKind::Model,
        &mut references,
        0,
    )?;
    if file.stream_position().map_err(OnnxArtifactError::Io)? != metadata.len() {
        return Err(OnnxArtifactError::MalformedProtobuf);
    }
    let authorized_root = model_path
        .parent()
        .ok_or(OnnxArtifactError::InvalidModelPath)?;
    let mut unique = BTreeMap::<PathBuf, ExternalDataFile>::new();
    for reference in references {
        let relative = Path::new(&reference.location);
        if reference.location.is_empty()
            || reference.location.contains('\\')
            || reference.location.contains(':')
            || reference.location.chars().any(char::is_control)
            || relative
                .components()
                .any(|part| !matches!(part, Component::Normal(_)))
        {
            return Err(OnnxArtifactError::UnsafeExternalLocation(
                reference.location,
            ));
        }
        let path = crate::resolve_existing_under(authorized_root, relative).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                OnnxArtifactError::MissingExternalData(reference.location.clone())
            } else {
                OnnxArtifactError::UnsafeExternalLocation(reference.location.clone())
            }
        })?;
        let external_metadata = fs::metadata(&path).map_err(OnnxArtifactError::Io)?;
        if !external_metadata.is_file() {
            return Err(OnnxArtifactError::ExternalDataNotRegularFile(
                reference.location,
            ));
        }
        let file_bytes = external_metadata.len();
        if file_bytes > MAX_MODEL_BYTES {
            return Err(OnnxArtifactError::ExternalDataTooLarge(reference.location));
        }
        let (digest, verified_bytes) =
            crate::artifacts::fingerprint_file(&path).map_err(OnnxArtifactError::Artifact)?;
        if verified_bytes != file_bytes {
            return Err(OnnxArtifactError::ExternalDataChanged);
        }
        let end = reference
            .offset
            .checked_add(
                reference
                    .length
                    .unwrap_or(file_bytes.saturating_sub(reference.offset)),
            )
            .ok_or_else(|| OnnxArtifactError::InvalidExternalRange(reference.location.clone()))?;
        if reference.offset > file_bytes || end > file_bytes {
            return Err(OnnxArtifactError::InvalidExternalRange(reference.location));
        }
        let record = unique
            .entry(path.clone())
            .or_insert_with(|| ExternalDataFile {
                path,
                location: reference.location.clone(),
                bytes: file_bytes,
                sha256: digest,
                reference_count: 0,
            });
        if record.bytes != file_bytes {
            return Err(OnnxArtifactError::ExternalDataChanged);
        }
        record.reference_count = record
            .reference_count
            .checked_add(1)
            .ok_or(OnnxArtifactError::TooManyReferences)?;
    }
    let model_bytes = metadata.len();
    let external_data_files: Vec<_> = unique.into_values().collect();
    let total_bytes = external_data_files
        .iter()
        .try_fold(model_bytes, |total, data| total.checked_add(data.bytes))
        .ok_or(OnnxArtifactError::ArtifactSizeOverflow)?;
    if total_bytes > MAX_MODEL_BYTES {
        return Err(OnnxArtifactError::ArtifactSizeLimit);
    }
    Ok(OnnxArtifactFootprint {
        model_path,
        model_bytes,
        external_data_files,
        total_bytes,
        method: "onnx-protobuf-external-data-files-v1",
    })
}

fn scan_message(
    reader: &mut (impl Read + Seek),
    message_length: u64,
    kind: MessageKind,
    references: &mut Vec<ExternalReference>,
    depth: usize,
) -> Result<(), OnnxArtifactError> {
    if depth > MAX_PROTO_DEPTH {
        return Err(OnnxArtifactError::NestingLimit);
    }
    let start = reader.stream_position().map_err(OnnxArtifactError::Io)?;
    let end = start
        .checked_add(message_length)
        .ok_or(OnnxArtifactError::MalformedProtobuf)?;
    let mut external_entries = BTreeMap::<String, String>::new();
    let mut external_tensor_seen = false;
    let mut data_location_external = false;
    let mut model_graph_seen = false;
    let mut fields_scanned = 0_u64;
    while reader.stream_position().map_err(OnnxArtifactError::Io)? < end {
        fields_scanned += 1;
        if fields_scanned > 10_000_000 {
            return Err(OnnxArtifactError::FieldLimit);
        }
        let key = read_varint(reader, end)?;
        let raw_field_number = key >> 3;
        if raw_field_number > 536_870_911 {
            return Err(OnnxArtifactError::MalformedProtobuf);
        }
        let field_number = raw_field_number as u32;
        let wire_type = (key & 7) as u8;
        if field_number == 0 {
            return Err(OnnxArtifactError::MalformedProtobuf);
        }
        let nested_kind = nested_message_kind(kind, field_number);
        match wire_type {
            0 => {
                let value = read_varint(reader, end)?;
                if matches!(kind, MessageKind::Model) && field_number == 7 {
                    return Err(OnnxArtifactError::MalformedProtobuf);
                }
                if matches!(kind, MessageKind::Tensor) && field_number == 14 {
                    data_location_external = value == 1;
                }
            }
            1 => skip_within(reader, 8, end)?,
            2 => {
                let length = read_varint(reader, end)?;
                let body_start = reader.stream_position().map_err(OnnxArtifactError::Io)?;
                let body_end = body_start
                    .checked_add(length)
                    .ok_or(OnnxArtifactError::MalformedProtobuf)?;
                if body_end > end {
                    return Err(OnnxArtifactError::MalformedProtobuf);
                }
                if let Some(child_kind) = nested_kind {
                    if matches!(kind, MessageKind::Model) && field_number == 7 {
                        model_graph_seen = true;
                    }
                    if matches!(kind, MessageKind::Tensor) && field_number == 13 {
                        external_tensor_seen = true;
                    }
                    if matches!(child_kind, MessageKind::ExternalEntry) {
                        if length > MAX_METADATA_STRING_BYTES {
                            return Err(OnnxArtifactError::MetadataLimit);
                        }
                        let (key, value) = scan_external_entry(reader, length)?;
                        if external_entries.insert(key, value).is_some() {
                            return Err(OnnxArtifactError::MalformedExternalData);
                        }
                    } else {
                        scan_message(reader, length, child_kind, references, depth + 1)?;
                    }
                }
                let position = reader.stream_position().map_err(OnnxArtifactError::Io)?;
                if position > body_end {
                    return Err(OnnxArtifactError::MalformedProtobuf);
                }
                if position < body_end {
                    reader
                        .seek(SeekFrom::Start(body_end))
                        .map_err(OnnxArtifactError::Io)?;
                }
            }
            5 => skip_within(reader, 4, end)?,
            _ => return Err(OnnxArtifactError::MalformedProtobuf),
        }
    }
    if reader.stream_position().map_err(OnnxArtifactError::Io)? != end {
        return Err(OnnxArtifactError::MalformedProtobuf);
    }
    if matches!(kind, MessageKind::Model) && !model_graph_seen {
        return Err(OnnxArtifactError::MalformedProtobuf);
    }
    if matches!(kind, MessageKind::Tensor) && external_tensor_seen {
        if !data_location_external {
            return Err(OnnxArtifactError::MalformedExternalData);
        }
        let location = external_entries
            .remove("location")
            .filter(|value| !value.is_empty())
            .ok_or(OnnxArtifactError::MalformedExternalData)?;
        let offset = external_entries
            .remove("offset")
            .map_or(Ok(0), |value| parse_external_integer(&value))?;
        let length = external_entries
            .remove("length")
            .map(|value| parse_external_integer(&value))
            .transpose()?;
        references.push(ExternalReference {
            location,
            offset,
            length,
        });
        if references.len() > MAX_EXTERNAL_REFERENCES {
            return Err(OnnxArtifactError::TooManyReferences);
        }
    }
    Ok(())
}

fn nested_message_kind(kind: MessageKind, field: u32) -> Option<MessageKind> {
    use MessageKind::*;
    match kind {
        Model => match field {
            7 => Some(Graph),
            20 => Some(TrainingInfo),
            25 => Some(Function),
            _ => None,
        },
        TrainingInfo => match field {
            1 | 2 => Some(Graph),
            _ => None,
        },
        Graph => match field {
            1 => Some(Node),
            5 => Some(Tensor),
            15 => Some(SparseTensor),
            _ => None,
        },
        Node => (field == 5).then_some(Attribute),
        Attribute => match field {
            5 | 10 => Some(Tensor),
            6 | 11 => Some(Graph),
            22 | 23 => Some(SparseTensor),
            _ => None,
        },
        SparseTensor => (field == 1 || field == 2).then_some(Tensor),
        Tensor => (field == 13).then_some(ExternalEntry),
        Function => (field == 7).then_some(Node),
        ExternalEntry => None,
    }
}

fn scan_external_entry(
    reader: &mut (impl Read + Seek),
    length: u64,
) -> Result<(String, String), OnnxArtifactError> {
    let start = reader.stream_position().map_err(OnnxArtifactError::Io)?;
    let end = start
        .checked_add(length)
        .ok_or(OnnxArtifactError::MalformedProtobuf)?;
    let mut key = String::new();
    let mut value = String::new();
    while reader.stream_position().map_err(OnnxArtifactError::Io)? < end {
        let tag = read_varint(reader, end)?;
        let field = (tag >> 3) as u32;
        let wire = (tag & 7) as u8;
        if wire == 2 && (field == 1 || field == 2) {
            let size = read_varint(reader, end)?;
            if size > MAX_METADATA_STRING_BYTES {
                return Err(OnnxArtifactError::MetadataLimit);
            }
            let bytes = read_bounded(reader, size, end)?;
            let text =
                String::from_utf8(bytes).map_err(|_| OnnxArtifactError::MalformedExternalData)?;
            if field == 1 {
                key = text;
            } else {
                value = text;
            }
        } else {
            skip_field(reader, wire, end)?;
        }
    }
    if key.is_empty() {
        return Err(OnnxArtifactError::MalformedExternalData);
    }
    Ok((key, value))
}

fn read_bounded(
    reader: &mut (impl Read + Seek),
    length: u64,
    end: u64,
) -> Result<Vec<u8>, OnnxArtifactError> {
    if length > end.saturating_sub(reader.stream_position().map_err(OnnxArtifactError::Io)?) {
        return Err(OnnxArtifactError::MalformedProtobuf);
    }
    let size = usize::try_from(length).map_err(|_| OnnxArtifactError::MetadataLimit)?;
    let mut bytes = vec![0; size];
    reader
        .read_exact(&mut bytes)
        .map_err(OnnxArtifactError::Io)?;
    Ok(bytes)
}

fn read_varint(reader: &mut (impl Read + Seek), end: u64) -> Result<u64, OnnxArtifactError> {
    let mut result = 0_u64;
    for shift in (0..70).step_by(7) {
        if reader.stream_position().map_err(OnnxArtifactError::Io)? >= end {
            return Err(OnnxArtifactError::MalformedProtobuf);
        }
        let mut byte = [0_u8; 1];
        reader
            .read_exact(&mut byte)
            .map_err(OnnxArtifactError::Io)?;
        if shift == 63 && byte[0] > 1 {
            return Err(OnnxArtifactError::MalformedProtobuf);
        }
        result |= u64::from(byte[0] & 0x7f)
            .checked_shl(shift)
            .ok_or(OnnxArtifactError::MalformedProtobuf)?;
        if byte[0] & 0x80 == 0 {
            return Ok(result);
        }
    }
    Err(OnnxArtifactError::MalformedProtobuf)
}

fn skip_within(
    reader: &mut (impl Read + Seek),
    count: u64,
    end: u64,
) -> Result<(), OnnxArtifactError> {
    let position = reader.stream_position().map_err(OnnxArtifactError::Io)?;
    let target = position
        .checked_add(count)
        .ok_or(OnnxArtifactError::MalformedProtobuf)?;
    if target > end {
        return Err(OnnxArtifactError::MalformedProtobuf);
    }
    reader
        .seek(SeekFrom::Start(target))
        .map_err(OnnxArtifactError::Io)?;
    Ok(())
}

fn skip_field(
    reader: &mut (impl Read + Seek),
    wire: u8,
    end: u64,
) -> Result<(), OnnxArtifactError> {
    match wire {
        0 => {
            read_varint(reader, end)?;
            Ok(())
        }
        1 => skip_within(reader, 8, end),
        2 => {
            let length = read_varint(reader, end)?;
            skip_within(reader, length, end)
        }
        5 => skip_within(reader, 4, end),
        _ => Err(OnnxArtifactError::MalformedProtobuf),
    }
}

fn parse_external_integer(value: &str) -> Result<u64, OnnxArtifactError> {
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(OnnxArtifactError::MalformedExternalData);
    }
    value
        .parse()
        .map_err(|_| OnnxArtifactError::MalformedExternalData)
}

/// Errors distinguish malformed metadata, unsafe/missing data, and invalid byte ranges.
#[derive(Debug)]
pub enum OnnxArtifactError {
    Io(io::Error),
    InvalidModelPath,
    InvalidModelSize,
    MalformedProtobuf,
    MalformedExternalData,
    UnsafeExternalLocation(String),
    MissingExternalData(String),
    ExternalDataNotRegularFile(String),
    InvalidExternalRange(String),
    ExternalDataChanged,
    Artifact(crate::artifacts::ArtifactError),
    ArtifactSizeOverflow,
    NestingLimit,
    FieldLimit,
    MetadataLimit,
    TooManyReferences,
    ExternalDataTooLarge(String),
    ArtifactSizeLimit,
}

impl std::fmt::Display for OnnxArtifactError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "ONNX artifact I/O error: {error}"),
            Self::Artifact(error) => write!(f, "could not hash ONNX external data: {error}"),
            Self::InvalidModelPath => f.write_str("ONNX model path has no parent directory"),
            Self::InvalidModelSize => {
                f.write_str("ONNX model must be a regular file between 1 byte and 16 GiB")
            }
            Self::MalformedProtobuf => {
                f.write_str("ONNX protobuf metadata is malformed or truncated")
            }
            Self::MalformedExternalData => {
                f.write_str("ONNX external tensor metadata is malformed")
            }
            Self::UnsafeExternalLocation(path) => write!(
                f,
                "ONNX external tensor location is unsafe or escapes the model directory: {path}"
            ),
            Self::MissingExternalData(path) => {
                write!(f, "ONNX external tensor data file is missing: {path}")
            }
            Self::ExternalDataNotRegularFile(path) => {
                write!(f, "ONNX external tensor data is not a regular file: {path}")
            }
            Self::InvalidExternalRange(path) => write!(
                f,
                "ONNX external tensor byte range is outside its file: {path}"
            ),
            Self::ExternalDataChanged => {
                f.write_str("ONNX external data changed while its footprint was inspected")
            }
            Self::ArtifactSizeOverflow => {
                f.write_str("ONNX artifact footprint exceeds the supported byte range")
            }
            Self::NestingLimit => f.write_str("ONNX protobuf nesting exceeds the safety limit"),
            Self::FieldLimit => f.write_str("ONNX protobuf field count exceeds the safety limit"),
            Self::MetadataLimit => f.write_str("ONNX metadata string exceeds the safety limit"),
            Self::TooManyReferences => {
                f.write_str("ONNX model contains too many external tensor references")
            }
            Self::ExternalDataTooLarge(path) => write!(
                f,
                "ONNX external data file exceeds the 16 GiB limit: {path}"
            ),
            Self::ArtifactSizeLimit => {
                f.write_str("ONNX artifact footprint exceeds the 16 GiB limit")
            }
        }
    }
}
impl std::error::Error for OnnxArtifactError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Artifact(error) => Some(error),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{inspect_onnx_artifact, OnnxArtifactError};
    use sha2::Digest;
    use std::io;
    use std::path::PathBuf;

    fn varint(mut value: u64) -> Vec<u8> {
        let mut bytes = Vec::new();
        while value >= 0x80 {
            bytes.push((value as u8) | 0x80);
            value >>= 7;
        }
        bytes.push(value as u8);
        bytes
    }
    fn field(number: u64, bytes: &[u8]) -> Vec<u8> {
        let mut result = varint((number << 3) | 2);
        result.extend(varint(bytes.len() as u64));
        result.extend(bytes);
        result
    }
    fn external_tensor(location: &str, offset: Option<u64>, length: Option<u64>) -> Vec<u8> {
        let entry = |key: &str, value: &str| {
            let mut bytes = field(1, key.as_bytes());
            bytes.extend(field(2, value.as_bytes()));
            bytes
        };
        let mut tensor = Vec::new();
        tensor.extend(field(13, &entry("location", location)));
        if let Some(value) = offset {
            tensor.extend(field(13, &entry("offset", &value.to_string())));
        }
        if let Some(value) = length {
            tensor.extend(field(13, &entry("length", &value.to_string())));
        }
        tensor.extend(varint(14 << 3));
        tensor.extend(varint(1));
        tensor
    }
    fn model_with_tensors(tensors: &[Vec<u8>]) -> Vec<u8> {
        let mut graph = Vec::new();
        for tensor in tensors {
            graph.extend(field(5, tensor));
        }
        field(7, &graph)
    }
    fn temporary_root() -> io::Result<PathBuf> {
        let root = std::env::temp_dir().join(format!(
            "quantforge-onnx-footprint-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root)?;
        Ok(root)
    }

    #[test]
    fn counts_each_referenced_external_file_once_and_checks_ranges() -> io::Result<()> {
        let root = temporary_root()?;
        let model_path = root.join("model.onnx");
        std::fs::write(root.join("weights.bin"), [1_u8; 16])?;
        let bytes = model_with_tensors(&[
            external_tensor("weights.bin", Some(0), Some(8)),
            external_tensor("weights.bin", Some(8), Some(8)),
        ]);
        std::fs::write(&model_path, &bytes)?;
        let footprint = inspect_onnx_artifact(&model_path).expect("valid external-data graph");
        assert_eq!(footprint.model_bytes, bytes.len() as u64);
        assert_eq!(footprint.total_bytes, bytes.len() as u64 + 16);
        assert_eq!(footprint.external_data_files.len(), 1);
        assert_eq!(footprint.external_data_files[0].reference_count, 2);
        assert_eq!(footprint.external_data_files[0].location, "weights.bin");
        assert_eq!(
            footprint.external_data_files[0].sha256,
            format!("{:x}", sha2::Sha256::digest([1_u8; 16]))
        );
        let exported = serde_json::to_value(&footprint.external_data_files)
            .expect("external data report serializes");
        assert!(
            exported[0].get("path").is_none(),
            "absolute local path is not exported"
        );
        std::fs::write(
            &model_path,
            model_with_tensors(&[external_tensor("weights.bin", Some(12), Some(8))]),
        )?;
        assert!(matches!(
            inspect_onnx_artifact(&model_path),
            Err(OnnxArtifactError::InvalidExternalRange(_))
        ));
        std::fs::remove_dir_all(root)
    }

    #[test]
    fn rejects_traversal_missing_external_data_and_malformed_protobuf() -> io::Result<()> {
        let root = temporary_root()?;
        let model_path = root.join("model.onnx");
        std::fs::write(
            &model_path,
            model_with_tensors(&[external_tensor("../escape.bin", None, None)]),
        )?;
        assert!(matches!(
            inspect_onnx_artifact(&model_path),
            Err(OnnxArtifactError::UnsafeExternalLocation(_))
        ));
        std::fs::write(
            &model_path,
            model_with_tensors(&[external_tensor("missing.bin", None, None)]),
        )?;
        assert!(matches!(
            inspect_onnx_artifact(&model_path),
            Err(OnnxArtifactError::MissingExternalData(_))
        ));
        std::fs::write(&model_path, [0x3a, 0xff])?;
        assert!(matches!(
            inspect_onnx_artifact(&model_path),
            Err(OnnxArtifactError::MalformedProtobuf)
        ));
        std::fs::remove_dir_all(root)
    }
}
