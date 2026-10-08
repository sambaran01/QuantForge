//! Bounded, content-addressed storage for immutable model and result artifacts.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_ARTIFACT_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const BUFFER_BYTES: usize = 64 * 1024;
static TEMPORARY_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Immutable object metadata. `relative_path` is derived from the content digest.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactRecord {
    pub sha256: String,
    pub byte_size: u64,
    pub relative_path: String,
}

/// Content-addressed object store rooted at a user-selected local directory.
pub struct ArtifactStore {
    root: PathBuf,
}

impl ArtifactStore {
    /// Creates or opens a store directory and retains its canonical root path.
    pub fn open(root: &Path) -> Result<Self, ArtifactError> {
        fs::create_dir_all(root).map_err(ArtifactError::Io)?;
        let root = root.canonicalize().map_err(ArtifactError::Io)?;
        if !root.is_dir() {
            return Err(ArtifactError::InvalidStoreRoot);
        }
        Ok(Self { root })
    }

    /// Streams a regular file into an atomic temporary object, then moves it under its digest.
    pub fn ingest(&self, source: &Path) -> Result<ArtifactRecord, ArtifactError> {
        let mut input = File::open(source).map_err(ArtifactError::Io)?;
        let metadata_before = input.metadata().map_err(ArtifactError::Io)?;
        if !metadata_before.is_file() {
            return Err(ArtifactError::InvalidSource);
        }
        if metadata_before.len() > MAX_ARTIFACT_BYTES {
            return Err(ArtifactError::TooLarge(metadata_before.len()));
        }
        let temporary_path = self.root.join(format!(
            ".incoming-{}-{}-{}.tmp",
            std::process::id(),
            timestamp()?,
            TEMPORARY_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        let mut temporary = TemporaryObject::create(temporary_path.clone())?;
        let output = temporary
            .file
            .as_mut()
            .ok_or(ArtifactError::TemporaryFileClosed)?;
        let (sha256, byte_size) = copy_and_hash(&mut input, output).map_err(ArtifactError::Io)?;
        if byte_size > MAX_ARTIFACT_BYTES {
            return Err(ArtifactError::TooLarge(byte_size));
        }
        let metadata_after = input.metadata().map_err(ArtifactError::Io)?;
        if metadata_before.len() != metadata_after.len()
            || metadata_before.modified().ok() != metadata_after.modified().ok()
        {
            return Err(ArtifactError::SourceChanged);
        }
        let output = temporary
            .file
            .as_mut()
            .ok_or(ArtifactError::TemporaryFileClosed)?;
        output.flush().map_err(ArtifactError::Io)?;
        output.sync_all().map_err(ArtifactError::Io)?;
        drop(temporary.file.take());

        let relative_path = object_path(&sha256);
        let destination = self.root.join(&relative_path);
        let parent = destination.parent().ok_or(ArtifactError::InvalidDigest)?;
        fs::create_dir_all(parent).map_err(ArtifactError::Io)?;
        let canonical_parent = parent.canonicalize().map_err(ArtifactError::Io)?;
        if !canonical_parent.starts_with(&self.root) {
            return Err(ArtifactError::StorePathEscaped);
        }
        match fs::rename(&temporary_path, &destination) {
            Ok(()) => temporary.disarm(),
            Err(error) if destination.exists() => {
                self.verify(&sha256, byte_size)?;
                if !error.kind().eq(&io::ErrorKind::AlreadyExists)
                    && !error.kind().eq(&io::ErrorKind::PermissionDenied)
                {
                    return Err(ArtifactError::Io(error));
                }
            }
            Err(error) => return Err(ArtifactError::Io(error)),
        }
        Ok(ArtifactRecord {
            sha256,
            byte_size,
            relative_path: relative_path.to_string_lossy().replace('\\', "/"),
        })
    }

    /// Verifies object type, containment, byte count, and SHA-256 before use.
    pub fn verify(&self, sha256: &str, expected_size: u64) -> Result<PathBuf, ArtifactError> {
        if !is_sha256(sha256) {
            return Err(ArtifactError::InvalidDigest);
        }
        if expected_size > MAX_ARTIFACT_BYTES {
            return Err(ArtifactError::TooLarge(expected_size));
        }
        let relative = object_path(sha256);
        let path = self.root.join(relative);
        let canonical = path.canonicalize().map_err(ArtifactError::Io)?;
        if !canonical.starts_with(&self.root) {
            return Err(ArtifactError::StorePathEscaped);
        }
        let metadata = fs::metadata(&canonical).map_err(ArtifactError::Io)?;
        if !metadata.is_file() {
            return Err(ArtifactError::InvalidObject);
        }
        if metadata.len() != expected_size {
            return Err(ArtifactError::SizeMismatch {
                expected: expected_size,
                actual: metadata.len(),
            });
        }
        let mut file = File::open(&canonical).map_err(ArtifactError::Io)?;
        let mut hasher = Sha256::new();
        io::copy(&mut file, &mut hasher).map_err(ArtifactError::Io)?;
        let actual = format!("{:x}", hasher.finalize());
        if actual != sha256 {
            return Err(ArtifactError::DigestMismatch);
        }
        Ok(canonical)
    }

    /// Verifies an artifact record against this store's digest-derived key.
    pub fn verify_record(&self, record: &ArtifactRecord) -> Result<PathBuf, ArtifactError> {
        if !is_sha256(&record.sha256) {
            return Err(ArtifactError::InvalidDigest);
        }
        let expected_path = object_path(&record.sha256)
            .to_string_lossy()
            .replace('\\', "/");
        if record.relative_path != expected_path {
            return Err(ArtifactError::InvalidRecordPath);
        }
        self.verify(&record.sha256, record.byte_size)
    }

    /// Removes one unreferenced object at its digest-derived path.
    pub(crate) fn remove_record(&self, record: &ArtifactRecord) -> Result<bool, ArtifactError> {
        if !is_sha256(&record.sha256)
            || record.relative_path
                != object_path(&record.sha256)
                    .to_string_lossy()
                    .replace('\\', "/")
        {
            return Err(ArtifactError::InvalidRecordPath);
        }
        let path = self.root.join(object_path(&record.sha256));
        let parent = path.parent().ok_or(ArtifactError::InvalidRecordPath)?;
        let canonical_parent = match parent.canonicalize() {
            Ok(path) => path,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(ArtifactError::Io(error)),
        };
        if !canonical_parent.starts_with(&self.root) {
            return Err(ArtifactError::StorePathEscaped);
        }
        match fs::symlink_metadata(&path) {
            Ok(metadata) if metadata.file_type().is_file() => {
                fs::remove_file(path).map_err(ArtifactError::Io)?;
                Ok(true)
            }
            Ok(_) => Err(ArtifactError::InvalidObject),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(error) => Err(ArtifactError::Io(error)),
        }
    }

    /// Returns the canonical root path for database configuration and diagnostics.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Removes digest-named object files absent from the supplied live index when they
    /// are older than `minimum_age`. The age grace period prevents racing a recent ingest
    /// before its database attachment has committed.
    pub fn sweep_unindexed(
        &self,
        indexed_digests: &HashSet<String>,
        minimum_age: std::time::Duration,
    ) -> Result<usize, ArtifactError> {
        let mut removed = 0;
        for prefix_entry in fs::read_dir(&self.root).map_err(ArtifactError::Io)? {
            let prefix_entry = prefix_entry.map_err(ArtifactError::Io)?;
            let prefix_name = prefix_entry.file_name();
            let Some(prefix) = prefix_name.to_str() else {
                continue;
            };
            if prefix.len() != 2
                || !prefix
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
            {
                continue;
            }
            let prefix_path = prefix_entry.path();
            let prefix_metadata = fs::symlink_metadata(&prefix_path).map_err(ArtifactError::Io)?;
            if !prefix_metadata.is_dir() || prefix_metadata.file_type().is_symlink() {
                continue;
            }
            for object_entry in fs::read_dir(&prefix_path).map_err(ArtifactError::Io)? {
                let object_entry = object_entry.map_err(ArtifactError::Io)?;
                let name = object_entry.file_name();
                let Some(digest) = name.to_str() else {
                    continue;
                };
                if !is_sha256(digest)
                    || !digest.starts_with(prefix)
                    || indexed_digests.contains(digest)
                {
                    continue;
                }
                let path = object_entry.path();
                let metadata = fs::symlink_metadata(&path).map_err(ArtifactError::Io)?;
                if !metadata.file_type().is_file()
                    || metadata
                        .modified()
                        .map_err(ArtifactError::Io)?
                        .elapsed()
                        .unwrap_or_default()
                        < minimum_age
                {
                    continue;
                }
                fs::remove_file(path).map_err(ArtifactError::Io)?;
                removed += 1;
            }
        }
        Ok(removed)
    }
}

/// Fingerprints a regular file without copying it into the artifact store.
/// The same per-file limit as artifact ingestion applies to bound work on untrusted paths.
pub fn fingerprint_file(path: &Path) -> Result<(String, u64), ArtifactError> {
    let mut input = File::open(path).map_err(ArtifactError::Io)?;
    let metadata = input.metadata().map_err(ArtifactError::Io)?;
    if !metadata.is_file() {
        return Err(ArtifactError::InvalidSource);
    }
    if metadata.len() > MAX_ARTIFACT_BYTES {
        return Err(ArtifactError::TooLarge(metadata.len()));
    }
    let (digest, size) = copy_and_hash(&mut input, &mut io::sink()).map_err(ArtifactError::Io)?;
    if size != metadata.len() {
        return Err(ArtifactError::SourceChanged);
    }
    Ok((digest, size))
}

fn object_path(digest: &str) -> PathBuf {
    PathBuf::from(&digest[..2]).join(digest)
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn copy_and_hash(input: &mut impl Read, output: &mut impl Write) -> io::Result<(String, u64)> {
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; BUFFER_BYTES];
    let mut total = 0_u64;
    loop {
        let count = input.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        total = total
            .checked_add(count as u64)
            .ok_or_else(|| io::Error::other("artifact size overflow"))?;
        if total > MAX_ARTIFACT_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "artifact exceeds the 16 GiB limit",
            ));
        }
        hasher.update(&buffer[..count]);
        output.write_all(&buffer[..count])?;
    }
    Ok((format!("{:x}", hasher.finalize()), total))
}

fn timestamp() -> Result<u128, ArtifactError> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .map_err(|_| ArtifactError::ClockBeforeEpoch)
}

struct TemporaryObject {
    path: PathBuf,
    file: Option<File>,
    armed: bool,
}

impl TemporaryObject {
    fn create(path: PathBuf) -> Result<Self, ArtifactError> {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(ArtifactError::Io)?;
        Ok(Self {
            path,
            file: Some(file),
            armed: true,
        })
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TemporaryObject {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

#[derive(Debug)]
pub enum ArtifactError {
    Io(io::Error),
    InvalidStoreRoot,
    InvalidSource,
    TooLarge(u64),
    SourceChanged,
    InvalidDigest,
    StorePathEscaped,
    InvalidObject,
    SizeMismatch { expected: u64, actual: u64 },
    DigestMismatch,
    InvalidRecordPath,
    TemporaryFileClosed,
    ClockBeforeEpoch,
}

impl std::fmt::Display for ArtifactError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "artifact store filesystem error: {error}"),
            Self::InvalidStoreRoot => f.write_str("artifact store root must be a directory"),
            Self::InvalidSource => f.write_str("artifact source must be a regular file"),
            Self::TooLarge(size) => write!(f, "artifact size {size} exceeds the 16 GiB limit"),
            Self::SourceChanged => {
                f.write_str("artifact source changed while it was being imported")
            }
            Self::InvalidDigest => f.write_str("artifact digest must be lowercase SHA-256 hex"),
            Self::StorePathEscaped => f.write_str("artifact object path escaped its store root"),
            Self::InvalidObject => f.write_str("artifact object is not a regular file"),
            Self::SizeMismatch { expected, actual } => write!(
                f,
                "artifact size mismatch: expected {expected} bytes, found {actual}"
            ),
            Self::DigestMismatch => f.write_str("artifact content does not match its SHA-256 path"),
            Self::InvalidRecordPath => {
                f.write_str("artifact record path does not match its SHA-256 key")
            }
            Self::TemporaryFileClosed => f.write_str("artifact temporary file is already closed"),
            Self::ClockBeforeEpoch => f.write_str("system clock is before the Unix epoch"),
        }
    }
}

impl std::error::Error for ArtifactError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{fingerprint_file, ArtifactError, ArtifactStore};
    use sha2::{Digest, Sha256};
    use std::fs;
    use std::path::PathBuf;

    fn temp_root(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "quantforge-artifact-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ))
    }

    #[test]
    fn imports_streams_deduplicates_and_verifies_content() {
        let root = temp_root("store");
        let source = temp_root("source");
        fs::write(&source, b"quantforge-artifact").expect("write fixture");
        let store = ArtifactStore::open(&root).expect("open store");
        let first = store.ingest(&source).expect("ingest");
        let second = store.ingest(&source).expect("deduplicate");
        assert_eq!(first, second);
        assert_eq!(first.byte_size, 19);
        let verified = store.verify_record(&first).expect("verify");
        assert_eq!(
            fs::read(verified).expect("read verified object"),
            b"quantforge-artifact"
        );
        fs::remove_dir_all(root).expect("remove store");
        fs::remove_file(source).expect("remove source");
    }

    #[test]
    fn fingerprints_without_importing_content() {
        let root = temp_root("fingerprint-only");
        fs::create_dir_all(&root).expect("create test root");
        let source = root.join("validation.csv");
        fs::write(&source, b"held-out inputs").expect("write source");
        let (digest, size) = fingerprint_file(&source).expect("fingerprint source");
        assert_eq!(digest, format!("{:x}", Sha256::digest(b"held-out inputs")));
        assert_eq!(size, 15);
        assert_eq!(fs::read(&source).expect("read source"), b"held-out inputs");
        fs::remove_dir_all(root).expect("remove test root");
    }

    #[test]
    fn detects_corrupted_objects_and_forged_relative_paths() {
        let root = temp_root("corrupt");
        let source = temp_root("corrupt-source");
        fs::write(&source, b"integrity").expect("write fixture");
        let store = ArtifactStore::open(&root).expect("open store");
        let mut record = store.ingest(&source).expect("ingest");
        record.relative_path = "../../outside".to_owned();
        assert!(matches!(
            store.verify_record(&record),
            Err(ArtifactError::InvalidRecordPath)
        ));
        record.relative_path = format!("{}/{}", &record.sha256[..2], record.sha256);
        fs::write(store.root().join(&record.relative_path), b"corrupt!!").expect("corrupt fixture");
        assert!(matches!(
            store.verify_record(&record),
            Err(ArtifactError::DigestMismatch)
        ));
        record.sha256 = "bad".to_owned();
        assert!(matches!(
            store.verify_record(&record),
            Err(ArtifactError::InvalidDigest)
        ));
        fs::remove_dir_all(root).expect("remove store");
        fs::remove_file(source).expect("remove source");
    }

    #[test]
    fn sweeps_only_unindexed_digest_objects() {
        use std::collections::HashSet;
        use std::time::Duration;

        let root = temp_root("orphan-sweep");
        let source = temp_root("orphan-sweep-source");
        fs::write(&source, b"live object").expect("write live source");
        let store = ArtifactStore::open(&root).expect("open store");
        let live = store.ingest(&source).expect("ingest live object");
        let orphan_bytes = b"interrupted after index commit";
        let orphan_digest = format!("{:x}", Sha256::digest(orphan_bytes));
        let orphan_path = store.root().join(&orphan_digest[..2]).join(&orphan_digest);
        fs::create_dir_all(orphan_path.parent().expect("digest parent")).expect("create prefix");
        fs::write(&orphan_path, orphan_bytes).expect("write orphan");
        let malformed = store.root().join(&orphan_digest[..2]).join("not-a-digest");
        fs::write(&malformed, b"preserve").expect("write unrelated file");
        let incoming = store.root().join(".incoming-stale.tmp");
        fs::write(&incoming, b"preserve").expect("write temp file");

        let removed = store
            .sweep_unindexed(&HashSet::from([live.sha256.clone()]), Duration::ZERO)
            .expect("sweep orphans");
        assert_eq!(removed, 1);
        assert!(store.verify_record(&live).is_ok());
        assert!(!orphan_path.exists());
        assert!(malformed.exists());
        assert!(incoming.exists());
        fs::remove_dir_all(root).expect("remove store");
        fs::remove_file(source).expect("remove source");
    }
}
