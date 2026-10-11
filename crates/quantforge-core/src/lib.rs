//! Shared domain types and orchestration interfaces for QuantForge.

use std::io;
use std::path::{Component, Path, PathBuf};

pub mod artifacts;
pub mod dataset;
pub mod evaluation;
pub mod hardware;
pub mod input_contract;
pub mod onnx_artifact;
pub mod process_memory;
pub mod protocol;
pub mod quantization;
pub mod store;
pub mod tensor_dataset;
pub mod typed_inference;
pub mod worker;

/// Product version from the Cargo package metadata.
pub const fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Resolves an existing relative path and rejects paths that escape `authorized_root`.
///
/// Canonicalization also detects symlinks that lead outside the authorized root.
/// The returned path is canonical, so callers should use it for subsequent access.
pub fn resolve_existing_under(authorized_root: &Path, relative_path: &Path) -> io::Result<PathBuf> {
    if relative_path.as_os_str().is_empty()
        || relative_path
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "path must be a non-empty relative path without traversal components",
        ));
    }

    let canonical_root = authorized_root.canonicalize()?;
    let canonical_path = canonical_root.join(relative_path).canonicalize()?;
    if !canonical_path.starts_with(&canonical_root) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "resolved path is outside the authorized root",
        ));
    }

    Ok(canonical_path)
}

#[cfg(test)]
mod tests {
    use super::{resolve_existing_under, version};
    use std::io;
    use std::path::{Path, PathBuf};

    #[test]
    fn exposes_package_version() {
        assert_eq!(version(), "0.1.0");
    }

    #[test]
    fn resolves_existing_child_path() -> io::Result<()> {
        let root = temporary_directory("child")?;
        let file = root.join("model.onnx");
        std::fs::write(&file, b"fixture")?;

        let resolved = resolve_existing_under(&root, Path::new("model.onnx"))?;
        assert_eq!(resolved, file.canonicalize()?);
        std::fs::remove_dir_all(root)
    }

    #[test]
    fn rejects_absolute_and_traversal_paths() -> io::Result<()> {
        let root = temporary_directory("reject")?;
        let traversal = resolve_existing_under(&root, Path::new("../outside.onnx"));
        let absolute = resolve_existing_under(&root, &root);

        assert_eq!(traversal.unwrap_err().kind(), io::ErrorKind::InvalidInput);
        assert_eq!(absolute.unwrap_err().kind(), io::ErrorKind::InvalidInput);
        std::fs::remove_dir_all(root)
    }

    fn temporary_directory(label: &str) -> io::Result<PathBuf> {
        let unique = format!(
            "quantforge-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let directory = std::env::temp_dir().join(unique);
        std::fs::create_dir(&directory)?;
        Ok(directory)
    }
}
