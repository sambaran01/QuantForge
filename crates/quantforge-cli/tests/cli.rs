#[cfg(windows)]
use std::path::PathBuf;
use std::process::Command;

#[test]
fn version_flag_prints_product_and_version() {
    let output = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .arg("--version")
        .output()
        .expect("CLI binary should launch");

    assert!(output.status.success());
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).trim(),
        "quantforge 0.1.0"
    );
    assert!(output.stderr.is_empty());
}

#[test]
fn recover_requires_an_existing_experiment_journal() {
    let output_directory = std::env::temp_dir().join(format!(
        "quantforge-recovery-missing-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock follows Unix epoch")
            .as_nanos()
    ));
    let output = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["recover", "--output"])
        .arg(output_directory)
        .output()
        .expect("CLI binary should launch");

    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("experiment journal does not exist"));
}

#[test]
fn optimize_validates_config_without_claiming_to_run_optimization() {
    let output = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args([
            "optimize",
            "--model",
            "model.onnx",
            "--calibration",
            "calibration.json",
            "--validation",
            "validation.json",
            "--preprocess",
            "preprocess.json",
            "--metric",
            "top1-accuracy",
            "--output",
            "run",
        ])
        .output()
        .expect("CLI binary should launch");

    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr)
        .contains("optimization execution is not implemented yet"));
}

#[test]
fn optimize_reports_ambiguous_size_units_as_invalid_config() {
    let output = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args([
            "optimize",
            "--model",
            "model.onnx",
            "--calibration",
            "calibration.json",
            "--validation",
            "validation.json",
            "--preprocess",
            "preprocess.json",
            "--metric",
            "top1-accuracy",
            "--output",
            "run",
            "--max-size",
            "256MB",
        ])
        .output()
        .expect("CLI binary should launch");

    assert_eq!(output.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("decimal MB and KB units are unsupported")
    );
}

#[test]
fn quantize_rejects_methods_that_are_not_implemented() {
    let output = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args([
            "quantize",
            "static",
            "--model",
            "model.onnx",
            "--output",
            "run",
        ])
        .output()
        .expect("CLI binary should launch");

    assert_eq!(output.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("requires the supported method 'dynamic'")
    );
}

#[test]
fn quantize_rejects_duplicate_operator_options_before_creating_output() {
    let output_directory = std::env::temp_dir().join(format!(
        "quantforge-invalid-quantize-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock follows Unix epoch")
            .as_nanos()
    ));
    let output = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["quantize", "dynamic", "--model", "model.onnx", "--output"])
        .arg(&output_directory)
        .args(["--op-type", "MatMul", "--op-type", "MatMul"])
        .output()
        .expect("CLI binary should launch");

    assert_eq!(output.status.code(), Some(2));
    assert!(!output_directory.exists());
}

#[cfg(windows)]
#[test]
fn inspect_command_runs_the_native_onnx_worker() {
    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model = repository
        .join("native/benchmark-worker/tests/fixtures/identity.onnx")
        .canonicalize()
        .expect("generated ONNX fixture is available");
    let worker = repository
        .join("build/native/benchmark-worker/Release/quantforge-benchmark-worker.exe")
        .canonicalize()
        .expect("native worker is built before Windows CLI integration tests");
    let output = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["inspect", "--model"])
        .arg(model)
        .args(["--worker"])
        .arg(worker)
        .arg("--json")
        .output()
        .expect("CLI binary should launch");

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let response: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("CLI emits a JSON protocol response");
    assert_eq!(response["status"], "ok");
    assert_eq!(response["result"]["runtime_version"], "1.30.0");
    assert_eq!(response["result"]["inputs"][0]["name"], "x");
    assert_eq!(response["result"]["outputs"][0]["name"], "y");
}
