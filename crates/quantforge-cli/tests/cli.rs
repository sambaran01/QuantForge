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
