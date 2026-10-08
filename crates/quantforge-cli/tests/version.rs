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
