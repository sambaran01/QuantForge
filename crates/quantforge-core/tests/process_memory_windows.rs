#![cfg(windows)]

use quantforge_core::process_memory::ProcessTreeMonitor;
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

const FIXTURE_ENV: &str = "QUANTFORGE_MEMORY_TREE_FIXTURE";

#[test]
fn process_tree_fixture() {
    let mode = std::env::var(FIXTURE_ENV).unwrap_or_default();
    if mode.is_empty() {
        return;
    }
    let mut child = if mode == "parent" {
        Some(
            Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "process_tree_fixture", "--nocapture"])
                .env(FIXTURE_ENV, "grandchild")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap(),
        )
    } else {
        None
    };
    let mut memory = vec![0_u8; 48 * 1024 * 1024];
    for index in (0..memory.len()).step_by(4096) {
        memory[index] = 1;
    }
    thread::sleep(Duration::from_secs(3));
    std::hint::black_box(memory);
    if let Some(child) = child.as_mut() {
        assert!(child.wait().unwrap().success());
    }
}

#[test]
fn samples_simultaneous_parent_child_and_grandchild_working_sets() {
    let baseline = ProcessTreeMonitor::start().unwrap();
    let baseline = baseline
        .finish()
        .unwrap()
        .peak_simultaneous_working_set_bytes;
    let monitor = ProcessTreeMonitor::start().unwrap();
    let parent = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "process_tree_fixture", "--nocapture"])
        .env(FIXTURE_ENV, "parent")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    thread::sleep(Duration::from_millis(1500));
    let result = monitor.finish().unwrap();
    let output = parent.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(result.max_process_count >= 3, "{result:?}");
    assert!(
        result.peak_simultaneous_working_set_bytes > baseline + 80 * 1024 * 1024,
        "baseline={baseline}, result={result:?}"
    );
    assert!(result.sample_count > 10);
    assert_eq!(result.incomplete_sample_count, 0, "{result:?}");
}
