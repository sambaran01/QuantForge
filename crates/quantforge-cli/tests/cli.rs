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
fn gc_cli_prunes_orphan_object_and_preserves_attached_artifact() {
    let output_directory = std::env::temp_dir().join(format!(
        "quantforge-gc-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock follows Unix epoch")
            .as_nanos()
    ));
    let artifact_root = output_directory.join("artifacts");
    std::fs::create_dir_all(&output_directory).expect("create output directory");
    let store =
        quantforge_core::store::ExperimentStore::open(&output_directory.join("experiments.sqlite"))
            .expect("create journal");
    let artifact_store = quantforge_core::artifacts::ArtifactStore::open(&artifact_root)
        .expect("create artifact store");
    let attached_source = output_directory.join("attached.bin");
    std::fs::write(&attached_source, b"referenced object").expect("write attached source");
    let attached = artifact_store
        .ingest(&attached_source)
        .expect("ingest artifact");
    let experiment = store
        .create(&quantforge_core::store::ExperimentSpec {
            id: "gc-run".to_owned(),
            configuration: serde_json::json!({"workflow":"test"}),
            source_model_sha256: "a".repeat(64),
            validation_manifest_sha256: "b".repeat(64),
            calibration_manifest_sha256: None,
        })
        .expect("create experiment");
    store
        .attach_artifact(&artifact_store, &experiment.id, "model", &attached)
        .expect("attach artifact");

    let orphan_bytes = b"orphan for CLI integration";
    let orphan_source = output_directory.join("orphan.bin");
    std::fs::write(&orphan_source, orphan_bytes).expect("write orphan source");
    let (orphan_digest, _) =
        quantforge_core::artifacts::fingerprint_file(&orphan_source).expect("hash orphan");
    let orphan_path = artifact_root.join(&orphan_digest[..2]).join(&orphan_digest);
    std::fs::create_dir_all(orphan_path.parent().expect("digest parent"))
        .expect("create digest directory");
    std::fs::write(&orphan_path, orphan_bytes).expect("write orphan object");

    let output = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["gc", "--output"])
        .arg(&output_directory)
        .args(["--minimum-age-hours", "0", "--json"])
        .output()
        .expect("CLI binary should launch");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("JSON report");
    assert_eq!(report["unindexed_files_removed"], 1);
    assert!(!orphan_path.exists());
    assert!(artifact_store.verify_record(&attached).is_ok());
    drop(store);
    drop(artifact_store);
    std::fs::remove_dir_all(output_directory).expect("remove test data");
}

#[test]
fn optimize_enters_the_execution_path_after_validating_config() {
    let output = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args([
            "optimize",
            "--model",
            "model.onnx",
            "--dataset",
            "heldout.csv",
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

    assert_eq!(output.status.code(), Some(3));
    assert!(!String::from_utf8_lossy(&output.stderr).contains("not implemented"));
}

#[test]
fn autopilot_uses_the_shared_optimization_pipeline() {
    let output = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args([
            "autopilot",
            "--model",
            "model.onnx",
            "--dataset",
            "heldout.csv",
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

    assert_eq!(output.status.code(), Some(3));
    assert!(!String::from_utf8_lossy(&output.stderr).contains("unknown argument"));
    assert!(!String::from_utf8_lossy(&output.stderr).contains("not implemented"));
}

#[test]
fn optimize_rejects_thread_counts_above_detected_hardware_before_model_access() {
    let output = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args([
            "autopilot",
            "--model",
            "missing.onnx",
            "--dataset",
            "missing.csv",
            "--calibration",
            "missing-calibration.json",
            "--validation",
            "missing-validation.json",
            "--preprocess",
            "missing-preprocess.json",
            "--metric",
            "top1-accuracy",
            "--output",
            "run",
            "--intra-op-threads",
            "99999",
        ])
        .output()
        .expect("CLI binary should launch");

    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("exceeds the detected"));
}

#[test]
fn optimize_reports_ambiguous_size_units_as_invalid_config() {
    let output = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args([
            "optimize",
            "--model",
            "model.onnx",
            "--dataset",
            "heldout.csv",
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
fn compare_command_ranks_and_persists_complete_candidate_snapshots() {
    let output_directory = std::env::temp_dir().join(format!(
        "quantforge-compare-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock follows Unix epoch")
            .as_nanos()
    ));
    std::fs::create_dir_all(&output_directory).expect("create output");
    let store =
        quantforge_core::store::ExperimentStore::open(&output_directory.join("experiments.sqlite"))
            .expect("store");
    store
        .create(&quantforge_core::store::ExperimentSpec {
            id: "compare-run".to_owned(),
            configuration: serde_json::json!({"objective":"p50-latency"}),
            source_model_sha256: "a".repeat(64),
            validation_manifest_sha256: "b".repeat(64),
            calibration_manifest_sha256: None,
        })
        .expect("experiment");
    let candidate = serde_json::json!({
        "candidate_id":"dynamic-matmul-a",
        "parent_model_id":"baseline",
        "transformation_configuration":"{\"method\":\"dynamic_int8\"}",
        "artifact_sha256":"c".repeat(64),
        "artifact_bytes":1024,
        "artifact_size_complete":true,
        "baseline_accuracy":0.96,
        "accuracy":0.96,
        "accuracy_degradation":null,
        "median_latency_us":100.0,
        "p95_latency_us":120.0,
        "benchmark_sample_count":500,
        "finalist_remeasurement_count":0,
        "benchmark_configuration":{
            "intra_op_threads":1,"warmup_count":5,"round_count":5,"runs_per_round":100,
            "input_workload_sha256":"d".repeat(64)
        },
        "hardware_profile":{
            "cpu_vendor":"GenuineIntel","cpu_model":"fixture CPU","logical_processors":8,
            "instruction_sets":["AVX2"],"operating_system":"Windows x64",
            "onnxruntime_version":"1.30.0","execution_provider":"CPUExecutionProvider"
        },
        "constraint_outcomes":[],"rejection_reasons":[],"state":"validated"
    });
    store
        .save_candidate_record("compare-run", "dynamic-matmul-a", &candidate)
        .expect("candidate");
    drop(store);

    let output = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["compare", "--output"])
        .arg(&output_directory)
        .args(["--experiment", "compare-run", "--json"])
        .output()
        .expect("CLI launch");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("JSON");
    assert_eq!(
        report["comparison"]["selected_candidate_id"],
        "dynamic-matmul-a"
    );
    assert_eq!(report["candidates"][0]["state"], "feasible");
    let store =
        quantforge_core::store::ExperimentStore::open(&output_directory.join("experiments.sqlite"))
            .expect("reopen");
    assert_eq!(
        store.candidate_records("compare-run").expect("records")[0]["state"],
        "feasible"
    );
    drop(store);
    std::fs::remove_dir_all(output_directory).expect("cleanup");
}

#[test]
fn quantize_static_requires_a_calibration_contract() {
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
    assert!(String::from_utf8_lossy(&output.stderr)
        .contains("quantize static requires --calibration-contract PATH"));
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

#[cfg(windows)]
#[test]
fn typed_infer_command_uses_protocol_v2_with_real_onnx_runtime() {
    use quantforge_core::input_contract::{
        ModelTensorElementType as DType, ModelTensorSpec, OutputAdapterV2, TensorContractV2,
        TensorDimension as Dim, TensorLayout as Layout,
    };
    use quantforge_core::typed_inference::{TypedInferencePayload, TypedTensorPayload};
    use serde_json::json;

    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model = repository.join("native/benchmark-worker/tests/fixtures/typed-two-input.onnx");
    let worker =
        repository.join("build/native/benchmark-worker/Release/quantforge-benchmark-worker.exe");
    let root = std::env::temp_dir().join(format!("quantforge-typed-infer-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let payload_path = root.join("payload.json");
    let payload = TypedInferencePayload {
        contract: TensorContractV2 {
            schema_version: 2,
            inputs: vec![
                ModelTensorSpec {
                    name: "left".into(),
                    element_type: DType::Float32,
                    shape: vec![Dim::Dynamic("batch".into()), Dim::Fixed(1)],
                    layout: Layout::Nc,
                    source: Some("features".into()),
                },
                ModelTensorSpec {
                    name: "right".into(),
                    element_type: DType::Int64,
                    shape: vec![Dim::Dynamic("batch".into()), Dim::Fixed(1)],
                    layout: Layout::Nc,
                    source: Some("token".into()),
                },
            ],
            outputs: vec![
                ModelTensorSpec {
                    name: "sum".into(),
                    element_type: DType::Float32,
                    shape: vec![Dim::Dynamic("batch".into()), Dim::Fixed(1)],
                    layout: Layout::Nc,
                    source: None,
                },
                ModelTensorSpec {
                    name: "scores".into(),
                    element_type: DType::Float32,
                    shape: vec![Dim::Dynamic("batch".into()), Dim::Fixed(2)],
                    layout: Layout::Nc,
                    source: None,
                },
            ],
            output_adapter: OutputAdapterV2::Scores {
                tensor: "scores".into(),
                class_dimension: 1,
                labels: vec!["positive".into(), "negative".into()],
                logits: true,
                top_k: 2,
            },
        },
        tensors: vec![
            TypedTensorPayload {
                name: "left".into(),
                element_type: DType::Float32,
                shape: vec![1, 1],
                layout: "nc".into(),
                data: vec![json!(3.0)],
            },
            TypedTensorPayload {
                name: "right".into(),
                element_type: DType::Int64,
                shape: vec![1, 1],
                layout: "nc".into(),
                data: vec![json!(2)],
            },
        ],
        labels: Some(vec![0]),
    };
    std::fs::write(&payload_path, serde_json::to_vec(&payload).unwrap()).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["infer", "--model"])
        .arg(model)
        .args(["--payload"])
        .arg(payload_path)
        .args(["--worker"])
        .arg(worker)
        .arg("--json")
        .output()
        .expect("typed CLI launches");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let response: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(response["execution_provider"], "CPUExecutionProvider");
    assert_eq!(response["inputs"], 2);
    assert_eq!(response["outputs"][0]["name"], "sum");
    assert_eq!(response["outputs"][0]["data"][0], 5.0);
    assert_eq!(response["outputs"][1]["name"], "scores");
    assert_eq!(response["evaluation"]["top1_accuracy"], 1.0);
    assert_eq!(response["evaluation"]["top_k_accuracy"], 1.0);
    assert_eq!(response["evaluation"]["predictions"][0], "positive");
    let _ = std::fs::remove_dir_all(root);
}

#[cfg(windows)]
#[test]
fn typed_profile_captures_real_onnx_runtime_operator_events() {
    use quantforge_core::input_contract::TensorContractV2;
    use quantforge_core::protocol::JsonObject;
    use quantforge_core::typed_inference::{profile, TypedInferencePayload, TypedTensorPayload};
    use quantforge_core::worker::CancellationToken;
    use std::time::Duration;
    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model =
        repository.join("workers/quantization/tests/fixtures/grayscale-cnn/grayscale-cnn.onnx");
    let worker =
        repository.join("build/native/benchmark-worker/Release/quantforge-benchmark-worker.exe");
    let output = std::env::temp_dir().join(format!("quantforge-profile-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&output);
    std::fs::create_dir_all(&output).unwrap();
    let contract: TensorContractV2 = serde_json::from_value(serde_json::json!({
        "schema_version": 2,
        "inputs": [
            {"name":"pixels","element_type":"float32","shape":[1,1,4,4],"layout":"nchw","source":"pixels"}
        ],
        "outputs": [
            {"name":"scores","element_type":"float32","shape":["batch",2],"layout":"nc"}
        ],
        "output_adapter":{"kind":"scores","tensor":"scores","class_dimension":1,"labels":[],"logits":true,"top_k":1}
    })).unwrap();
    let payload = TypedInferencePayload {
        contract,
        tensors: vec![TypedTensorPayload {
            name: "pixels".into(),
            element_type: quantforge_core::input_contract::ModelTensorElementType::Float32,
            shape: vec![1, 1, 4, 4],
            layout: "nchw".into(),
            data: vec![serde_json::json!(0.25); 16],
        }],
        labels: None,
    };
    let settings = JsonObject::from([
        ("warmup_runs".into(), 1.into()),
        ("profiling_iterations".into(), 2.into()),
        ("intra_op_threads".into(), 1.into()),
        ("graph_optimization_level".into(), "disable".into()),
    ]);
    let result = profile(
        &model,
        &payload,
        &worker,
        &output,
        Duration::from_secs(30),
        &settings,
        &CancellationToken::default(),
    )
    .unwrap();
    assert!(
        result["profiling"]["event_count"].as_u64().unwrap() > 0,
        "{result}"
    );
    assert!(!result["profiling"]["operators"]
        .as_array()
        .unwrap()
        .is_empty());
    let operators = result["profiling"]["operators"].as_array().unwrap();
    for operator in ["Conv", "GlobalAveragePool", "Flatten", "Gemm"] {
        assert!(
            operators
                .iter()
                .any(|item| item["operator_type"] == operator),
            "missing {operator}: {result}"
        );
    }
    for operator in operators {
        assert!(operator["invocation_count"].as_u64().unwrap() > 0);
        assert!(
            operator["minimum_duration_us"].as_f64().unwrap()
                <= operator["maximum_duration_us"].as_f64().unwrap()
        );
        assert!(operator["percentage_of_operator_time"].as_f64().unwrap() >= 0.0);
    }
    assert_eq!(result["profiling"]["unit"], "microseconds");
    assert!(PathBuf::from(result["profiling"]["profile_path"].as_str().unwrap()).is_file());
    std::fs::remove_dir_all(output).unwrap();
}

#[cfg(windows)]
#[test]
fn profile_cli_persists_and_restores_real_operator_events() {
    use quantforge_core::store::{ExperimentSpec, ExperimentStore};
    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model = repository.join("native/benchmark-worker/tests/fixtures/typed-two-input.onnx");
    let worker =
        repository.join("build/native/benchmark-worker/Release/quantforge-benchmark-worker.exe");
    let root =
        std::env::temp_dir().join(format!("quantforge-profile-store-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let model_hash = quantforge_core::artifacts::fingerprint_file(&model)
        .unwrap()
        .0;
    let store = ExperimentStore::open(&root.join("experiments.sqlite")).unwrap();
    store
        .create(&ExperimentSpec {
            id: "profile-experiment".into(),
            configuration: serde_json::json!({"protocol_version":2}),
            source_model_sha256: model_hash,
            validation_manifest_sha256: "b".repeat(64),
            calibration_manifest_sha256: None,
        })
        .unwrap();
    drop(store);
    let payload = serde_json::json!({
        "contract":{"schema_version":2,"inputs":[
            {"name":"left","element_type":"float32","shape":[1,1],"layout":"nc","source":"x"},
            {"name":"right","element_type":"int64","shape":[1,1],"layout":"nc","source":"y"}],
            "outputs":[{"name":"sum","element_type":"float32","shape":[1,1],"layout":"nc"},{"name":"scores","element_type":"float32","shape":[1,2],"layout":"nc"}],
            "output_adapter":{"kind":"scores","tensor":"scores","class_dimension":1,"labels":[],"logits":true,"top_k":1}},
        "tensors":[{"name":"left","element_type":"float32","shape":[1,1],"layout":"nc","data":[3.0]},
            {"name":"right","element_type":"int64","shape":[1,1],"layout":"nc","data":[2]}]});
    let payload_path = root.join("profile-payload.json");
    std::fs::write(&payload_path, serde_json::to_vec(&payload).unwrap()).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["profile", "--model"])
        .arg(&model)
        .args(["--payload"])
        .arg(&payload_path)
        .args(["--output"])
        .arg(&root)
        .args(["--worker"])
        .arg(&worker)
        .args([
            "--experiment",
            "profile-experiment",
            "--candidate",
            "baseline",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert!(report["profiling"]["event_count"].as_u64().unwrap() > 0);
    let reopened = ExperimentStore::open(&root.join("experiments.sqlite")).unwrap();
    let profiles = reopened.operator_profiles("profile-experiment").unwrap();
    assert_eq!(profiles.len(), 1);
    assert!(!profiles[0]["operators"].as_array().unwrap().is_empty());
    drop(reopened);
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(windows)]
#[test]
fn typed_dataset_manifest_evaluates_multiple_inputs_through_real_onnx_runtime() {
    use quantforge_core::dataset::{DatasetInput, DatasetManifest, DatasetSample};
    use quantforge_core::input_contract::{
        ModelTensorElementType as DType, ModelTensorSpec, OutputAdapterV2, TensorContractV2,
        TensorDimension as Dim, TensorLayout as Layout,
    };
    use std::collections::BTreeMap;
    use std::time::Duration;

    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model = repository.join("native/benchmark-worker/tests/fixtures/typed-two-input.onnx");
    let worker =
        repository.join("build/native/benchmark-worker/Release/quantforge-benchmark-worker.exe");
    let root =
        std::env::temp_dir().join(format!("quantforge-typed-dataset-{}", std::process::id()));
    std::fs::create_dir_all(root.join("samples")).unwrap();
    let float_bytes = 3.0f32.to_le_bytes();
    let int_bytes = 2i64.to_le_bytes();
    std::fs::write(root.join("samples/left.bin"), float_bytes).unwrap();
    std::fs::write(root.join("samples/right.bin"), int_bytes).unwrap();
    let hash = |name: &str| {
        quantforge_core::artifacts::fingerprint_file(&root.join("samples").join(name))
            .unwrap()
            .0
    };
    let manifest = DatasetManifest {
        schema_version: 2,
        dataset_id: "typed-real-onnx".into(),
        split: "validation".into(),
        preprocessing_id: "raw-v2".into(),
        samples: vec![DatasetSample {
            id: "row-0".into(),
            label: 0,
            input_path: "samples/left.bin".into(),
            input_sha256: hash("left.bin"),
            inputs: Some(BTreeMap::from([
                (
                    "left".into(),
                    DatasetInput {
                        path: "samples/left.bin".into(),
                        sha256: hash("left.bin"),
                        element_type: DType::Float32,
                        shape: vec![1],
                    },
                ),
                (
                    "right".into(),
                    DatasetInput {
                        path: "samples/right.bin".into(),
                        sha256: hash("right.bin"),
                        element_type: DType::Int64,
                        shape: vec![1],
                    },
                ),
            ])),
        }],
        stream: None,
    };
    let contract = TensorContractV2 {
        schema_version: 2,
        inputs: vec![
            ModelTensorSpec {
                name: "left".into(),
                element_type: DType::Float32,
                shape: vec![Dim::Fixed(1), Dim::Fixed(1)],
                layout: Layout::Nc,
                source: Some("feature_a".into()),
            },
            ModelTensorSpec {
                name: "right".into(),
                element_type: DType::Int64,
                shape: vec![Dim::Fixed(1), Dim::Fixed(1)],
                layout: Layout::Nc,
                source: Some("feature_b".into()),
            },
        ],
        outputs: vec![
            ModelTensorSpec {
                name: "sum".into(),
                element_type: DType::Float32,
                shape: vec![Dim::Fixed(1), Dim::Fixed(1)],
                layout: Layout::Nc,
                source: None,
            },
            ModelTensorSpec {
                name: "scores".into(),
                element_type: DType::Float32,
                shape: vec![Dim::Fixed(1), Dim::Fixed(2)],
                layout: Layout::Nc,
                source: None,
            },
        ],
        output_adapter: OutputAdapterV2::Scores {
            tensor: "scores".into(),
            class_dimension: 1,
            labels: vec!["positive".into(), "negative".into()],
            logits: true,
            top_k: 2,
        },
    };
    let result = quantforge_core::typed_inference::evaluate_manifest(
        quantforge_core::typed_inference::TypedDatasetEvaluationContext {
            model: &model,
            contract: &contract,
            manifest: &manifest,
            input_root: &root,
            worker: &worker,
            working_directory: &repository,
            timeout: Duration::from_secs(30),
            requested_batch_size: 0,
            benchmark_settings: None,
            cancellation: None,
        },
    )
    .expect("dataset tensors run through ORT");
    assert_eq!(result.sample_count, 1);
    assert_eq!(result.correct_count, 1);
    assert_eq!(result.top1_accuracy, 1.0);
    assert_eq!(result.top_k_accuracy, Some(1.0));
    assert_eq!(result.predictions, [0]);
    let manifest_path = root.join("validation-manifest.json");
    let contract_path = root.join("tensor-contract.json");
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    std::fs::write(&contract_path, serde_json::to_vec(&contract).unwrap()).unwrap();
    let cli = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["evaluate", "typed", "--model"])
        .arg(&model)
        .args(["--manifest"])
        .arg(&manifest_path)
        .args(["--contract"])
        .arg(&contract_path)
        .args(["--input-root"])
        .arg(&root)
        .args(["--worker"])
        .arg(&worker)
        .arg("--json")
        .output()
        .expect("typed dataset CLI launches");
    assert!(
        cli.status.success(),
        "{}",
        String::from_utf8_lossy(&cli.stderr)
    );
    let cli_result: serde_json::Value = serde_json::from_slice(&cli.stdout).unwrap();
    assert_eq!(cli_result["top1_accuracy"], 1.0);
    assert_eq!(cli_result["sample_count"], 1);
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(windows)]
#[test]
fn typed_infer_evaluates_real_classification_scores_with_topk() {
    use quantforge_core::input_contract::{
        ModelTensorElementType as DType, ModelTensorSpec, OutputAdapterV2, TensorContractV2,
        TensorDimension as Dim, TensorLayout as Layout,
    };
    use quantforge_core::typed_inference::{TypedInferencePayload, TypedTensorPayload};
    use serde_json::json;
    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = std::env::temp_dir().join(format!("quantforge-typed-eval-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let payload_path = root.join("payload.json");
    let payload = TypedInferencePayload {
        contract: TensorContractV2 {
            schema_version: 2,
            inputs: vec![ModelTensorSpec {
                name: "input".into(),
                element_type: DType::Float32,
                shape: vec![Dim::Dynamic("batch".into()), Dim::Fixed(3)],
                layout: Layout::Nc,
                source: Some("features".into()),
            }],
            outputs: vec![ModelTensorSpec {
                name: "output".into(),
                element_type: DType::Float32,
                shape: vec![Dim::Dynamic("batch".into()), Dim::Fixed(2)],
                layout: Layout::Nc,
                source: None,
            }],
            output_adapter: OutputAdapterV2::Scores {
                tensor: "output".into(),
                class_dimension: 1,
                labels: vec!["zero".into(), "one".into()],
                logits: true,
                top_k: 2,
            },
        },
        tensors: vec![TypedTensorPayload {
            name: "input".into(),
            element_type: DType::Float32,
            shape: vec![1, 3],
            layout: "nc".into(),
            data: vec![json!(2.0), json!(4.0), json!(6.0)],
        }],
        labels: Some(vec![1]),
    };
    std::fs::write(&payload_path, serde_json::to_vec(&payload).unwrap()).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["infer", "--model"])
        .arg(repository.join("native/benchmark-worker/tests/fixtures/tiny-classifier-1x3.onnx"))
        .args(["--payload"])
        .arg(payload_path)
        .args(["--worker"])
        .arg(
            repository
                .join("build/native/benchmark-worker/Release/quantforge-benchmark-worker.exe"),
        )
        .arg("--json")
        .output()
        .expect("typed evaluation launches");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let response: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(response["evaluation"]["top1_accuracy"], 1.0);
    assert_eq!(response["evaluation"]["top_k_accuracy"], 1.0);
    assert_eq!(response["evaluation"]["predictions"][0], "one");
    let _ = std::fs::remove_dir_all(root);
}

#[test]
#[cfg(windows)]
fn one_million_rows_stream_through_real_onnx_runtime_with_bounded_batches() {
    use quantforge_core::dataset::{DatasetManifest, StreamDatasetStorage, StreamTensorFile};
    use quantforge_core::input_contract::{
        ModelTensorElementType as DType, ModelTensorSpec, OutputAdapterV2, TensorContractV2,
        TensorDimension as Dim, TensorLayout as Layout,
    };
    use std::time::Instant;

    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model = repository
        .join("build/native/benchmark-worker/typed-fixtures/stream-classifier-dynamic-batch.onnx");
    let worker =
        repository.join("build/native/benchmark-worker/Release/quantforge-benchmark-worker.exe");
    let root =
        std::env::temp_dir().join(format!("quantforge-stream-million-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let inputs_path = root.join("features-f32.bin");
    let labels_path = root.join("labels-u32.bin");
    {
        use std::io::Write;
        let mut features = std::fs::File::create(&inputs_path).unwrap();
        let mut labels = std::fs::File::create(&labels_path).unwrap();
        for index in 0..1_000_000u32 {
            let class = index & 1;
            for value in [0.0f32, class as f32, 0.0f32] {
                features.write_all(&value.to_le_bytes()).unwrap();
            }
            labels.write_all(&class.to_le_bytes()).unwrap();
        }
        features.flush().unwrap();
        labels.flush().unwrap();
    }
    let input_hash = quantforge_core::artifacts::fingerprint_file(&inputs_path)
        .unwrap()
        .0;
    let labels_hash = quantforge_core::artifacts::fingerprint_file(&labels_path)
        .unwrap()
        .0;
    let manifest = DatasetManifest {
        schema_version: 3,
        dataset_id: "generated-million-classification".into(),
        split: "test".into(),
        preprocessing_id: "stream-f32-v1".into(),
        samples: Vec::new(),
        stream: Some(StreamDatasetStorage {
            sample_count: 1_000_000,
            batch_size: 1024,
            labels_path: "labels-u32.bin".into(),
            labels_sha256: labels_hash,
            inputs: vec![StreamTensorFile {
                name: "input".into(),
                path: "features-f32.bin".into(),
                sha256: input_hash,
                element_type: DType::Float32,
                sample_shape: vec![3],
            }],
        }),
    };
    let contract = TensorContractV2 {
        schema_version: 2,
        inputs: vec![ModelTensorSpec {
            name: "input".into(),
            element_type: DType::Float32,
            shape: vec![Dim::Dynamic("batch".into()), Dim::Fixed(3)],
            layout: Layout::Nc,
            source: Some("f0,f1,f2".into()),
        }],
        outputs: vec![ModelTensorSpec {
            name: "output".into(),
            element_type: DType::Float32,
            shape: vec![Dim::Dynamic("batch".into()), Dim::Fixed(2)],
            layout: Layout::Nc,
            source: None,
        }],
        output_adapter: OutputAdapterV2::Scores {
            tensor: "output".into(),
            class_dimension: 1,
            labels: vec!["zero".into(), "one".into()],
            logits: true,
            top_k: 1,
        },
    };
    let calibration_input = root.join("calibration-f32.bin");
    let calibration_labels = root.join("calibration-u32.bin");
    std::fs::write(
        &calibration_input,
        [
            0.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>(),
    )
    .unwrap();
    std::fs::write(
        &calibration_labels,
        [0u32, 1, 0, 1]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let calibration = DatasetManifest {
        schema_version: 3,
        dataset_id: manifest.dataset_id.clone(),
        split: "calibration".into(),
        preprocessing_id: manifest.preprocessing_id.clone(),
        samples: Vec::new(),
        stream: Some(StreamDatasetStorage {
            sample_count: 4,
            batch_size: 2,
            labels_path: "calibration-u32.bin".into(),
            labels_sha256: quantforge_core::artifacts::fingerprint_file(&calibration_labels)
                .unwrap()
                .0,
            inputs: vec![StreamTensorFile {
                name: "input".into(),
                path: "calibration-f32.bin".into(),
                sha256: quantforge_core::artifacts::fingerprint_file(&calibration_input)
                    .unwrap()
                    .0,
                element_type: DType::Float32,
                sample_shape: vec![3],
            }],
        }),
    };
    std::fs::write(
        root.join("calibration-manifest.json"),
        serde_json::to_vec(&calibration).unwrap(),
    )
    .unwrap();
    std::fs::write(
        root.join("validation-manifest.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    std::fs::write(
        root.join("input-contract.json"),
        serde_json::to_vec(&contract).unwrap(),
    )
    .unwrap();
    let model_hash = quantforge_core::artifacts::fingerprint_file(&model)
        .unwrap()
        .0;
    std::fs::write(root.join("calibration-contract.json"), serde_json::to_vec(&serde_json::json!({"schema_version":2,"model_sha256":model_hash,"dataset_id":manifest.dataset_id,"split":"calibration","quantization_eligible":false,"quantization_reason":"out-of-core typed calibration sampling is bounded and currently inference-only"})).unwrap()).unwrap();
    let start = Instant::now();
    let run = root.join("experiment");
    let result = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["autopilot", "--model"])
        .arg(&model)
        .args(["--dataset"])
        .arg(&root)
        .args(["--calibration"])
        .arg(root.join("calibration-contract.json"))
        .args(["--validation"])
        .arg(root.join("validation-manifest.json"))
        .args(["--preprocess"])
        .arg(root.join("input-contract.json"))
        .args([
            "--metric",
            "top1-accuracy",
            "--candidates",
            "baseline,static-int8,dynamic-int8",
            "--max-candidates",
            "3",
            "--thread-counts",
            "1",
            "--graph-optimization-levels",
            "disable",
            "--output",
        ])
        .arg(&run)
        .arg("--json")
        .env("QUANTFORGE_BENCHMARK_WORKER", &worker)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["baseline"]["sample_count"], 1_000_000);
    assert_eq!(report["baseline"]["correct_count"], 1_000_000);
    assert_eq!(report["baseline"]["top1_accuracy"], 1.0);
    assert_eq!(report["quantization_eligibility"]["eligible"], false);
    assert_eq!(
        report["baseline"]["streaming_evidence"]["native_session_reused"],
        true
    );
    let benchmark = &report["baseline"]["benchmark"];
    assert_eq!(benchmark["sample_count"], 500);
    assert_eq!(benchmark["batch_size"], 1024);
    let elapsed = start.elapsed().as_secs_f64();
    eprintln!(
        "Autopilot streamed 1000000 ONNX rows in {elapsed:.3}s; evidence: {}",
        report["baseline"]["streaming_evidence"]
    );
    let store =
        quantforge_core::store::ExperimentStore::open(&run.join("experiments.sqlite")).unwrap();
    let restored = store
        .get(report["experiment_id"].as_str().unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(restored.protocol_version, 2);
    assert!(!restored.validation_manifest_sha256.is_empty());
    assert_eq!(
        restored.tensor_contract.as_ref().unwrap()["inputs"][0]["name"],
        "input"
    );
    drop(store);
    let _ = std::fs::remove_dir_all(root);
}

#[cfg(windows)]
#[test]
fn typed_mixed_input_stream_runs_through_autopilot_worker() {
    use quantforge_core::dataset::{DatasetManifest, StreamDatasetStorage, StreamTensorFile};
    use quantforge_core::input_contract::{
        ModelTensorElementType as DType, ModelTensorSpec, OutputAdapterV2, TensorContractV2,
        TensorDimension as Dim, TensorLayout as Layout,
    };
    use std::io::Write;

    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model = repository
        .join("build/native/benchmark-worker/typed-fixtures/typed-two-input-fixed-batch.onnx");
    let worker =
        repository.join("build/native/benchmark-worker/Release/quantforge-benchmark-worker.exe");
    let root = std::env::temp_dir().join(format!("quantforge-typed-stream-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let contract = TensorContractV2 {
        schema_version: 2,
        inputs: vec![
            ModelTensorSpec {
                name: "left".into(),
                element_type: DType::Float32,
                shape: vec![Dim::Fixed(2), Dim::Fixed(1)],
                layout: Layout::Nc,
                source: Some("left".into()),
            },
            ModelTensorSpec {
                name: "right".into(),
                element_type: DType::Int64,
                shape: vec![Dim::Fixed(2), Dim::Fixed(1)],
                layout: Layout::Nc,
                source: Some("right".into()),
            },
        ],
        outputs: vec![ModelTensorSpec {
            name: "scores".into(),
            element_type: DType::Float32,
            shape: vec![Dim::Fixed(2), Dim::Fixed(2)],
            layout: Layout::Nc,
            source: None,
        }],
        output_adapter: OutputAdapterV2::Scores {
            tensor: "scores".into(),
            class_dimension: 1,
            labels: vec!["positive".into(), "negative".into()],
            logits: true,
            top_k: 1,
        },
    };
    let mut manifests = Vec::new();
    for split in ["calibration", "test"] {
        let left_path = root.join(format!("{split}-left.bin"));
        let right_path = root.join(format!("{split}-right.bin"));
        let labels_path = root.join(format!("{split}-labels.bin"));
        let mut left = std::fs::File::create(&left_path).unwrap();
        let mut right = std::fs::File::create(&right_path).unwrap();
        let mut labels = std::fs::File::create(&labels_path).unwrap();
        for index in 0..3u32 {
            let class = index % 2;
            left.write_all(&(if class == 0 { 5.0f32 } else { -5.0f32 }).to_le_bytes())
                .unwrap();
            right.write_all(&0i64.to_le_bytes()).unwrap();
            labels.write_all(&class.to_le_bytes()).unwrap();
        }
        let inputs = [
            ("left", &left_path, DType::Float32),
            ("right", &right_path, DType::Int64),
        ]
        .into_iter()
        .map(|(name, path, element_type)| StreamTensorFile {
            name: name.into(),
            path: path.file_name().unwrap().to_string_lossy().into_owned(),
            sha256: quantforge_core::artifacts::fingerprint_file(path)
                .unwrap()
                .0,
            element_type,
            sample_shape: vec![1],
        })
        .collect();
        manifests.push(DatasetManifest {
            schema_version: 3,
            dataset_id: "typed-mixed-stream".into(),
            split: split.into(),
            preprocessing_id: "typed-stream-v1".into(),
            samples: Vec::new(),
            stream: Some(StreamDatasetStorage {
                sample_count: 3,
                batch_size: 2,
                labels_path: labels_path
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned(),
                labels_sha256: quantforge_core::artifacts::fingerprint_file(&labels_path)
                    .unwrap()
                    .0,
                inputs,
            }),
        });
    }
    std::fs::write(
        root.join("calibration-manifest.json"),
        serde_json::to_vec(&manifests[0]).unwrap(),
    )
    .unwrap();
    std::fs::write(
        root.join("validation-manifest.json"),
        serde_json::to_vec(&manifests[1]).unwrap(),
    )
    .unwrap();
    std::fs::write(
        root.join("input-contract.json"),
        serde_json::to_vec(&contract).unwrap(),
    )
    .unwrap();
    let model_hash = quantforge_core::artifacts::fingerprint_file(&model)
        .unwrap()
        .0;
    std::fs::write(root.join("calibration-contract.json"), serde_json::to_vec(&serde_json::json!({"schema_version":2,"model_sha256":model_hash,"dataset_id":"typed-mixed-stream","split":"calibration","quantization_eligible":false,"quantization_reason":"stream calibration is not enabled"})).unwrap()).unwrap();
    let output = root.join("experiment");
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["autopilot", "--model"])
        .arg(&model)
        .args(["--dataset"])
        .arg(&root)
        .args(["--calibration"])
        .arg(root.join("calibration-contract.json"))
        .args(["--validation"])
        .arg(root.join("validation-manifest.json"))
        .args(["--preprocess"])
        .arg(root.join("input-contract.json"))
        .args([
            "--metric",
            "top1-accuracy",
            "--candidates",
            "baseline,static-int8,dynamic-int8",
            "--max-candidates",
            "3",
            "--thread-counts",
            "1",
            "--graph-optimization-levels",
            "disable",
            "--output",
        ])
        .arg(&output)
        .arg("--json")
        .env("QUANTFORGE_BENCHMARK_WORKER", &worker)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(report["baseline"]["sample_count"], 3);
    assert_eq!(report["baseline"]["top1_accuracy"], 1.0);
    assert_eq!(
        report["baseline"]["streaming_evidence"]["native_session_reused"],
        true
    );
    assert_eq!(report["quantization_eligibility"]["eligible"], false);
    let _ = std::fs::remove_dir_all(root);
}

#[cfg(windows)]
#[test]
fn typed_stream_binary_and_class_index_adapters_use_real_onnx_runtime() {
    use quantforge_core::dataset::{DatasetManifest, StreamDatasetStorage, StreamTensorFile};
    use quantforge_core::input_contract::{
        ModelTensorElementType as DType, ModelTensorSpec, OutputAdapterV2, TensorContractV2,
        TensorDimension as Dim, TensorLayout as Layout,
    };
    use quantforge_core::typed_inference::TypedDatasetEvaluationContext;
    use std::time::Duration;

    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixtures = repository.join("build/native/benchmark-worker/typed-fixtures");
    let worker =
        repository.join("build/native/benchmark-worker/Release/quantforge-benchmark-worker.exe");
    let root =
        std::env::temp_dir().join(format!("quantforge-stream-adapters-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let benchmark_settings = std::collections::BTreeMap::from([(
        "graph_optimization_level".to_owned(),
        serde_json::json!("disable"),
    )]);
    let cases = [
        (
            "binary",
            "typed-stream-binary.onnx",
            "x",
            "probability",
            DType::Float32,
            vec![1],
            vec![Dim::Dynamic("batch".into()), Dim::Fixed(1)],
            OutputAdapterV2::Binary {
                tensor: "probability".into(),
                positive_index: 1,
                threshold: 0.5,
                logits: false,
            },
            [
                0.0f32.to_le_bytes(),
                1.0f32.to_le_bytes(),
                0.0f32.to_le_bytes(),
            ]
            .concat(),
        ),
        (
            "class-index",
            "typed-stream-class-index.onnx",
            "scores",
            "prediction",
            DType::Float32,
            vec![2],
            vec![Dim::Dynamic("batch".into())],
            OutputAdapterV2::ClassIndex {
                tensor: "prediction".into(),
                labels: vec!["zero".into(), "one".into()],
            },
            [9.0f32, 1.0, 1.0, 9.0, 8.0, 2.0]
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        ),
    ];
    for (
        name,
        model_name,
        input_name,
        output_name,
        input_dtype,
        sample_shape,
        output_shape,
        adapter,
        input_bytes,
    ) in cases
    {
        let directory = root.join(name);
        std::fs::create_dir_all(&directory).unwrap();
        let input_path = directory.join("input.bin");
        let labels_path = directory.join("labels.bin");
        std::fs::write(&input_path, input_bytes).unwrap();
        std::fs::write(
            &labels_path,
            [0u32, 1, 0]
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let input = ModelTensorSpec {
            name: input_name.into(),
            element_type: input_dtype,
            shape: std::iter::once(Dim::Dynamic("batch".into()))
                .chain(sample_shape.iter().map(|size| Dim::Fixed(*size as u32)))
                .collect(),
            layout: Layout::Nc,
            source: Some("fixture".into()),
        };
        let output = ModelTensorSpec {
            name: output_name.into(),
            element_type: if name == "binary" {
                DType::Float32
            } else {
                DType::Int64
            },
            shape: output_shape,
            layout: Layout::Explicit,
            source: None,
        };
        let contract = TensorContractV2 {
            schema_version: 2,
            inputs: vec![input],
            outputs: vec![output],
            output_adapter: adapter,
        };
        let manifest = DatasetManifest {
            schema_version: 3,
            dataset_id: format!("typed-stream-{name}"),
            split: "test".into(),
            preprocessing_id: "adapter-fixture-v1".into(),
            samples: Vec::new(),
            stream: Some(StreamDatasetStorage {
                sample_count: 3,
                batch_size: 2,
                labels_path: "labels.bin".into(),
                labels_sha256: quantforge_core::artifacts::fingerprint_file(&labels_path)
                    .unwrap()
                    .0,
                inputs: vec![StreamTensorFile {
                    name: input_name.into(),
                    path: "input.bin".into(),
                    sha256: quantforge_core::artifacts::fingerprint_file(&input_path)
                        .unwrap()
                        .0,
                    element_type: input_dtype,
                    sample_shape: sample_shape.iter().map(|size| *size as u64).collect(),
                }],
            }),
        };
        let model = fixtures.join(model_name);
        let result =
            quantforge_core::typed_inference::evaluate_manifest(TypedDatasetEvaluationContext {
                model: &model,
                contract: &contract,
                manifest: &manifest,
                input_root: &directory,
                worker: &worker,
                working_directory: &directory,
                timeout: Duration::from_secs(30),
                requested_batch_size: 2,
                benchmark_settings: Some(&benchmark_settings),
                cancellation: None,
            })
            .unwrap();
        assert_eq!(result.sample_count, 3, "{name}");
        assert_eq!(result.correct_count, 3, "{name}");
        assert_eq!(result.top1_accuracy, 1.0, "{name}");
        assert_eq!(result.top_k, None, "{name}");
    }
    let _ = std::fs::remove_dir_all(root);
}

#[cfg(windows)]
#[test]
fn evaluate_tensors_runs_manifest_contract_through_native_inference_and_benchmark() {
    use quantforge_core::dataset::{DatasetManifest, DatasetSample};
    use quantforge_core::input_contract::{
        FeatureOrder, InputContractV1, MissingValuePolicy, PreprocessingPipeline, TargetExtraction,
        TensorDimension, TensorElementType, TensorSpec,
    };
    use std::collections::BTreeMap;

    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model = repository.join("native/benchmark-worker/tests/fixtures/tiny-classifier-1x3.onnx");
    let worker =
        repository.join("build/native/benchmark-worker/Release/quantforge-benchmark-worker.exe");
    let root = std::env::temp_dir().join(format!(
        "quantforge-tensor-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let inputs = root.join("inputs");
    let output_dir = root.join("run");
    std::fs::create_dir_all(&inputs).expect("create input root");
    let bytes = [
        2.0f32.to_le_bytes(),
        4.0f32.to_le_bytes(),
        6.0f32.to_le_bytes(),
    ]
    .concat();
    std::fs::write(inputs.join("a.bin"), &bytes).expect("write tensor row");
    std::fs::write(inputs.join("b.bin"), &bytes).expect("write second tensor row");
    let (digest, _) =
        quantforge_core::artifacts::fingerprint_file(&inputs.join("a.bin")).expect("hash sample");
    let manifest = DatasetManifest {
        schema_version: 1,
        dataset_id: "tiny-classifier-data".into(),
        split: "test".into(),
        preprocessing_id: "raw-f32-v1".into(),
        samples: vec![
            DatasetSample {
                id: "sample-a".into(),
                label: 1,
                input_path: "a.bin".into(),
                input_sha256: digest.clone(),
                inputs: None,
            },
            DatasetSample {
                id: "sample-b".into(),
                label: 1,
                input_path: "b.bin".into(),
                input_sha256: digest,
                inputs: None,
            },
        ],
        stream: None,
    };
    let contract = InputContractV1 {
        schema_version: 1,
        dataset_id: "tiny-classifier-data".into(),
        partition: "test".into(),
        manifest_sha256: None,
        tensors: vec![TensorSpec {
            name: "input".into(),
            element_type: TensorElementType::Float32,
            shape: vec![TensorDimension::Fixed(1), TensorDimension::Fixed(3)],
        }],
        feature_order: FeatureOrder::RowMajor,
        feature_names: None,
        preprocessing: PreprocessingPipeline {
            id: "raw-f32-v1".into(),
            operations: vec![
                quantforge_core::input_contract::PreprocessingOperation::Scale {
                    multiplier: 0.5,
                    offset: 0.0,
                },
            ],
        },
        missing_values: MissingValuePolicy::Reject,
        categorical_encodings: BTreeMap::new(),
        target: Some(TargetExtraction {
            source: "manifest_label".into(),
            label_mapping: BTreeMap::new(),
        }),
    };
    let manifest_path = root.join("manifest.json");
    let contract_path = root.join("contract.json");
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).expect("write manifest");
    std::fs::write(&contract_path, serde_json::to_vec(&contract).unwrap()).expect("write contract");

    let result = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["evaluate", "tensors", "--model"])
        .arg(model)
        .args(["--manifest"])
        .arg(&manifest_path)
        .args(["--contract"])
        .arg(&contract_path)
        .args(["--input-root"])
        .arg(&inputs)
        .args(["--output"])
        .arg(&output_dir)
        .args(["--worker"])
        .arg(worker)
        .arg("--json")
        .output()
        .expect("CLI launches");
    assert!(
        result.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&result.stdout).expect("JSON report");
    assert_eq!(report["dataset_id"], "tiny-classifier-data");
    assert_eq!(report["sample_count"], 2);
    assert_eq!(report["correct_count"], 2);
    assert_eq!(report["top1_accuracy"], 1.0);
    assert_eq!(report["input_sample_shape"], serde_json::json!([3]));
    assert_eq!(report["benchmark"]["sample_count"], 500);
    assert_eq!(
        report["benchmark"]["execution_provider"],
        "CPUExecutionProvider"
    );
    let persisted: serde_json::Value = serde_json::from_slice(
        &std::fs::read(output_dir.join("tensor-evaluation.json")).expect("persisted report"),
    )
    .expect("parse persisted report");
    assert_eq!(persisted, report);
    std::fs::remove_dir_all(root).expect("clean up fixture");
}

#[cfg(windows)]
#[test]
fn optimize_pipeline_runs_static_and_dynamic_candidates_for_manifest_tensors() {
    use quantforge_core::dataset::{DatasetManifest, DatasetSample};
    use quantforge_core::input_contract::{
        FeatureOrder, InputContractV1, MissingValuePolicy, PreprocessingPipeline, TargetExtraction,
        TensorDimension, TensorElementType, TensorSpec,
    };
    use std::collections::BTreeMap;

    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model = repository.join("native/benchmark-worker/tests/fixtures/tiny-classifier-1x3.onnx");
    let native =
        repository.join("build/native/benchmark-worker/Release/quantforge-benchmark-worker.exe");
    let quantizer = repository.join("build/quantization-package/quantforge-quantization-worker/quantforge-quantization-worker.exe");
    let root = std::env::temp_dir().join(format!(
        "quantforge-optimize-tensor-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let inputs = root.join("inputs");
    let output_dir = root.join("run");
    std::fs::create_dir_all(&inputs).expect("create tensor input root");
    let bytes = [
        1.0f32.to_le_bytes(),
        2.0f32.to_le_bytes(),
        3.0f32.to_le_bytes(),
    ]
    .concat();
    std::fs::write(inputs.join("sample.bin"), &bytes).expect("write sample tensor");
    let (digest, _) =
        quantforge_core::artifacts::fingerprint_file(&inputs.join("sample.bin")).unwrap();
    let manifest = DatasetManifest {
        schema_version: 1,
        dataset_id: "tiny-classifier-data".into(),
        split: "test".into(),
        preprocessing_id: "raw-f32-v1".into(),
        samples: vec![DatasetSample {
            id: "sample-a".into(),
            label: 1,
            input_path: "sample.bin".into(),
            input_sha256: digest,
            inputs: None,
        }],
        stream: None,
    };
    let contract = InputContractV1 {
        schema_version: 1,
        dataset_id: "tiny-classifier-data".into(),
        partition: "test".into(),
        manifest_sha256: None,
        tensors: vec![TensorSpec {
            name: "input".into(),
            element_type: TensorElementType::Float32,
            shape: vec![TensorDimension::Fixed(1), TensorDimension::Fixed(3)],
        }],
        feature_order: FeatureOrder::RowMajor,
        feature_names: None,
        preprocessing: PreprocessingPipeline {
            id: "raw-f32-v1".into(),
            operations: vec![
                quantforge_core::input_contract::PreprocessingOperation::Scale {
                    multiplier: 0.5,
                    offset: 0.0,
                },
            ],
        },
        missing_values: MissingValuePolicy::Reject,
        categorical_encodings: BTreeMap::new(),
        target: Some(TargetExtraction {
            source: "manifest_label".into(),
            label_mapping: BTreeMap::new(),
        }),
    };
    let manifest_path = root.join("validation.json");
    let contract_path = root.join("input-contract.json");
    let calibration_path = root.join("calibration.json");
    let calibration_dir = root.join("calibration");
    std::fs::create_dir_all(&calibration_dir).unwrap();
    let calibration_bytes = [
        0.1f32.to_le_bytes(),
        0.2f32.to_le_bytes(),
        0.3f32.to_le_bytes(),
    ]
    .concat();
    std::fs::write(calibration_dir.join("train.bin"), &calibration_bytes).unwrap();
    let (calibration_digest, _) =
        quantforge_core::artifacts::fingerprint_file(&calibration_dir.join("train.bin")).unwrap();
    let model_hash = quantforge_core::artifacts::fingerprint_file(&model)
        .unwrap()
        .0;
    let mut calibration_input_contract = contract.clone();
    calibration_input_contract.partition = "train".into();
    calibration_input_contract.target = None;
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    std::fs::write(&contract_path, serde_json::to_vec(&contract).unwrap()).unwrap();
    std::fs::write(&calibration_path, serde_json::to_vec(&serde_json::json!({
        "schema_version": 1,
        "model_sha256": model_hash,
        "dataset_id": "tiny-classifier-data",
        "split": "train",
        "preprocessing": {"id": "raw-f32-v1", "metadata": {"layout": "row-major", "normalization": "scale-0.5"}},
        "tensors": [{"name": "input", "shape": [1, 3], "dtype": "float32"}],
        "input_contract": calibration_input_contract,
        "samples": [{"id": "cal-1", "input_sha256": calibration_digest, "inputs": {
            "input": {"path": "calibration/train.bin", "sha256": calibration_digest}
        }}]
    })).unwrap()).unwrap();

    let result = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["optimize", "--model"])
        .arg(&model)
        .args(["--dataset"])
        .arg(&inputs)
        .args(["--calibration"])
        .arg(&calibration_path)
        .args(["--validation"])
        .arg(&manifest_path)
        .args(["--preprocess"])
        .arg(&contract_path)
        .args([
            "--metric",
            "top1-accuracy",
            "--candidates",
            "baseline,static-int8,dynamic-int8",
            "--max-candidates",
            "3",
            "--output",
        ])
        .arg(&output_dir)
        .arg("--json")
        .env("QUANTFORGE_BENCHMARK_WORKER", &native)
        .env("QUANTFORGE_QUANTIZATION_WORKER", &quantizer)
        .output()
        .expect("CLI launches");
    assert!(
        result.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&result.stdout).expect("optimization report");
    assert_eq!(report["baseline"]["sample_count"], 1);
    assert_eq!(report["baseline"]["top1_accuracy"], 1.0);
    assert_eq!(report["candidates"].as_array().unwrap().len(), 3);
    let static_qdq = report["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|candidate| candidate["candidate_id"] == "static-int8-qdq-minmax")
        .expect("static QDQ candidate record");
    assert!(static_qdq["artifact_size_complete"].as_bool().unwrap());
    assert!(static_qdq["artifact_sha256"].as_str().is_some());
    assert!(static_qdq["accuracy"].as_f64().is_some());
    assert!(static_qdq["benchmark_sample_count"].as_u64().unwrap() >= 500);
    let dynamic = report["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|candidate| {
            candidate["candidate_id"]
                .as_str()
                .is_some_and(|id| id.starts_with("dynamic-int8"))
        })
        .expect("dynamic candidate record");
    assert_eq!(dynamic["state"], "feasible");
    assert_eq!(dynamic["accuracy"], 1.0);
    // A near-tied finalist may have three additional 500-sample rounds
    // persisted into this total, so require the initial protocol minimum.
    assert!(dynamic["benchmark_sample_count"].as_u64().unwrap() >= 500);
    let selected_id = report["comparison"]["selected_candidate_id"]
        .as_str()
        .expect("comparison selects a feasible candidate");
    assert!(
        selected_id == "baseline"
            || report["candidates"]
                .as_array()
                .unwrap()
                .iter()
                .any(|candidate| {
                    candidate["candidate_id"] == selected_id && candidate["state"] == "feasible"
                }),
        "selected candidate must have complete feasible evidence"
    );
    assert_eq!(report["experiment_status"], "succeeded");
    assert_eq!(report["process_tree_memory"]["status"], "measured");
    assert!(
        report["process_tree_memory"]["measurement"]["peak_simultaneous_working_set_bytes"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(
        report["process_tree_memory"]["measurement"]["max_process_count"]
            .as_u64()
            .unwrap()
            >= 2
    );
    let persisted: serde_json::Value =
        serde_json::from_slice(&std::fs::read(output_dir.join("optimization.json")).unwrap())
            .unwrap();
    assert_eq!(persisted, report);
    let comparison = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["compare", "--output"])
        .arg(&output_dir)
        .args(["--experiment"])
        .arg(report["experiment_id"].as_str().unwrap())
        .arg("--json")
        .output()
        .expect("compare command launches");
    assert!(
        comparison.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&comparison.stderr)
    );
    let reloaded: serde_json::Value = serde_json::from_slice(&comparison.stdout).unwrap();
    assert_eq!(reloaded["candidate_count"], 3);
    assert_eq!(reloaded["comparison"]["selected_candidate_id"], selected_id);
    assert_eq!(
        reloaded["process_tree_memory"],
        report["process_tree_memory"]
    );

    let autopilot_dir = root.join("autopilot");
    let autopilot = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["autopilot", "--model"])
        .arg(&model)
        .args(["--dataset"])
        .arg(&inputs)
        .args(["--calibration"])
        .arg(&calibration_path)
        .args(["--validation"])
        .arg(&manifest_path)
        .args(["--preprocess"])
        .arg(&contract_path)
        .args([
            "--metric",
            "top1-accuracy",
            "--candidates",
            "baseline,static-int8,dynamic-int8",
            "--max-candidates",
            "3",
            "--thread-counts",
            "1",
            "--graph-optimization-levels",
            "disable",
            "--output",
        ])
        .arg(&autopilot_dir)
        .arg("--json")
        .env("QUANTFORGE_BENCHMARK_WORKER", &native)
        .env("QUANTFORGE_QUANTIZATION_WORKER", &quantizer)
        .output()
        .expect("Autopilot CLI launches");
    assert!(
        autopilot.status.success(),
        "Autopilot stderr: {}",
        String::from_utf8_lossy(&autopilot.stderr)
    );
    let autopilot_report: serde_json::Value =
        serde_json::from_slice(&autopilot.stdout).expect("Autopilot report");
    assert_eq!(
        autopilot_report["reproducibility"]["workflow"],
        "autopilot-v1"
    );
    assert_eq!(autopilot_report["baseline"]["sample_count"], 1);
    assert_eq!(autopilot_report["candidates"].as_array().unwrap().len(), 3);
    let autopilot_selected = autopilot_report["comparison"]["selected_candidate_id"]
        .as_str()
        .expect("Autopilot reports its measured winner");
    assert!(
        autopilot_selected == "baseline"
            || autopilot_report["candidates"]
                .as_array()
                .unwrap()
                .iter()
                .any(|candidate| {
                    candidate["candidate_id"] == autopilot_selected
                        && candidate["state"] == "feasible"
                }),
        "Autopilot winner must be the baseline or a fully feasible measured candidate"
    );
    let autopilot_comparison = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["compare", "--output"])
        .arg(&autopilot_dir)
        .args(["--experiment"])
        .arg(autopilot_report["experiment_id"].as_str().unwrap())
        .arg("--json")
        .output()
        .expect("Autopilot comparison reload launches");
    assert!(
        autopilot_comparison.status.success(),
        "compare stderr: {}",
        String::from_utf8_lossy(&autopilot_comparison.stderr)
    );
    let reloaded_autopilot: serde_json::Value =
        serde_json::from_slice(&autopilot_comparison.stdout).unwrap();
    assert_eq!(reloaded_autopilot["candidate_count"], 3);
    assert_eq!(
        reloaded_autopilot["process_tree_memory"],
        autopilot_report["process_tree_memory"]
    );
    assert_eq!(
        reloaded_autopilot["comparison"]["selected_candidate_id"], autopilot_selected,
        "persisted comparison must preserve the measured Autopilot winner"
    );
    std::fs::remove_dir_all(root).expect("remove integration run");
}

#[cfg(windows)]
#[test]
fn typed_dataset_runs_through_autopilot_and_persists_restorable_contract() {
    use quantforge_core::dataset::{DatasetInput, DatasetManifest, DatasetSample};
    use quantforge_core::input_contract::{
        ModelTensorElementType as DType, ModelTensorSpec, OutputAdapterV2, TensorContractV2,
        TensorDimension as Dim, TensorLayout as Layout,
    };
    use std::collections::BTreeMap;

    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model = repository.join("native/benchmark-worker/tests/fixtures/typed-two-input.onnx");
    let native =
        repository.join("build/native/benchmark-worker/Release/quantforge-benchmark-worker.exe");
    let root = std::env::temp_dir().join(format!(
        "quantforge-typed-autopilot-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let samples_root = root.join("samples");
    std::fs::create_dir_all(&samples_root).unwrap();
    let model_hash = quantforge_core::artifacts::fingerprint_file(&model)
        .unwrap()
        .0;
    let mut partitions = Vec::new();
    for (split, indices) in [("calibration", vec![0usize, 1]), ("test", vec![2usize, 3])] {
        let mut samples = Vec::new();
        for index in indices {
            let id = format!("row-{index}");
            let left = (index as f32 + 3.0).to_le_bytes();
            let right = (index as i64 + 1).to_le_bytes();
            let left_path = samples_root.join(format!("{id}-left.bin"));
            let right_path = samples_root.join(format!("{id}-right.bin"));
            std::fs::write(&left_path, left).unwrap();
            std::fs::write(&right_path, right).unwrap();
            let left_hash = quantforge_core::artifacts::fingerprint_file(&left_path)
                .unwrap()
                .0;
            let right_hash = quantforge_core::artifacts::fingerprint_file(&right_path)
                .unwrap()
                .0;
            let inputs = BTreeMap::from([
                (
                    "left".into(),
                    DatasetInput {
                        path: format!("samples/{id}-left.bin"),
                        sha256: left_hash.clone(),
                        element_type: DType::Float32,
                        shape: vec![1],
                    },
                ),
                (
                    "right".into(),
                    DatasetInput {
                        path: format!("samples/{id}-right.bin"),
                        sha256: right_hash.clone(),
                        element_type: DType::Int64,
                        shape: vec![1],
                    },
                ),
            ]);
            samples.push(DatasetSample {
                id,
                label: 0,
                input_path: format!("samples/{index}-left.bin"),
                input_sha256: left_hash,
                inputs: Some(inputs),
            });
        }
        partitions.push(DatasetManifest {
            schema_version: 2,
            dataset_id: "typed-two-input-data".into(),
            split: split.into(),
            preprocessing_id: "typed-map-v1".into(),
            samples,
            stream: None,
        });
    }
    let calibration_manifest = &partitions[0];
    let validation_manifest = &partitions[1];
    let contract = TensorContractV2 {
        schema_version: 2,
        inputs: vec![
            ModelTensorSpec {
                name: "left".into(),
                element_type: DType::Float32,
                shape: vec![Dim::Dynamic("batch".into()), Dim::Fixed(1)],
                layout: Layout::Nc,
                source: Some("left_value".into()),
            },
            ModelTensorSpec {
                name: "right".into(),
                element_type: DType::Int64,
                shape: vec![Dim::Dynamic("batch".into()), Dim::Fixed(1)],
                layout: Layout::Nc,
                source: Some("right_value".into()),
            },
        ],
        outputs: vec![
            ModelTensorSpec {
                name: "sum".into(),
                element_type: DType::Float32,
                shape: vec![Dim::Dynamic("batch".into()), Dim::Fixed(1)],
                layout: Layout::Nc,
                source: None,
            },
            ModelTensorSpec {
                name: "scores".into(),
                element_type: DType::Float32,
                shape: vec![Dim::Dynamic("batch".into()), Dim::Fixed(2)],
                layout: Layout::Nc,
                source: None,
            },
        ],
        output_adapter: OutputAdapterV2::Scores {
            tensor: "scores".into(),
            class_dimension: 1,
            labels: vec!["a".into(), "b".into()],
            logits: true,
            top_k: 1,
        },
    };
    std::fs::write(
        root.join("calibration-manifest.json"),
        serde_json::to_vec(calibration_manifest).unwrap(),
    )
    .unwrap();
    std::fs::write(
        root.join("validation-manifest.json"),
        serde_json::to_vec(validation_manifest).unwrap(),
    )
    .unwrap();
    std::fs::write(
        root.join("input-contract.json"),
        serde_json::to_vec(&contract).unwrap(),
    )
    .unwrap();
    std::fs::write(root.join("calibration-contract.json"), serde_json::to_vec(&serde_json::json!({"schema_version":2,"model_sha256":model_hash,"dataset_id":"typed-two-input-data","split":"calibration","quantization_eligible":false,"quantization_reason":"typed test model is inference-only"})).unwrap()).unwrap();
    let run = root.join("experiment");
    let result = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["autopilot", "--model"])
        .arg(&model)
        .args(["--dataset"])
        .arg(&root)
        .args(["--calibration"])
        .arg(root.join("calibration-contract.json"))
        .args(["--validation"])
        .arg(root.join("validation-manifest.json"))
        .args(["--preprocess"])
        .arg(root.join("input-contract.json"))
        .args([
            "--metric",
            "top1-accuracy",
            "--candidates",
            "baseline,static-int8,dynamic-int8",
            "--max-candidates",
            "3",
            "--thread-counts",
            "1",
            "--graph-optimization-levels",
            "disable",
            "--output",
        ])
        .arg(&run)
        .arg("--json")
        .env("QUANTFORGE_BENCHMARK_WORKER", &native)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["baseline"]["top1_accuracy"], 1.0);
    assert_eq!(report["baseline"]["benchmark"]["sample_count"], 500);
    assert_eq!(report["quantization_eligibility"]["eligible"], false);
    assert_eq!(report["reproducibility"]["protocol_version"], 2);
    let store =
        quantforge_core::store::ExperimentStore::open(&run.join("experiments.sqlite")).unwrap();
    let experiment = store
        .get(report["experiment_id"].as_str().unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(experiment.protocol_version, 2);
    assert_eq!(
        experiment.tensor_contract.as_ref().unwrap()["inputs"][1]["element_type"],
        "int64"
    );
    drop(store);
    let reopened =
        quantforge_core::store::ExperimentStore::open(&run.join("experiments.sqlite")).unwrap();
    let restored = reopened.get(&experiment.id).unwrap().unwrap();
    assert_eq!(restored.tensor_contract, experiment.tensor_contract);
    assert_eq!(
        restored.validation_manifest_sha256,
        experiment.validation_manifest_sha256
    );
    let saved = &restored.configuration;
    let rerun_dir = root.join("rerun");
    let rerun = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["autopilot", "--model"])
        .arg(saved["source_model_path"].as_str().unwrap())
        .args(["--dataset"])
        .arg(saved["dataset_root"].as_str().unwrap())
        .args(["--calibration"])
        .arg(saved["calibration_contract_path"].as_str().unwrap())
        .args(["--validation"])
        .arg(saved["validation_manifest_path"].as_str().unwrap())
        .args(["--preprocess"])
        .arg(saved["preprocessing_contract_path"].as_str().unwrap())
        .args([
            "--metric",
            "top1-accuracy",
            "--candidates",
            "baseline,static-int8,dynamic-int8",
            "--max-candidates",
            "3",
            "--thread-counts",
            "1",
            "--graph-optimization-levels",
            "disable",
            "--output",
        ])
        .arg(&rerun_dir)
        .arg("--json")
        .env("QUANTFORGE_BENCHMARK_WORKER", &native)
        .output()
        .unwrap();
    assert!(
        rerun.status.success(),
        "restored run failed: {}",
        String::from_utf8_lossy(&rerun.stderr)
    );
    let rerun_report: serde_json::Value = serde_json::from_slice(&rerun.stdout).unwrap();
    assert_eq!(
        rerun_report["baseline"]["top1_accuracy"],
        report["baseline"]["top1_accuracy"]
    );
    assert_eq!(
        rerun_report["baseline"]["dataset_sha256"],
        report["baseline"]["dataset_sha256"]
    );
    drop(reopened);
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(windows)]
#[test]
fn image_folder_runs_through_prepare_typed_autopilot_and_sqlite() {
    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixture = repository.join("workers/quantization/tests/fixtures/image-classifier");
    let model = fixture.join("image-classifier.onnx");
    let native =
        repository.join("build/native/benchmark-worker/Release/quantforge-benchmark-worker.exe");
    let quantizer = repository.join("build/quantization-package/quantforge-quantization-worker/quantforge-quantization-worker.exe");
    assert!(
        native.is_file(),
        "native worker must be built by the Windows integration-test setup"
    );
    assert!(
        quantizer.is_file(),
        "bundled Python worker must be built by the Windows integration-test setup"
    );
    let root =
        std::env::temp_dir().join(format!("quantforge-image-autopilot-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let contract = serde_json::json!({
        "schema_version": 2,
        "inputs": [{"name":"image","element_type":"float32","shape":["batch",3,1,1],"layout":"nchw","source":"image"}],
        "outputs": [{"name":"scores","element_type":"float32","shape":["batch",2],"layout":"nc"}],
        "output_adapter": {"kind":"scores","tensor":"scores","class_dimension":1,"labels":["cat","dog"],"logits":true,"top_k":1}
    });
    let config = serde_json::json!({"seed":7,"validation_fraction":0.5,"preprocessing":{"kind":"none"},
        "typed_contract":contract,
        "image_preprocessing":{"resize":[1,1],"color":"rgb","layout":"nchw","dtype":"float32","scale":"zero_one"}});
    let config_path = root.join("dataset.json");
    std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
    let prepared_dir = root.join("prepared");
    let prepare = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["dataset", "prepare", "--source"])
        .arg(&fixture)
        .args(["--model"])
        .arg(&model)
        .args(["--config"])
        .arg(&config_path)
        .args(["--output"])
        .arg(&prepared_dir)
        .args(["--worker"])
        .arg(&quantizer)
        .arg("--json")
        .output()
        .expect("image dataset preparation starts");
    assert!(
        prepare.status.success(),
        "{}",
        String::from_utf8_lossy(&prepare.stderr)
    );
    let prepared: serde_json::Value = serde_json::from_slice(&prepare.stdout).unwrap();
    assert_eq!(prepared["sample_count"], 4);
    assert_eq!(prepared["format"], "image_folder");
    let output = root.join("experiment");
    let run = Command::new(env!("CARGO_BIN_EXE_quantforge"))
        .args(["autopilot", "--model"])
        .arg(&model)
        .args(["--dataset"])
        .arg(&prepared_dir)
        .args(["--calibration"])
        .arg(prepared_dir.join("calibration-contract.json"))
        .args(["--validation"])
        .arg(prepared_dir.join("validation-manifest.json"))
        .args(["--preprocess"])
        .arg(prepared_dir.join("input-contract.json"))
        .args([
            "--metric",
            "top1-accuracy",
            "--candidates",
            "baseline,static-int8,dynamic-int8",
            "--max-candidates",
            "3",
            "--thread-counts",
            "1",
            "--graph-optimization-levels",
            "disable",
            "--output",
        ])
        .arg(&output)
        .arg("--json")
        .env("QUANTFORGE_BENCHMARK_WORKER", &native)
        .env("QUANTFORGE_QUANTIZATION_WORKER", &quantizer)
        .output()
        .expect("image Autopilot starts");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(report["baseline"]["top1_accuracy"], 1.0);
    assert_eq!(report["baseline"]["sample_count"], 2);
    assert_eq!(report["quantization_eligibility"]["eligible"], true);
    assert!(
        report["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .any(
                |candidate| candidate["candidate_id"] == "static-int8-qdq-minmax"
                    && candidate["artifact_sha256"].as_str().is_some()
                    && candidate["accuracy"].as_f64() == Some(1.0)
            ),
        "{report:#}"
    );
    assert!(output.join("experiments.sqlite").is_file());
    std::fs::remove_dir_all(root).unwrap();
}
