use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static OPTIMIZE_CANCELLATION: OnceLock<quantforge_core::worker::CancellationToken> =
    OnceLock::new();

// Windows control-handler ABI boundary. The callback only performs an atomic signal.
#[allow(unsafe_code)]
mod windows_console_control {
    #[cfg(windows)]
    use super::OPTIMIZE_CANCELLATION;

    #[cfg(windows)]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(
            handler: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }

    #[cfg(windows)]
    unsafe extern "system" fn optimize_console_handler(event: u32) -> i32 {
        if matches!(event, 0 | 1) {
            if let Some(token) = OPTIMIZE_CANCELLATION.get() {
                token.cancel();
                return 1;
            }
        }
        0
    }

    #[cfg(windows)]
    pub(super) fn register() -> bool {
        // SAFETY: the callback has the required Win32 ABI and does not retain pointers.
        unsafe { SetConsoleCtrlHandler(Some(optimize_console_handler), 1) != 0 }
    }

    #[cfg(not(windows))]
    pub(super) fn register() -> bool {
        true
    }
}

fn install_optimize_cancellation_handler(
    token: quantforge_core::worker::CancellationToken,
) -> Result<(), String> {
    OPTIMIZE_CANCELLATION
        .set(token)
        .map_err(|_| "optimization cancellation handler is already installed".to_owned())?;
    // The handler only flips an atomic cancellation signal; worker cleanup runs
    // on the orchestration thread after the subprocess supervisor observes it.
    if !windows_console_control::register() {
        return Err("could not register the Windows Ctrl+C handler".to_owned());
    }
    Ok(())
}

struct ExperimentDeadline {
    stop: Arc<AtomicBool>,
    watcher: Option<JoinHandle<()>>,
}

impl ExperimentDeadline {
    fn start(token: quantforge_core::worker::CancellationToken, budget: Duration) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let watcher_stop = Arc::clone(&stop);
        let watcher = thread::spawn(move || {
            let started = Instant::now();
            while !watcher_stop.load(Ordering::Acquire) {
                if started.elapsed() >= budget {
                    token.expire_deadline();
                    break;
                }
                thread::sleep(Duration::from_millis(5));
            }
        });
        Self {
            stop,
            watcher: Some(watcher),
        }
    }
}

impl Drop for ExperimentDeadline {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(watcher) = self.watcher.take() {
            let _ = watcher.join();
        }
    }
}

fn main() -> ExitCode {
    let mut arguments = env::args().skip(1);
    match arguments.next().as_deref() {
        Some("--version" | "-V") => {
            println!("quantforge {}", quantforge_core::version());
            ExitCode::SUCCESS
        }
        Some("--help" | "-h") | None => {
            println!("QuantForge offline ONNX optimization workbench

Usage:
  quantforge --version
  quantforge inspect --model PATH [--worker PATH] [--graph] [--quantization-worker PATH] [--json]
  quantforge infer --model PATH --payload JSON [--worker PATH] [--json]
  quantforge profile --model PATH --payload JSON --output DIR [--worker PATH] [--warmup COUNT] [--iterations COUNT] [--json]
  quantforge dataset inspect --source PATH [--config JSON] [--labels PATH] [--worker PATH] [--json]
  quantforge dataset prepare --source PATH --model PATH --config JSON --output DIR [--labels PATH] [--worker PATH] [--json]
  quantforge baseline --model PATH --dataset PATH --preprocess PATH --output DIR [--worker PATH] [--json]
  quantforge evaluate candidate --model PATH --baseline-model PATH --dataset PATH --preprocess PATH --output DIR [--worker PATH] [--json]
  quantforge evaluate tensors --model PATH --manifest PATH --contract PATH --input-root DIR --output DIR [--worker PATH] [--json]
  quantforge evaluate typed --model PATH --manifest PATH --contract PATH --input-root DIR [--worker PATH] [--batch-size COUNT] [--json]
  quantforge compare --output DIR --experiment ID [--json]
  quantforge recover --output DIR [--json]
  quantforge gc --output DIR [--minimum-age-hours HOURS] [--json]
  quantforge quantize dynamic --model PATH --output DIR [--worker PATH] [--per-channel] [--reduce-range] [--op-type NAME] [--exclude-node NAME] [--json]
  quantforge quantize static --model PATH --calibration-contract PATH --validation-manifest PATH --output DIR [--worker PATH] [--format QDQ|QOperator] [--method MinMax|Entropy|Percentile] [--per-channel] [--reduce-range] [--op-type NAME] [--json]
  quantforge optimize --model PATH --dataset CSV --calibration CONTRACT --validation MANIFEST --preprocess PATH --metric top1-accuracy --output DIR [OPTIONS]
  quantforge autopilot --model PATH --dataset CSV --calibration CONTRACT --validation MANIFEST --preprocess PATH --metric top1-accuracy --output DIR [OPTIONS]

Optimize options:
  --max-size SIZE            Default 256MiB; units B, KiB, MiB
  --max-accuracy-loss VALUE  Absolute percentage points, for example 1pp
  --objective p50-latency    Default objective
  --candidates LIST          baseline,static-int8,dynamic-int8 (default: all)
  --max-candidates COUNT     Default 40
  --time-budget DURATION     Default 30m; units s, m, h
  --candidate-timeout DURATION Default 10m per candidate worker stage
  --cancel-file PATH         Desktop cooperative cancellation marker
  --intra-op-threads COUNT   Default 1; cannot exceed detected logical processors
  --thread-counts LIST       Serial sweep, for example 1,2,4; sorted and deduplicated
                              Autopilot defaults to 1 and bounded CPU profiles
  --graph-optimization-level LEVEL  Single graph level; compatibility option
  --graph-optimization-levels LIST  Deterministic search, for example disable,basic,extended,all
  --execution-provider NAME  CPUExecutionProvider only in this build
  --seed INTEGER             Default 42");
            ExitCode::SUCCESS
        }
        Some("inspect") => {
            let options: Vec<String> = arguments.collect();
            match inspect_command(&options) {
                Ok(()) => ExitCode::SUCCESS,
                Err((code, message)) => {
                    eprintln!("{message}");
                    ExitCode::from(code)
                }
            }
        }
        Some("infer") => {
            let options: Vec<String> = arguments.collect();
            match typed_infer_command(&options) {
                Ok(()) => ExitCode::SUCCESS,
                Err((code, message)) => {
                    eprintln!("{message}");
                    ExitCode::from(code)
                }
            }
        }
        Some("profile") => {
            let options: Vec<String> = arguments.collect();
            match typed_profile_command(&options) {
                Ok(()) => ExitCode::SUCCESS,
                Err((code, message)) => {
                    eprintln!("{message}");
                    ExitCode::from(code)
                }
            }
        }
        Some("baseline") => {
            let options: Vec<String> = arguments.collect();
            match baseline_command(&options) {
                Ok(()) => ExitCode::SUCCESS,
                Err((code, message)) => {
                    eprintln!("{message}");
                    ExitCode::from(code)
                }
            }
        }
        Some("evaluate") => {
            let options: Vec<String> = arguments.collect();
            let result = match options.first().map(String::as_str) {
                Some("tensors") => evaluate_tensor_manifest_command(&options),
                Some("typed") => evaluate_typed_manifest_command(&options),
                _ => evaluate_command(&options),
            };
            match result {
                Ok(()) => ExitCode::SUCCESS,
                Err((code, message)) => {
                    eprintln!("{message}");
                    ExitCode::from(code)
                }
            }
        }
        Some("compare") => {
            let options: Vec<String> = arguments.collect();
            match compare_command(&options) {
                Ok(()) => ExitCode::SUCCESS,
                Err((code, message)) => {
                    eprintln!("{message}");
                    ExitCode::from(code)
                }
            }
        }
        Some("recover") => {
            let options: Vec<String> = arguments.collect();
            match recover_command(&options) {
                Ok(()) => ExitCode::SUCCESS,
                Err((code, message)) => {
                    eprintln!("{message}");
                    ExitCode::from(code)
                }
            }
        }
        Some("gc") => {
            let options: Vec<String> = arguments.collect();
            match gc_command(&options) {
                Ok(()) => ExitCode::SUCCESS,
                Err((code, message)) => {
                    eprintln!("{message}");
                    ExitCode::from(code)
                }
            }
        }
        Some("quantize") => {
            let options: Vec<String> = arguments.collect();
            match quantize_command(&options) {
                Ok(()) => ExitCode::SUCCESS,
                Err((code, message)) => {
                    eprintln!("{message}");
                    ExitCode::from(code)
                }
            }
        }
        Some("dataset") => {
            let options: Vec<String> = arguments.collect();
            match dataset_command(&options) {
                Ok(()) => ExitCode::SUCCESS,
                Err((code, message)) => {
                    eprintln!("{message}");
                    ExitCode::from(code)
                }
            }
        }
        Some("optimize") => {
            let options: Vec<String> = arguments.collect();
            match optimize_command(&options) {
                Ok(()) => ExitCode::SUCCESS,
                Err((code, message)) => {
                    eprintln!("{message}");
                    ExitCode::from(code)
                }
            }
        }
        Some("autopilot") => {
            let options: Vec<String> = arguments.collect();
            match autopilot_command(&options) {
                Ok(()) => ExitCode::SUCCESS,
                Err((code, message)) => {
                    eprintln!("{message}");
                    ExitCode::from(code)
                }
            }
        }
        Some(argument) => {
            eprintln!("unknown argument: {argument}\ntry 'quantforge --help'");
            ExitCode::from(2)
        }
    }
}

fn optimize_command(options: &[String]) -> Result<(), (u8, String)> {
    optimization_command(options, "optimize-v1")
}

fn autopilot_command(options: &[String]) -> Result<(), (u8, String)> {
    optimization_command(options, "autopilot-v1")
}

fn optimization_command(options: &[String], workflow: &str) -> Result<(), (u8, String)> {
    let mut config_args = Vec::new();
    let mut worker_override = None;
    let mut cancellation_marker = None;
    let mut json_output = false;
    let mut index = 0;
    while index < options.len() {
        match options[index].as_str() {
            "--json" if !json_output => {
                json_output = true;
                index += 1;
            }
            "--json" => return Err((2, "--json was provided more than once".into())),
            "--worker" => {
                let value = options
                    .get(index + 1)
                    .filter(|value| !value.is_empty() && !value.starts_with("--"))
                    .ok_or_else(|| (2, "--worker requires a path".into()))?;
                if worker_override.replace(PathBuf::from(value)).is_some() {
                    return Err((2, "--worker was provided more than once".into()));
                }
                index += 2;
            }
            "--cancel-file" => {
                let value = options
                    .get(index + 1)
                    .filter(|value| !value.is_empty() && !value.starts_with("--"))
                    .ok_or_else(|| (2, "--cancel-file requires a path".to_owned()))?;
                if cancellation_marker.replace(PathBuf::from(value)).is_some() {
                    return Err((2, "--cancel-file was provided more than once".into()));
                }
                index += 2;
            }
            _ => {
                config_args.push(options[index].clone());
                if let Some(value) = options.get(index + 1) {
                    config_args.push(value.clone());
                    index += 2;
                } else {
                    index += 1;
                }
            }
        }
    }
    let mut config = quantforge_autopilot::config::OptimizationConfig::parse_args(&config_args)
        .map_err(|error| (2, format!("invalid optimize configuration: {error}")))?;
    if workflow == "autopilot-v1" {
        let host = quantforge_core::hardware::detect();
        config
            .apply_autopilot_defaults(host.physical_cores, host.logical_processors)
            .map_err(|error| (2, format!("invalid Autopilot configuration: {error}")))?;
    }
    let cancellation = quantforge_core::worker::CancellationToken::default();
    install_optimize_cancellation_handler(cancellation.clone()).map_err(|error| (3, error))?;
    let watcher =
        cancellation_marker.map(|path| watch_cancellation_file(path, cancellation.clone()));
    let result = execute_optimization(
        &config,
        worker_override,
        json_output,
        &cancellation,
        workflow,
    );
    cancellation.cancel();
    if let Some(watcher) = watcher {
        let _ = watcher.join();
    }
    result
}

fn watch_cancellation_file(
    path: PathBuf,
    token: quantforge_core::worker::CancellationToken,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        while !token.is_cancelled() {
            if path.is_file() {
                token.cancel();
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    })
}

fn validate_tensor_calibration_contract(
    calibration: &serde_json::Value,
    evaluation: &quantforge_core::input_contract::InputContractV1,
    validation: &quantforge_core::dataset::DatasetManifest,
    model: &std::path::Path,
) -> Result<(), String> {
    use quantforge_core::dataset::{DatasetManifest, DatasetSample};
    let shared: quantforge_core::input_contract::InputContractV1 = serde_json::from_value(
        calibration
            .get("input_contract")
            .cloned()
            .ok_or("missing shared calibration contract")?,
    )
    .map_err(|error| format!("invalid shared calibration contract: {error}"))?;
    shared
        .validate()
        .map_err(|error| format!("invalid shared calibration contract: {error}"))?;
    let preprocessing_id = calibration
        .get("preprocessing")
        .and_then(|value| value.get("id"))
        .and_then(serde_json::Value::as_str)
        .ok_or("missing calibration preprocessing ID")?;
    let dataset_id = calibration
        .get("dataset_id")
        .and_then(serde_json::Value::as_str)
        .ok_or("missing calibration dataset ID")?;
    let split = calibration
        .get("split")
        .and_then(serde_json::Value::as_str)
        .ok_or("missing calibration split")?;
    let model_hash = quantforge_core::artifacts::fingerprint_file(model)
        .map_err(|error| {
            format!("could not fingerprint model for calibration validation: {error}")
        })?
        .0;
    if calibration
        .get("model_sha256")
        .and_then(serde_json::Value::as_str)
        != Some(&model_hash)
    {
        return Err("calibration contract model SHA-256 does not match the source model".into());
    }
    if shared.preprocessing.id != preprocessing_id
        || shared.dataset_id != dataset_id
        || shared.partition != split
        || shared.dataset_id != evaluation.dataset_id
        || shared.tensors != evaluation.tensors
        || shared.feature_order != evaluation.feature_order
        || shared.feature_names != evaluation.feature_names
        || shared.preprocessing != evaluation.preprocessing
        || shared.missing_values != evaluation.missing_values
        || shared.categorical_encodings != evaluation.categorical_encodings
    {
        return Err("calibration and evaluation tensor/preprocessing metadata must match (apart from partition and target labels)".into());
    }
    let rows = calibration
        .get("samples")
        .and_then(serde_json::Value::as_array)
        .ok_or("calibration samples are missing")?;
    let samples = rows
        .iter()
        .map(|row| {
            let id = row
                .get("id")
                .and_then(serde_json::Value::as_str)
                .ok_or("calibration sample ID is missing")?;
            let hash = row
                .get("input_sha256")
                .and_then(serde_json::Value::as_str)
                .ok_or("calibration sample hash is missing")?;
            Ok(DatasetSample {
                id: id.into(),
                label: 0,
                input_path: format!("calibration/{id}.bin"),
                input_sha256: hash.into(),
                inputs: None,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let calibration_manifest = DatasetManifest {
        schema_version: 1,
        dataset_id: dataset_id.into(),
        split: split.into(),
        preprocessing_id: preprocessing_id.into(),
        samples,
        stream: None,
    };
    quantforge_core::dataset::ensure_disjoint_splits(&calibration_manifest, validation)
        .map_err(|error| error.to_string())
}

fn execute_optimization(
    config: &quantforge_autopilot::config::OptimizationConfig,
    quantization_worker_override: Option<PathBuf>,
    json_output: bool,
    cancellation: &quantforge_core::worker::CancellationToken,
    workflow: &str,
) -> Result<(), (u8, String)> {
    // This command intentionally dispatches through the established Rust worker,
    // evaluation, artifact-store and comparison APIs; it does not run inference itself.
    optimization_pipeline(
        config,
        quantization_worker_override,
        json_output,
        cancellation,
        workflow,
    )
}

fn optimization_pipeline(
    config: &quantforge_autopilot::config::OptimizationConfig,
    quantization_worker_override: Option<PathBuf>,
    json_output: bool,
    cancellation: &quantforge_core::worker::CancellationToken,
    workflow: &str,
) -> Result<(), (u8, String)> {
    use quantforge_autopilot::comparison::{
        compare_candidates, persist_candidate_records, BenchmarkConfiguration, CandidateRecord,
        CandidateState, HardwareProfile,
    };
    use quantforge_core::store::{ExperimentSpec, ExperimentStatus};
    let detected_hardware = quantforge_core::hardware::detect();
    if let Some(unsupported) = config
        .thread_counts
        .iter()
        .find(|threads| **threads > detected_hardware.logical_processors)
    {
        return Err((
            2,
            format!(
                "thread count {unsupported} exceeds the detected {} logical processors",
                detected_hardware.logical_processors
            ),
        ));
    }
    let output = &config.output_dir;
    std::fs::create_dir_all(output).map_err(|error| (3, error.to_string()))?;
    let output = output
        .canonicalize()
        .map_err(|error| (3, error.to_string()))?;
    let model = config
        .model_path
        .canonicalize()
        .map_err(|error| (3, error.to_string()))?;
    let dataset = config
        .validation_dataset_path
        .canonicalize()
        .map_err(|error| (3, error.to_string()))?;
    let calibration = config
        .calibration_manifest_path
        .canonicalize()
        .map_err(|error| (3, error.to_string()))?;
    let validation = config
        .validation_manifest_path
        .canonicalize()
        .map_err(|error| (3, error.to_string()))?;
    let preprocessing = config
        .preprocessing_path
        .canonicalize()
        .map_err(|error| (3, error.to_string()))?;
    let calibration_json: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&calibration).map_err(|error| (3, error.to_string()))?,
    )
    .map_err(|error| (2, format!("invalid calibration JSON: {error}")))?;
    let image_static_eligible = calibration_json
        .get("quantization_kind")
        .and_then(serde_json::Value::as_str)
        == Some("image_static_int8_v1")
        && calibration_json
            .get("quantization_eligible")
            .and_then(serde_json::Value::as_bool)
            == Some(true);
    let stream_static_eligible = calibration_json
        .get("quantization_kind")
        .and_then(serde_json::Value::as_str)
        == Some("bounded_stream_reservoir_v1")
        && calibration_json
            .get("quantization_eligible")
            .and_then(serde_json::Value::as_bool)
            == Some(true);
    if calibration_json.get("input_contract").is_none()
        && !(calibration_json
            .get("schema_version")
            .and_then(serde_json::Value::as_u64)
            == Some(2)
            && calibration_json
                .get("quantization_eligible")
                .and_then(serde_json::Value::as_bool)
                == Some(false))
        && !image_static_eligible
        && !stream_static_eligible
    {
        return Err((2, "optimize requires calibration InputContractV1".into()));
    }
    let manifest: quantforge_core::dataset::DatasetManifest = serde_json::from_slice(
        &std::fs::read(&validation).map_err(|error| (3, error.to_string()))?,
    )
    .map_err(|error| (2, format!("invalid validation manifest: {error}")))?;
    let prep_json: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&preprocessing).map_err(|error| (3, error.to_string()))?,
    )
    .map_err(|error| (2, format!("invalid preprocessing JSON: {error}")))?;
    let typed_contract = if prep_json
        .get("schema_version")
        .and_then(serde_json::Value::as_u64)
        == Some(2)
    {
        let contract: quantforge_core::input_contract::TensorContractV2 = serde_json::from_slice(
            &std::fs::read(&preprocessing).map_err(|error| (3, error.to_string()))?,
        )
        .map_err(|error| (2, format!("invalid typed evaluation contract: {error}")))?;
        contract
            .validate()
            .map_err(|error| (2, format!("invalid typed evaluation contract: {error}")))?;
        Some(contract)
    } else {
        None
    };
    let tensor_contract = if prep_json
        .get("schema_version")
        .and_then(serde_json::Value::as_u64)
        == Some(1)
    {
        let contract: quantforge_core::input_contract::InputContractV1 = serde_json::from_slice(
            &std::fs::read(&preprocessing).map_err(|error| (3, error.to_string()))?,
        )
        .map_err(|error| (2, format!("invalid evaluation InputContractV1: {error}")))?;
        contract
            .validate()
            .map_err(|error| (2, format!("invalid evaluation InputContractV1: {error}")))?;
        Some(contract)
    } else {
        None
    };
    if let Some(contract) = &typed_contract {
        let source_hash = quantforge_core::artifacts::fingerprint_file(&model)
            .map_err(|error| (3, error.to_string()))?
            .0;
        if calibration_json
            .get("model_sha256")
            .and_then(serde_json::Value::as_str)
            != Some(&source_hash)
            || calibration_json
                .get("dataset_id")
                .and_then(serde_json::Value::as_str)
                != Some(manifest.dataset_id.as_str())
            || calibration_json
                .get("split")
                .and_then(serde_json::Value::as_str)
                != Some("calibration")
            || (calibration_json
                .get("quantization_eligible")
                .and_then(serde_json::Value::as_bool)
                != Some(false)
                && !image_static_eligible
                && !stream_static_eligible)
        {
            return Err((
                2,
                "typed calibration provenance is invalid or is not marked quantization-ineligible"
                    .into(),
            ));
        }
        if contract.inputs.is_empty() || !matches!(manifest.schema_version, 2 | 3) {
            return Err((
                2,
                "typed optimization requires a schema-v2 named-tensor validation manifest".into(),
            ));
        }
        if (image_static_eligible
            && (contract.inputs.len() != 1
                || contract.inputs[0].element_type
                    != quantforge_core::input_contract::ModelTensorElementType::Float32
                || calibration_json
                    .get("tensors")
                    .and_then(serde_json::Value::as_array)
                    .map_or(true, |tensors| tensors.len() != 1)))
            || (stream_static_eligible
                && (contract.inputs.is_empty()
                    || contract.inputs.iter().any(|input| {
                        input.element_type
                            != quantforge_core::input_contract::ModelTensorElementType::Float32
                    })
                    || calibration_json
                        .get("tensors")
                        .and_then(serde_json::Value::as_array)
                        .map_or(true, |tensors| tensors.len() != contract.inputs.len())))
        {
            return Err((
                2,
                "image static INT8 requires exactly one float32 image tensor".into(),
            ));
        }
        let data_root = preprocessing.parent().unwrap_or(&dataset);
        (if manifest.stream.is_some() {
            manifest.verify_stream_storage(data_root).map(|_| ())
        } else {
            manifest.verify_typed_inputs(data_root).map(|_| ())
        })
        .map_err(|error| {
            (
                2,
                format!("typed validation payload verification failed: {error}"),
            )
        })?;
        let calibration_manifest_path = calibration
            .parent()
            .unwrap_or(&calibration)
            .join("calibration-manifest.json");
        let calibration_manifest: quantforge_core::dataset::DatasetManifest =
            serde_json::from_slice(
                &std::fs::read(&calibration_manifest_path).map_err(|error| {
                    (2, format!("typed calibration manifest is missing: {error}"))
                })?,
            )
            .map_err(|error| (2, format!("typed calibration manifest is invalid: {error}")))?;
        if calibration_manifest.dataset_id != manifest.dataset_id
            || calibration_manifest.preprocessing_id != manifest.preprocessing_id
            || calibration_manifest.split != "calibration"
        {
            return Err((
                2,
                "typed calibration and validation provenance do not match".into(),
            ));
        }
        (if calibration_manifest.stream.is_some() {
            calibration_manifest
                .verify_stream_storage(data_root)
                .map(|_| ())
        } else {
            calibration_manifest
                .verify_typed_inputs(data_root)
                .map(|_| ())
        })
        .map_err(|error| {
            (
                2,
                format!("typed calibration payload verification failed: {error}"),
            )
        })?;
        quantforge_core::dataset::ensure_disjoint_splits(&calibration_manifest, &manifest)
            .map_err(|error| {
                (
                    2,
                    format!("typed calibration and validation splits overlap: {error}"),
                )
            })?;
        for spec in &contract.inputs {
            if calibration_manifest.samples.iter().chain(manifest.samples.iter()).any(|sample| {
                sample.inputs.as_ref().and_then(|inputs| inputs.get(&spec.name)).map_or(true, |input| {
                    input.element_type != spec.element_type
                        || input.shape.len() + 1 != spec.shape.len()
                        || input.shape.iter().zip(&spec.shape[1..]).any(|(actual, dimension)|
                            matches!(dimension, quantforge_core::input_contract::TensorDimension::Fixed(expected) if *actual != u64::from(*expected)))
                })
            }) {
                return Err((2, format!("saved mapping for input '{}' does not match calibration and validation tensors", spec.name)));
            }
        }
    }
    if let Some(evaluation_contract) = &tensor_contract {
        validate_tensor_calibration_contract(
            &calibration_json,
            evaluation_contract,
            &manifest,
            &model,
        )
        .map_err(|error| {
            (
                2,
                format!("calibration and held-out tensor contracts disagree: {error}"),
            )
        })?;
    }
    let prep_id = match (&tensor_contract, &typed_contract) {
        (Some(contract), _) => contract.preprocessing.id.as_str(),
        (_, Some(_)) => manifest.preprocessing_id.as_str(),
        _ => prep_json
            .get("id")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| (2, "preprocessing id is missing".into()))?,
    };
    if manifest.split != "test" || manifest.preprocessing_id != prep_id {
        return Err((
            2,
            "validation manifest must be the held-out test split with matching preprocessing"
                .into(),
        ));
    }
    if tensor_contract.is_some() {
        manifest.verify_inputs(&dataset).map_err(|error| {
            (
                2,
                format!("held-out tensor inputs do not match their manifest: {error}"),
            )
        })?;
    } else if typed_contract.is_none() {
        quantforge_core::evaluation::validate_uci_optdigits_manifest(&dataset, &manifest).map_err(
            |error| {
                (
                    2,
                    format!("held-out dataset does not match its manifest: {error}"),
                )
            },
        )?;
    }
    let native = locate_worker(None)?;
    let quantizer = if typed_contract.is_some() && !image_static_eligible && !stream_static_eligible
    {
        std::path::PathBuf::new()
    } else {
        locate_quantization_worker(quantization_worker_override)?
    };
    let cwd = env::current_dir().map_err(|error| (3, error.to_string()))?;
    let store = quantforge_core::store::ExperimentStore::open(&output.join("experiments.sqlite"))
        .map_err(|error| (3, error.to_string()))?;
    let artifacts = quantforge_core::artifacts::ArtifactStore::open(&output.join("artifacts"))
        .map_err(|error| (3, error.to_string()))?;
    let source_artifact = artifacts
        .ingest(&model)
        .map_err(|error| (3, error.to_string()))?;
    let (calibration_hash, _) = quantforge_core::artifacts::fingerprint_file(&calibration)
        .map_err(|error| (3, error.to_string()))?;
    let (validation_hash, _) = quantforge_core::artifacts::fingerprint_file(&validation)
        .map_err(|error| (3, error.to_string()))?;
    let dataset_hash = if tensor_contract.is_some() || typed_contract.is_some() {
        manifest.sha256().map_err(|error| (2, error.to_string()))?
    } else {
        quantforge_core::artifacts::fingerprint_file(&dataset)
            .map_err(|error| (3, error.to_string()))?
            .0
    };
    let experiment_id = format!(
        "optimize-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    );
    let experiment = store.create(&ExperimentSpec {
        id: experiment_id.clone(),
        configuration: serde_json::json!({"workflow":workflow,"objective":"p50-latency","search_strategy":"deterministic-runtime-family-grid-v2","execution_provider":config.execution_provider,"candidate_families":config.candidate_families,"thread_counts":config.thread_counts,"graph_optimization_levels":config.graph_optimization_levels,"max_artifact_bytes":config.max_artifact_bytes,"max_accuracy_loss":config.constraints().max_accuracy_loss,"source_model_path":model,"dataset_root":preprocessing.parent().unwrap_or(&dataset),"calibration_contract_path":calibration,"validation_manifest_path":validation,"preprocessing_contract_path":preprocessing,"calibration_sha256":calibration_hash,"validation_manifest_sha256":validation_hash,"validation_dataset_sha256":dataset_hash,"preprocessing_id":prep_id,"preprocessing_config":{"preprocessing_id":prep_id,"typed_input_mappings":calibration_json.get("inputs"),"calibration_sampling":calibration_json.get("preprocessing").and_then(|value| value.get("metadata")).and_then(|value| value.get("sampling"))},"tensor_contract":typed_contract,"calibration_quantization_eligible":calibration_json.get("quantization_eligible"),"calibration_quantization_reason":calibration_json.get("quantization_reason"),"seed":config.seed,"max_candidates":config.max_candidates,"time_budget_seconds":config.time_budget_seconds,"candidate_timeout_seconds":config.candidate_timeout_seconds}),
        source_model_sha256: source_artifact.sha256.clone(), validation_manifest_sha256: validation_hash.clone(), calibration_manifest_sha256: Some(calibration_hash.clone()),
    }).map_err(|error| (3, format!("could not create experiment: {error}")))?;
    store
        .attach_artifact(&artifacts, &experiment.id, "source-model", &source_artifact)
        .map_err(|error| (3, format!("could not attach source model: {error}")))?;
    store
        .transition(
            &experiment.id,
            ExperimentStatus::Running,
            &serde_json::json!({"stage":"baseline"}),
        )
        .map_err(|error| (3, error.to_string()))?;
    let (memory_monitor, memory_start_error) =
        match quantforge_core::process_memory::ProcessTreeMonitor::start() {
            Ok(monitor) => (Some(monitor), None),
            Err(error) => (None, Some(error.to_string())),
        };
    let started = Instant::now();
    let deadline = ExperimentDeadline::start(
        cancellation.clone(),
        Duration::from_secs(config.time_budget_seconds),
    );
    let run = (|| -> Result<serde_json::Value, (u8, String)> {
        let baseline_timeout = remaining_duration(started, config.time_budget_seconds);
        let baseline = quantforge_core::evaluation::evaluate_supported_manifest_top1_controlled(
            &model,
            None,
            quantforge_core::evaluation::ManifestEvaluationContext {
                dataset_or_input_root: &dataset,
                preprocessing_document: &preprocessing,
                manifest: &manifest,
                worker: &native,
                working_directory: &cwd,
                control: quantforge_core::evaluation::EvaluationControl {
                    cancellation,
                    timeout: baseline_timeout,
                    intra_op_threads: config.thread_counts[0] as usize,
                    graph_optimization_level: &config.graph_optimization_levels[0],
                },
            },
        )
        .map_err(|error| (3, format!("baseline evaluation failed: {error}")))?;
        if baseline.dataset_id != manifest.dataset_id
            || baseline.dataset_split != manifest.split
            || baseline.preprocessing_id != manifest.preprocessing_id
            || baseline.sample_count
                != manifest
                    .stream
                    .as_ref()
                    .map_or(manifest.samples.len() as u64, |stream| stream.sample_count)
                    as usize
        {
            return Err((
                2,
                "held-out CSV and manifest provenance or sample count disagree".into(),
            ));
        }
        let benchmark = |report: &quantforge_core::evaluation::Top1Report| BenchmarkConfiguration {
            intra_op_threads: report.benchmark.intra_op_threads as u32,
            warmup_count: report.benchmark.warmup_runs as u32,
            round_count: report.benchmark.rounds as u32,
            runs_per_round: report.benchmark.runs_per_round as u32,
            input_workload_sha256: report.dataset_sha256.clone(),
            graph_optimization_level: report.benchmark.graph_optimization_level.clone(),
        };
        let hardware = |report: &quantforge_core::evaluation::Top1Report| {
            let detected = quantforge_core::hardware::detect();
            HardwareProfile {
                cpu_vendor: detected.cpu_vendor.unwrap_or_else(|| "unknown".into()),
                cpu_model: detected
                    .cpu_model
                    .unwrap_or_else(|| report.benchmark.cpu.clone()),
                logical_processors: detected.logical_processors,
                instruction_sets: detected.instruction_sets,
                operating_system: report.benchmark.os.clone(),
                onnxruntime_version: report.benchmark.runtime_version.clone(),
                execution_provider: report.benchmark.execution_provider.clone(),
                available_execution_providers: report
                    .benchmark
                    .available_execution_providers
                    .clone(),
                physical_cores: detected.physical_cores,
                installed_memory_bytes: detected.installed_memory_bytes,
                available_memory_bytes: detected.available_memory_bytes,
                windows_version: detected.windows_version,
                avx2: detected.avx2,
                avx512: detected.avx512,
                vnni: detected.vnni,
            }
        };
        let mut records = vec![CandidateRecord {
            candidate_id: "baseline".into(),
            parent_model_id: "baseline".into(),
            transformation_configuration:
                serde_json::json!({"benchmark_intra_op_threads":config.thread_counts[0],"graph_optimization_level":config.graph_optimization_levels[0]})
                    .to_string(),
            artifact_sha256: Some(baseline.model_sha256.clone()),
            artifact_bytes: Some(baseline.onnx_file_bytes + baseline.external_tensor_data_bytes),
            artifact_size_complete: baseline.artifact_size_complete,
            baseline_accuracy: Some(baseline.top1_accuracy),
            accuracy: Some(baseline.top1_accuracy),
            accuracy_degradation: Some(0.0),
            median_latency_us: Some(baseline.benchmark.p50_latency_ms * 1000.0),
            p95_latency_us: Some(baseline.benchmark.p95_latency_ms * 1000.0),
            benchmark_sample_count: Some(baseline.benchmark.sample_count),
            finalist_remeasurement_count: 0,
            benchmark_configuration: Some(benchmark(&baseline)),
            hardware_profile: Some(hardware(&baseline)),
            constraint_outcomes: Vec::new(),
            rejection_reasons: Vec::new(),
            state: CandidateState::Validated,
        }];
        let baseline_variants = measure_configuration_variants(
            &records[0],
            &config.thread_counts,
            &config.graph_optimization_levels,
            cancellation,
            &benchmark,
            &hardware,
            |threads, graph_level| {
                quantforge_core::evaluation::evaluate_supported_manifest_top1_controlled(
                    &model,
                    None,
                    quantforge_core::evaluation::ManifestEvaluationContext {
                        dataset_or_input_root: &dataset,
                        preprocessing_document: &preprocessing,
                        manifest: &manifest,
                        worker: &native,
                        working_directory: &cwd,
                        control: quantforge_core::evaluation::EvaluationControl {
                            cancellation,
                            timeout: remaining_duration(started, config.time_budget_seconds),
                            intra_op_threads: threads as usize,
                            graph_optimization_level: graph_level,
                        },
                    },
                )
            },
        );
        records.extend(baseline_variants);
        persist_candidate_records(&store, &experiment.id, &records)
            .map_err(|error| (3, error.to_string()))?;
        let base_report_path = output.join("baseline.json");
        std::fs::write(
            &base_report_path,
            serde_json::to_vec_pretty(&baseline).map_err(|error| (3, error.to_string()))?,
        )
        .map_err(|error| (3, error.to_string()))?;
        let base_report = artifacts
            .ingest(&base_report_path)
            .map_err(|error| (3, error.to_string()))?;
        store
            .attach_artifact(&artifacts, &experiment.id, "baseline-report", &base_report)
            .map_err(|error| (3, error.to_string()))?;
        store.record_event(&experiment.id, &serde_json::json!({"candidate_id":"baseline","stage":"validated","accuracy":baseline.top1_accuracy,"sample_count":baseline.sample_count})).map_err(|error| (3, error.to_string()))?;
        let mut candidate_model_path = None;
        let mut dynamic_candidate_model_path = None;
        if config
            .candidate_families
            .iter()
            .any(|family| family == "static-int8")
            && (typed_contract.is_none() || image_static_eligible || stream_static_eligible)
        {
            let candidate_started = Instant::now();
            let candidate_id = "static-int8-qdq-minmax".to_owned();
            let static_ops = if image_static_eligible || stream_static_eligible {
                vec!["Conv".to_owned(), "MatMul".to_owned(), "Gemm".to_owned()]
            } else {
                vec!["MatMul".to_owned(), "Gemm".to_owned()]
            };
            let mut transformation = serde_json::json!({"method":"static_int8","quant_format":"QDQ","calibration_method":"MinMax","per_channel":false,"reduce_range":false,"op_types_to_quantize":static_ops});
            let mut candidate = CandidateRecord {
                candidate_id: candidate_id.clone(),
                parent_model_id: source_artifact.sha256.clone(),
                transformation_configuration: serde_json::to_string(&transformation)
                    .map_err(|error| (3, error.to_string()))?,
                artifact_sha256: None,
                artifact_bytes: None,
                artifact_size_complete: false,
                baseline_accuracy: Some(baseline.top1_accuracy),
                accuracy: None,
                accuracy_degradation: None,
                median_latency_us: None,
                p95_latency_us: None,
                benchmark_sample_count: None,
                finalist_remeasurement_count: 0,
                benchmark_configuration: None,
                hardware_profile: None,
                constraint_outcomes: Vec::new(),
                rejection_reasons: Vec::new(),
                state: CandidateState::Pending,
            };
            records.push(candidate.clone());
            let static_index = records.len() - 1;
            persist_candidate_records(&store, &experiment.id, &records)
                .map_err(|error| (3, error.to_string()))?;
            store
                .record_event(
                    &experiment.id,
                    &serde_json::json!({"candidate_id":candidate_id,"stage":"pending"}),
                )
                .map_err(|error| (3, error.to_string()))?;
            let candidate_dir = output.join("candidates").join("static-int8");
            std::fs::create_dir_all(&candidate_dir).map_err(|error| (3, error.to_string()))?;
            let candidate_dir = candidate_dir
                .canonicalize()
                .map_err(|error| (3, error.to_string()))?;
            candidate.state = CandidateState::Running;
            candidate.transformation_configuration = thread_configuration(
                &candidate.transformation_configuration,
                config.thread_counts[0],
                &config.graph_optimization_levels[0],
            );
            records[static_index] = candidate.clone();
            persist_candidate_records(&store, &experiment.id, &records)
                .map_err(|error| (3, error.to_string()))?;
            store
                .record_event(
                    &experiment.id,
                    &serde_json::json!({"candidate_id":candidate_id,"stage":"quantizing"}),
                )
                .map_err(|error| (3, error.to_string()))?;
            if cancellation.is_cancelled() {
                candidate.state = interrupted_candidate_state(cancellation);
                candidate
                    .rejection_reasons
                    .push(interruption_reason(cancellation));
            } else if started.elapsed().as_secs() >= config.time_budget_seconds {
                cancellation.expire_deadline();
                candidate.state = CandidateState::TimedOut;
                candidate
                    .rejection_reasons
                    .push("time budget expired before candidate generation".into());
            } else {
                let worker_timeout = remaining_candidate_duration(
                    candidate_started,
                    started,
                    config.time_budget_seconds,
                    config.candidate_timeout_seconds,
                );
                let quantizer = quantforge_core::worker::WorkerSpec::new(quantizer.clone(), &cwd)
                    .timeout(worker_timeout);
                let mut static_settings =
                    quantforge_core::quantization::StaticQuantizationSettings::default();
                if image_static_eligible || stream_static_eligible {
                    static_settings.op_types_to_quantize =
                        vec!["Conv".into(), "MatMul".into(), "Gemm".into()];
                }
                let conversion = quantforge_core::quantization::run_static_quantization(
                    &quantizer,
                    cancellation,
                    &model,
                    &calibration,
                    &validation,
                    &candidate_dir,
                    &static_settings,
                );
                match conversion {
                    Ok(result) => {
                        candidate_model_path = Some(result.model_path.clone());
                        transformation["calibration_sample_count"] =
                            result.calibration_sample_count.into();
                        transformation["calibration_contract_sha256"] =
                            result.calibration_contract_sha256.clone().into();
                        transformation["preprocessing_id"] = result.preprocessing_id.clone().into();
                        transformation["onnxruntime_version"] =
                            result.runtime_version.clone().into();
                        transformation["quantized_node_types"] =
                            serde_json::json!(result.quantized_node_types.clone());
                        candidate.transformation_configuration =
                            serde_json::to_string(&transformation)
                                .map_err(|error| (3, error.to_string()))?;
                        candidate.artifact_sha256 = Some(result.model_sha256.clone());
                        candidate.artifact_bytes = Some(result.model_bytes);
                        candidate.artifact_size_complete = true;
                        let quantization_report_path = candidate_dir.join("quantization.json");
                        std::fs::write(
                            &quantization_report_path,
                            serde_json::to_vec_pretty(&result)
                                .map_err(|error| (3, error.to_string()))?,
                        )
                        .map_err(|error| (3, error.to_string()))?;
                        let quantization_report_artifact = artifacts
                            .ingest(&quantization_report_path)
                            .map_err(|error| (3, error.to_string()))?;
                        store
                            .attach_artifact(
                                &artifacts,
                                &experiment.id,
                                "candidate-static-int8-quantization",
                                &quantization_report_artifact,
                            )
                            .map_err(|error| (3, error.to_string()))?;
                        store.record_event(&experiment.id, &serde_json::json!({"candidate_id":candidate_id,"stage":"validating","quantized_node_types":result.quantized_node_types})).map_err(|error| (3, error.to_string()))?;
                        match quantforge_core::evaluation::evaluate_supported_manifest_top1_controlled(
                            &result.model_path,
                            Some(&model),
                            quantforge_core::evaluation::ManifestEvaluationContext {
                                dataset_or_input_root: &dataset,
                                preprocessing_document: &preprocessing,
                                manifest: &manifest,
                                worker: &native,
                                working_directory: &cwd,
                                control: quantforge_core::evaluation::EvaluationControl {
                                    cancellation,
                                    timeout: remaining_candidate_duration(candidate_started, started, config.time_budget_seconds, config.candidate_timeout_seconds),
                                    intra_op_threads: config.thread_counts[0] as usize,
                                    graph_optimization_level: &config.graph_optimization_levels[0],
                                },
                            },
                        ) {
                            Ok(report) => {
                                candidate.artifact_sha256 = Some(report.model_sha256.clone());
                                candidate.artifact_bytes = Some(
                                    report.onnx_file_bytes + report.external_tensor_data_bytes,
                                );
                                candidate.artifact_size_complete = report.artifact_size_complete;
                                candidate.accuracy = Some(report.top1_accuracy);
                                candidate.accuracy_degradation =
                                    Some(baseline.top1_accuracy - report.top1_accuracy);
                                candidate.median_latency_us =
                                    Some(report.benchmark.p50_latency_ms * 1000.0);
                                candidate.p95_latency_us =
                                    Some(report.benchmark.p95_latency_ms * 1000.0);
                                candidate.benchmark_sample_count =
                                    Some(report.benchmark.sample_count);
                                candidate.benchmark_configuration = Some(benchmark(&report));
                                candidate.hardware_profile = Some(hardware(&report));
                                candidate.state = CandidateState::Validated;
                                let report_path = candidate_dir.join("evaluation.json");
                                std::fs::write(
                                    &report_path,
                                    serde_json::to_vec_pretty(&report)
                                        .map_err(|error| (3, error.to_string()))?,
                                )
                                .map_err(|error| (3, error.to_string()))?;
                                let artifact = artifacts
                                    .ingest(&result.model_path)
                                    .map_err(|error| (3, error.to_string()))?;
                                let report_artifact = artifacts
                                    .ingest(&report_path)
                                    .map_err(|error| (3, error.to_string()))?;
                                store
                                    .attach_artifact(
                                        &artifacts,
                                        &experiment.id,
                                        "candidate-static-int8",
                                        &artifact,
                                    )
                                    .and_then(|_| {
                                        store.attach_artifact(
                                            &artifacts,
                                            &experiment.id,
                                            "candidate-static-int8-evaluation",
                                            &report_artifact,
                                        )
                                    })
                                    .map_err(|error| (3, error.to_string()))?;
                                records[static_index] = candidate.clone();
                                persist_candidate_records(&store, &experiment.id, &records)
                                    .map_err(|error| (3, error.to_string()))?;
                                store
                            .record_event(
                                &experiment.id,
                                &serde_json::json!({"candidate_id":candidate_id,"stage":"validated","artifact_sha256":candidate.artifact_sha256,"artifact_bytes":candidate.artifact_bytes}),
                            )
                            .map_err(|error| (3, error.to_string()))?;
                                store.record_event(&experiment.id, &serde_json::json!({"candidate_id":candidate_id,"stage":"evaluated_and_benchmarked","accuracy":report.top1_accuracy,"sample_count":report.sample_count})).map_err(|error| (3, error.to_string()))?;
                            }
                            Err(error) => {
                            candidate.state = classify_candidate_error(
                                cancellation,
                                matches!(
                                    error,
                                    quantforge_core::evaluation::EvaluationError::Worker(
                                        quantforge_core::worker::ProtocolWorkerError::Terminated(
                                            quantforge_core::worker::WorkerTermination::TimedOut
                                        )
                                    )
                                ),
                            );
                                candidate
                                    .rejection_reasons
                                    .push(format!("evaluation failed: {error}"));
                            }
                        }
                    }
                    Err(error) => {
                        candidate.state = classify_candidate_error(
                            cancellation,
                            matches!(
                                error,
                                quantforge_core::quantization::QuantizationError::Worker(
                                    quantforge_core::worker::ProtocolWorkerError::Terminated(
                                        quantforge_core::worker::WorkerTermination::TimedOut
                                    )
                                )
                            ),
                        );
                        candidate
                            .rejection_reasons
                            .push(format!("quantization failed: {error}"));
                    }
                }
            }
            records[static_index] = candidate.clone();
            if let Some(candidate_model) = candidate_model_path.as_deref() {
                let variants = measure_configuration_variants(
                    &records[static_index],
                    &config.thread_counts,
                    &config.graph_optimization_levels,
                    cancellation,
                    &benchmark,
                    &hardware,
                    |threads, graph_level| {
                        quantforge_core::evaluation::evaluate_supported_manifest_top1_controlled(
                            candidate_model,
                            Some(&model),
                            quantforge_core::evaluation::ManifestEvaluationContext {
                                dataset_or_input_root: &dataset,
                                preprocessing_document: &preprocessing,
                                manifest: &manifest,
                                worker: &native,
                                working_directory: &cwd,
                                control: quantforge_core::evaluation::EvaluationControl {
                                    cancellation,
                                    timeout: remaining_candidate_duration(
                                        candidate_started,
                                        started,
                                        config.time_budget_seconds,
                                        config.candidate_timeout_seconds,
                                    ),
                                    intra_op_threads: threads as usize,
                                    graph_optimization_level: graph_level,
                                },
                            },
                        )
                    },
                );
                records.extend(variants);
            }
            persist_candidate_records(&store, &experiment.id, &records)
                .map_err(|error| (3, error.to_string()))?;
            store.record_event(&experiment.id, &serde_json::json!({"candidate_id":candidate_id,"stage":format!("{:?}",records[static_index].state).to_lowercase(),"reasons":records[static_index].rejection_reasons})).map_err(|error| (3, error.to_string()))?;
        }

        // Dynamic INT8 is an independent candidate. Unsupported models are kept as
        // an explicit terminal outcome and never abort the static candidate result.
        if config
            .candidate_families
            .iter()
            .any(|family| family == "dynamic-int8")
            && typed_contract.is_none()
        {
            let candidate_started = Instant::now();
            let dynamic_id = "dynamic-int8-matmul-gemm".to_owned();
            let dynamic_dir = output.join("candidates").join("dynamic-int8");
            std::fs::create_dir_all(&dynamic_dir).map_err(|error| (3, error.to_string()))?;
            let dynamic_dir = dynamic_dir
                .canonicalize()
                .map_err(|error| (3, error.to_string()))?;
            let mut dynamic_transformation = serde_json::json!({"method":"dynamic_int8","per_channel":false,"reduce_range":false,"op_types_to_quantize":["MatMul","Gemm"]});
            let mut dynamic_candidate = CandidateRecord {
                candidate_id: dynamic_id.clone(),
                parent_model_id: source_artifact.sha256.clone(),
                transformation_configuration: dynamic_transformation.to_string(),
                artifact_sha256: None,
                artifact_bytes: None,
                artifact_size_complete: false,
                baseline_accuracy: Some(baseline.top1_accuracy),
                accuracy: None,
                accuracy_degradation: None,
                median_latency_us: None,
                p95_latency_us: None,
                benchmark_sample_count: None,
                finalist_remeasurement_count: 0,
                benchmark_configuration: None,
                hardware_profile: None,
                constraint_outcomes: Vec::new(),
                rejection_reasons: Vec::new(),
                state: CandidateState::Pending,
            };
            let dynamic_index = records.len();
            records.push(dynamic_candidate.clone());
            persist_candidate_records(&store, &experiment.id, &records)
                .map_err(|error| (3, error.to_string()))?;
            store
                .record_event(
                    &experiment.id,
                    &serde_json::json!({"candidate_id":dynamic_id,"stage":"pending"}),
                )
                .map_err(|error| (3, error.to_string()))?;
            dynamic_candidate.state = CandidateState::Running;
            records[dynamic_index] = dynamic_candidate.clone();
            persist_candidate_records(&store, &experiment.id, &records)
                .map_err(|error| (3, error.to_string()))?;
            store
                .record_event(
                    &experiment.id,
                    &serde_json::json!({"candidate_id":dynamic_id,"stage":"quantizing"}),
                )
                .map_err(|error| (3, error.to_string()))?;
            if cancellation.is_cancelled() {
                dynamic_candidate.state = interrupted_candidate_state(cancellation);
                dynamic_candidate
                    .rejection_reasons
                    .push(interruption_reason(cancellation));
            } else if started.elapsed().as_secs() >= config.time_budget_seconds {
                cancellation.expire_deadline();
                dynamic_candidate.state = CandidateState::TimedOut;
                dynamic_candidate
                    .rejection_reasons
                    .push("time budget expired before dynamic quantization".into());
            } else {
                let worker_timeout = remaining_candidate_duration(
                    candidate_started,
                    started,
                    config.time_budget_seconds,
                    config.candidate_timeout_seconds,
                );
                let dynamic_worker = quantforge_core::worker::WorkerSpec::new(quantizer, &cwd)
                    .timeout(worker_timeout);
                let dynamic_result = quantforge_core::quantization::run_dynamic_quantization(
                    &dynamic_worker,
                    cancellation,
                    &model,
                    &dynamic_dir,
                    &quantforge_core::quantization::DynamicQuantizationSettings::default(),
                );
                match dynamic_result {
                    Ok(result) => {
                        dynamic_candidate_model_path = Some(result.model_path.clone());
                        dynamic_transformation["runtime_version"] =
                            result.runtime_version.clone().into();
                        dynamic_transformation["quantized_node_types"] =
                            serde_json::json!(result.quantized_node_types);
                        dynamic_candidate.transformation_configuration =
                            dynamic_transformation.to_string();
                        dynamic_candidate.artifact_sha256 = Some(result.model_sha256.clone());
                        dynamic_candidate.artifact_bytes = Some(result.model_bytes);
                        dynamic_candidate.artifact_size_complete = true;
                        store.record_event(&experiment.id, &serde_json::json!({"candidate_id":dynamic_id,"stage":"validating","quantized_node_types":result.quantized_node_types}))
                        .map_err(|error| (3, error.to_string()))?;
                        match quantforge_core::evaluation::evaluate_supported_manifest_top1_controlled(
                            &result.model_path,
                            Some(&model),
                            quantforge_core::evaluation::ManifestEvaluationContext {
                                dataset_or_input_root: &dataset,
                                preprocessing_document: &preprocessing,
                                manifest: &manifest,
                                worker: &native,
                                working_directory: &cwd,
                                control: quantforge_core::evaluation::EvaluationControl {
                                    cancellation,
                                    timeout: remaining_candidate_duration(candidate_started, started, config.time_budget_seconds, config.candidate_timeout_seconds),
                                    intra_op_threads: config.thread_counts[0] as usize,
                                    graph_optimization_level: &config.graph_optimization_levels[0],
                                },
                            },
                        ) {
                            Ok(report) => {
                                dynamic_candidate.artifact_sha256 =
                                    Some(report.model_sha256.clone());
                                dynamic_candidate.artifact_bytes = Some(
                                    report.onnx_file_bytes + report.external_tensor_data_bytes,
                                );
                                dynamic_candidate.artifact_size_complete =
                                    report.artifact_size_complete;
                                dynamic_candidate.accuracy = Some(report.top1_accuracy);
                                dynamic_candidate.accuracy_degradation =
                                    Some(baseline.top1_accuracy - report.top1_accuracy);
                                dynamic_candidate.median_latency_us =
                                    Some(report.benchmark.p50_latency_ms * 1000.0);
                                dynamic_candidate.p95_latency_us =
                                    Some(report.benchmark.p95_latency_ms * 1000.0);
                                dynamic_candidate.benchmark_sample_count =
                                    Some(report.benchmark.sample_count);
                                dynamic_candidate.benchmark_configuration =
                                    Some(benchmark(&report));
                                dynamic_candidate.hardware_profile = Some(hardware(&report));
                                dynamic_candidate.state = CandidateState::Validated;
                                let evaluation_path = dynamic_dir.join("evaluation.json");
                                std::fs::write(
                                    &evaluation_path,
                                    serde_json::to_vec_pretty(&report)
                                        .map_err(|error| (3, error.to_string()))?,
                                )
                                .map_err(|error| (3, error.to_string()))?;
                                let model_artifact = artifacts
                                    .ingest(&result.model_path)
                                    .map_err(|error| (3, error.to_string()))?;
                                let evaluation_artifact = artifacts
                                    .ingest(&evaluation_path)
                                    .map_err(|error| (3, error.to_string()))?;
                                store
                                    .attach_artifact(
                                        &artifacts,
                                        &experiment.id,
                                        "candidate-dynamic-int8",
                                        &model_artifact,
                                    )
                                    .and_then(|_| {
                                        store.attach_artifact(
                                            &artifacts,
                                            &experiment.id,
                                            "candidate-dynamic-int8-evaluation",
                                            &evaluation_artifact,
                                        )
                                    })
                                    .map_err(|error| (3, error.to_string()))?;
                                store.record_event(&experiment.id, &serde_json::json!({"candidate_id":dynamic_id,"stage":"evaluated_and_benchmarked","accuracy":report.top1_accuracy,"sample_count":report.sample_count}))
                                .map_err(|error| (3, error.to_string()))?;
                            }
                            Err(error) => {
                                dynamic_candidate.state = classify_candidate_error(
                                    cancellation,
                                    matches!(
                                        error,
                                        quantforge_core::evaluation::EvaluationError::Worker(
                                            quantforge_core::worker::ProtocolWorkerError::Terminated(
                                                quantforge_core::worker::WorkerTermination::TimedOut
                                            )
                                        )
                                    ),
                                );
                                dynamic_candidate
                                    .rejection_reasons
                                    .push(format!("evaluation failed: {error}"));
                            }
                        }
                    }
                    Err(quantforge_core::quantization::QuantizationError::WorkerRejected {
                        code,
                        message,
                    }) if matches!(
                        code,
                        quantforge_core::protocol::WorkerErrorCode::UnsupportedModel
                            | quantforge_core::protocol::WorkerErrorCode::UnsupportedOperator
                    ) =>
                    {
                        dynamic_candidate.state = CandidateState::Unsupported;
                        dynamic_candidate
                            .rejection_reasons
                            .push(format!("{code:?}: {message}"));
                    }
                    Err(error) => {
                        dynamic_candidate.state = classify_candidate_error(
                            cancellation,
                            matches!(
                                error,
                                quantforge_core::quantization::QuantizationError::Worker(
                                    quantforge_core::worker::ProtocolWorkerError::Terminated(
                                        quantforge_core::worker::WorkerTermination::TimedOut
                                    )
                                )
                            ),
                        );
                        dynamic_candidate
                            .rejection_reasons
                            .push(format!("dynamic quantization failed: {error}"));
                    }
                }
            }
            dynamic_candidate.transformation_configuration = thread_configuration(
                &dynamic_candidate.transformation_configuration,
                config.thread_counts[0],
                &config.graph_optimization_levels[0],
            );
            if let Some(candidate_model) = dynamic_candidate_model_path.as_deref() {
                let variants = measure_configuration_variants(
                    &dynamic_candidate,
                    &config.thread_counts,
                    &config.graph_optimization_levels,
                    cancellation,
                    &benchmark,
                    &hardware,
                    |threads, graph_level| {
                        quantforge_core::evaluation::evaluate_supported_manifest_top1_controlled(
                            candidate_model,
                            Some(&model),
                            quantforge_core::evaluation::ManifestEvaluationContext {
                                dataset_or_input_root: &dataset,
                                preprocessing_document: &preprocessing,
                                manifest: &manifest,
                                worker: &native,
                                working_directory: &cwd,
                                control: quantforge_core::evaluation::EvaluationControl {
                                    cancellation,
                                    timeout: remaining_candidate_duration(
                                        candidate_started,
                                        started,
                                        config.time_budget_seconds,
                                        config.candidate_timeout_seconds,
                                    ),
                                    intra_op_threads: threads as usize,
                                    graph_optimization_level: graph_level,
                                },
                            },
                        )
                    },
                );
                records.extend(variants);
            }
            records[dynamic_index] = dynamic_candidate.clone();
            persist_candidate_records(&store, &experiment.id, &records)
                .map_err(|error| (3, error.to_string()))?;
            store.record_event(&experiment.id, &serde_json::json!({"candidate_id":dynamic_id,"stage":format!("{:?}",dynamic_candidate.state).to_lowercase(),"reasons":dynamic_candidate.rejection_reasons}))
            .map_err(|error| (3, error.to_string()))?;
        }
        let mut comparison = compare_candidates(&mut records, config.constraints(), 0.02);
        if !comparison.finalists_requiring_rebenchmark.is_empty() {
            let finalists = comparison.finalists_requiring_rebenchmark.clone();
            for finalist_id in finalists {
                if cancellation.is_cancelled() {
                    break;
                }
                let Some(record_index) = records
                    .iter()
                    .position(|record| record.candidate_id == finalist_id)
                else {
                    continue;
                };
                let finalist_threads = records[record_index]
                    .benchmark_configuration
                    .as_ref()
                    .map_or(config.thread_counts[0] as usize, |configuration| {
                        configuration.intra_op_threads as usize
                    });
                let finalist_graph_level = records[record_index]
                    .benchmark_configuration
                    .as_ref()
                    .map_or(
                        config.graph_optimization_levels[0].as_str(),
                        |configuration| configuration.graph_optimization_level.as_str(),
                    );
                let mut medians = Vec::new();
                let mut p95s = Vec::new();
                let mut extra_samples = 0_usize;
                let mut extra_rounds = 0_u32;
                let mut remeasurement_error = None;
                let candidate_started = Instant::now();
                for _ in 0..3 {
                    let measured = if finalist_id.starts_with("baseline") {
                        quantforge_core::evaluation::evaluate_supported_manifest_top1_controlled(
                            &model,
                            None,
                            quantforge_core::evaluation::ManifestEvaluationContext {
                                dataset_or_input_root: &dataset,
                                preprocessing_document: &preprocessing,
                                manifest: &manifest,
                                worker: &native,
                                working_directory: &cwd,
                                control: quantforge_core::evaluation::EvaluationControl {
                                    cancellation,
                                    timeout: remaining_duration(
                                        started,
                                        config.time_budget_seconds,
                                    ),
                                    intra_op_threads: finalist_threads,
                                    graph_optimization_level: finalist_graph_level,
                                },
                            },
                        )
                    } else if finalist_id.starts_with("static-int8") {
                        if let Some(candidate_model) = &candidate_model_path {
                            quantforge_core::evaluation::evaluate_supported_manifest_top1_controlled(
                                candidate_model,
                                Some(&model),
                                quantforge_core::evaluation::ManifestEvaluationContext {
                                    dataset_or_input_root: &dataset,
                                    preprocessing_document: &preprocessing,
                                    manifest: &manifest,
                                    worker: &native,
                                    working_directory: &cwd,
                                    control: quantforge_core::evaluation::EvaluationControl {
                                        cancellation,
                                        timeout: remaining_candidate_duration(
                                            candidate_started,
                                            started,
                                            config.time_budget_seconds,
                                            config.candidate_timeout_seconds,
                                        ),
                                        intra_op_threads: finalist_threads,
                                        graph_optimization_level: finalist_graph_level,
                                    },
                                },
                            )
                        } else {
                            remeasurement_error =
                                Some("static candidate model artifact is unavailable".to_owned());
                            break;
                        }
                    } else if let Some(candidate_model) = &dynamic_candidate_model_path {
                        quantforge_core::evaluation::evaluate_supported_manifest_top1_controlled(
                            candidate_model,
                            Some(&model),
                            quantforge_core::evaluation::ManifestEvaluationContext {
                                dataset_or_input_root: &dataset,
                                preprocessing_document: &preprocessing,
                                manifest: &manifest,
                                worker: &native,
                                working_directory: &cwd,
                                control: quantforge_core::evaluation::EvaluationControl {
                                    cancellation,
                                    timeout: remaining_candidate_duration(
                                        candidate_started,
                                        started,
                                        config.time_budget_seconds,
                                        config.candidate_timeout_seconds,
                                    ),
                                    intra_op_threads: finalist_threads,
                                    graph_optimization_level: finalist_graph_level,
                                },
                            },
                        )
                    } else {
                        remeasurement_error =
                            Some("candidate model artifact is unavailable".to_owned());
                        break;
                    };
                    match measured {
                        Ok(report) => {
                            medians.push(report.benchmark.p50_latency_ms * 1000.0);
                            p95s.push(report.benchmark.p95_latency_ms * 1000.0);
                            extra_samples =
                                extra_samples.saturating_add(report.benchmark.sample_count);
                            extra_rounds =
                                extra_rounds.saturating_add(report.benchmark.rounds as u32);
                        }
                        Err(error) => {
                            remeasurement_error = Some(error.to_string());
                            break;
                        }
                    }
                }
                let record = &mut records[record_index];
                if let Some(error) = remeasurement_error.as_ref() {
                    record.state = CandidateState::Failed;
                    record
                        .rejection_reasons
                        .push(format!("finalist remeasurement failed: {error}"));
                } else {
                    medians.sort_by(f64::total_cmp);
                    p95s.sort_by(f64::total_cmp);
                    record.median_latency_us = medians.get(medians.len() / 2).copied();
                    record.p95_latency_us = p95s.get(p95s.len() / 2).copied();
                    record.benchmark_sample_count = record
                        .benchmark_sample_count
                        .map(|count| count.saturating_add(extra_samples));
                    record.finalist_remeasurement_count = 3;
                    if let Some(configuration) = &mut record.benchmark_configuration {
                        configuration.round_count =
                            configuration.round_count.saturating_add(extra_rounds);
                    }
                }
                store.record_event(&experiment.id, &serde_json::json!({"candidate_id":finalist_id,"stage":"finalist_remeasured","remeasurements":3,"extra_sample_count":extra_samples,"error":remeasurement_error}))
                    .map_err(|error| (3, error.to_string()))?;
            }
            comparison = compare_candidates(&mut records, config.constraints(), 0.02);
        }
        persist_candidate_records(&store, &experiment.id, &records)
            .map_err(|error| (3, error.to_string()))?;
        Ok(
            serde_json::json!({"schema_version":1,"experiment_id":experiment.id,"baseline":baseline,"candidates":records,"comparison":comparison,"quantization_eligibility":{"eligible":typed_contract.is_none() || image_static_eligible || stream_static_eligible,"reason":if typed_contract.is_some() && !image_static_eligible && !stream_static_eligible{calibration_json.get("quantization_reason").and_then(serde_json::Value::as_str).map(str::to_owned).or_else(|| Some("This typed model is inference-capable but its input mapping is unsupported by available quantization strategies.".to_owned()))}else{None}},"reproducibility":{"workflow":workflow,"protocol_version":if typed_contract.is_some(){2}else{1},"tensor_contract":typed_contract,"calibration_sampling":calibration_json.get("preprocessing").and_then(|value| value.get("metadata")).and_then(|value| value.get("sampling")),"search_strategy":"deterministic-runtime-family-grid-v2","execution_provider":config.execution_provider,"candidate_families":config.candidate_families,"thread_counts":config.thread_counts,"graph_optimization_levels":config.graph_optimization_levels,"max_candidates":config.max_candidates,"seed":config.seed,"time_budget_seconds":config.time_budget_seconds,"candidate_timeout_seconds":config.candidate_timeout_seconds,"validation_dataset_sha256":dataset_hash,"validation_manifest_sha256":validation_hash,"calibration_contract_sha256":calibration_hash,"benchmark":benchmark(&baseline),"hardware":hardware(&baseline)}}),
        )
    })();
    if started.elapsed() >= Duration::from_secs(config.time_budget_seconds) {
        cancellation.expire_deadline();
    }
    drop(deadline);
    let process_tree_memory = match memory_monitor {
        Some(monitor) => match monitor.finish() {
            Ok(measurement) => serde_json::json!({"status":"measured","measurement":measurement}),
            Err(error) => serde_json::json!({"status":"unavailable","reason":error.to_string()}),
        },
        None => serde_json::json!({"status":"unavailable","reason":memory_start_error}),
    };
    store.record_event(&experiment.id, &serde_json::json!({"stage":"process_tree_memory","process_tree_memory":process_tree_memory}))
        .map_err(|error| (3, error.to_string()))?;
    match run {
        Ok(mut report) => {
            report["process_tree_memory"] = process_tree_memory.clone();
            let selected = report["comparison"]["selected_candidate_id"]
                .as_str()
                .map(str::to_owned);
            let interrupted = cancellation.is_cancelled();
            report["experiment_status"] = serde_json::json!(if interrupted {
                if cancellation.is_deadline_expired() {
                    "timed_out"
                } else {
                    "cancelled"
                }
            } else if selected.is_some() {
                "succeeded"
            } else {
                "infeasible"
            });
            store
                .transition(
                    &experiment.id,
                    if interrupted {
                        ExperimentStatus::Cancelled
                    } else if selected.is_some() {
                        ExperimentStatus::Succeeded
                    } else {
                        ExperimentStatus::Infeasible
                    },
                    &serde_json::json!({"selected_candidate_id":selected,"termination":if cancellation.is_deadline_expired(){"time_budget_expired"}else if interrupted{"user_cancelled"}else{"completed"}}),
                )
                .map_err(|error| (3, error.to_string()))?;
            let report_path = output.join("optimization.json");
            std::fs::write(
                &report_path,
                serde_json::to_vec_pretty(&report).map_err(|error| (3, error.to_string()))?,
            )
            .map_err(|error| (3, error.to_string()))?;
            let artifact = artifacts
                .ingest(&report_path)
                .map_err(|error| (3, error.to_string()))?;
            store
                .attach_artifact(&artifacts, &experiment.id, "optimization-report", &artifact)
                .map_err(|error| (3, error.to_string()))?;
            if json_output {
                println!(
                    "{}",
                    serde_json::to_string(&report).map_err(|error| (3, error.to_string()))?
                );
            } else {
                println!("Experiment: {}", experiment.id);
                println!(
                    "Baseline accuracy: {:.6}",
                    report["baseline"]["top1_accuracy"]
                        .as_f64()
                        .unwrap_or_default()
                );
                println!(
                    "Best feasible candidate: {}",
                    report["comparison"]["selected_candidate_id"]
                        .as_str()
                        .unwrap_or("none")
                );
                println!("Report: {}", report_path.display());
                print_process_tree_memory(&process_tree_memory);
            }
            if interrupted {
                Err((
                    4,
                    if cancellation.is_deadline_expired() {
                        "optimization time budget expired; completed evidence was saved".into()
                    } else {
                        "optimization cancelled; completed evidence was saved".into()
                    },
                ))
            } else {
                Ok(())
            }
        }
        Err(error) => {
            let interrupted = cancellation.is_cancelled();
            let _ = store.transition(
                &experiment.id,
                if interrupted {
                    ExperimentStatus::Cancelled
                } else {
                    ExperimentStatus::Failed
                },
                &serde_json::json!({"error":error.1,"termination":if cancellation.is_deadline_expired(){"time_budget_expired"}else if interrupted{"user_cancelled"}else{"failed"}}),
            );
            if interrupted {
                Err((
                    4,
                    if cancellation.is_deadline_expired() {
                        format!("optimization time budget expired: {}", error.1)
                    } else {
                        format!("optimization cancelled: {}", error.1)
                    },
                ))
            } else {
                Err(error)
            }
        }
    }
}

fn remaining_duration(started: Instant, budget_seconds: u64) -> Duration {
    Duration::from_secs(
        budget_seconds
            .saturating_sub(started.elapsed().as_secs())
            .max(1),
    )
}

fn remaining_candidate_duration(
    candidate_started: Instant,
    experiment_started: Instant,
    experiment_budget_seconds: u64,
    candidate_budget_seconds: u64,
) -> Duration {
    remaining_duration(experiment_started, experiment_budget_seconds).min(remaining_duration(
        candidate_started,
        candidate_budget_seconds,
    ))
}

fn measure_configuration_variants<E, B, H>(
    base: &quantforge_autopilot::comparison::CandidateRecord,
    thread_counts: &[u32],
    graph_levels: &[String],
    cancellation: &quantforge_core::worker::CancellationToken,
    benchmark: &B,
    hardware: &H,
    mut evaluate: E,
) -> Vec<quantforge_autopilot::comparison::CandidateRecord>
where
    E: FnMut(
        u32,
        &str,
    ) -> Result<
        quantforge_core::evaluation::Top1Report,
        quantforge_core::evaluation::EvaluationError,
    >,
    B: Fn(
        &quantforge_core::evaluation::Top1Report,
    ) -> quantforge_autopilot::comparison::BenchmarkConfiguration,
    H: Fn(
        &quantforge_core::evaluation::Top1Report,
    ) -> quantforge_autopilot::comparison::HardwareProfile,
{
    use quantforge_autopilot::comparison::CandidateState;

    let base_threads = base
        .benchmark_configuration
        .as_ref()
        .map_or(thread_counts[0], |configuration| {
            configuration.intra_op_threads
        });
    let base_graph_level = base
        .benchmark_configuration
        .as_ref()
        .map_or(graph_levels[0].as_str(), |configuration| {
            configuration.graph_optimization_level.as_str()
        });
    thread_counts
        .iter()
        .copied()
        .flat_map(|threads| graph_levels.iter().map(move |level| (threads, level)))
        .filter(|(threads, level)| *threads != base_threads || level.as_str() != base_graph_level)
        .map(|(threads, graph_level)| {
            let mut variant = base.clone();
            variant.candidate_id = format!(
                "{}-threads-{threads}-graph-{graph_level}",
                base.candidate_id
            );
            variant.transformation_configuration =
                thread_configuration(&base.transformation_configuration, threads, graph_level);
            variant.constraint_outcomes.clear();
            variant.rejection_reasons.clear();
            variant.finalist_remeasurement_count = 0;
            match if cancellation.is_cancelled() {
                None
            } else {
                Some(evaluate(threads, graph_level))
            } {
                Some(Ok(report)) => {
                    variant.artifact_sha256 = Some(report.model_sha256.clone());
                    variant.artifact_bytes =
                        Some(report.onnx_file_bytes + report.external_tensor_data_bytes);
                    variant.artifact_size_complete = report.artifact_size_complete;
                    variant.accuracy = Some(report.top1_accuracy);
                    variant.accuracy_degradation = variant
                        .baseline_accuracy
                        .map(|baseline| baseline - report.top1_accuracy);
                    variant.median_latency_us = Some(report.benchmark.p50_latency_ms * 1000.0);
                    variant.p95_latency_us = Some(report.benchmark.p95_latency_ms * 1000.0);
                    variant.benchmark_sample_count = Some(report.benchmark.sample_count);
                    variant.benchmark_configuration = Some(benchmark(&report));
                    variant.hardware_profile = Some(hardware(&report));
                    variant.state = CandidateState::Validated;
                }
                Some(Err(error)) => {
                    let worker_timed_out = matches!(
                        error,
                        quantforge_core::evaluation::EvaluationError::Worker(
                            quantforge_core::worker::ProtocolWorkerError::Terminated(
                                quantforge_core::worker::WorkerTermination::TimedOut
                            )
                        )
                    );
                    variant.state = classify_candidate_error(cancellation, worker_timed_out);
                    variant.accuracy = None;
                    variant.accuracy_degradation = None;
                    variant.median_latency_us = None;
                    variant.p95_latency_us = None;
                    variant.benchmark_sample_count = None;
                    variant.benchmark_configuration = None;
                    variant.hardware_profile = None;
                    variant
                        .rejection_reasons
                        .push(format!("thread configuration evaluation failed: {error}"));
                }
                None => {
                    variant.state = interrupted_candidate_state(cancellation);
                    variant.accuracy = None;
                    variant.accuracy_degradation = None;
                    variant.median_latency_us = None;
                    variant.p95_latency_us = None;
                    variant.benchmark_sample_count = None;
                    variant.benchmark_configuration = None;
                    variant.hardware_profile = None;
                    variant
                        .rejection_reasons
                        .push(interruption_reason(cancellation));
                }
            }
            variant
        })
        .collect()
}

fn thread_configuration(configuration: &str, threads: u32, graph_level: &str) -> String {
    let mut value = serde_json::from_str::<serde_json::Value>(configuration)
        .unwrap_or_else(|_| serde_json::json!({}));
    if !value.is_object() {
        value = serde_json::json!({"transformation":value});
    }
    if let Some(object) = value.as_object_mut() {
        object.insert(
            "benchmark_intra_op_threads".into(),
            serde_json::json!(threads),
        );
        object.insert(
            "graph_optimization_level".into(),
            serde_json::json!(graph_level),
        );
    }
    value.to_string()
}

fn interrupted_candidate_state(
    cancellation: &quantforge_core::worker::CancellationToken,
) -> quantforge_autopilot::comparison::CandidateState {
    if cancellation.is_deadline_expired() {
        quantforge_autopilot::comparison::CandidateState::TimedOut
    } else {
        quantforge_autopilot::comparison::CandidateState::Cancelled
    }
}

fn classify_candidate_error(
    cancellation: &quantforge_core::worker::CancellationToken,
    worker_timed_out: bool,
) -> quantforge_autopilot::comparison::CandidateState {
    if cancellation.is_deadline_expired() || worker_timed_out {
        quantforge_autopilot::comparison::CandidateState::TimedOut
    } else if cancellation.is_cancelled() {
        quantforge_autopilot::comparison::CandidateState::Cancelled
    } else {
        quantforge_autopilot::comparison::CandidateState::Failed
    }
}

fn interruption_reason(cancellation: &quantforge_core::worker::CancellationToken) -> String {
    if cancellation.is_deadline_expired() {
        "experiment time budget expired".into()
    } else {
        "user cancellation requested".into()
    }
}

fn compare_command(options: &[String]) -> Result<(), (u8, String)> {
    let mut output_directory = None;
    let mut experiment_id = None;
    let mut json_output = false;
    let mut index = 0;
    while index < options.len() {
        match options[index].as_str() {
            "--json" if !json_output => {
                json_output = true;
                index += 1;
            }
            "--json" => return Err((2, "--json was provided more than once".to_owned())),
            option @ ("--output" | "--experiment") => {
                let value = options
                    .get(index + 1)
                    .filter(|value| !value.is_empty() && !value.starts_with("--"))
                    .ok_or_else(|| (2, format!("{option} requires a value")))?;
                let destination = if option == "--output" {
                    &mut output_directory
                } else {
                    &mut experiment_id
                };
                if destination.replace(value.to_owned()).is_some() {
                    return Err((2, format!("{option} was provided more than once")));
                }
                index += 2;
            }
            option => return Err((2, format!("unknown compare option '{option}'"))),
        }
    }
    let output_directory =
        output_directory.ok_or_else(|| (2, "compare requires --output DIR".to_owned()))?;
    let experiment_id =
        experiment_id.ok_or_else(|| (2, "compare requires --experiment ID".to_owned()))?;
    let database = PathBuf::from(output_directory).join("experiments.sqlite");
    if !database.is_file() {
        return Err((
            2,
            format!("experiment journal does not exist: {}", database.display()),
        ));
    }
    let store = quantforge_core::store::ExperimentStore::open(&database)
        .map_err(|error| (3, format!("could not open experiment journal: {error}")))?;
    let experiment = store
        .get(&experiment_id)
        .map_err(|error| (3, format!("could not load experiment: {error}")))?
        .ok_or_else(|| (2, format!("unknown experiment '{experiment_id}'")))?;
    let records = store
        .candidate_records(&experiment_id)
        .map_err(|error| (3, format!("could not load candidate records: {error}")))?;
    let mut candidates: Vec<quantforge_autopilot::comparison::CandidateRecord> = records
        .into_iter()
        .map(serde_json::from_value)
        .collect::<Result<_, _>>()
        .map_err(|error| (3, format!("stored candidate record is invalid: {error}")))?;
    let maximum_bytes = experiment
        .configuration
        .get("max_artifact_bytes")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(quantforge_autopilot::DEFAULT_MAX_ARTIFACT_BYTES);
    let maximum_accuracy_loss = experiment
        .configuration
        .get("max_accuracy_loss")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(quantforge_autopilot::DEFAULT_MAX_ACCURACY_LOSS);
    let report = quantforge_autopilot::comparison::compare_candidates(
        &mut candidates,
        quantforge_autopilot::Constraints {
            max_artifact_bytes: maximum_bytes,
            max_accuracy_loss: maximum_accuracy_loss,
        },
        0.02,
    );
    quantforge_autopilot::comparison::persist_candidate_records(
        &store,
        &experiment_id,
        &candidates,
    )
    .map_err(|error| (3, format!("could not persist comparison results: {error}")))?;
    let result = serde_json::json!({
        "schema_version": 1,
        "experiment_id": experiment_id,
        "candidate_count": candidates.len(),
        "candidates": candidates,
        "comparison": report,
        "process_tree_memory": store.events(&experiment_id)
            .map_err(|error| (3, format!("could not load memory measurements: {error}")))?
            .into_iter().rev()
            .find_map(|event| event.details.get("process_tree_memory").cloned()),
    });
    if json_output {
        println!(
            "{}",
            serde_json::to_string(&result)
                .map_err(|error| (3, format!("could not serialize comparison: {error}")))?
        );
    } else {
        println!("Compared {} candidate(s)", candidates.len());
        if let Some(memory) = result.get("process_tree_memory") {
            print_process_tree_memory(memory);
        }
        if let Some(winner) = report.selected_candidate_id {
            println!("Selected feasible candidate: {winner}");
        } else if report.ranked_candidate_ids.is_empty() {
            println!("No candidate satisfies the required constraints");
        } else {
            println!(
                "Finalists require additional serial benchmarking: {}",
                report.finalists_requiring_rebenchmark.join(", ")
            );
        }
    }
    Ok(())
}

fn print_process_tree_memory(value: &serde_json::Value) {
    if let Some(measurement) = value.get("measurement") {
        if let Some(bytes) = measurement["peak_simultaneous_working_set_bytes"].as_u64() {
            println!("Peak sampled process-tree working set: {bytes} bytes");
        }
        if measurement["incomplete_sample_count"].as_u64().unwrap_or(0) > 0 {
            println!("Memory sampling: partial (some processes or samples were unavailable)");
        }
    } else {
        println!("Process-tree memory: unavailable");
    }
}

fn recover_command(options: &[String]) -> Result<(), (u8, String)> {
    let mut output_directory = None;
    let mut json_output = false;
    let mut index = 0;
    while index < options.len() {
        match options[index].as_str() {
            "--json" if !json_output => {
                json_output = true;
                index += 1;
            }
            "--json" => return Err((2, "--json was provided more than once".to_owned())),
            "--output" => {
                let value = options
                    .get(index + 1)
                    .filter(|value| !value.is_empty() && !value.starts_with("--"))
                    .ok_or_else(|| (2, "--output requires a directory".to_owned()))?;
                if output_directory.replace(PathBuf::from(value)).is_some() {
                    return Err((2, "--output was provided more than once".to_owned()));
                }
                index += 2;
            }
            option => return Err((2, format!("unknown recover option '{option}'"))),
        }
    }
    let output_directory =
        output_directory.ok_or_else(|| (2, "recover requires --output DIR".to_owned()))?;
    let database = output_directory.join("experiments.sqlite");
    if !database.is_file() {
        return Err((
            2,
            format!("experiment journal does not exist: {}", database.display()),
        ));
    }
    let store = quantforge_core::store::ExperimentStore::open(&database)
        .map_err(|error| (3, format!("could not open experiment journal: {error}")))?;
    let recovered = store.recover_interrupted().map_err(|error| {
        (
            3,
            format!("could not recover interrupted experiments: {error}"),
        )
    })?;
    if json_output {
        let response = serde_json::json!({
            "recovered_count": recovered.len(),
            "experiments": recovered,
        });
        println!(
            "{}",
            serde_json::to_string(&response).map_err(|error| {
                (3, format!("could not serialize recovery result: {error}"))
            })?
        );
    } else {
        println!("Recovered {} interrupted experiment(s)", recovered.len());
        for experiment in recovered {
            println!("{}: failed", experiment.id);
        }
    }
    Ok(())
}

fn evaluate_typed_manifest_command(options: &[String]) -> Result<(), (u8, String)> {
    let mut values = std::collections::BTreeMap::<&str, PathBuf>::new();
    let mut batch_size = 0usize;
    let mut json_output = false;
    let mut index = 1;
    while index < options.len() {
        match options[index].as_str() {
            "--json" if !json_output => {
                json_output = true;
                index += 1;
            }
            "--model" | "--manifest" | "--contract" | "--input-root" | "--worker"
            | "--batch-size" => {
                let flag = options[index].as_str();
                let value = options
                    .get(index + 1)
                    .filter(|value| !value.is_empty() && !value.starts_with("--"))
                    .ok_or_else(|| (2, format!("{flag} requires a value")))?;
                if flag == "--batch-size" {
                    batch_size = value
                        .parse::<usize>()
                        .ok()
                        .filter(|size| *size > 0 && *size <= 1024)
                        .ok_or_else(|| (2, "--batch-size must be between 1 and 1024".into()))?;
                } else if values.insert(flag, PathBuf::from(value)).is_some() {
                    return Err((2, format!("{flag} was provided more than once")));
                }
                index += 2;
            }
            option => return Err((2, format!("unknown typed evaluation option: {option}"))),
        }
    }
    let required = |name: &'static str| {
        values
            .get(name)
            .cloned()
            .ok_or_else(|| (2, format!("evaluate typed requires {name} PATH")))
    };
    let model = required("--model")?;
    let manifest_path = required("--manifest")?;
    let contract_path = required("--contract")?;
    let input_root = required("--input-root")?;
    let worker = locate_worker(values.get("--worker").cloned())?;
    let manifest = quantforge_core::dataset::DatasetManifest::read(&manifest_path)
        .map_err(|error| (2, format!("invalid typed dataset manifest: {error}")))?;
    let contract: quantforge_core::input_contract::TensorContractV2 = serde_json::from_slice(
        &std::fs::read(&contract_path).map_err(|error| (3, error.to_string()))?,
    )
    .map_err(|error| (2, format!("invalid typed tensor contract: {error}")))?;
    // Stream manifests use the native worker's protocol-v2 session and return
    // benchmark evidence alongside incremental metrics. Keep this standalone
    // command on the same conservative CPU configuration used by evaluation.
    let benchmark_settings: quantforge_core::protocol::JsonObject = [
        ("warmup_runs".to_owned(), serde_json::json!(50)),
        ("rounds".to_owned(), serde_json::json!(5)),
        ("runs_per_round".to_owned(), serde_json::json!(100)),
        ("intra_op_threads".to_owned(), serde_json::json!(1)),
        (
            "graph_optimization_level".to_owned(),
            serde_json::json!("disable"),
        ),
    ]
    .into_iter()
    .collect();
    let working_directory = std::env::current_dir().map_err(|error| (3, error.to_string()))?;
    let result = quantforge_core::typed_inference::evaluate_manifest(
        quantforge_core::typed_inference::TypedDatasetEvaluationContext {
            model: &model,
            contract: &contract,
            manifest: &manifest,
            input_root: &input_root,
            worker: &worker,
            working_directory: &working_directory,
            timeout: typed_evaluation_timeout(&manifest),
            requested_batch_size: batch_size,
            benchmark_settings: Some(&benchmark_settings),
            cancellation: None,
        },
    )
    .map_err(|error| (1, format!("typed dataset evaluation failed: {error}")))?;
    let output = serde_json::to_string_pretty(&result).map_err(|error| (1, error.to_string()))?;
    if json_output {
        println!("{output}");
    } else {
        println!(
            "Typed evaluation: {}/{} top-1 ({:.4})",
            result.correct_count, result.sample_count, result.top1_accuracy
        );
    }
    Ok(())
}

fn typed_evaluation_timeout(manifest: &quantforge_core::dataset::DatasetManifest) -> Duration {
    // A streamed image evaluation performs one CPU inference per batch before
    // the 50-warmup/500-sample benchmark. Quantized operator formats can take
    // substantially longer per image than the source model, so reserve one
    // second per batch in addition to the fixed benchmark allowance.
    let seconds = manifest.stream.as_ref().map_or(300, |stream| {
        300_u64
            .saturating_add(stream.sample_count / u64::from(stream.batch_size))
            .clamp(300, 7200)
    });
    Duration::from_secs(seconds)
}

fn evaluate_tensor_manifest_command(options: &[String]) -> Result<(), (u8, String)> {
    let mut model = None;
    let mut manifest = None;
    let mut contract = None;
    let mut input_root = None;
    let mut output = None;
    let mut worker = None;
    let mut json_output = false;
    let mut index = 1;
    while index < options.len() {
        match options[index].as_str() {
            "--json" if !json_output => {
                json_output = true;
                index += 1;
            }
            "--json" => return Err((2, "--json was provided more than once".into())),
            option @ ("--model" | "--manifest" | "--contract" | "--input-root" | "--output"
            | "--worker") => {
                let value = options
                    .get(index + 1)
                    .filter(|value| !value.is_empty() && !value.starts_with("--"))
                    .ok_or_else(|| (2, format!("{option} requires a path")))?;
                let destination = match option {
                    "--model" => &mut model,
                    "--manifest" => &mut manifest,
                    "--contract" => &mut contract,
                    "--input-root" => &mut input_root,
                    "--output" => &mut output,
                    _ => &mut worker,
                };
                if destination.replace(PathBuf::from(value)).is_some() {
                    return Err((2, format!("{option} was provided more than once")));
                }
                index += 2;
            }
            other => return Err((2, format!("unknown evaluate tensors option '{other}'"))),
        }
    }
    let model = model.ok_or_else(|| (2, "evaluate tensors requires --model PATH".into()))?;
    let manifest_path =
        manifest.ok_or_else(|| (2, "evaluate tensors requires --manifest PATH".into()))?;
    let contract_path =
        contract.ok_or_else(|| (2, "evaluate tensors requires --contract PATH".into()))?;
    let input_root =
        input_root.ok_or_else(|| (2, "evaluate tensors requires --input-root DIR".into()))?;
    let output_directory =
        output.ok_or_else(|| (2, "evaluate tensors requires --output DIR".into()))?;
    let manifest = quantforge_core::dataset::DatasetManifest::read(&manifest_path)
        .map_err(|error| (2, format!("invalid tensor dataset manifest: {error}")))?;
    let contract_bytes = std::fs::read(&contract_path)
        .map_err(|error| (2, format!("could not read input contract: {error}")))?;
    let contract: quantforge_core::input_contract::InputContractV1 =
        serde_json::from_slice(&contract_bytes)
            .map_err(|error| (2, format!("invalid InputContractV1: {error}")))?;
    contract
        .validate()
        .map_err(|error| (2, format!("invalid InputContractV1: {error}")))?;
    std::fs::create_dir_all(&output_directory).map_err(|error| {
        (
            3,
            format!("could not create evaluation output directory: {error}"),
        )
    })?;
    let worker = locate_worker(worker)?;
    let cancellation = quantforge_core::worker::CancellationToken::default();
    let report = quantforge_core::evaluation::evaluate_tensor_manifest_top1_controlled(
        &model,
        &manifest,
        &contract,
        &input_root,
        &worker,
        &output_directory,
        quantforge_core::evaluation::EvaluationControl {
            cancellation: &cancellation,
            timeout: Duration::from_secs(300),
            intra_op_threads: 1,
            graph_optimization_level: "disable",
        },
    )
    .map_err(|error| (3, format!("tensor evaluation failed: {error}")))?;
    let report_path = output_directory.join("tensor-evaluation.json");
    let report_bytes = serde_json::to_vec_pretty(&report).map_err(|error| {
        (
            3,
            format!("could not serialize tensor evaluation report: {error}"),
        )
    })?;
    std::fs::write(&report_path, report_bytes).map_err(|error| {
        (
            3,
            format!("could not write tensor evaluation report: {error}"),
        )
    })?;
    if json_output {
        println!(
            "{}",
            serde_json::to_string(&report).map_err(|error| (3, error.to_string()))?
        );
    } else {
        println!("Manifest-backed top-1 evaluation completed");
        println!(
            "Dataset: {} ({})",
            report.dataset_id, report.dataset_partition
        );
        println!(
            "Accuracy: {:.6} ({}/{})",
            report.top1_accuracy, report.correct_count, report.sample_count
        );
        println!(
            "Latency: {:.6} ms median / {:.6} ms p95",
            report.benchmark.p50_latency_ms, report.benchmark.p95_latency_ms
        );
        println!("Report: {}", report_path.display());
    }
    Ok(())
}

fn evaluate_command(options: &[String]) -> Result<(), (u8, String)> {
    if options.first().map(String::as_str) != Some("candidate") {
        return Err((
            2,
            "evaluate requires the supported target 'candidate'".to_owned(),
        ));
    }
    let mut model_path = None;
    let mut baseline_model_path = None;
    let mut dataset_path = None;
    let mut preprocessing_path = None;
    let mut output_directory = None;
    let mut worker_path = None;
    let mut json_output = false;
    let mut index = 1;
    while index < options.len() {
        match options[index].as_str() {
            "--json" if !json_output => {
                json_output = true;
                index += 1;
            }
            "--json" => return Err((2, "--json was provided more than once".to_owned())),
            option @ ("--model" | "--baseline-model" | "--dataset" | "--preprocess"
            | "--output" | "--worker") => {
                let value = options
                    .get(index + 1)
                    .filter(|value| !value.is_empty() && !value.starts_with("--"))
                    .ok_or_else(|| (2, format!("{option} requires a path")))?;
                let destination = match option {
                    "--model" => &mut model_path,
                    "--baseline-model" => &mut baseline_model_path,
                    "--dataset" => &mut dataset_path,
                    "--preprocess" => &mut preprocessing_path,
                    "--output" => &mut output_directory,
                    _ => &mut worker_path,
                };
                if destination.replace(PathBuf::from(value)).is_some() {
                    return Err((2, format!("{option} was provided more than once")));
                }
                index += 2;
            }
            option => return Err((2, format!("unknown evaluate option '{option}'"))),
        }
    }
    let model_path = model_path.ok_or_else(|| (2, "evaluate requires --model PATH".to_owned()))?;
    let baseline_model_path = baseline_model_path
        .ok_or_else(|| (2, "evaluate requires --baseline-model PATH".to_owned()))?;
    let dataset_path =
        dataset_path.ok_or_else(|| (2, "evaluate requires --dataset PATH".to_owned()))?;
    let preprocessing_path =
        preprocessing_path.ok_or_else(|| (2, "evaluate requires --preprocess PATH".to_owned()))?;
    let output_directory =
        output_directory.ok_or_else(|| (2, "evaluate requires --output DIR".to_owned()))?;
    let worker_path = locate_worker(worker_path)?;
    let working_directory = env::current_dir()
        .map_err(|error| (3, format!("could not determine current directory: {error}")))?;
    std::fs::create_dir_all(&output_directory).map_err(|error| {
        (
            3,
            format!("could not create evaluation output directory: {error}"),
        )
    })?;
    let report = quantforge_core::evaluation::evaluate_uci_optdigits_candidate_top1(
        &model_path,
        &baseline_model_path,
        &dataset_path,
        &preprocessing_path,
        &worker_path,
        &working_directory,
    )
    .map_err(|error| (3, format!("candidate evaluation failed: {error}")))?;
    let report_path = output_directory.join("candidate-evaluation.json");
    let report_bytes = serde_json::to_vec_pretty(&report)
        .map_err(|error| (3, format!("could not serialize candidate report: {error}")))?;
    std::fs::write(&report_path, report_bytes)
        .map_err(|error| (3, format!("could not write candidate report: {error}")))?;
    if json_output {
        println!(
            "{}",
            serde_json::to_string(&report).map_err(|error| {
                (3, format!("could not serialize candidate result: {error}"))
            })?
        );
    } else {
        println!("QuantForge candidate evaluation completed (not a feasibility decision)");
        println!(
            "Accuracy: {:.6} ({}/{})",
            report.top1_accuracy, report.correct_count, report.sample_count
        );
        println!("Candidate SHA-256: {}", report.model_sha256);
        println!("Report: {}", report_path.display());
    }
    Ok(())
}

fn gc_command(options: &[String]) -> Result<(), (u8, String)> {
    let mut output_directory = None;
    let mut minimum_age_hours = 24_u64;
    let mut age_seen = false;
    let mut json_output = false;
    let mut index = 0;
    while index < options.len() {
        match options[index].as_str() {
            "--json" if !json_output => {
                json_output = true;
                index += 1;
            }
            "--json" => return Err((2, "--json was provided more than once".to_owned())),
            "--output" | "--minimum-age-hours" => {
                let option = options[index].as_str();
                let value = options
                    .get(index + 1)
                    .filter(|value| !value.is_empty() && !value.starts_with("--"))
                    .ok_or_else(|| (2, format!("{option} requires a value")))?;
                if option == "--output" {
                    if output_directory.replace(PathBuf::from(value)).is_some() {
                        return Err((2, "--output was provided more than once".to_owned()));
                    }
                } else {
                    if age_seen {
                        return Err((
                            2,
                            "--minimum-age-hours was provided more than once".to_owned(),
                        ));
                    }
                    minimum_age_hours = value.parse().map_err(|_| {
                        (
                            2,
                            "--minimum-age-hours must be an integer from 0 through 8760".to_owned(),
                        )
                    })?;
                    if minimum_age_hours > 8_760 {
                        return Err((
                            2,
                            "--minimum-age-hours must be an integer from 0 through 8760".to_owned(),
                        ));
                    }
                    age_seen = true;
                }
                index += 2;
            }
            option => return Err((2, format!("unknown gc option '{option}'"))),
        }
    }
    let output_directory =
        output_directory.ok_or_else(|| (2, "gc requires --output DIR".to_owned()))?;
    let database = output_directory.join("experiments.sqlite");
    let artifact_root = output_directory.join("artifacts");
    if !database.is_file() || !artifact_root.is_dir() {
        return Err((
            2,
            "gc requires an existing experiment journal and artifact store".to_owned(),
        ));
    }
    let journal = quantforge_core::store::ExperimentStore::open(&database)
        .map_err(|error| (3, format!("could not open experiment journal: {error}")))?;
    let artifacts = quantforge_core::artifacts::ArtifactStore::open(&artifact_root)
        .map_err(|error| (3, format!("could not open artifact store: {error}")))?;
    let indexed_report = journal
        .collect_unreferenced_artifacts(&artifacts)
        .map_err(|error| {
            (
                3,
                format!("could not prune unreferenced artifact records: {error}"),
            )
        })?;
    let orphan_files_removed = journal
        .sweep_unindexed_artifacts(
            &artifacts,
            std::time::Duration::from_secs(minimum_age_hours * 60 * 60),
        )
        .map_err(|error| {
            (
                3,
                format!("could not sweep unindexed artifact files: {error}"),
            )
        })?;
    let indexed_files_removed = indexed_report.files_removed;
    if json_output {
        println!(
            "{}",
            serde_json::json!({
                "indexed_rows_removed": indexed_report.index_rows_removed,
                "indexed_files_removed": indexed_files_removed,
                "indexed_files_already_missing": indexed_report.files_already_missing,
                "unindexed_files_removed": orphan_files_removed,
                "unindexed_minimum_age_hours": minimum_age_hours,
            })
        );
    } else {
        println!("Removed {indexed_files_removed} unreferenced indexed artifact(s) and {orphan_files_removed} aged unindexed object(s)");
    }
    Ok(())
}

fn dataset_command(options: &[String]) -> Result<(), (u8, String)> {
    if options.first().map(String::as_str) == Some("inspect") {
        return dataset_inspect_command(&options[1..]);
    }
    if options.first().map(String::as_str) != Some("prepare") {
        return Err((
            2,
            "dataset requires the supported action 'prepare'".to_owned(),
        ));
    }
    let mut source = None;
    let mut model = None;
    let mut config_path = None;
    let mut output_dir = None;
    let mut labels = None;
    let mut worker = None;
    let mut json_output = false;
    let mut index = 1;
    while index < options.len() {
        if options[index] == "--json" {
            if json_output {
                return Err((2, "--json was provided more than once".to_owned()));
            }
            json_output = true;
            index += 1;
            continue;
        }
        let option = options[index].as_str();
        let value = options
            .get(index + 1)
            .filter(|value| !value.is_empty() && !value.starts_with("--"))
            .ok_or_else(|| (2, format!("{option} requires a path")))?;
        let destination = match option {
            "--source" => &mut source,
            "--model" => &mut model,
            "--config" => &mut config_path,
            "--output" => &mut output_dir,
            "--labels" => &mut labels,
            "--worker" => &mut worker,
            _ => return Err((2, format!("unknown dataset option '{option}'"))),
        };
        if destination.replace(PathBuf::from(value)).is_some() {
            return Err((2, format!("{option} was provided more than once")));
        }
        index += 2;
    }
    let source = source.ok_or_else(|| (2, "dataset prepare requires --source PATH".to_owned()))?;
    let model = model.ok_or_else(|| (2, "dataset prepare requires --model PATH".to_owned()))?;
    let config_path =
        config_path.ok_or_else(|| (2, "dataset prepare requires --config JSON".to_owned()))?;
    let output_dir =
        output_dir.ok_or_else(|| (2, "dataset prepare requires --output DIR".to_owned()))?;
    let source = std::fs::canonicalize(source)
        .map_err(|error| (2, format!("cannot access dataset source: {error}")))?;
    let model = std::fs::canonicalize(model)
        .map_err(|error| (2, format!("cannot access ONNX model: {error}")))?;
    let source_hash = if source.is_dir() {
        "image-folder".to_owned()
    } else {
        quantforge_core::artifacts::fingerprint_file(&source)
            .map_err(|error| (2, format!("cannot fingerprint dataset source: {error}")))?
            .0
    };
    let model_hash = quantforge_core::artifacts::fingerprint_file(&model)
        .map_err(|error| (2, format!("cannot fingerprint ONNX model: {error}")))?
        .0;
    let config_bytes = std::fs::read(config_path)
        .map_err(|error| (2, format!("cannot read dataset configuration: {error}")))?;
    let mut settings: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&config_bytes).map_err(|error| {
            (
                2,
                format!("dataset configuration must be a JSON object: {error}"),
            )
        })?;
    settings.insert(
        "source_sha256".to_owned(),
        serde_json::Value::String(source_hash.clone()),
    );
    let mut inputs = serde_json::Map::from_iter([
        (
            "source_path".to_owned(),
            serde_json::Value::String(source.to_string_lossy().into_owned()),
        ),
        (
            "source_sha256".to_owned(),
            serde_json::Value::String(source_hash),
        ),
        (
            "model_path".to_owned(),
            serde_json::Value::String(model.to_string_lossy().into_owned()),
        ),
        (
            "model_sha256".to_owned(),
            serde_json::Value::String(model_hash),
        ),
    ]);
    if let Some(labels) = labels {
        let labels = std::fs::canonicalize(labels)
            .map_err(|error| (2, format!("cannot access labels file: {error}")))?;
        let labels_hash = quantforge_core::artifacts::fingerprint_file(&labels)
            .map_err(|error| (2, format!("cannot fingerprint labels file: {error}")))?
            .0;
        settings.insert(
            "labels_path".to_owned(),
            serde_json::Value::String(labels.to_string_lossy().into_owned()),
        );
        settings.insert(
            "labels_sha256".to_owned(),
            serde_json::Value::String(labels_hash.clone()),
        );
        inputs.insert(
            "labels_path".to_owned(),
            serde_json::Value::String(labels.to_string_lossy().into_owned()),
        );
        inputs.insert(
            "labels_sha256".to_owned(),
            serde_json::Value::String(labels_hash),
        );
    }
    if let Some(parent) = output_dir.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| (3, format!("cannot create dataset output parent: {error}")))?;
    }
    std::fs::create_dir_all(&output_dir).map_err(|error| {
        (
            3,
            format!("cannot create dataset output directory: {error}"),
        )
    })?;
    if std::fs::read_dir(&output_dir)
        .map_err(|error| {
            (
                3,
                format!("cannot inspect dataset output directory: {error}"),
            )
        })?
        .next()
        .is_some()
    {
        return Err((2, "dataset output directory must be empty".to_owned()));
    }
    let worker_path = locate_quantization_worker(worker)?;
    let working_directory = env::current_dir()
        .map_err(|error| (3, format!("could not determine current directory: {error}")))?;
    let request = quantforge_core::protocol::WorkerRequest::new(
        format!(
            "dataset-prepare-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ),
        "prepare_dataset",
        inputs.into_iter().collect(),
        settings.into_iter().collect(),
        600,
        output_dir.to_string_lossy(),
    )
    .map_err(|error| (2, format!("invalid dataset preparation request: {error}")))?;
    let specification = quantforge_core::worker::WorkerSpec::new(worker_path, working_directory)
        .timeout(Duration::from_secs(600));
    let output = quantforge_core::worker::run_protocol_worker(
        &specification,
        &request,
        &quantforge_core::worker::CancellationToken::default(),
    )
    .map_err(|error| (3, format!("dataset preparation worker failed: {error}")))?;
    match &output.response {
        quantforge_core::protocol::WorkerResponse::Ok { result, .. } => {
            let value = serde_json::to_value(result).map_err(|error| (3, error.to_string()))?;
            if json_output {
                println!(
                    "{}",
                    serde_json::to_string(&value).map_err(|error| (3, error.to_string()))?
                );
            } else {
                println!(
                    "Dataset prepared: {} rows, {} calibration and {} held-out samples\nOutput: {}",
                    value["sample_count"],
                    value["calibration_count"],
                    value["evaluation_count"],
                    output_dir.display()
                );
            }
            Ok(())
        }
        quantforge_core::protocol::WorkerResponse::Error { error, .. } => Err((
            3,
            format!(
                "dataset preparation rejected ({:?}): {}",
                error.code, error.message
            ),
        )),
        quantforge_core::protocol::WorkerResponse::Cancelled { .. } => {
            Err((3, "dataset preparation was cancelled".to_owned()))
        }
    }
}

fn dataset_inspect_command(options: &[String]) -> Result<(), (u8, String)> {
    let mut source = None;
    let mut config_path = None;
    let mut labels = None;
    let mut worker = None;
    let mut json_output = false;
    let mut index = 0;
    while index < options.len() {
        if options[index] == "--json" {
            if json_output {
                return Err((2, "--json was provided more than once".into()));
            }
            json_output = true;
            index += 1;
            continue;
        }
        let option = options[index].as_str();
        let value = options
            .get(index + 1)
            .filter(|value| !value.is_empty() && !value.starts_with("--"))
            .ok_or_else(|| (2, format!("{option} requires a path")))?;
        let destination = match option {
            "--source" => &mut source,
            "--config" => &mut config_path,
            "--labels" => &mut labels,
            "--worker" => &mut worker,
            _ => return Err((2, format!("unknown dataset inspect option '{option}'"))),
        };
        if destination.replace(PathBuf::from(value)).is_some() {
            return Err((2, format!("{option} was provided more than once")));
        }
        index += 2;
    }
    let source = std::fs::canonicalize(
        source.ok_or_else(|| (2, "dataset inspect requires --source PATH".into()))?,
    )
    .map_err(|error| (2, format!("cannot access dataset source: {error}")))?;
    let source_hash = if source.is_dir() {
        "image-folder".to_owned()
    } else {
        quantforge_core::artifacts::fingerprint_file(&source)
            .map_err(|error| (2, format!("cannot fingerprint dataset source: {error}")))?
            .0
    };
    let mut settings = serde_json::Map::new();
    if let Some(config_path) = config_path {
        settings = serde_json::from_slice(
            &std::fs::read(config_path)
                .map_err(|error| (2, format!("cannot read dataset configuration: {error}")))?,
        )
        .map_err(|error| {
            (
                2,
                format!("dataset inspection settings must be a JSON object: {error}"),
            )
        })?;
    }
    let mut inputs = serde_json::Map::from_iter([
        (
            "source_path".to_owned(),
            serde_json::Value::String(source.to_string_lossy().into_owned()),
        ),
        (
            "source_sha256".to_owned(),
            serde_json::Value::String(source_hash),
        ),
    ]);
    if let Some(labels) = labels {
        let labels = std::fs::canonicalize(labels)
            .map_err(|error| (2, format!("cannot access labels file: {error}")))?;
        let (digest, _) = quantforge_core::artifacts::fingerprint_file(&labels)
            .map_err(|error| (2, error.to_string()))?;
        inputs.insert(
            "labels_path".to_owned(),
            serde_json::Value::String(labels.to_string_lossy().into_owned()),
        );
        inputs.insert(
            "labels_sha256".to_owned(),
            serde_json::Value::String(digest),
        );
    }
    let output_dir = source
        .parent()
        .ok_or((2, "dataset source has no parent directory".into()))?;
    let worker = locate_quantization_worker(worker)?;
    let cwd = env::current_dir().map_err(|error| (3, error.to_string()))?;
    let request = quantforge_core::protocol::WorkerRequest::new(
        format!(
            "dataset-inspect-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ),
        "inspect_dataset",
        inputs.into_iter().collect(),
        settings.into_iter().collect(),
        120,
        output_dir.to_string_lossy(),
    )
    .map_err(|error| (2, error.to_string()))?;
    let spec =
        quantforge_core::worker::WorkerSpec::new(worker, cwd).timeout(Duration::from_secs(120));
    let output = quantforge_core::worker::run_protocol_worker(
        &spec,
        &request,
        &quantforge_core::worker::CancellationToken::default(),
    )
    .map_err(|error| (3, format!("dataset inspection worker failed: {error}")))?;
    match output.response {
        quantforge_core::protocol::WorkerResponse::Ok { result, .. } => {
            let result = serde_json::to_value(result).map_err(|error| (3, error.to_string()))?;
            if json_output {
                println!(
                    "{}",
                    serde_json::to_string(&result).map_err(|error| (3, error.to_string()))?
                );
            } else {
                println!(
                    "{} dataset: {} rows, {} columns\nSource SHA-256: {}",
                    result["format"],
                    result["row_count"],
                    result["columns"].as_array().map_or(0, Vec::len),
                    result["sha256"]
                );
            }
            Ok(())
        }
        quantforge_core::protocol::WorkerResponse::Error { error, .. } => Err((
            3,
            format!(
                "dataset inspection rejected ({:?}): {}",
                error.code, error.message
            ),
        )),
        quantforge_core::protocol::WorkerResponse::Cancelled { .. } => {
            Err((3, "dataset inspection was cancelled".into()))
        }
    }
}

fn quantize_command(options: &[String]) -> Result<(), (u8, String)> {
    if options.first().map(String::as_str) == Some("static") {
        return static_quantize_command(&options[1..]);
    }
    if options.first().map(String::as_str) != Some("dynamic") {
        return Err((
            2,
            "quantize requires the supported method 'dynamic'".to_owned(),
        ));
    }
    let mut model_path = None;
    let mut output_directory = None;
    let mut worker_path = None;
    let mut settings = quantforge_core::quantization::DynamicQuantizationSettings::default();
    let mut per_channel_seen = false;
    let mut reduce_range_seen = false;
    let mut op_type_seen = false;
    let mut json_output = false;
    let mut index = 1;
    while index < options.len() {
        let option = options[index].as_str();
        match option {
            "--per-channel" => {
                if per_channel_seen {
                    return Err((2, "--per-channel was provided more than once".to_owned()));
                }
                per_channel_seen = true;
                settings.per_channel = true;
                index += 1;
            }
            "--reduce-range" => {
                if reduce_range_seen {
                    return Err((2, "--reduce-range was provided more than once".to_owned()));
                }
                reduce_range_seen = true;
                settings.reduce_range = true;
                index += 1;
            }
            "--json" => {
                if json_output {
                    return Err((2, "--json was provided more than once".to_owned()));
                }
                json_output = true;
                index += 1;
            }
            option @ ("--model" | "--output" | "--worker" | "--op-type" | "--exclude-node") => {
                let value = options
                    .get(index + 1)
                    .filter(|value| !value.is_empty() && !value.starts_with("--"))
                    .ok_or_else(|| (2, format!("{option} requires a value")))?;
                let value_path = PathBuf::from(value);
                match option {
                    "--model" => {
                        if model_path.replace(value_path).is_some() {
                            return Err((2, "--model was provided more than once".to_owned()));
                        }
                    }
                    "--output" => {
                        if output_directory.replace(value_path).is_some() {
                            return Err((2, "--output was provided more than once".to_owned()));
                        }
                    }
                    "--worker" => {
                        if worker_path.replace(value_path).is_some() {
                            return Err((2, "--worker was provided more than once".to_owned()));
                        }
                    }
                    "--op-type" => {
                        if !op_type_seen {
                            settings.op_types_to_quantize.clear();
                            op_type_seen = true;
                        }
                        settings.op_types_to_quantize.push(value.clone());
                    }
                    _ => settings.nodes_to_exclude.push(value.clone()),
                }
                index += 2;
            }
            _ => return Err((2, format!("unknown quantize option '{option}'"))),
        }
    }
    let model_path = model_path.ok_or_else(|| (2, "quantize requires --model PATH".to_owned()))?;
    let output_directory =
        output_directory.ok_or_else(|| (2, "quantize requires --output DIR".to_owned()))?;
    settings
        .validate()
        .map_err(|error| (2, format!("invalid dynamic quantization settings: {error}")))?;
    std::fs::create_dir_all(&output_directory).map_err(|error| {
        (
            3,
            format!("could not create quantization output directory: {error}"),
        )
    })?;
    let output_directory = output_directory.canonicalize().map_err(|error| {
        (
            3,
            format!("could not resolve quantization output directory: {error}"),
        )
    })?;
    let worker_path = locate_quantization_worker(worker_path)?;
    let working_directory = env::current_dir()
        .map_err(|error| (3, format!("could not determine current directory: {error}")))?;
    let worker = quantforge_core::worker::WorkerSpec::new(worker_path, working_directory)
        .timeout(Duration::from_secs(3600));
    let cancellation = quantforge_core::worker::CancellationToken::default();
    let result = quantforge_core::quantization::run_dynamic_quantization(
        &worker,
        &cancellation,
        &model_path,
        &output_directory,
        &settings,
    )
    .map_err(|error| (3, format!("dynamic INT8 quantization failed: {error}")))?;
    let report_path = output_directory.join("quantization.json");
    let report_bytes = serde_json::to_vec_pretty(&result).map_err(|error| {
        (
            3,
            format!("could not serialize quantization result: {error}"),
        )
    })?;
    std::fs::write(&report_path, report_bytes)
        .map_err(|error| (3, format!("could not write quantization report: {error}")))?;
    if json_output {
        println!(
            "{}",
            serde_json::to_string(&result).map_err(|error| (
                3,
                format!("could not serialize quantization result: {error}")
            ))?
        );
    } else {
        println!("QuantForge dynamic INT8 quantization completed");
        println!("Artifact: {}", result.model_path.display());
        println!("SHA-256: {}", result.model_sha256);
        println!("Size: {} bytes", result.model_bytes);
        println!(
            "Quantized integer operators: {}",
            result.quantized_operator_count
        );
        println!("Report: {}", report_path.display());
    }
    Ok(())
}

fn static_quantize_command(options: &[String]) -> Result<(), (u8, String)> {
    let mut model = None;
    let mut contract = None;
    let mut validation_manifest = None;
    let mut output = None;
    let mut worker_path = None;
    let mut settings = quantforge_core::quantization::StaticQuantizationSettings::default();
    let mut ops_seen = false;
    let mut format_seen = false;
    let mut method_seen = false;
    let mut json_output = false;
    let mut per_channel_seen = false;
    let mut reduce_range_seen = false;
    let mut index = 0;
    while index < options.len() {
        match options[index].as_str() {
            "--json" if !json_output => {
                json_output = true;
                index += 1;
            }
            "--json" => return Err((2, "--json was provided more than once".into())),
            "--per-channel" if !per_channel_seen => {
                settings.per_channel = true;
                per_channel_seen = true;
                index += 1;
            }
            "--per-channel" => return Err((2, "--per-channel was provided more than once".into())),
            "--reduce-range" if !reduce_range_seen => {
                settings.reduce_range = true;
                reduce_range_seen = true;
                index += 1;
            }
            "--reduce-range" => {
                return Err((2, "--reduce-range was provided more than once".into()))
            }
            option @ ("--model"
            | "--calibration-contract"
            | "--validation-manifest"
            | "--output"
            | "--worker"
            | "--format"
            | "--method"
            | "--op-type") => {
                let value = options
                    .get(index + 1)
                    .filter(|value| !value.is_empty() && !value.starts_with("--"))
                    .ok_or_else(|| (2, format!("{option} requires a value")))?;
                match option {
                    "--model" if model.replace(PathBuf::from(value)).is_none() => {}
                    "--calibration-contract"
                        if contract.replace(PathBuf::from(value)).is_none() => {}
                    "--validation-manifest"
                        if validation_manifest.replace(PathBuf::from(value)).is_none() => {}
                    "--output" if output.replace(PathBuf::from(value)).is_none() => {}
                    "--worker" if worker_path.replace(PathBuf::from(value)).is_none() => {}
                    "--format" if !format_seen => {
                        settings.quant_format = value.clone();
                        format_seen = true;
                    }
                    "--method" if !method_seen => {
                        settings.calibration_method = value.clone();
                        method_seen = true;
                    }
                    "--op-type" => {
                        if !ops_seen {
                            settings.op_types_to_quantize.clear();
                            ops_seen = true;
                        }
                        settings.op_types_to_quantize.push(value.clone());
                    }
                    _ => return Err((2, format!("{option} was provided more than once"))),
                }
                index += 2;
            }
            other => return Err((2, format!("unknown static quantize option '{other}'"))),
        }
    }
    let model = model.ok_or_else(|| (2, "quantize static requires --model PATH".into()))?;
    let contract = contract.ok_or_else(|| {
        (
            2,
            "quantize static requires --calibration-contract PATH".into(),
        )
    })?;
    let validation_manifest = validation_manifest.ok_or_else(|| {
        (
            2,
            "quantize static requires --validation-manifest PATH".into(),
        )
    })?;
    let output = output.ok_or_else(|| (2, "quantize static requires --output DIR".into()))?;
    settings
        .validate()
        .map_err(|error| (2, format!("invalid static quantization settings: {error}")))?;
    std::fs::create_dir_all(&output)
        .map_err(|error| (3, format!("could not create output directory: {error}")))?;
    let output = output
        .canonicalize()
        .map_err(|error| (3, format!("could not resolve output directory: {error}")))?;
    let worker_path = locate_quantization_worker(worker_path)?;
    let cwd = env::current_dir()
        .map_err(|error| (3, format!("could not determine current directory: {error}")))?;
    let worker = quantforge_core::worker::WorkerSpec::new(worker_path, cwd)
        .timeout(Duration::from_secs(3600));
    let result = quantforge_core::quantization::run_static_quantization(
        &worker,
        &quantforge_core::worker::CancellationToken::default(),
        &model,
        &contract,
        &validation_manifest,
        &output,
        &settings,
    )
    .map_err(|error| (3, format!("static INT8 quantization failed: {error}")))?;
    let report_path = output.join("quantization.json");
    std::fs::write(
        &report_path,
        serde_json::to_vec_pretty(&result).map_err(|error| {
            (
                3,
                format!("could not serialize quantization report: {error}"),
            )
        })?,
    )
    .map_err(|error| (3, format!("could not write quantization report: {error}")))?;
    if json_output {
        println!(
            "{}",
            serde_json::to_string(&result)
                .map_err(|error| (3, format!("could not serialize result: {error}")))?
        );
    } else {
        println!("QuantForge static INT8 quantization completed\nArtifact: {}\nSHA-256: {}\nSize: {} bytes\nCalibration rows: {}\nReport: {}",
        result.model_path.display(), result.model_sha256, result.model_bytes, result.calibration_sample_count, report_path.display());
    }
    Ok(())
}

fn locate_quantization_worker(worker_path: Option<PathBuf>) -> Result<PathBuf, (u8, String)> {
    worker_path
        .or_else(|| env::var_os("QUANTFORGE_QUANTIZATION_WORKER").map(PathBuf::from))
        .or_else(|| {
            env::current_exe()
                .ok()
                .and_then(|executable| executable.parent().map(PathBuf::from))
                .map(|directory| {
                    directory
                        .join("quantization-worker")
                        .join("quantforge-quantization-worker.exe")
                })
        })
        .ok_or_else(|| {
            (
                3,
                "could not locate quantforge-quantization-worker.exe".to_owned(),
            )
        })
}

fn baseline_command(options: &[String]) -> Result<(), (u8, String)> {
    let mut model_path = None;
    let mut dataset_path = None;
    let mut preprocessing_path = None;
    let mut output_directory = None;
    let mut worker_path = None;
    let mut json_output = false;
    let mut index = 0;
    while index < options.len() {
        match options[index].as_str() {
            "--json" => {
                if json_output {
                    return Err((2, "--json was provided more than once".to_owned()));
                }
                json_output = true;
                index += 1;
            }
            option @ ("--model" | "--dataset" | "--preprocess" | "--output" | "--worker") => {
                let value = options
                    .get(index + 1)
                    .ok_or_else(|| (2, format!("{option} requires a path")))?;
                if value.is_empty() || value.starts_with("--") {
                    return Err((2, format!("{option} requires a path")));
                }
                let destination = match option {
                    "--model" => &mut model_path,
                    "--dataset" => &mut dataset_path,
                    "--preprocess" => &mut preprocessing_path,
                    "--output" => &mut output_directory,
                    _ => &mut worker_path,
                };
                if destination.replace(PathBuf::from(value)).is_some() {
                    return Err((2, format!("{option} was provided more than once")));
                }
                index += 2;
            }
            other => return Err((2, format!("unknown baseline option '{other}'"))),
        }
    }
    let model_path = model_path.ok_or_else(|| (2, "baseline requires --model PATH".to_owned()))?;
    let dataset_path =
        dataset_path.ok_or_else(|| (2, "baseline requires --dataset PATH".to_owned()))?;
    let preprocessing_path =
        preprocessing_path.ok_or_else(|| (2, "baseline requires --preprocess PATH".to_owned()))?;
    let output_directory =
        output_directory.ok_or_else(|| (2, "baseline requires --output DIR".to_owned()))?;
    let worker_path = locate_worker(worker_path)?;
    let working_directory = env::current_dir()
        .map_err(|error| (3, format!("could not determine current directory: {error}")))?;
    std::fs::create_dir_all(&output_directory)
        .map_err(|error| (3, format!("could not create report directory: {error}")))?;
    let artifact_store =
        quantforge_core::artifacts::ArtifactStore::open(&output_directory.join("artifacts"))
            .map_err(|error| (3, format!("could not open artifact store: {error}")))?;
    let model_artifact = artifact_store
        .ingest(&model_path)
        .map_err(|error| (3, format!("could not register source model: {error}")))?;
    let store =
        quantforge_core::store::ExperimentStore::open(&output_directory.join("experiments.sqlite"))
            .map_err(|error| (3, format!("could not open experiment journal: {error}")))?;
    let experiment_id = format!(
        "baseline-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    );
    let (dataset_sha256, _) =
        quantforge_core::artifacts::fingerprint_file(&dataset_path).map_err(|error| {
            (
                3,
                format!("could not fingerprint validation dataset: {error}"),
            )
        })?;
    let created = store
        .create(&quantforge_core::store::ExperimentSpec {
            id: experiment_id.clone(),
            configuration: serde_json::json!({
                "workflow": "baseline",
                "dataset_id": "uci-optical-recognition-of-handwritten-digits",
                "dataset_split": "test",
                "preprocessing_id": "uci-optdigits8-to-mnist28-v1",
                "source": "cli-baseline",
            }),
            source_model_sha256: model_artifact.sha256.clone(),
            validation_manifest_sha256: dataset_sha256.clone(),
            calibration_manifest_sha256: None,
        })
        .map_err(|error| (3, format!("could not create baseline experiment: {error}")))?;
    store
        .transition(
            &created.id,
            quantforge_core::store::ExperimentStatus::Running,
            &serde_json::json!({"source": "cli-baseline"}),
        )
        .map_err(|error| (3, format!("could not start baseline experiment: {error}")))?;
    let report = match quantforge_core::evaluation::evaluate_uci_optdigits_top1(
        &model_path,
        &dataset_path,
        &preprocessing_path,
        &worker_path,
        &working_directory,
    ) {
        Ok(report) => report,
        Err(error) => {
            let journal = store.transition(
                &created.id,
                quantforge_core::store::ExperimentStatus::Failed,
                &serde_json::json!({"error": error.to_string()}),
            );
            return match journal {
                Ok(_) => Err((3, format!("baseline evaluation failed: {error}"))),
                Err(journal_error) => Err((3, format!("baseline evaluation failed: {error}; could not record failure: {journal_error}"))),
            };
        }
    };
    if report.model_sha256 != model_artifact.sha256 || report.dataset_sha256 != dataset_sha256 {
        let _ = store.transition(
            &created.id,
            quantforge_core::store::ExperimentStatus::Failed,
            &serde_json::json!({"error": "input changed during baseline evaluation"}),
        );
        return Err((
            3,
            "model or validation dataset changed during baseline evaluation".to_owned(),
        ));
    }
    let report_path = output_directory.join("baseline.json");
    let report_bytes = serde_json::to_vec_pretty(&report)
        .map_err(|error| (3, format!("could not serialize baseline report: {error}")))?;
    std::fs::write(&report_path, report_bytes)
        .map_err(|error| (3, format!("could not write baseline report: {error}")))?;
    let report_artifact = artifact_store
        .ingest(&report_path)
        .map_err(|error| (3, format!("could not register baseline report: {error}")))?;
    store
        .attach_artifact(
            &artifact_store,
            &created.id,
            "source-model",
            &model_artifact,
        )
        .and_then(|_| {
            store.attach_artifact(
                &artifact_store,
                &created.id,
                "baseline-report",
                &report_artifact,
            )
        })
        .map_err(|error| (3, format!("could not index baseline artifacts: {error}")))?;
    store
        .transition(
            &created.id,
            quantforge_core::store::ExperimentStatus::Succeeded,
            &serde_json::json!({
                "correct_count": report.correct_count,
                "sample_count": report.sample_count,
                "top1_accuracy": report.top1_accuracy,
                "report_sha256": report_artifact.sha256,
            }),
        )
        .map_err(|error| (3, format!("could not finish baseline experiment: {error}")))?;
    if json_output {
        println!(
            "{}",
            serde_json::to_string(&report).map_err(|error| {
                (3, format!("could not serialize baseline result: {error}"))
            })?
        );
    } else {
        println!("QuantForge top-1 baseline completed");
        println!("Dataset: {} ({})", report.dataset_id, report.dataset_split);
        println!(
            "Accuracy: {:.6} ({}/{})",
            report.top1_accuracy, report.correct_count, report.sample_count
        );
        println!("ONNX Runtime: {}", report.runtime_version);
        println!("Report: {}", report_path.display());
    }
    Ok(())
}

fn locate_worker(worker_path: Option<PathBuf>) -> Result<PathBuf, (u8, String)> {
    worker_path
        .or_else(|| env::var_os("QUANTFORGE_BENCHMARK_WORKER").map(PathBuf::from))
        .or_else(|| {
            env::current_exe()
                .ok()
                .and_then(|executable| executable.parent().map(PathBuf::from))
                .map(|directory| directory.join("quantforge-benchmark-worker.exe"))
        })
        .ok_or_else(|| {
            (
                3,
                "could not locate quantforge-benchmark-worker.exe".to_owned(),
            )
        })
}

fn inspect_command(options: &[String]) -> Result<(), (u8, String)> {
    let mut model_path = None;
    let mut worker_path = None;
    let mut quantization_worker_path = None;
    let mut inspect_graph = false;
    let mut json_output = false;
    let mut index = 0;
    while index < options.len() {
        match options[index].as_str() {
            "--json" => {
                if json_output {
                    return Err((2, "--json was provided more than once".to_owned()));
                }
                json_output = true;
                index += 1;
            }
            "--graph" if !inspect_graph => {
                inspect_graph = true;
                index += 1;
            }
            "--graph" => return Err((2, "--graph was provided more than once".into())),
            option @ ("--model" | "--worker" | "--quantization-worker") => {
                let value = options
                    .get(index + 1)
                    .ok_or_else(|| (2, format!("{option} requires a path")))?;
                if value.is_empty() || value.starts_with("--") {
                    return Err((2, format!("{option} requires a path")));
                }
                let destination = match option {
                    "--model" => &mut model_path,
                    "--worker" => &mut worker_path,
                    _ => &mut quantization_worker_path,
                };
                if destination.replace(PathBuf::from(value)).is_some() {
                    return Err((2, format!("{option} was provided more than once")));
                }
                index += 2;
            }
            other => return Err((2, format!("unknown inspect option '{other}'"))),
        }
    }

    let model_path = model_path.ok_or_else(|| (2, "inspect requires --model PATH".to_owned()))?;
    let model_path = std::fs::canonicalize(&model_path)
        .map_err(|error| (2, format!("cannot access model path: {error}")))?;
    let model_path_text = model_path
        .to_str()
        .ok_or_else(|| (2, "model path must be valid Unicode".to_owned()))?;
    if inspect_graph {
        return inspect_graph_command(
            &model_path,
            model_path_text,
            quantization_worker_path,
            json_output,
        );
    }
    let worker_path = locate_worker(worker_path)?;
    let working_directory = env::current_dir()
        .map_err(|error| (3, format!("could not determine current directory: {error}")))?;
    let process_id = std::process::id();
    let request = quantforge_core::protocol::WorkerRequest::new(
        format!("inspect-{process_id}"),
        "inspect",
        quantforge_core::protocol::JsonObject::from([(
            "model_path".to_owned(),
            serde_json::Value::String(model_path_text.to_owned()),
        )]),
        quantforge_core::protocol::JsonObject::new(),
        300,
        "runs/inspect",
    )
    .map_err(|error| (2, format!("invalid inspect request: {error}")))?;
    let specification = quantforge_core::worker::WorkerSpec::new(worker_path, working_directory)
        .timeout(Duration::from_secs(300));
    let output = quantforge_core::worker::run_protocol_worker(
        &specification,
        &request,
        &quantforge_core::worker::CancellationToken::default(),
    )
    .map_err(|error| (3, format!("native model inspection failed: {error}")))?;

    match &output.response {
        quantforge_core::protocol::WorkerResponse::Ok { .. } if json_output => {
            println!(
                "{}",
                serde_json::to_string(&output.response).map_err(|error| (
                    3,
                    format!("could not serialize inspection result: {error}")
                ))?
            );
        }
        quantforge_core::protocol::WorkerResponse::Ok { result, .. } => {
            let result = serde_json::to_value(result)
                .map_err(|error| (3, format!("could not read inspection result: {error}")))?;
            println!("ONNX model inspection succeeded");
            println!(
                "Runtime: {}",
                result["runtime_version"].as_str().unwrap_or("unknown")
            );
            println!("Execution provider: CPUExecutionProvider");
            for (label, key) in [("Inputs", "inputs"), ("Outputs", "outputs")] {
                println!("{label}:");
                if let Some(values) = result[key].as_array() {
                    for value in values {
                        let name = value["name"].as_str().unwrap_or("unknown");
                        let element_type = value["element_type"].as_str().unwrap_or("non-tensor");
                        let shape = value["shape"]
                            .as_array()
                            .map(|dimensions| {
                                dimensions
                                    .iter()
                                    .map(|dimension| {
                                        dimension
                                            .as_i64()
                                            .map_or_else(|| "?".to_owned(), |size| size.to_string())
                                    })
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            })
                            .unwrap_or_default();
                        println!("  {name}: {element_type} [{shape}]");
                    }
                }
            }
        }
        quantforge_core::protocol::WorkerResponse::Error { error, .. } if json_output => {
            println!(
                "{}",
                serde_json::to_string(&output.response).map_err(|serialization| (
                    3,
                    format!("could not serialize worker error: {serialization}")
                ))?
            );
            return Err((3, format!("model inspection rejected: {}", error.message)));
        }
        quantforge_core::protocol::WorkerResponse::Error { error, .. } => {
            return Err((3, format!("model inspection rejected: {}", error.message)));
        }
        quantforge_core::protocol::WorkerResponse::Cancelled { .. } => {
            return Err((3, "model inspection was cancelled".to_owned()));
        }
    }
    Ok(())
}

fn typed_infer_command(options: &[String]) -> Result<(), (u8, String)> {
    let mut model = None;
    let mut payload_path = None;
    let mut worker = None;
    let mut json_output = false;
    let mut index = 0;
    while index < options.len() {
        match options[index].as_str() {
            "--json" if !json_output => {
                json_output = true;
                index += 1;
            }
            option @ ("--model" | "--payload" | "--worker") => {
                let value = options
                    .get(index + 1)
                    .ok_or_else(|| (2, format!("{option} requires a path")))?;
                if value.is_empty() || value.starts_with("--") {
                    return Err((2, format!("{option} requires a path")));
                }
                let destination = match option {
                    "--model" => &mut model,
                    "--payload" => &mut payload_path,
                    _ => &mut worker,
                };
                if destination.replace(PathBuf::from(value)).is_some() {
                    return Err((2, format!("{option} was provided more than once")));
                }
                index += 2;
            }
            other => return Err((2, format!("unknown infer option '{other}'"))),
        }
    }
    let model = model.ok_or_else(|| (2, "infer requires --model PATH".to_owned()))?;
    let payload_path =
        payload_path.ok_or_else(|| (2, "infer requires --payload JSON".to_owned()))?;
    let model = std::fs::canonicalize(model)
        .map_err(|error| (2, format!("cannot access model path: {error}")))?;
    let payload_bytes = std::fs::read(&payload_path)
        .map_err(|error| (2, format!("cannot read tensor payload: {error}")))?;
    if payload_bytes.len() > 4 * 1024 * 1024 {
        return Err((
            2,
            "typed inference payload exceeds the 4 MiB worker limit".into(),
        ));
    }
    let payload: quantforge_core::typed_inference::TypedInferencePayload =
        serde_json::from_slice(&payload_bytes)
            .map_err(|error| (2, format!("invalid typed inference payload: {error}")))?;
    let worker = locate_worker(worker)?;
    let cwd = std::env::current_dir()
        .map_err(|error| (3, format!("could not determine current directory: {error}")))?;
    let result = quantforge_core::typed_inference::infer(
        &model,
        &payload,
        &worker,
        &cwd,
        Duration::from_secs(300),
    )
    .map_err(|error| (3, error.to_string()))?;
    if json_output {
        println!(
            "{}",
            serde_json::to_string(&result).map_err(|error| (
                3,
                format!("could not serialize typed inference result: {error}")
            ))?
        );
    } else {
        println!(
            "Typed ONNX inference succeeded\n{}",
            serde_json::to_string_pretty(&result).map_err(|error| (3, error.to_string()))?
        );
    }
    Ok(())
}

fn typed_profile_command(options: &[String]) -> Result<(), (u8, String)> {
    let mut model = None;
    let mut payload_path = None;
    let mut output = None;
    let mut worker = None;
    let mut experiment_id = None;
    let mut candidate_id = "standalone".to_owned();
    let mut warmup = 5usize;
    let mut iterations = 20usize;
    let mut json_output = false;
    let mut index = 0;
    while index < options.len() {
        match options[index].as_str() {
            "--json" if !json_output => {
                json_output = true;
                index += 1;
            }
            option @ ("--model" | "--payload" | "--output" | "--worker" | "--warmup"
            | "--iterations" | "--experiment" | "--candidate") => {
                let value = options
                    .get(index + 1)
                    .filter(|value| !value.is_empty() && !value.starts_with("--"))
                    .ok_or_else(|| (2, format!("{option} requires a value")))?;
                match option {
                    "--model" if model.replace(PathBuf::from(value)).is_none() => {}
                    "--payload" if payload_path.replace(PathBuf::from(value)).is_none() => {}
                    "--output" if output.replace(PathBuf::from(value)).is_none() => {}
                    "--worker" if worker.replace(PathBuf::from(value)).is_none() => {}
                    "--experiment" if experiment_id.replace(value.clone()).is_none() => {}
                    "--candidate" if candidate_id == "standalone" => candidate_id = value.clone(),
                    "--warmup" => {
                        warmup = value
                            .parse()
                            .map_err(|_| (2, "--warmup must be a positive integer".into()))?
                    }
                    "--iterations" => {
                        iterations = value
                            .parse()
                            .map_err(|_| (2, "--iterations must be a positive integer".into()))?
                    }
                    _ => return Err((2, format!("{option} was provided more than once"))),
                }
                index += 2;
            }
            other => return Err((2, format!("unknown profile option '{other}'"))),
        }
    }
    if warmup == 0 || warmup > 10_000 || iterations == 0 || iterations > 10_000 {
        return Err((
            2,
            "profile warmup and iterations must each be 1..=10000".into(),
        ));
    }
    let model =
        std::fs::canonicalize(model.ok_or_else(|| (2, "profile requires --model PATH".into()))?)
            .map_err(|error| (2, format!("cannot access model path: {error}")))?;
    let payload_path = payload_path.ok_or_else(|| (2, "profile requires --payload JSON".into()))?;
    let payload_bytes = std::fs::read(&payload_path)
        .map_err(|error| (2, format!("cannot read tensor payload: {error}")))?;
    if payload_bytes.len() > 4 * 1024 * 1024 {
        return Err((
            2,
            "typed profile payload exceeds the 4 MiB worker limit".into(),
        ));
    }
    let payload: quantforge_core::typed_inference::TypedInferencePayload =
        serde_json::from_slice(&payload_bytes)
            .map_err(|error| (2, format!("invalid typed inference payload: {error}")))?;
    let output = output.ok_or_else(|| (2, "profile requires --output DIR".into()))?;
    std::fs::create_dir_all(&output).map_err(|error| {
        (
            3,
            format!("could not create profile output directory: {error}"),
        )
    })?;
    let output = output.canonicalize().map_err(|error| {
        (
            3,
            format!("could not resolve profile output directory: {error}"),
        )
    })?;
    let worker = locate_worker(worker)?;
    let settings = quantforge_core::protocol::JsonObject::from([
        ("warmup_runs".into(), warmup.into()),
        ("profiling_iterations".into(), iterations.into()),
        ("intra_op_threads".into(), 1.into()),
        ("graph_optimization_level".into(), "disable".into()),
    ]);
    let mut result = quantforge_core::typed_inference::profile(
        &model,
        &payload,
        &worker,
        &output,
        Duration::from_secs(600),
        &settings,
        &quantforge_core::worker::CancellationToken::default(),
    )
    .map_err(|error| (3, format!("ONNX Runtime profiling failed: {error}")))?;
    let model_sha256 = quantforge_core::artifacts::fingerprint_file(&model)
        .map_err(|error| (3, error.to_string()))?
        .0;
    let profile_id = format!(
        "profile-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
    );
    let mut profile = result
        .get("profiling")
        .ok_or_else(|| (3, "native worker omitted profiling results".into()))?
        .clone();
    profile["profile_id"] = serde_json::Value::String(profile_id.clone());
    profile["model_sha256"] = serde_json::Value::String(model_sha256.clone());
    profile["candidate_id"] = serde_json::Value::String(candidate_id.clone());
    if let Some(experiment) = &experiment_id {
        let store =
            quantforge_core::store::ExperimentStore::open(&output.join("experiments.sqlite"))
                .map_err(|error| (3, format!("cannot open experiment profile store: {error}")))?;
        store
            .save_operator_profile(
                &profile_id,
                Some(experiment),
                &model_sha256,
                &candidate_id,
                &profile,
            )
            .map_err(|error| (3, format!("could not persist operator profile: {error}")))?;
    }
    let report_path = output.join(format!("{profile_id}.json"));
    profile["report_path"] = serde_json::Value::String(report_path.to_string_lossy().into_owned());
    result["profiling"] = profile;
    std::fs::write(
        &report_path,
        serde_json::to_vec_pretty(&result).map_err(|error| (3, error.to_string()))?,
    )
    .map_err(|error| (3, format!("could not write profiling report: {error}")))?;
    let report = result;
    if json_output {
        println!(
            "{}",
            serde_json::to_string(&report).map_err(|error| (3, error.to_string()))?
        );
    } else {
        println!(
            "ONNX Runtime profiling completed\n{}",
            serde_json::to_string_pretty(&report).map_err(|error| (3, error.to_string()))?
        );
    }
    Ok(())
}

fn inspect_graph_command(
    model_path: &std::path::Path,
    model_path_text: &str,
    worker_path: Option<PathBuf>,
    json_output: bool,
) -> Result<(), (u8, String)> {
    let worker_path = locate_quantization_worker(worker_path)?;
    let working_directory = env::current_dir()
        .map_err(|error| (3, format!("could not determine current directory: {error}")))?;
    let (model_sha256, _) = quantforge_core::artifacts::fingerprint_file(model_path)
        .map_err(|error| (2, format!("could not fingerprint graph model: {error}")))?;
    let request = quantforge_core::protocol::WorkerRequest::new(
        format!("graph-inspect-{}", std::process::id()),
        "inspect_graph",
        quantforge_core::protocol::JsonObject::from([
            (
                "model_path".into(),
                serde_json::Value::String(model_path_text.into()),
            ),
            (
                "model_sha256".into(),
                serde_json::Value::String(model_sha256),
            ),
        ]),
        quantforge_core::protocol::JsonObject::new(),
        300,
        model_path
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."))
            .to_str()
            .ok_or((2, "model directory must be valid Unicode".to_owned()))?,
    )
    .map_err(|error| (2, format!("invalid graph-inspection request: {error}")))?;
    let specification = quantforge_core::worker::WorkerSpec::new(worker_path, working_directory)
        .timeout(Duration::from_secs(300))
        .output_limits(16 * 1024 * 1024, 4 * 1024 * 1024);
    let output = quantforge_core::worker::run_protocol_worker(
        &specification,
        &request,
        &quantforge_core::worker::CancellationToken::default(),
    )
    .map_err(|error| (3, format!("ONNX graph inspection worker failed: {error}")))?;
    match &output.response {
        quantforge_core::protocol::WorkerResponse::Ok { .. } if json_output => {
            println!(
                "{}",
                serde_json::to_string(&output.response).map_err(|error| (
                    3,
                    format!("could not serialize graph inspection result: {error}"),
                ))?
            );
        }
        quantforge_core::protocol::WorkerResponse::Ok { result, .. } => {
            println!("ONNX graph inspection succeeded");
            println!(
                "Nodes: {}",
                result
                    .get("node_count")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0)
            );
            println!(
                "Edges: {}",
                result
                    .get("edge_count")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0)
            );
            println!(
                "Quantization: {}",
                result
                    .get("quantization_status")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("unknown")
            );
        }
        quantforge_core::protocol::WorkerResponse::Error { error, .. } => {
            return Err((
                3,
                format!(
                    "ONNX graph inspection rejected the model [{:?}]: {}",
                    error.code, error.message
                ),
            ));
        }
        quantforge_core::protocol::WorkerResponse::Cancelled { .. } => {
            return Err((3, "ONNX graph inspection was cancelled".into()));
        }
    }
    Ok(())
}

#[cfg(test)]
mod optimize_deadline_tests {
    use super::{typed_evaluation_timeout, watch_cancellation_file, ExperimentDeadline};
    use quantforge_core::worker::CancellationToken;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn full_streamed_validation_set_has_a_bounded_scaled_deadline() {
        let mut manifest = quantforge_core::dataset::DatasetManifest {
            schema_version: 3,
            dataset_id: "images".into(),
            split: "test".into(),
            preprocessing_id: "preprocess".into(),
            samples: Vec::new(),
            stream: Some(quantforge_core::dataset::StreamDatasetStorage {
                sample_count: 3925,
                batch_size: 1,
                labels_path: "labels.bin".into(),
                labels_sha256: "0".repeat(64),
                inputs: Vec::new(),
            }),
        };
        assert_eq!(
            typed_evaluation_timeout(&manifest),
            Duration::from_secs(4225)
        );
        manifest.stream.as_mut().unwrap().sample_count = 1000;
        assert_eq!(
            typed_evaluation_timeout(&manifest),
            Duration::from_secs(1300)
        );
        manifest.stream.as_mut().unwrap().sample_count = u64::MAX;
        assert_eq!(
            typed_evaluation_timeout(&manifest),
            Duration::from_secs(7200)
        );
        manifest.stream = None;
        assert_eq!(
            typed_evaluation_timeout(&manifest),
            Duration::from_secs(300)
        );
    }

    #[test]
    fn experiment_deadline_propagates_timeout_to_shared_worker_token() {
        let token = CancellationToken::default();
        let deadline = ExperimentDeadline::start(token.clone(), Duration::from_millis(20));
        thread::sleep(Duration::from_millis(60));
        assert!(token.is_cancelled());
        assert!(token.is_deadline_expired());
        drop(deadline);
    }

    #[test]
    fn cancellation_marker_sets_shared_worker_token() {
        let path = std::env::temp_dir().join(format!(
            "quantforge-cancel-{}-{}.flag",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let token = CancellationToken::default();
        let watcher = watch_cancellation_file(path.clone(), token.clone());
        std::thread::sleep(Duration::from_millis(40));
        std::fs::write(&path, b"cancel").unwrap();
        watcher.join().unwrap();
        assert!(token.is_cancelled());
        let _ = std::fs::remove_file(path);
    }
}
