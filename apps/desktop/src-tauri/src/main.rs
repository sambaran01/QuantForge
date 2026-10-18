#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use quantforge_core::{
    hardware,
    store::{ExperimentStatus, ExperimentStore},
};
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::HashSet,
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    process::Stdio,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};
use tauri::{Emitter, Manager, State};
use tokio::{
    io::AsyncReadExt,
    process::{Child, Command},
    sync::{Mutex, MutexGuard},
};

static EXPORT_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct DesktopState {
    active: Mutex<Option<Child>>,
    cancel_marker: Mutex<Option<PathBuf>>,
    preparation_cancel_marker: Mutex<Option<PathBuf>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OptimizationRequest {
    model: String,
    dataset: String,
    calibration: String,
    validation: String,
    preprocess: String,
    output: String,
    candidates: String,
    max_candidates: u8,
    max_accuracy_loss: String,
    max_size: String,
    time_budget: String,
    candidate_timeout: String,
    #[serde(default)]
    thread_counts: String,
    #[serde(default)]
    graph_optimization_levels: String,
    autopilot: bool,
}

#[derive(Clone, serde::Serialize)]
struct OptimizationProgress {
    status: String,
    elapsed_ms: u64,
    experiment_id: Option<String>,
    candidate_id: Option<String>,
    candidate_stage: Option<String>,
    stage: Option<String>,
    records_processed: Option<u64>,
    total_records: Option<u64>,
    percentage: Option<f64>,
    throughput_records_per_second: Option<f64>,
    active_batch_size: Option<u64>,
    memory_bytes: Option<u64>,
    cancellation_requested: bool,
}

#[derive(Deserialize)]
struct StreamTelemetry {
    status: Option<String>,
    stage: Option<String>,
    records_processed: Option<u64>,
    total_records: Option<u64>,
    throughput_records_per_second: Option<f64>,
    active_batch_size: Option<u64>,
    memory_bytes: Option<u64>,
}

async fn reserve_inactive<T>(
    active: &Mutex<Option<T>>,
) -> Result<MutexGuard<'_, Option<T>>, String> {
    let guard = active.lock().await;
    if guard.is_some() {
        Err("an optimization process is already active".into())
    } else {
        Ok(guard)
    }
}

fn journal_candidate_progress(
    store: &ExperimentStore,
    previous_experiment_ids: &HashSet<String>,
) -> (Option<String>, Option<String>, Option<String>) {
    let Ok(experiments) = store.list_all() else {
        return (None, None, None);
    };
    let Some(experiment) = experiments.into_iter().find(|record| {
        !previous_experiment_ids.contains(&record.id)
            && matches!(
                record.status,
                ExperimentStatus::Queued | ExperimentStatus::Running
            )
    }) else {
        return (None, None, None);
    };
    let Ok(events) = store.events(&experiment.id) else {
        return (Some(experiment.id), None, None);
    };
    let details = events.last().map(|event| &event.details);
    (
        Some(experiment.id),
        details
            .and_then(|value| value.get("candidate_id"))
            .and_then(Value::as_str)
            .map(str::to_owned),
        details
            .and_then(|value| value.get("stage"))
            .and_then(Value::as_str)
            .map(str::to_owned),
    )
}

fn canonical_file(path: &str, label: &str) -> Result<PathBuf, String> {
    let canonical = Path::new(path)
        .canonicalize()
        .map_err(|error| format!("cannot access {label}: {error}"))?;
    if !canonical.is_file() {
        return Err(format!("{label} must be a regular file"));
    }
    Ok(canonical)
}

fn canonical_dataset(path: &str) -> Result<PathBuf, String> {
    let canonical = Path::new(path)
        .canonicalize()
        .map_err(|error| format!("cannot access dataset source: {error}"))?;
    if !canonical.is_file() && !canonical.is_dir() {
        return Err("dataset source must be a regular file or directory".into());
    }
    Ok(canonical)
}

fn cli_path(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    let current_executable = std::env::current_exe()
        .ok()
        .and_then(|path| path.canonicalize().ok());
    if let Some(override_path) = std::env::var_os("QUANTFORGE_CLI_PATH") {
        let path = PathBuf::from(override_path)
            .canonicalize()
            .map_err(|error| format!("could not resolve QUANTFORGE_CLI_PATH: {error}"))?;
        return validate_cli_candidate(path, current_executable.as_deref());
    }
    if let Ok(resources) = app.path().resource_dir() {
        // A portable layout keeps Tauri's resources in a subdirectory, while a
        // bundled install exposes its resource directory directly. Never probe
        // `quantforge.exe`: Windows treats it as the same filename as the GUI's
        // `QuantForge.exe`, which recursively launched the desktop app on IPC.
        for candidate in [
            resources.join("quantforge-cli.exe"),
            resources.join("resources").join("quantforge-cli.exe"),
        ] {
            if candidate.is_file() {
                return validate_cli_candidate(candidate, current_executable.as_deref());
            }
        }
    }
    #[cfg(debug_assertions)]
    {
        let development_binary = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../target/release/quantforge.exe")
            .canonicalize()
            .map_err(|_| {
                "QuantForge CLI was not found; set QUANTFORGE_CLI_PATH for development".to_owned()
            })?;
        validate_cli_candidate(development_binary, current_executable.as_deref())
    }
    #[cfg(not(debug_assertions))]
    Err("QuantForge CLI was not found in the application resources".to_owned())
}

fn validate_cli_candidate(
    path: PathBuf,
    current_executable: Option<&Path>,
) -> Result<PathBuf, String> {
    if !path.is_file() {
        return Err(format!(
            "QuantForge CLI is not a regular file: {}",
            path.display()
        ));
    }
    if current_executable.is_some_and(|current| {
        current
            .to_string_lossy()
            .eq_ignore_ascii_case(&path.to_string_lossy())
    }) {
        return Err("QuantForge CLI path resolves to the desktop executable".to_owned());
    }
    Ok(path)
}

async fn cli_json(app: &tauri::AppHandle, args: &[&str]) -> Result<Value, String> {
    let executable = cli_path(app)?;
    let working_directory = app_working_directory(app)?;
    let mut command = Command::new(executable);
    command
        .args(args)
        .arg("--json")
        .current_dir(working_directory)
        .stdin(Stdio::null());
    #[cfg(windows)]
    command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW: GUI actions must not open a console.
    let output = command
        .output()
        .await
        .map_err(|error| format!("could not start QuantForge CLI: {error}"))?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).trim().to_owned());
    }
    serde_json::from_slice(&output.stdout)
        .map_err(|error| format!("QuantForge CLI returned invalid JSON: {error}"))
}

fn app_working_directory(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    let directory = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("cannot resolve application data directory: {error}"))?
        .join("working");
    create_writable_working_directory(&directory)
}

fn create_writable_working_directory(directory: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(directory)
        .map_err(|error| format!("cannot create application working directory: {error}"))?;
    directory
        .canonicalize()
        .map_err(|error| format!("cannot resolve application working directory: {error}"))
}

#[tauri::command]
fn hardware_profile() -> Value {
    let host = hardware::detect();
    serde_json::json!({
        "cpu_vendor": host.cpu_vendor,
        "cpu_model": host.cpu_model,
        "physical_cores": host.physical_cores,
        "logical_processors": host.logical_processors,
        "instruction_sets": host.instruction_sets,
        "avx2": host.avx2,
        "avx512": host.avx512,
        "vnni": host.vnni,
        "installed_memory_bytes": host.installed_memory_bytes,
        "available_memory_bytes": host.available_memory_bytes,
        "windows_version": host.windows_version,
    })
}

#[tauri::command]
async fn inspect_model(app: tauri::AppHandle, model_path: String) -> Result<Value, String> {
    let model = canonical_file(&model_path, "ONNX model")?;
    let model_text = model.to_str().ok_or("model path must be valid Unicode")?;
    let mut inspection = cli_json(&app, &["inspect", "--model", model_text]).await?;
    let metadata = fs::metadata(&model)
        .map_err(|error| format!("cannot inspect ONNX model file metadata: {error}"))?;
    let result = inspection
        .as_object_mut()
        .ok_or("ONNX model inspection returned an invalid response")?;
    result.insert("file_bytes".into(), Value::from(metadata.len()));
    Ok(inspection)
}

#[tauri::command]
async fn typed_infer(
    app: tauri::AppHandle,
    model_path: String,
    payload_path: String,
) -> Result<Value, String> {
    let model = canonical_file(&model_path, "ONNX model")?;
    let payload = canonical_file(&payload_path, "typed tensor payload")?;
    let metadata = fs::metadata(&payload)
        .map_err(|error| format!("cannot inspect tensor payload: {error}"))?;
    if metadata.len() > 4 * 1024 * 1024 {
        return Err("typed tensor payload exceeds the 4 MiB worker limit".into());
    }
    let model_text = model.to_str().ok_or("model path must be valid Unicode")?;
    let payload_text = payload
        .to_str()
        .ok_or("payload path must be valid Unicode")?;
    cli_json(
        &app,
        &["infer", "--model", model_text, "--payload", payload_text],
    )
    .await
}

#[tauri::command]
async fn typed_profile(
    app: tauri::AppHandle,
    model_path: String,
    payload_path: String,
    output_directory: String,
    experiment_id: Option<String>,
    candidate_id: Option<String>,
) -> Result<Value, String> {
    let model = canonical_file(&model_path, "ONNX model")?;
    let payload = canonical_file(&payload_path, "typed tensor payload")?;
    if fs::metadata(&payload)
        .map_err(|error| format!("cannot inspect tensor payload: {error}"))?
        .len()
        > 4 * 1024 * 1024
    {
        return Err("typed tensor payload exceeds the 4 MiB worker limit".into());
    }
    let output = Path::new(&output_directory);
    fs::create_dir_all(output)
        .map_err(|error| format!("cannot create profile output directory: {error}"))?;
    let output = output
        .canonicalize()
        .map_err(|error| format!("cannot resolve profile output directory: {error}"))?;
    let args = profile_cli_args(
        &model.to_string_lossy(),
        &payload.to_string_lossy(),
        &output.to_string_lossy(),
        experiment_id.as_deref(),
        candidate_id.as_deref(),
    );
    let refs = args.iter().map(String::as_str).collect::<Vec<_>>();
    cli_json(&app, &refs).await
}

fn profile_cli_args(
    model: &str,
    payload: &str,
    output: &str,
    experiment_id: Option<&str>,
    candidate_id: Option<&str>,
) -> Vec<String> {
    let mut args = vec![
        "profile".to_owned(),
        "--model".to_owned(),
        model.to_owned(),
        "--payload".to_owned(),
        payload.to_owned(),
        "--output".to_owned(),
        output.to_owned(),
    ];
    if let Some(id) = experiment_id {
        args.extend(["--experiment".into(), id.to_owned()]);
    }
    if let Some(id) = candidate_id {
        args.extend(["--candidate".into(), id.to_owned()]);
    }
    args
}

#[tauri::command]
async fn inspect_model_graph(app: tauri::AppHandle, model_path: String) -> Result<Value, String> {
    let model = canonical_file(&model_path, "ONNX model")?;
    let model_text = model.to_str().ok_or("model path must be valid Unicode")?;
    cli_json(&app, &["inspect", "--graph", "--model", model_text]).await
}

fn write_dataset_settings(app: &tauri::AppHandle, settings: &Value) -> Result<PathBuf, String> {
    let bytes = serde_json::to_vec(settings)
        .map_err(|error| format!("cannot encode dataset settings: {error}"))?;
    let directory = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("cannot resolve application data directory: {error}"))?
        .join("dataset-requests");
    fs::create_dir_all(&directory)
        .map_err(|error| format!("cannot create dataset request directory: {error}"))?;
    let name = format!(
        "request-{}-{}.json",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    );
    let path = directory.join(name);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(|error| format!("cannot create dataset request file: {error}"))?;
    if let Err(error) = file.write_all(&bytes) {
        drop(file);
        let _ = fs::remove_file(&path);
        return Err(format!("cannot write dataset settings: {error}"));
    }
    drop(file);
    Ok(path)
}

#[tauri::command]
async fn inspect_dataset(
    app: tauri::AppHandle,
    source_path: String,
    labels_path: Option<String>,
    settings: Value,
) -> Result<Value, String> {
    let source = canonical_dataset(&source_path)?;
    let labels = labels_path
        .map(|path| canonical_file(&path, "dataset labels"))
        .transpose()?;
    let config = write_dataset_settings(&app, &settings)?;
    let mut arguments = vec![
        "dataset".to_owned(),
        "inspect".to_owned(),
        "--source".to_owned(),
        source.to_string_lossy().into_owned(),
        "--config".to_owned(),
        config.to_string_lossy().into_owned(),
    ];
    if let Some(labels) = labels {
        arguments.extend(["--labels".to_owned(), labels.to_string_lossy().into_owned()]);
    }
    let refs = arguments.iter().map(String::as_str).collect::<Vec<_>>();
    let result = cli_json(&app, &refs).await;
    let _ = fs::remove_file(config);
    result
}

#[tauri::command]
async fn prepare_dataset(
    app: tauri::AppHandle,
    state: State<'_, DesktopState>,
    source_path: String,
    model_path: String,
    labels_path: Option<String>,
    output_path: String,
    settings: Value,
) -> Result<Value, String> {
    let source = canonical_dataset(&source_path)?;
    let model = canonical_file(&model_path, "ONNX model")?;
    let labels = labels_path
        .map(|path| canonical_file(&path, "dataset labels"))
        .transpose()?;
    let output_parent = PathBuf::from(output_path);
    fs::create_dir_all(&output_parent)
        .map_err(|error| format!("cannot create experiment output folder: {error}"))?;
    let output_parent = output_parent
        .canonicalize()
        .map_err(|error| format!("cannot resolve experiment output folder: {error}"))?;
    let destination = output_parent.join("dataset-inputs");
    if destination.exists() {
        return Err("dataset-inputs already exists in this experiment folder; choose a new folder or remove that generated dataset configuration".into());
    }
    let cancel_marker = output_parent.join(format!(
        ".quantforge-dataset-cancel-{}-{}.marker",
        std::process::id(),
        EXPORT_SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    {
        let mut active = state.preparation_cancel_marker.lock().await;
        if active.is_some() {
            return Err("dataset preparation is already active".into());
        }
        *active = Some(cancel_marker.clone());
    }
    let mut settings = settings;
    let Some(object) = settings.as_object_mut() else {
        state.preparation_cancel_marker.lock().await.take();
        return Err("dataset settings must be a JSON object".into());
    };
    object.insert(
        "cancel_file".into(),
        Value::String(cancel_marker.to_string_lossy().into_owned()),
    );
    let config = match write_dataset_settings(&app, &settings) {
        Ok(config) => config,
        Err(error) => {
            state.preparation_cancel_marker.lock().await.take();
            return Err(error);
        }
    };
    if let Err(error) = fs::create_dir(&destination) {
        let _ = fs::remove_file(&config);
        state.preparation_cancel_marker.lock().await.take();
        return Err(format!("cannot reserve dataset output directory: {error}"));
    }
    let mut arguments = vec![
        "dataset".to_owned(),
        "prepare".to_owned(),
        "--source".to_owned(),
        source.to_string_lossy().into_owned(),
        "--model".to_owned(),
        model.to_string_lossy().into_owned(),
        "--config".to_owned(),
        config.to_string_lossy().into_owned(),
        "--output".to_owned(),
        destination.to_string_lossy().into_owned(),
    ];
    if let Some(labels) = labels {
        arguments.extend(["--labels".to_owned(), labels.to_string_lossy().into_owned()]);
    }
    let refs = arguments.iter().map(String::as_str).collect::<Vec<_>>();
    let result = cli_json(&app, &refs).await;
    let _ = fs::remove_file(config);
    state.preparation_cancel_marker.lock().await.take();
    let cancelled = cancel_marker.is_file();
    let _ = fs::remove_file(&cancel_marker);
    if cancelled {
        let _ = fs::remove_dir_all(&destination);
        return Err("image dataset preparation cancelled by user".into());
    }
    let mut result = match result {
        Ok(result) => result,
        Err(error) => {
            let _ = fs::remove_dir_all(&destination);
            return Err(error);
        }
    };
    if let Some(object) = result.as_object_mut() {
        object.insert(
            "prepared_directory".into(),
            Value::String(destination.to_string_lossy().into_owned()),
        );
    }
    Ok(result)
}

#[tauri::command]
fn list_experiments(
    output_dir: String,
) -> Result<Vec<quantforge_core::store::ExperimentRecord>, String> {
    let root = Path::new(&output_dir)
        .canonicalize()
        .map_err(|error| format!("cannot access experiment folder: {error}"))?;
    if !root.is_dir() {
        return Err("experiment store path must be a directory".into());
    }
    let database = root.join("experiments.sqlite");
    if !database.is_file() {
        return Ok(Vec::new());
    }
    ExperimentStore::open(&database)
        .and_then(|store| store.list_all())
        .map_err(|error| format!("could not read experiment history: {error}"))
}

#[tauri::command]
async fn compare_experiment(
    app: tauri::AppHandle,
    output_dir: String,
    experiment_id: String,
) -> Result<Value, String> {
    let root = Path::new(&output_dir)
        .canonicalize()
        .map_err(|error| format!("cannot access experiment folder: {error}"))?;
    if !root.is_dir() || experiment_id.is_empty() || experiment_id.len() > 128 {
        return Err("invalid experiment comparison request".into());
    }
    let root_text = root
        .to_str()
        .ok_or("experiment path must be valid Unicode")?;
    cli_json(
        &app,
        &[
            "compare",
            "--output",
            root_text,
            "--experiment",
            &experiment_id,
        ],
    )
    .await
}

#[tauri::command]
fn read_report(output_dir: String, experiment_id: String) -> Result<Value, String> {
    let root = Path::new(&output_dir)
        .canonicalize()
        .map_err(|error| format!("cannot access experiment folder: {error}"))?;
    let report_path = root.join("optimization.json");
    let report_path = report_path
        .canonicalize()
        .map_err(|error| format!("could not locate optimization report: {error}"))?;
    if !report_path.starts_with(&root) {
        return Err("report path escapes the selected experiment folder".into());
    }
    let metadata = std::fs::metadata(&report_path)
        .map_err(|error| format!("could not inspect report: {error}"))?;
    if !metadata.is_file() || metadata.len() > 16 * 1024 * 1024 {
        return Err("report must be a regular file no larger than 16 MiB".into());
    }
    let bytes =
        std::fs::read(report_path).map_err(|error| format!("could not read report: {error}"))?;
    let mut report: Value =
        serde_json::from_slice(&bytes).map_err(|error| format!("invalid report JSON: {error}"))?;
    if report.get("experiment_id").and_then(Value::as_str) != Some(&experiment_id) {
        return Err("report experiment ID does not match the selected history record".into());
    }
    let database = root.join("experiments.sqlite");
    if database.is_file() {
        let profiles = ExperimentStore::open(&database)
            .and_then(|store| store.operator_profiles(&experiment_id))
            .map_err(|error| format!("could not restore operator profiles: {error}"))?;
        report["operator_profiles"] = serde_json::to_value(profiles)
            .map_err(|error| format!("could not encode operator profiles: {error}"))?;
    }
    Ok(report)
}

fn report_baseline(report: &Value) -> Result<&Value, String> {
    report
        .get("baseline")
        .ok_or_else(|| "baseline artifact evidence is missing from the experiment report".into())
}

#[tauri::command]
fn export_report(
    output_dir: String,
    experiment_id: String,
    destination: String,
) -> Result<(), String> {
    let report = read_report(output_dir, experiment_id)?;
    let destination = PathBuf::from(destination);
    let parent = destination
        .parent()
        .ok_or("export destination requires a parent folder")?
        .canonicalize()
        .map_err(|error| format!("cannot access export folder: {error}"))?;
    let name = destination
        .file_name()
        .filter(|name| !name.is_empty())
        .ok_or("export destination requires a file name")?;
    let destination = parent.join(name);
    if std::fs::symlink_metadata(&destination)
        .map(|metadata| metadata.file_type().is_symlink())
        .unwrap_or(false)
    {
        return Err("export destination cannot be a symbolic link".into());
    }
    let bytes = serde_json::to_vec_pretty(&report)
        .map_err(|error| format!("could not serialize report: {error}"))?;
    std::fs::write(destination, bytes).map_err(|error| format!("could not export report: {error}"))
}

fn export_verified_model(
    artifact: &Path,
    expected_sha256: &str,
    expected_bytes: u64,
    source_model: Option<&Path>,
    destination: &Path,
) -> Result<Value, String> {
    let source = if let Some(source) = source_model {
        let source = source
            .canonicalize()
            .map_err(|error| format!("cannot access source model: {error}"))?;
        let (digest, _) = quantforge_core::artifacts::fingerprint_file(&source)
            .map_err(|error| format!("could not verify source model: {error}"))?;
        if digest != expected_sha256 {
            return Err("selected source model does not match the chosen candidate digest".into());
        }
        source
    } else {
        artifact
            .canonicalize()
            .map_err(|error| format!("cannot access selected model artifact: {error}"))?
    };
    let actual_digest = quantforge_core::artifacts::fingerprint_file(&source)
        .map_err(|error| format!("could not verify selected model artifact: {error}"))?;
    if actual_digest.0 != expected_sha256 {
        return Err(
            "selected model artifact digest does not match persisted comparison evidence".into(),
        );
    }
    let footprint = quantforge_core::onnx_artifact::inspect_onnx_artifact(&source)
        .map_err(|error| format!("selected candidate is not a valid ONNX artifact: {error}"))?;
    if footprint.total_bytes != expected_bytes {
        return Err(format!(
            "selected model footprint is {} bytes, but comparison evidence records {expected_bytes} bytes",
            footprint.total_bytes
        ));
    }

    let destination = destination.to_path_buf();
    let parent = destination
        .parent()
        .ok_or("export destination requires a parent folder")?
        .canonicalize()
        .map_err(|error| format!("cannot access export folder: {error}"))?;
    if !parent.is_dir() {
        return Err("export destination parent must be a directory".into());
    }
    let name = destination
        .file_name()
        .filter(|name| !name.is_empty())
        .ok_or("export destination requires a file name")?;
    let destination = parent.join(name);
    if fs::symlink_metadata(&destination).is_ok() {
        return Err("export destination already exists; choose a new file name".into());
    }

    let source_parent = source
        .parent()
        .ok_or("selected ONNX model has no parent folder")?;
    let mut created_sidecars = Vec::new();
    let sidecar_result = (|| -> Result<(), String> {
        for external in &footprint.external_data_files {
            let external_source = external.path.canonicalize().map_err(|error| {
                format!(
                    "cannot access required external tensor data {}: {error}",
                    external.location
                )
            })?;
            if !external_source.starts_with(source_parent) {
                return Err(format!(
                    "external tensor data {} escapes the model folder",
                    external.location
                ));
            }
            let (digest, size) = quantforge_core::artifacts::fingerprint_file(&external_source)
                .map_err(|error| {
                    format!(
                        "could not verify external tensor data {}: {error}",
                        external.location
                    )
                })?;
            if digest != external.sha256 || size != external.bytes {
                return Err(format!(
                    "external tensor data {} failed integrity validation",
                    external.location
                ));
            }
            let relative = Path::new(&external.location);
            if relative.is_absolute()
                || relative
                    .components()
                    .any(|part| !matches!(part, std::path::Component::Normal(_)))
            {
                return Err(format!(
                    "external tensor location {} is not a safe relative path",
                    external.location
                ));
            }
            let external_destination = parent.join(relative);
            if external_destination == destination {
                return Err(
                    "external tensor location conflicts with the exported model filename".into(),
                );
            }
            let mut cursor = parent.to_path_buf();
            for component in relative.parent().into_iter().flat_map(Path::components) {
                cursor.push(component);
                if fs::symlink_metadata(&cursor)
                    .is_ok_and(|metadata| metadata.file_type().is_symlink())
                {
                    return Err(
                        "external tensor destination cannot traverse a symbolic link".into(),
                    );
                }
            }
            if fs::symlink_metadata(&external_destination).is_ok() {
                return Err(format!(
                    "required external tensor destination already exists: {}",
                    external.location
                ));
            }
            if let Some(external_parent) = external_destination.parent() {
                fs::create_dir_all(external_parent)
                    .map_err(|error| format!("cannot create external tensor folder: {error}"))?;
            }
            let copy_result = (|| -> Result<(), String> {
                let mut output = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&external_destination)
                    .map_err(|error| {
                        format!("cannot create external tensor destination: {error}")
                    })?;
                let mut input = fs::File::open(&external_source)
                    .map_err(|error| format!("cannot read external tensor data: {error}"))?;
                io::copy(&mut input, &mut output)
                    .map_err(|error| format!("could not export external tensor data: {error}"))?;
                output
                    .sync_all()
                    .map_err(|error| format!("could not flush external tensor data: {error}"))?;
                Ok(())
            })();
            if let Err(error) = copy_result {
                let _ = fs::remove_file(&external_destination);
                return Err(error);
            }
            created_sidecars.push(external_destination);
        }
        Ok(())
    })();
    if let Err(error) = sidecar_result {
        for path in created_sidecars {
            let _ = fs::remove_file(path);
        }
        return Err(error);
    }

    let temporary = parent.join(format!(
        ".quantforge-export-{}-{}.tmp",
        std::process::id(),
        EXPORT_SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    let export_result = (|| -> Result<(), String> {
        let mut output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(|error| format!("cannot create temporary model export: {error}"))?;
        io::copy(
            &mut fs::File::open(&source)
                .map_err(|error| format!("cannot read selected model: {error}"))?,
            &mut output,
        )
        .map_err(|error| format!("could not copy selected model: {error}"))?;
        output
            .sync_all()
            .map_err(|error| format!("could not flush selected model: {error}"))?;
        fs::rename(&temporary, &destination)
            .map_err(|error| format!("could not finalize model export: {error}"))?;
        Ok(())
    })();
    if let Err(error) = export_result {
        let _ = fs::remove_file(&temporary);
        for path in created_sidecars {
            let _ = fs::remove_file(path);
        }
        return Err(error);
    }
    Ok(serde_json::json!({
        "path": destination,
        "sha256": expected_sha256,
        "artifact_bytes": expected_bytes,
        "external_tensor_files": footprint.external_data_files.len(),
        "external_tensor_data_bytes": footprint.total_bytes - footprint.model_bytes,
    }))
}

#[tauri::command]
async fn export_model(
    app: tauri::AppHandle,
    output_dir: String,
    experiment_id: String,
    destination: String,
    source_model: Option<String>,
) -> Result<Value, String> {
    let root = Path::new(&output_dir)
        .canonicalize()
        .map_err(|error| format!("cannot access experiment folder: {error}"))?;
    if !root.is_dir() || experiment_id.is_empty() || experiment_id.len() > 128 {
        return Err("invalid model export request".into());
    }
    let root_text = root
        .to_str()
        .ok_or("experiment path must be valid Unicode")?;
    let comparison = cli_json(
        &app,
        &[
            "compare",
            "--output",
            root_text,
            "--experiment",
            &experiment_id,
        ],
    )
    .await?;
    let selected_id = comparison
        .pointer("/comparison/selected_candidate_id")
        .and_then(Value::as_str)
        .ok_or("experiment comparison has no feasible selected candidate")?;
    let candidate = comparison
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|rows| {
            rows.iter()
                .find(|row| row.get("candidate_id").and_then(Value::as_str) == Some(selected_id))
        })
        .ok_or("selected candidate evidence is missing")?;
    if candidate.get("state").and_then(Value::as_str) != Some("feasible") {
        return Err("selected candidate is not feasible and cannot be exported".into());
    }
    let digest = candidate
        .get("artifact_sha256")
        .and_then(Value::as_str)
        .ok_or("selected candidate artifact digest is unavailable")?;
    let size = candidate
        .get("artifact_bytes")
        .and_then(Value::as_u64)
        .ok_or("selected candidate artifact size is unavailable")?;
    // `compare --json` intentionally returns ranked candidates and the selection,
    // while the optimization report carries the baseline's source-artifact
    // metadata needed for integrity checks and external-data handling.
    let report = read_report(root_text.to_owned(), experiment_id)?;
    let baseline = report_baseline(&report)?;
    let has_external_data = baseline.get("model_sha256").and_then(Value::as_str) == Some(digest)
        && baseline
            .get("external_tensor_data")
            .and_then(Value::as_array)
            .is_some_and(|files| !files.is_empty());
    if has_external_data && source_model.is_none() {
        return Err("the selected ONNX model references external tensor files; select the original model so its sidecar data can be verified and exported".into());
    }
    let stored_model_bytes = if baseline.get("model_sha256").and_then(Value::as_str) == Some(digest)
    {
        baseline
            .get("onnx_file_bytes")
            .and_then(Value::as_u64)
            .ok_or("baseline ONNX file size is unavailable")?
    } else {
        size
    };
    let artifacts = quantforge_core::artifacts::ArtifactStore::open(&root.join("artifacts"))
        .map_err(|error| format!("cannot open experiment artifacts: {error}"))?;
    let artifact = artifacts
        .verify(digest, stored_model_bytes)
        .map_err(|error| {
            format!("selected candidate failed artifact integrity verification: {error}")
        })?;
    let source_model = source_model.map(PathBuf::from);
    let destination = PathBuf::from(destination);
    let validation_path = source_model.as_deref().unwrap_or(&artifact);
    let validation_path = validation_path
        .canonicalize()
        .map_err(|error| format!("cannot access model for runtime validation: {error}"))?;
    let validation_text = validation_path
        .to_str()
        .ok_or("model path must be valid Unicode")?;
    cli_json(&app, &["inspect", "--model", validation_text])
        .await
        .map_err(|error| {
            format!("selected candidate did not pass ONNX Runtime validation: {error}")
        })?;
    let result = export_verified_model(
        &artifact,
        digest,
        size,
        source_model.as_deref(),
        &destination,
    )?;
    Ok(result)
}

#[tauri::command]
async fn run_optimization(
    app: tauri::AppHandle,
    state: State<'_, DesktopState>,
    request: OptimizationRequest,
) -> Result<Value, String> {
    if request.max_candidates == 0 || request.max_candidates > 40 {
        return Err("candidate budget must be between 1 and 40".into());
    }
    let model = canonical_file(&request.model, "ONNX model")?;
    let dataset = Path::new(&request.dataset)
        .canonicalize()
        .map_err(|error| format!("cannot access dataset: {error}"))?;
    let calibration = canonical_file(&request.calibration, "calibration contract")?;
    let validation = canonical_file(&request.validation, "held-out manifest")?;
    let preprocess = canonical_file(&request.preprocess, "input contract")?;
    let output = PathBuf::from(&request.output);
    std::fs::create_dir_all(&output)
        .map_err(|error| format!("cannot create output folder: {error}"))?;
    let output = output
        .canonicalize()
        .map_err(|error| format!("cannot resolve output folder: {error}"))?;
    let database = output.join("experiments.sqlite");
    let mut progress_store = if database.is_file() {
        ExperimentStore::open(&database).ok()
    } else {
        None
    };
    let previous_experiment_ids = progress_store
        .as_ref()
        .and_then(|store| store.list_all().ok())
        .map(|records| records.into_iter().map(|record| record.id).collect())
        .unwrap_or_default();
    let cancel_marker = output.join(format!(".quantforge-cancel-{}.flag", std::process::id()));
    let telemetry_path = output.join(format!(".quantforge-progress-{}.json", std::process::id()));
    let candidates = request.candidates.trim();
    if candidates.is_empty() {
        return Err("select at least one candidate family".into());
    }
    let executable = cli_path(&app)?;
    let command = if request.autopilot {
        "autopilot"
    } else {
        "optimize"
    };
    // Keep the reservation locked through spawn and registration. Otherwise two invoke calls can
    // both observe an empty slot and the later child can replace the first one in DesktopState.
    let mut child_command = Command::new(executable);
    child_command
        .args([command, "--model"])
        .arg(model)
        .args(["--dataset"])
        .arg(dataset)
        .args(["--calibration"])
        .arg(calibration)
        .args(["--validation"])
        .arg(validation)
        .args(["--preprocess"])
        .arg(preprocess)
        .args([
            "--metric",
            "top1-accuracy",
            "--candidates",
            candidates,
            "--max-candidates",
        ])
        .arg(request.max_candidates.to_string())
        .args([
            "--max-size",
            &request.max_size,
            "--max-accuracy-loss",
            &request.max_accuracy_loss,
            "--time-budget",
            &request.time_budget,
            "--candidate-timeout",
            &request.candidate_timeout,
            "--output",
        ])
        .arg(&output)
        .args(["--cancel-file"])
        .arg(&cancel_marker)
        .env("QUANTFORGE_PROGRESS_FILE", &telemetry_path)
        .arg("--json")
        // The evaluator stages its batched input tensor in the current
        // directory. A GUI app launched by Explorer can inherit System32 or
        // another unwritable directory, so use this experiment's writable
        // output directory instead of inheriting the desktop process CWD.
        .current_dir(&output)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if !request.thread_counts.trim().is_empty() {
        child_command.args(["--thread-counts", request.thread_counts.trim()]);
    }
    if !request.graph_optimization_levels.trim().is_empty() {
        child_command.args([
            "--graph-optimization-levels",
            request.graph_optimization_levels.trim(),
        ]);
    }
    #[cfg(windows)]
    child_command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW keeps the desktop session window-only.
    let mut active = reserve_inactive(&state.active).await?;
    let _ = std::fs::remove_file(&cancel_marker);
    let _ = std::fs::remove_file(&telemetry_path);
    *state.cancel_marker.lock().await = Some(cancel_marker.clone());
    let mut child = match child_command.spawn() {
        Ok(child) => child,
        Err(error) => {
            state.cancel_marker.lock().await.take();
            let _ = std::fs::remove_file(&cancel_marker);
            let _ = std::fs::remove_file(&telemetry_path);
            return Err(format!("could not launch QuantForge CLI: {error}"));
        }
    };
    let stdout = child.stdout.take().ok_or("CLI stdout was not captured")?;
    let stderr = child.stderr.take().ok_or("CLI stderr was not captured")?;
    let stdout_task = tokio::spawn(async move {
        let mut reader = stdout;
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).await.map(|_| bytes)
    });
    let stderr_task = tokio::spawn(async move {
        let mut reader = stderr;
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).await.map(|_| bytes)
    });
    *active = Some(child);
    drop(active);
    let started = Instant::now();
    let status = loop {
        let status = {
            let mut active = state.active.lock().await;
            match active.as_mut() {
                Some(child) => child
                    .try_wait()
                    .map_err(|error| format!("could not monitor optimizer: {error}"))?,
                None => return Err("optimizer process state was cleared unexpectedly".into()),
            }
        };
        if let Some(status) = status {
            break status;
        }
        if progress_store.is_none() && database.is_file() {
            progress_store = ExperimentStore::open(&database).ok();
        }
        let (experiment_id, candidate_id, candidate_stage) = progress_store
            .as_ref()
            .map(|store| journal_candidate_progress(store, &previous_experiment_ids))
            .unwrap_or((None, None, None));
        let telemetry = fs::read(&telemetry_path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<StreamTelemetry>(&bytes).ok());
        let percentage = telemetry.as_ref().and_then(|item| {
            match (item.records_processed, item.total_records) {
                (Some(done), Some(total)) if total > 0 => {
                    Some((100.0 * done as f64 / total as f64).clamp(0.0, 100.0))
                }
                _ => None,
            }
        });
        let cancellation_requested = cancel_marker.is_file();
        let progress = OptimizationProgress {
            status: if cancellation_requested {
                "cancelling".into()
            } else {
                telemetry
                    .as_ref()
                    .and_then(|item| item.status.clone())
                    .unwrap_or_else(|| "running".into())
            },
            elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            experiment_id,
            candidate_id,
            candidate_stage,
            stage: telemetry.as_ref().and_then(|item| item.stage.clone()),
            records_processed: telemetry.as_ref().and_then(|item| item.records_processed),
            total_records: telemetry.as_ref().and_then(|item| item.total_records),
            percentage,
            throughput_records_per_second: telemetry
                .as_ref()
                .and_then(|item| item.throughput_records_per_second),
            active_batch_size: telemetry.as_ref().and_then(|item| item.active_batch_size),
            memory_bytes: telemetry.as_ref().and_then(|item| item.memory_bytes),
            cancellation_requested,
        };
        let _ = app.emit("optimization-progress", progress);
        tokio::time::sleep(Duration::from_millis(500)).await;
    };
    state.active.lock().await.take();
    state.cancel_marker.lock().await.take();
    let was_cancelled = cancel_marker.is_file();
    let _ = std::fs::remove_file(&cancel_marker);
    let _ = std::fs::remove_file(&telemetry_path);
    let stdout = stdout_task
        .await
        .map_err(|error| format!("CLI output task failed: {error}"))?
        .map_err(|error| format!("could not read CLI output: {error}"))?;
    let stderr = stderr_task
        .await
        .map_err(|error| format!("CLI diagnostics task failed: {error}"))?
        .map_err(|error| format!("could not read CLI diagnostics: {error}"))?;
    if was_cancelled {
        return Err("optimization cancelled by user".into());
    }
    if !status.success() {
        return Err(String::from_utf8_lossy(&stderr).trim().to_owned());
    }
    serde_json::from_slice(&stdout)
        .map_err(|error| format!("optimizer returned invalid JSON: {error}"))
}

#[tauri::command]
async fn cancel_optimization(state: State<'_, DesktopState>) -> Result<(), String> {
    let marker = state.cancel_marker.lock().await;
    if let Some(path) = marker.as_ref() {
        std::fs::write(path, b"cancel")
            .map_err(|error| format!("could not request cooperative cancellation: {error}"))?;
        Ok(())
    } else {
        Err("no optimization is currently active".into())
    }
}

#[tauri::command]
async fn cancel_dataset_preparation(state: State<'_, DesktopState>) -> Result<(), String> {
    let marker = state.preparation_cancel_marker.lock().await;
    if let Some(path) = marker.as_ref() {
        std::fs::write(path, b"cancel")
            .map_err(|error| format!("could not request dataset preparation cancellation: {error}"))
    } else {
        Err("no dataset preparation is currently active".into())
    }
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(DesktopState::default())
        .invoke_handler(tauri::generate_handler![
            hardware_profile,
            inspect_model,
            typed_infer,
            typed_profile,
            inspect_model_graph,
            inspect_dataset,
            prepare_dataset,
            list_experiments,
            compare_experiment,
            read_report,
            export_report,
            export_model,
            run_optimization,
            cancel_optimization,
            cancel_dataset_preparation
        ])
        .run(tauri::generate_context!())
        .expect("failed to run QuantForge desktop application");
}

#[cfg(test)]
mod tests {
    use super::{
        create_writable_working_directory, export_report, export_verified_model,
        journal_candidate_progress, profile_cli_args, read_report, report_baseline,
        reserve_inactive, validate_cli_candidate,
    };
    use quantforge_core::store::{ExperimentSpec, ExperimentStatus, ExperimentStore};
    use serde_json::json;
    use std::collections::HashSet;
    use std::{fs, path::PathBuf};
    use tokio::sync::Mutex;

    fn temp_dir() -> PathBuf {
        std::env::temp_dir().join(format!(
            "quantforge-desktop-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ))
    }

    #[test]
    fn profile_arguments_leave_json_flag_to_shared_cli_wrapper() {
        let args = profile_cli_args(
            "model.onnx",
            "sample.json",
            "results",
            Some("experiment"),
            Some("baseline"),
        );
        assert_eq!(args[0], "profile");
        assert_eq!(
            args.iter()
                .filter(|value| value.as_str() == "--json")
                .count(),
            0
        );
        assert!(args
            .windows(2)
            .any(|pair| pair == ["--experiment", "experiment"]));
        assert!(args
            .windows(2)
            .any(|pair| pair == ["--candidate", "baseline"]));
    }

    #[test]
    fn rejects_desktop_executable_as_its_own_cli() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        let desktop = root.join("QuantForge.exe");
        fs::write(&desktop, b"test executable").unwrap();
        let canonical = desktop.canonicalize().unwrap();
        assert!(validate_cli_candidate(canonical.clone(), Some(&canonical)).is_err());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn accepts_a_distinct_packaged_cli_executable() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        let desktop = root.join("QuantForge.exe");
        let cli = root.join("quantforge-cli.exe");
        fs::write(&desktop, b"desktop executable").unwrap();
        fs::write(&cli, b"cli executable").unwrap();
        let canonical_desktop = desktop.canonicalize().unwrap();
        let canonical_cli = cli.canonicalize().unwrap();
        assert_eq!(
            validate_cli_candidate(canonical_cli.clone(), Some(&canonical_desktop)).unwrap(),
            canonical_cli
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn creates_and_canonicalizes_a_writable_worker_directory() {
        let root = temp_dir();
        let working = create_writable_working_directory(&root.join("working")).unwrap();
        assert!(working.is_absolute());
        assert!(working.is_dir());
        let _ = fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn active_process_reservation_prevents_a_second_optimizer_from_replacing_it() {
        let active = std::sync::Arc::new(Mutex::new(None::<u8>));
        let mut first = reserve_inactive(&active).await.expect("first reservation");
        let second_active = active.clone();
        let second = tokio::spawn(async move { reserve_inactive(&second_active).await.is_err() });
        tokio::task::yield_now().await;
        assert!(
            !second.is_finished(),
            "second invoke waits for the reservation"
        );
        *first = Some(1);
        drop(first);
        assert!(second.await.expect("second invoke result"));
        assert_eq!(*active.lock().await, Some(1));
    }

    #[test]
    fn reads_and_exports_only_the_matching_experiment_report() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        fs::write(
            root.join("optimization.json"),
            br#"{"experiment_id":"run-1","comparison":{"selected_candidate_id":"baseline"}}"#,
        )
        .unwrap();
        let report = read_report(root.to_string_lossy().into_owned(), "run-1".into()).unwrap();
        assert_eq!(report["comparison"]["selected_candidate_id"], "baseline");
        assert!(read_report(root.to_string_lossy().into_owned(), "other".into()).is_err());
        let destination = root.join("export.json");
        export_report(
            root.to_string_lossy().into_owned(),
            "run-1".into(),
            destination.to_string_lossy().into_owned(),
        )
        .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&fs::read(destination).unwrap()).unwrap(),
            report
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn comparison_output_can_use_persisted_report_baseline_for_export_metadata() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        fs::write(
            root.join("optimization.json"),
            br#"{"experiment_id":"run-2","baseline":{"model_sha256":"abc","onnx_file_bytes":12,"external_tensor_data":[]}}"#,
        )
        .unwrap();

        // The `compare --json` contract does not repeat baseline metadata.
        let comparison = serde_json::json!({"comparison":{"selected_candidate_id":"baseline"}});
        assert!(comparison.get("baseline").is_none());
        let report = read_report(root.to_string_lossy().into_owned(), "run-2".into()).unwrap();
        let baseline = report_baseline(&report).unwrap();
        assert_eq!(baseline["model_sha256"], "abc");
        assert_eq!(baseline["onnx_file_bytes"], 12);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn exports_only_a_digest_matched_valid_onnx_model_without_overwrite() {
        let root = temp_dir();
        let source = root.join("source.onnx");
        let destination = root.join("exported.onnx");
        fs::create_dir_all(&root).unwrap();
        fs::write(
            &source,
            include_bytes!(
                "../../../../workers/quantization/tests/fixtures/dynamic-classifier.onnx"
            ),
        )
        .unwrap();
        let (digest, size) = quantforge_core::artifacts::fingerprint_file(&source).unwrap();
        let result = export_verified_model(&source, &digest, size, None, &destination).unwrap();
        assert_eq!(result["sha256"], digest);
        assert_eq!(result["artifact_bytes"], size);
        assert_eq!(fs::read(&source).unwrap(), fs::read(&destination).unwrap());
        assert!(quantforge_core::onnx_artifact::inspect_onnx_artifact(&destination).is_ok());

        let second = export_verified_model(&source, &digest, size, None, &destination);
        assert!(second.unwrap_err().contains("already exists"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn refuses_model_export_when_persisted_digest_does_not_match() {
        let root = temp_dir();
        let source = root.join("source.onnx");
        let destination = root.join("exported.onnx");
        fs::create_dir_all(&root).unwrap();
        fs::write(
            &source,
            include_bytes!(
                "../../../../workers/quantization/tests/fixtures/dynamic-classifier.onnx"
            ),
        )
        .unwrap();
        let error =
            export_verified_model(&source, &"a".repeat(64), 1, None, &destination).unwrap_err();
        assert!(error.contains("digest does not match"));
        assert!(!destination.exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn progress_uses_latest_candidate_event_for_the_new_run() {
        let root = temp_dir();
        fs::create_dir_all(&root).unwrap();
        let store = ExperimentStore::open(&root.join("experiments.sqlite")).unwrap();
        store
            .create(&ExperimentSpec {
                id: "run-progress".into(),
                configuration: json!({"workflow":"autopilot"}),
                source_model_sha256: "a".repeat(64),
                validation_manifest_sha256: "b".repeat(64),
                calibration_manifest_sha256: Some("c".repeat(64)),
            })
            .unwrap();
        store
            .transition(
                "run-progress",
                ExperimentStatus::Running,
                &json!({"reason":"test"}),
            )
            .unwrap();
        store
            .record_event(
                "run-progress",
                &json!({"candidate_id":"dynamic-int8","stage":"quantizing"}),
            )
            .unwrap();

        let progress = journal_candidate_progress(&store, &HashSet::new());
        assert_eq!(
            progress,
            (
                Some("run-progress".into()),
                Some("dynamic-int8".into()),
                Some("quantizing".into())
            )
        );
        let old_run = HashSet::from(["run-progress".to_owned()]);
        assert_eq!(
            journal_candidate_progress(&store, &old_run),
            (None, None, None)
        );
        let _ = fs::remove_dir_all(root);
    }
}
