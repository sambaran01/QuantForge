use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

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
  quantforge inspect --model PATH [--worker PATH] [--json]
  quantforge baseline --model PATH --dataset PATH --preprocess PATH --output DIR [--worker PATH] [--json]
  quantforge evaluate candidate --model PATH --baseline-model PATH --dataset PATH --preprocess PATH --output DIR [--worker PATH] [--json]
  quantforge compare --output DIR --experiment ID [--json]
  quantforge recover --output DIR [--json]
  quantforge gc --output DIR [--minimum-age-hours HOURS] [--json]
  quantforge quantize dynamic --model PATH --output DIR [--worker PATH] [--per-channel] [--reduce-range] [--op-type NAME] [--exclude-node NAME] [--json]
  quantforge quantize static --model PATH --calibration-contract PATH --validation-manifest PATH --output DIR [--worker PATH] [--format QDQ|QOperator] [--method MinMax|Entropy|Percentile] [--per-channel] [--reduce-range] [--op-type NAME] [--json]
  quantforge optimize --model PATH --calibration PATH --validation PATH --preprocess PATH --metric top1-accuracy --output DIR [OPTIONS]

Optimize options:
  --max-size SIZE            Default 256MiB; units B, KiB, MiB
  --max-accuracy-loss VALUE  Absolute percentage points, for example 1pp
  --objective p50-latency    Default objective
  --max-candidates COUNT     Default 40
  --time-budget DURATION     Default 30m; units s, m, h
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
            match evaluate_command(&options) {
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
        Some("optimize") => {
            let options: Vec<String> = arguments.collect();
            match quantforge_autopilot::config::OptimizationConfig::parse_args(&options) {
                Ok(_config) => {
                    eprintln!("options parsed, but optimization execution is not implemented yet");
                    ExitCode::from(1)
                }
                Err(error) => {
                    eprintln!("invalid optimize configuration: {error}");
                    ExitCode::from(2)
                }
            }
        }
        Some(argument) => {
            eprintln!("unknown argument: {argument}\ntry 'quantforge --help'");
            ExitCode::from(2)
        }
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
    if store
        .get(&experiment_id)
        .map_err(|error| (3, format!("could not load experiment: {error}")))?
        .is_none()
    {
        return Err((2, format!("unknown experiment '{experiment_id}'")));
    }
    let records = store
        .candidate_records(&experiment_id)
        .map_err(|error| (3, format!("could not load candidate records: {error}")))?;
    let mut candidates: Vec<quantforge_autopilot::comparison::CandidateRecord> = records
        .into_iter()
        .map(serde_json::from_value)
        .collect::<Result<_, _>>()
        .map_err(|error| (3, format!("stored candidate record is invalid: {error}")))?;
    let report = quantforge_autopilot::comparison::compare_candidates(
        &mut candidates,
        quantforge_autopilot::Constraints::default(),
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
    });
    if json_output {
        println!(
            "{}",
            serde_json::to_string(&result)
                .map_err(|error| (3, format!("could not serialize comparison: {error}")))?
        );
    } else {
        println!("Compared {} candidate(s)", candidates.len());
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
    let worker = quantforge_core::worker::WorkerSpec::new(worker_path, working_directory);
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
    let worker = quantforge_core::worker::WorkerSpec::new(worker_path, cwd);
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
            option @ ("--model" | "--worker") => {
                let value = options
                    .get(index + 1)
                    .ok_or_else(|| (2, format!("{option} requires a path")))?;
                if value.is_empty() || value.starts_with("--") {
                    return Err((2, format!("{option} requires a path")));
                }
                let destination = if option == "--model" {
                    &mut model_path
                } else {
                    &mut worker_path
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
