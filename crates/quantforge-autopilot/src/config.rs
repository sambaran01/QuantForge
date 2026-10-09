//! Parsing and validation for offline Autopilot command-line configuration.

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::path::PathBuf;

/// The supported v1 evaluation metric.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EvaluationMetric {
    Top1Accuracy,
}

/// The supported v1 optimization objective.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OptimizationObjective {
    P50Latency,
}

/// Validated, offline optimization inputs and hard constraints.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizationConfig {
    pub model_path: PathBuf,
    pub validation_dataset_path: PathBuf,
    pub calibration_manifest_path: PathBuf,
    pub validation_manifest_path: PathBuf,
    pub preprocessing_path: PathBuf,
    pub output_dir: PathBuf,
    pub metric: EvaluationMetric,
    pub objective: OptimizationObjective,
    pub max_artifact_bytes: u64,
    pub max_accuracy_loss_basis_points: u16,
    pub max_candidates: u32,
    /// Requested candidate families in canonical execution order; baseline is implicit.
    pub candidate_families: Vec<String>,
    pub time_budget_seconds: u64,
    pub candidate_timeout_seconds: u64,
    pub thread_counts: Vec<u32>,
    pub thread_counts_explicit: bool,
    pub graph_optimization_levels: Vec<String>,
    pub graph_optimization_levels_explicit: bool,
    pub execution_provider: String,
    pub seed: u64,
}

impl OptimizationConfig {
    /// Expands Autopilot's unconfigured graph search to every supported ORT level.
    pub fn apply_autopilot_defaults(
        &mut self,
        physical_cores: Option<u32>,
        logical_processors: u32,
    ) -> Result<(), ConfigError> {
        if !self.graph_optimization_levels_explicit {
            self.graph_optimization_levels = ["disable", "basic", "extended", "all"]
                .into_iter()
                .map(str::to_owned)
                .collect();
        }
        if !self.thread_counts_explicit {
            let logical = logical_processors.max(1);
            let physical = physical_cores
                .filter(|count| *count > 0)
                .unwrap_or(logical)
                .min(logical);
            self.thread_counts = [1, physical.min(4), logical.min(8)]
                .into_iter()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
        }
        let required = self
            .thread_counts
            .len()
            .checked_mul(self.graph_optimization_levels.len())
            .and_then(|count| count.checked_mul(self.candidate_families.len()))
            .and_then(|count| count.checked_sub(1))
            .ok_or_else(|| ConfigError::new("candidate configuration grid is too large"))?;
        if required > self.max_candidates as usize {
            return Err(ConfigError::new(format!(
                "Autopilot's graph/thread/family grid needs {required} candidates but --max-candidates is {}",
                self.max_candidates
            )));
        }
        Ok(())
    }

    /// Parses `--name value` options. Input paths are recorded but not opened here.
    ///
    /// Calibration and validation must be checked for disjoint sample identities
    /// when their manifests are loaded by the evaluation layer.
    pub fn parse_args(args: &[String]) -> Result<Self, ConfigError> {
        let mut values = std::collections::BTreeMap::new();
        let mut index = 0;
        while index < args.len() {
            let option = &args[index];
            if !option.starts_with("--") || option.len() == 2 {
                return Err(ConfigError::new(format!(
                    "expected an option name, received '{option}'"
                )));
            }
            if values.contains_key(option.as_str()) {
                return Err(ConfigError::new(format!(
                    "option '{option}' was provided more than once"
                )));
            }
            let value = args
                .get(index + 1)
                .ok_or_else(|| ConfigError::new(format!("option '{option}' requires a value")))?;
            if value.starts_with("--") {
                return Err(ConfigError::new(format!(
                    "option '{option}' requires a value"
                )));
            }
            values.insert(option.as_str(), value.as_str());
            index += 2;
        }

        let allowed: BTreeSet<&str> = [
            "--model",
            "--dataset",
            "--calibration",
            "--validation",
            "--preprocess",
            "--metric",
            "--output",
            "--max-size",
            "--max-accuracy-loss",
            "--objective",
            "--max-candidates",
            "--candidates",
            "--time-budget",
            "--candidate-timeout",
            "--intra-op-threads",
            "--thread-counts",
            "--graph-optimization-level",
            "--graph-optimization-levels",
            "--execution-provider",
            "--seed",
        ]
        .into_iter()
        .collect();
        if let Some(option) = values.keys().find(|option| !allowed.contains(**option)) {
            return Err(ConfigError::new(format!(
                "unknown optimize option '{option}'"
            )));
        }

        let model_path = required_path(&values, "--model")?;
        let validation_dataset_path = required_path(&values, "--dataset")?;
        let calibration_manifest_path = required_path(&values, "--calibration")?;
        let validation_manifest_path = required_path(&values, "--validation")?;
        let preprocessing_path = required_path(&values, "--preprocess")?;
        let output_dir = required_path(&values, "--output")?;

        let metric = match required_value(&values, "--metric")? {
            "top1-accuracy" => EvaluationMetric::Top1Accuracy,
            value => return Err(ConfigError::new(format!("unsupported metric '{value}'"))),
        };
        let objective = match values.get("--objective").copied().unwrap_or("p50-latency") {
            "p50-latency" => OptimizationObjective::P50Latency,
            value => return Err(ConfigError::new(format!("unsupported objective '{value}'"))),
        };
        let execution_provider = values
            .get("--execution-provider")
            .copied()
            .unwrap_or("CPUExecutionProvider");
        if execution_provider != "CPUExecutionProvider" {
            return Err(ConfigError::new(
                "this Windows build supports only CPUExecutionProvider",
            ));
        }

        let candidate_families = parse_candidate_families(
            values
                .get("--candidates")
                .copied()
                .unwrap_or("baseline,static-int8,dynamic-int8"),
        )?;
        if values.contains_key("--intra-op-threads") && values.contains_key("--thread-counts") {
            return Err(ConfigError::new(
                "use only one of --intra-op-threads and --thread-counts",
            ));
        }
        let thread_counts = if let Some(value) = values.get("--thread-counts") {
            parse_thread_counts(value)?
        } else if let Some(value) = values.get("--intra-op-threads") {
            vec![parse_positive_u32(value, "intra-op thread count")?]
        } else {
            vec![1]
        };
        let thread_counts_explicit =
            values.contains_key("--thread-counts") || values.contains_key("--intra-op-threads");
        if values.contains_key("--graph-optimization-level")
            && values.contains_key("--graph-optimization-levels")
        {
            return Err(ConfigError::new(
                "use only one of --graph-optimization-level and --graph-optimization-levels",
            ));
        }
        if values
            .get("--graph-optimization-level")
            .is_some_and(|value| value.contains(','))
        {
            return Err(ConfigError::new(
                "--graph-optimization-level accepts one value; use --graph-optimization-levels for a list",
            ));
        }
        let graph_optimization_levels = parse_graph_optimization_levels(
            values
                .get("--graph-optimization-levels")
                .or_else(|| values.get("--graph-optimization-level"))
                .copied()
                .unwrap_or("disable"),
        )?;
        let graph_optimization_levels_explicit = values.contains_key("--graph-optimization-level")
            || values.contains_key("--graph-optimization-levels");
        let max_candidates = values.get("--max-candidates").map_or(Ok(40), |value| {
            let count = parse_positive_integer(value, "candidate count")?;
            u32::try_from(count).map_err(|_| ConfigError::new("candidate count is too large"))
        })?;
        if candidate_families.len().saturating_sub(1) > max_candidates as usize {
            return Err(ConfigError::new(
                "--max-candidates is smaller than the explicitly requested candidate families",
            ));
        }
        let configurations = thread_counts
            .len()
            .checked_mul(graph_optimization_levels.len())
            .and_then(|count| count.checked_mul(candidate_families.len()))
            .map(|count| count.saturating_sub(1))
            .ok_or_else(|| ConfigError::new("thread candidate count is too large"))?;
        if configurations > max_candidates as usize {
            return Err(ConfigError::new(
                "--max-candidates is smaller than the requested thread, graph-level, and family configurations",
            ));
        }
        Ok(Self {
            model_path,
            validation_dataset_path,
            calibration_manifest_path,
            validation_manifest_path,
            preprocessing_path,
            output_dir,
            metric,
            objective,
            max_artifact_bytes: values
                .get("--max-size")
                .map_or(Ok(DEFAULT_MAX_SIZE_BYTES), |value| parse_size(value))?,
            max_accuracy_loss_basis_points: values
                .get("--max-accuracy-loss")
                .map_or(Ok(DEFAULT_MAX_ACCURACY_LOSS_BASIS_POINTS), |value| {
                    parse_accuracy_loss(value)
                })?,
            max_candidates,
            candidate_families,
            time_budget_seconds: values
                .get("--time-budget")
                .map_or(Ok(1_800), |value| parse_duration(value))?,
            candidate_timeout_seconds: values
                .get("--candidate-timeout")
                .map_or(Ok(600), |value| parse_duration(value))?,
            thread_counts,
            thread_counts_explicit,
            graph_optimization_levels,
            graph_optimization_levels_explicit,
            execution_provider: execution_provider.to_owned(),
            seed: values
                .get("--seed")
                .map_or(Ok(42), |value| parse_integer(value, "seed"))?,
        })
    }

    /// Converts the configured absolute constraints into the evaluator's domain type.
    pub fn constraints(&self) -> crate::Constraints {
        crate::Constraints {
            max_artifact_bytes: self.max_artifact_bytes,
            max_accuracy_loss: f64::from(self.max_accuracy_loss_basis_points) / 10_000.0,
        }
    }
}

fn parse_graph_optimization_levels(value: &str) -> Result<Vec<String>, ConfigError> {
    let requested: BTreeSet<&str> = value.split(',').map(str::trim).collect();
    if requested.is_empty() || requested.contains("") {
        return Err(ConfigError::new(
            "--graph-optimization-levels must contain at least one level",
        ));
    }
    if requested
        .iter()
        .any(|level| !["disable", "basic", "extended", "all"].contains(level))
    {
        return Err(ConfigError::new(
            "supported graph optimization levels are disable, basic, extended, and all",
        ));
    }
    if requested.len() != value.split(',').count() {
        return Err(ConfigError::new(
            "--graph-optimization-levels contains a duplicate level",
        ));
    }
    Ok(["disable", "basic", "extended", "all"]
        .into_iter()
        .filter(|level| requested.contains(level))
        .map(str::to_owned)
        .collect())
}

fn parse_positive_u32(value: &str, label: &str) -> Result<u32, ConfigError> {
    let count = parse_positive_integer(value, label)?;
    u32::try_from(count).map_err(|_| ConfigError::new(format!("{label} is too large")))
}

fn parse_thread_counts(value: &str) -> Result<Vec<u32>, ConfigError> {
    let mut counts = BTreeSet::new();
    for raw in value.split(',') {
        let count = parse_positive_u32(raw.trim(), "thread count")?;
        if !counts.insert(count) {
            return Err(ConfigError::new(
                "--thread-counts contains a duplicate count",
            ));
        }
    }
    if counts.is_empty() {
        return Err(ConfigError::new("--thread-counts must not be empty"));
    }
    Ok(counts.into_iter().collect())
}

fn parse_candidate_families(value: &str) -> Result<Vec<String>, ConfigError> {
    let requested: BTreeSet<&str> = value.split(',').map(str::trim).collect();
    if requested.contains("") {
        return Err(ConfigError::new("--candidates contains an empty family"));
    }
    if requested
        .iter()
        .any(|family| !["baseline", "static-int8", "dynamic-int8"].contains(family))
    {
        return Err(ConfigError::new(
            "supported candidate families are baseline, static-int8, and dynamic-int8",
        ));
    }
    if requested.len() != value.split(',').count() {
        return Err(ConfigError::new("--candidates contains a duplicate family"));
    }
    if !requested.contains("baseline") {
        return Err(ConfigError::new(
            "--candidates must include baseline for comparison",
        ));
    }
    Ok(["baseline", "static-int8", "dynamic-int8"]
        .into_iter()
        .filter(|family| requested.contains(family))
        .map(str::to_owned)
        .collect())
}

const DEFAULT_MAX_SIZE_BYTES: u64 = 268_435_456;
const DEFAULT_MAX_ACCURACY_LOSS_BASIS_POINTS: u16 = 100;

fn required_path(
    values: &std::collections::BTreeMap<&str, &str>,
    option: &str,
) -> Result<PathBuf, ConfigError> {
    let value = values
        .get(option)
        .ok_or_else(|| ConfigError::new(format!("required option '{option}' is missing")))?;
    if value.is_empty() {
        return Err(ConfigError::new(format!(
            "option '{option}' cannot be empty"
        )));
    }
    Ok(PathBuf::from(value))
}

fn required_value<'a>(
    values: &'a std::collections::BTreeMap<&str, &str>,
    option: &str,
) -> Result<&'a str, ConfigError> {
    values
        .get(option)
        .copied()
        .ok_or_else(|| ConfigError::new(format!("required option '{option}' is missing")))
}

fn parse_size(value: &str) -> Result<u64, ConfigError> {
    if value.ends_with("MB") || value.ends_with("KB") {
        return Err(ConfigError::new(
            "decimal MB and KB units are unsupported; use MiB or KiB",
        ));
    }
    let (number, multiplier) = if let Some(number) = value.strip_suffix("MiB") {
        (number, 1_048_576_u64)
    } else if let Some(number) = value.strip_suffix("KiB") {
        (number, 1_024_u64)
    } else if let Some(number) = value.strip_suffix('B') {
        (number, 1_u64)
    } else {
        return Err(ConfigError::new(
            "size must use an explicit B, KiB, or MiB unit",
        ));
    };
    let amount = parse_integer(number, "size")?;
    amount
        .checked_mul(multiplier)
        .ok_or_else(|| ConfigError::new("size is too large"))
}

fn parse_accuracy_loss(value: &str) -> Result<u16, ConfigError> {
    let points = value.strip_suffix("pp").ok_or_else(|| {
        ConfigError::new("accuracy loss must use percentage points, for example '1pp'")
    })?;
    let mut parts = points.split('.');
    let whole = parse_integer(parts.next().unwrap_or_default(), "accuracy loss")?;
    let fraction = parts.next();
    if parts.next().is_some() {
        return Err(ConfigError::new(
            "accuracy loss has an invalid decimal value",
        ));
    }
    let basis_points = match fraction {
        None => whole.checked_mul(100),
        Some(digits) if digits.len() == 1 && digits.bytes().all(|byte| byte.is_ascii_digit()) => {
            whole.checked_mul(100).and_then(|base| {
                digits.parse::<u16>().ok().and_then(|tenths| {
                    tenths
                        .checked_mul(10)
                        .and_then(|part| base.checked_add(u64::from(part)))
                })
            })
        }
        _ => {
            return Err(ConfigError::new(
                "accuracy loss supports at most one decimal place",
            ))
        }
    }
    .ok_or_else(|| ConfigError::new("accuracy loss is too large"))?;
    if basis_points > 10_000 {
        return Err(ConfigError::new("accuracy loss cannot exceed 100pp"));
    }
    u16::try_from(basis_points).map_err(|_| ConfigError::new("accuracy loss is too large"))
}

fn parse_duration(value: &str) -> Result<u64, ConfigError> {
    let (number, multiplier) = if let Some(number) = value.strip_suffix('s') {
        (number, 1_u64)
    } else if let Some(number) = value.strip_suffix('m') {
        (number, 60_u64)
    } else if let Some(number) = value.strip_suffix('h') {
        (number, 3_600_u64)
    } else {
        return Err(ConfigError::new(
            "time budget must use an explicit s, m, or h unit",
        ));
    };
    parse_positive_integer(number, "time budget")?
        .checked_mul(multiplier)
        .ok_or_else(|| ConfigError::new("time budget is too large"))
}

fn parse_positive_integer(value: &str, name: &str) -> Result<u64, ConfigError> {
    let parsed = parse_integer(value, name)?;
    if parsed == 0 {
        return Err(ConfigError::new(format!(
            "{name} must be greater than zero"
        )));
    }
    Ok(parsed)
}

fn parse_integer(value: &str, name: &str) -> Result<u64, ConfigError> {
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(ConfigError::new(format!(
            "{name} must be a non-negative integer"
        )));
    }
    value
        .parse()
        .map_err(|_| ConfigError::new(format!("{name} is too large")))
}

/// A configuration error suitable for safe CLI output.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConfigError {
    message: String,
}

impl ConfigError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl Display for ConfigError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for ConfigError {}

#[cfg(test)]
mod tests {
    use super::{EvaluationMetric, OptimizationConfig, OptimizationObjective};
    use std::path::PathBuf;

    fn base_args() -> Vec<String> {
        [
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
        ]
        .into_iter()
        .map(str::to_owned)
        .collect()
    }

    fn set_option(args: &mut Vec<String>, option: &str, value: &str) {
        args.extend([option.to_owned(), value.to_owned()]);
    }

    #[test]
    fn parses_required_paths_and_documented_defaults() {
        let config = OptimizationConfig::parse_args(&base_args()).expect("valid config");
        assert_eq!(config.model_path, PathBuf::from("model.onnx"));
        assert_eq!(config.validation_dataset_path, PathBuf::from("heldout.csv"));
        assert_eq!(
            config.calibration_manifest_path,
            PathBuf::from("calibration.json")
        );
        assert_eq!(
            config.validation_manifest_path,
            PathBuf::from("validation.json")
        );
        assert_eq!(config.preprocessing_path, PathBuf::from("preprocess.json"));
        assert_eq!(config.output_dir, PathBuf::from("run"));
        assert_eq!(config.metric, EvaluationMetric::Top1Accuracy);
        assert_eq!(config.objective, OptimizationObjective::P50Latency);
        assert_eq!(config.max_artifact_bytes, 268_435_456);
        assert_eq!(config.max_accuracy_loss_basis_points, 100);
        assert_eq!(config.constraints().max_accuracy_loss, 0.01);
        assert_eq!(config.max_candidates, 40);
        assert_eq!(
            config.candidate_families,
            ["baseline", "static-int8", "dynamic-int8"]
        );
        assert_eq!(config.time_budget_seconds, 1_800);
        assert_eq!(config.candidate_timeout_seconds, 600);
        assert_eq!(config.thread_counts, [1]);
        assert!(!config.thread_counts_explicit);
        assert_eq!(config.graph_optimization_levels, ["disable"]);
        assert!(!config.graph_optimization_levels_explicit);
        assert_eq!(config.execution_provider, "CPUExecutionProvider");
        assert_eq!(config.seed, 42);
    }

    #[test]
    fn parses_explicit_size_accuracy_time_budget_and_seed() {
        let mut args = base_args();
        set_option(&mut args, "--max-size", "512KiB");
        set_option(&mut args, "--max-accuracy-loss", "0.5pp");
        set_option(&mut args, "--max-candidates", "12");
        set_option(&mut args, "--time-budget", "2h");
        set_option(&mut args, "--candidate-timeout", "15m");
        set_option(&mut args, "--intra-op-threads", "6");
        set_option(&mut args, "--graph-optimization-level", "extended");
        set_option(&mut args, "--seed", "7");

        let config = OptimizationConfig::parse_args(&args).expect("valid config");
        assert_eq!(config.max_artifact_bytes, 524_288);
        assert_eq!(config.max_accuracy_loss_basis_points, 50);
        assert_eq!(config.max_candidates, 12);
        assert_eq!(config.time_budget_seconds, 7_200);
        assert_eq!(config.candidate_timeout_seconds, 900);
        assert_eq!(config.thread_counts, [6]);
        assert!(config.thread_counts_explicit);
        assert_eq!(config.graph_optimization_levels, ["extended"]);
        assert!(config.graph_optimization_levels_explicit);
        assert_eq!(config.seed, 7);
    }

    #[test]
    fn rejects_ambiguous_units_and_relative_accuracy_percent() {
        for (option, value) in [
            ("--max-size", "256MB"),
            ("--max-accuracy-loss", "1%"),
            ("--time-budget", "30"),
        ] {
            let mut args = base_args();
            set_option(&mut args, option, value);
            assert!(
                OptimizationConfig::parse_args(&args).is_err(),
                "{option}={value}"
            );
        }
    }

    #[test]
    fn graph_optimization_level_is_explicit_and_limited_to_ort_levels() {
        for unsupported in ["", "fast", "ORT_ENABLE_ALL", "extended,all"] {
            let mut args = base_args();
            set_option(&mut args, "--graph-optimization-level", unsupported);
            assert!(
                OptimizationConfig::parse_args(&args).is_err(),
                "unexpectedly accepted graph level {unsupported:?}"
            );
        }
    }

    #[test]
    fn only_the_verified_cpu_execution_provider_is_accepted() {
        let mut cpu = base_args();
        set_option(&mut cpu, "--execution-provider", "CPUExecutionProvider");
        assert_eq!(
            OptimizationConfig::parse_args(&cpu)
                .expect("CPU provider")
                .execution_provider,
            "CPUExecutionProvider"
        );
        for unsupported in ["AzureExecutionProvider", "CUDAExecutionProvider", "cpu"] {
            let mut args = base_args();
            set_option(&mut args, "--execution-provider", unsupported);
            assert!(
                OptimizationConfig::parse_args(&args).is_err(),
                "unexpectedly accepted {unsupported}"
            );
        }
    }

    #[test]
    fn graph_levels_are_canonical_unique_and_included_in_candidate_budget() {
        let mut args = base_args();
        set_option(
            &mut args,
            "--graph-optimization-levels",
            "all,disable,extended",
        );
        set_option(&mut args, "--thread-counts", "2,1");
        set_option(&mut args, "--max-candidates", "17");
        let config = OptimizationConfig::parse_args(&args).expect("valid grid");
        assert_eq!(
            config.graph_optimization_levels,
            ["disable", "extended", "all"]
        );
        set_option(&mut args, "--max-candidates", "16");
        assert!(OptimizationConfig::parse_args(&args).is_err());

        let mut duplicate = base_args();
        set_option(&mut duplicate, "--graph-optimization-levels", "all,all");
        assert!(OptimizationConfig::parse_args(&duplicate).is_err());
        set_option(&mut duplicate, "--graph-optimization-level", "basic");
        assert!(OptimizationConfig::parse_args(&duplicate).is_err());
    }

    #[test]
    fn autopilot_defaults_to_full_graph_level_search_and_checks_the_expanded_budget() {
        let mut config = OptimizationConfig::parse_args(&base_args()).expect("base config");
        config
            .apply_autopilot_defaults(Some(10), 12)
            .expect("default budget fits");
        assert_eq!(
            config.graph_optimization_levels,
            ["disable", "basic", "extended", "all"]
        );
        assert_eq!(config.thread_counts, [1, 4, 8]);

        let mut too_small = OptimizationConfig::parse_args(&base_args()).expect("base config");
        too_small.max_candidates = 10;
        assert!(too_small.apply_autopilot_defaults(Some(10), 12).is_err());

        let mut explicit = OptimizationConfig::parse_args(&base_args()).expect("base config");
        explicit.graph_optimization_levels_explicit = true;
        explicit.graph_optimization_levels = vec!["extended".into()];
        explicit.thread_counts_explicit = true;
        explicit.thread_counts = vec![2];
        explicit
            .apply_autopilot_defaults(Some(10), 12)
            .expect("explicit level stays selected");
        assert_eq!(explicit.graph_optimization_levels, ["extended"]);
        assert_eq!(explicit.thread_counts, [2]);
    }

    #[test]
    fn rejects_missing_duplicate_unknown_and_invalid_values() {
        assert!(OptimizationConfig::parse_args(&[]).is_err());

        let mut missing_metric = base_args();
        let metric_index = missing_metric
            .iter()
            .position(|value| value == "--metric")
            .expect("base config includes metric");
        missing_metric.drain(metric_index..metric_index + 2);
        assert!(OptimizationConfig::parse_args(&missing_metric).is_err());

        let mut duplicate = base_args();
        set_option(&mut duplicate, "--seed", "1");
        set_option(&mut duplicate, "--seed", "2");
        assert!(OptimizationConfig::parse_args(&duplicate).is_err());

        let mut unknown = base_args();
        set_option(&mut unknown, "--surprise", "value");
        assert!(OptimizationConfig::parse_args(&unknown).is_err());

        for (option, value) in [
            ("--max-size", "18446744073709551615MiB"),
            ("--max-accuracy-loss", "100.1pp"),
            ("--max-candidates", "0"),
            ("--max-candidates", "4294967296"),
            ("--time-budget", "0m"),
            ("--intra-op-threads", "0"),
            ("--intra-op-threads", "4294967296"),
            ("--metric", "top5-accuracy"),
            ("--objective", "throughput"),
        ] {
            let mut args = base_args();
            set_option(&mut args, option, value);
            assert!(
                OptimizationConfig::parse_args(&args).is_err(),
                "{option}={value}"
            );
        }
    }

    #[test]
    fn candidate_families_are_canonical_and_budgeted() {
        let mut args = base_args();
        set_option(
            &mut args,
            "--candidates",
            "dynamic-int8,baseline,static-int8",
        );
        let config = OptimizationConfig::parse_args(&args).expect("candidate list");
        assert_eq!(
            config.candidate_families,
            ["baseline", "static-int8", "dynamic-int8"]
        );
        set_option(&mut args, "--max-candidates", "1");
        assert!(OptimizationConfig::parse_args(&args).is_err());
    }

    #[test]
    fn thread_count_sweep_is_positive_unique_and_deterministically_sorted() {
        let mut args = base_args();
        set_option(&mut args, "--thread-counts", "4,1,2");
        let config = OptimizationConfig::parse_args(&args).expect("valid thread sweep");
        assert_eq!(config.thread_counts, [1, 2, 4]);
        set_option(&mut args, "--max-candidates", "4");
        assert!(OptimizationConfig::parse_args(&args).is_err());

        for value in ["", "1,0", "1,1", "1,4294967296"] {
            let mut invalid = base_args();
            set_option(&mut invalid, "--thread-counts", value);
            assert!(OptimizationConfig::parse_args(&invalid).is_err(), "{value}");
        }

        let mut conflicting = base_args();
        set_option(&mut conflicting, "--thread-counts", "1,2");
        set_option(&mut conflicting, "--intra-op-threads", "1");
        assert!(OptimizationConfig::parse_args(&conflicting).is_err());
    }

    #[test]
    fn rejects_candidate_duplicates_and_unknown_families() {
        for value in ["baseline,baseline", "baseline,fp16", "static-int8"] {
            let mut args = base_args();
            set_option(&mut args, "--candidates", value);
            assert!(OptimizationConfig::parse_args(&args).is_err(), "{value}");
        }
    }
}
