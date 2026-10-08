use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut arguments = env::args().skip(1);
    match arguments.next().as_deref() {
        Some("--version" | "-V") => {
            println!("quantforge {}", quantforge_core::version());
            ExitCode::SUCCESS
        }
        Some("--help" | "-h") | None => {
            println!(
                "QuantForge offline ONNX optimization workbench\n\nUsage:\n  quantforge --version\n  quantforge optimize --model PATH --calibration PATH --validation PATH --preprocess PATH --metric top1-accuracy --output DIR [OPTIONS]\n\nOptimize options:\n  --max-size SIZE            Default 256MiB; units B, KiB, MiB\n  --max-accuracy-loss VALUE  Absolute percentage points, for example 1pp\n  --objective p50-latency    Default objective\n  --max-candidates COUNT    Default 40\n  --time-budget DURATION     Default 30m; units s, m, h\n  --seed INTEGER             Default 42"
            );
            ExitCode::SUCCESS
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
