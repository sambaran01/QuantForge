use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    match env::args().nth(1).as_deref() {
        Some("--version" | "-V") => {
            println!("quantforge {}", quantforge_core::version());
            ExitCode::SUCCESS
        }
        Some("--help" | "-h") | None => {
            println!(
                "QuantForge offline ONNX optimization workbench\n\nUsage: quantforge --version"
            );
            ExitCode::SUCCESS
        }
        Some(argument) => {
            eprintln!("unknown argument: {argument}\ntry 'quantforge --help'");
            ExitCode::from(2)
        }
    }
}
