use std::{
    env,
    ffi::{OsStr, OsString},
    fs,
    net::{SocketAddr, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, ExitCode, Stdio},
    thread,
    time::Duration,
};

const HELP: &str = "QuantForge Windows build orchestrator\n\
\nUSAGE:\n  cargo xtask <COMMAND> [OPTIONS]\n\
\nCOMMANDS:\n\
  build cli       Build the existing CLI and native/quantization workers\n\
  build desktop   Build the production Tauri desktop application\n\
  build all       Build CLI, desktop, and required workers\n\
  test            Run root, desktop, frontend, native and Python tests\n\
  package         Build and verify releases/windows-x64 (clean Git tree required)\n\
  doctor          Report Windows build prerequisites\n\
  verify          Verify release manifest, hashes, PE architecture and startup\n\
  clean           Remove only known build-generated directories\n\
  --help          Show this help\n\
\nOPTIONS:\n  package --allow-dirty  Permit packaging a dirty tree (manifest records it)\n  clean --dry-run        List generated directories without removing them\n";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Action {
    BuildCli,
    BuildDesktop,
    BuildAll,
    Test,
    Package { allow_dirty: bool },
    Doctor,
    Verify,
    Clean { dry_run: bool },
    Help,
}

fn parse(args: &[String]) -> Result<Action, String> {
    if args.is_empty() || args == ["--help"] || args == ["-h"] {
        return Ok(Action::Help);
    }
    match args.first().map(String::as_str) {
        Some("build") if args.len() == 2 => match args[1].as_str() {
            "cli" => Ok(Action::BuildCli),
            "desktop" => Ok(Action::BuildDesktop),
            "all" => Ok(Action::BuildAll),
            other => Err(format!("unknown build target '{other}'")),
        },
        Some("test") if args.len() == 1 => Ok(Action::Test),
        Some("package") if args.len() == 1 || (args.len() == 2 && args[1] == "--allow-dirty") => {
            Ok(Action::Package {
                allow_dirty: args.get(1).is_some(),
            })
        }
        Some("doctor") if args.len() == 1 => Ok(Action::Doctor),
        Some("verify") if args.len() == 1 => Ok(Action::Verify),
        Some("clean") if args.len() == 1 || (args.len() == 2 && args[1] == "--dry-run") => {
            Ok(Action::Clean {
                dry_run: args.get(1).is_some(),
            })
        }
        Some(command) => Err(format!("invalid command or arguments for '{command}'")),
        None => Ok(Action::Help),
    }
}

struct Context {
    root: PathBuf,
    powershell: OsString,
    cargo: OsString,
    cmake: Option<PathBuf>,
    python: Option<OsString>,
    npm: Option<OsString>,
}

impl Context {
    fn discover() -> Result<Self, String> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .canonicalize()
            .map_err(|error| format!("cannot resolve repository root: {error}"))?;
        // Rust's Windows canonicalize can return the extended-length `\\?\\`
        // form. Several project PowerShell scripts and Visual Studio CMake
        // generators expect ordinary drive paths, so normalize this trusted
        // repository path once before passing it to child tools.
        let root = strip_verbatim_prefix(root);
        let windows_powershell = env::var_os("SystemRoot")
            .map(PathBuf::from)
            .map(|root| root.join(r"System32\WindowsPowerShell\v1.0\powershell.exe"))
            .filter(|path| path.is_file())
            .map(PathBuf::into_os_string);
        let powershell = windows_powershell
            .or_else(|| find_program("powershell.exe"))
            .or_else(|| find_program("pwsh.exe"))
            .ok_or_else(|| {
                "PowerShell was not found; this build system supports Windows x64 only".to_owned()
            })?;
        let cargo = find_program("cargo.exe")
            .or_else(|| {
                env::var_os("USERPROFILE").map(|profile| {
                    PathBuf::from(profile)
                        .join(".cargo/bin/cargo.exe")
                        .into_os_string()
                })
            })
            .ok_or_else(|| "cargo.exe was not found".to_owned())?;
        let cmake = find_program("cmake.exe")
            .map(PathBuf::from)
            .or_else(known_cmake);
        let packaged_python = root.join("build/quantization-build-env/Scripts/python.exe");
        let python = packaged_python
            .is_file()
            .then(|| packaged_python.into_os_string())
            .or_else(|| find_program("python.exe"))
            .or_else(|| find_program("python3.exe"));
        let npm = find_program("npm.cmd").or_else(|| find_program("npm.exe"));
        Ok(Self {
            root,
            powershell,
            cargo,
            cmake,
            python,
            npm,
        })
    }

    fn path(&self, relative: &str) -> PathBuf {
        self.root.join(relative)
    }

    fn run<I, S>(
        &self,
        program: impl AsRef<OsStr>,
        args: I,
        cwd: &Path,
        description: &str,
    ) -> Result<(), String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        println!("\n> {description}");
        let status = Command::new(program)
            .args(args)
            .current_dir(cwd)
            .status()
            .map_err(|error| format!("could not start {description}: {error}"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("{description} failed with {status}"))
        }
    }

    fn run_npm(
        &self,
        npm: &OsStr,
        args: &[&str],
        cwd: &Path,
        description: &str,
    ) -> Result<(), String> {
        // npm.cmd is a Windows command shim rather than a PE executable. Windows
        // requires cmd.exe to dispatch it; arguments here are fixed task names,
        // never user-provided command fragments.
        let command_processor = env::var_os("COMSPEC")
            .unwrap_or_else(|| OsString::from(r"C:\Windows\System32\cmd.exe"));
        println!("\n> {description}");
        let status = Command::new(command_processor)
            .arg("/d")
            .arg("/c")
            .arg(npm)
            .args(args)
            .current_dir(cwd)
            .status()
            .map_err(|error| format!("could not start {description}: {error}"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("{description} failed with {status}"))
        }
    }

    fn powershell_script(
        &self,
        script: &str,
        extra: &[&str],
        description: &str,
    ) -> Result<(), String> {
        let mut args = vec![
            OsString::from("-NoProfile"),
            // The packaging scripts are repository-local and may carry the
            // Mark-of-the-Web from an archive/download. Keep this exception
            // scoped to the child PowerShell process; never persist policy.
            OsString::from("-ExecutionPolicy"),
            OsString::from("Bypass"),
            OsString::from("-File"),
            self.path(script).into_os_string(),
        ];
        args.extend(extra.iter().map(OsString::from));
        self.run(&self.powershell, args, &self.root, description)
    }

    fn native_build(&self, test: bool) -> Result<(), String> {
        let cmake = self.cmake.as_ref().ok_or_else(|| "CMake was not found. Install the approved CMake 4.4.x Windows x64 build tools or put cmake.exe on PATH.".to_owned())?;
        let build = self.path("build/native/benchmark-worker");
        self.run(
            cmake,
            ["-S", "native/benchmark-worker", "-B"]
                .into_iter()
                .chain(std::iter::once(
                    build.to_str().ok_or("native build path is not Unicode")?,
                ))
                .chain(["-G", "Visual Studio 17 2022", "-A", "x64"]),
            &self.root,
            "configure native worker",
        )?;
        self.run(
            cmake,
            [
                "--build",
                build.to_str().ok_or("native build path is not Unicode")?,
                "--config",
                "Release",
            ],
            &self.root,
            "build native worker",
        )?;
        if test {
            let ctest = cmake.parent().unwrap_or(Path::new(".")).join("ctest.exe");
            self.run(
                ctest,
                [
                    "--test-dir",
                    build.to_str().ok_or("native build path is not Unicode")?,
                    "-C",
                    "Release",
                    "--output-on-failure",
                ],
                &self.root,
                "run native CTest",
            )?;
        }
        Ok(())
    }

    fn build_cli(&self) -> Result<(), String> {
        self.native_build(false)?;
        self.run(
            &self.cargo,
            [
                "build",
                "--package",
                "quantforge-cli",
                "--release",
                "--locked",
                "--offline",
            ],
            &self.root,
            "build QuantForge CLI",
        )?;
        self.quantizer_build()
    }

    fn quantizer_build(&self) -> Result<(), String> {
        self.powershell_script(
            "workers/quantization/build_worker.ps1",
            &[],
            "build and smoke-test quantization worker",
        )
    }

    fn build_desktop(&self) -> Result<(), String> {
        let npm = self.npm.as_ref().ok_or_else(|| {
            "npm.cmd was not found; Node.js is required to build the desktop only".to_owned()
        })?;
        self.run(
            npm,
            ["run", "tauri", "--", "build", "--no-bundle"],
            &self.path("apps/desktop"),
            "build production Tauri app and React assets",
        )
    }

    fn build_all(&self) -> Result<(), String> {
        self.build_cli()?;
        self.build_desktop()
    }

    fn tests(&self) -> Result<(), String> {
        self.run(
            &self.cargo,
            ["fmt", "--all", "--", "--check"],
            &self.root,
            "Rust formatting",
        )?;
        self.run(
            &self.cargo,
            [
                "clippy",
                "--workspace",
                "--all-targets",
                "--locked",
                "--offline",
                "--",
                "-D",
                "warnings",
            ],
            &self.root,
            "root Rust Clippy",
        )?;
        // CLI integration tests launch the native inference worker, so build
        // it before starting the Rust test suite (the same order used in CI).
        self.native_build(true)?;
        self.quantizer_build()?;
        self.run(
            &self.cargo,
            ["test", "--workspace", "--locked", "--offline"],
            &self.root,
            "root Rust tests",
        )?;
        let npm = self
            .npm
            .as_ref()
            .ok_or_else(|| "npm.cmd is required for frontend verification".to_owned())?;
        for script in ["lint", "typecheck", "test", "build"] {
            self.run_npm(
                npm,
                &["run", script],
                &self.path("apps/desktop"),
                &format!("frontend {script}"),
            )?;
        }
        // tauri-build validates bundle resources and frontendDist even for
        // backend tests, so prepare both before compiling the app crate.
        self.run(
            &self.cargo,
            [
                "build",
                "--package",
                "quantforge-cli",
                "--release",
                "--locked",
                "--offline",
            ],
            &self.root,
            "build CLI resource for desktop tests",
        )?;
        let desktop = self.path("apps/desktop/src-tauri");
        self.run(
            &self.cargo,
            ["fmt", "--all", "--", "--check"],
            &desktop,
            "desktop Rust formatting",
        )?;
        self.run(
            &self.cargo,
            [
                "clippy",
                "--all-targets",
                "--locked",
                "--offline",
                "--",
                "-D",
                "warnings",
            ],
            &desktop,
            "desktop Rust Clippy",
        )?;
        self.run(
            &self.cargo,
            ["test", "--locked", "--offline"],
            &desktop,
            "desktop Rust tests",
        )?;
        let python = self
            .python
            .as_ref()
            .ok_or_else(|| "Python is required for worker tests".to_owned())?;
        self.run(
            python,
            [
                "-m",
                "unittest",
                "discover",
                "-s",
                "workers/quantization/tests",
            ],
            &self.root,
            "quantization worker tests",
        )?;
        Ok(())
    }

    fn package(&self, allow_dirty: bool) -> Result<(), String> {
        let mut extra: Vec<&str> = Vec::new();
        if allow_dirty {
            extra.push("-AllowDirtySource");
        }
        self.powershell_script(
            "scripts/windows/build-portable-release.ps1",
            &extra,
            "build, stage and verify repository-local Windows release",
        )
    }

    fn verify(&self) -> Result<(), String> {
        let release = self.path("releases/windows-x64");
        verify_manifest(&release)?;
        verify_startup(&release)
    }

    fn doctor(&self) {
        println!("QuantForge Windows build environment");
        println!("  OS: {} / {}", env::consts::OS, env::consts::ARCH);
        for (name, found) in [
            (
                "PowerShell",
                Some(self.powershell.to_string_lossy().into_owned()),
            ),
            (
                "Rust cargo",
                Some(self.cargo.to_string_lossy().into_owned()),
            ),
            (
                "CMake",
                self.cmake.as_ref().map(|p| p.display().to_string()),
            ),
            (
                "Python",
                self.python
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
            ),
            (
                "npm",
                self.npm.as_ref().map(|p| p.to_string_lossy().into_owned()),
            ),
        ] {
            println!("  {}: {}", name, found.unwrap_or_else(|| "MISSING".into()));
        }
        for name in ["rustc.exe", "cl.exe", "node.exe"] {
            println!(
                "  {name}: {}",
                find_program(name)
                    .map(|path| path.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "MISSING".into())
            );
        }
        println!(
            "  Native ORT package: {}",
            self.path("build/deps/onnxruntime-1.30.0").exists()
        );
        println!(
            "  Native ORT DLLs: {}",
            [
                "build/native/benchmark-worker/Release/onnxruntime.dll",
                "build/native/benchmark-worker/Release/onnxruntime_providers_shared.dll"
            ]
            .iter()
            .all(|path| self.path(path).is_file())
        );
        for variable in ["VCToolsInstallDir", "WindowsSdkDir", "CARGO_HOME"] {
            println!(
                "  {variable}: {}",
                env::var_os(variable)
                    .map(|value| value.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "not set".into())
            );
        }
        println!(
            "  Cargo target: {}",
            env::var("CARGO_BUILD_TARGET").unwrap_or_else(|_| "default MSVC host target".into())
        );
    }

    fn clean(&self, dry_run: bool) -> Result<(), String> {
        let generated = [
            "target",
            "build/native/benchmark-worker",
            "build/quantization-build-env",
            "build/quantization-package",
            "apps/desktop/node_modules",
            "apps/desktop/dist",
            "apps/desktop/src-tauri/target",
        ];
        for relative in generated {
            let candidate = self.path(relative);
            if !candidate.exists() {
                continue;
            }
            let canonical_parent = candidate
                .parent()
                .ok_or("generated path has no parent")?
                .canonicalize()
                .map_err(|error| format!("cannot resolve generated path: {error}"))?;
            if !canonical_parent.starts_with(&self.root) {
                return Err(format!(
                    "refusing to clean path outside repository: {}",
                    candidate.display()
                ));
            }
            println!(
                "{} {}",
                if dry_run { "would remove" } else { "removing" },
                candidate.display()
            );
            if !dry_run {
                fs::remove_dir_all(&candidate)
                    .map_err(|error| format!("cannot remove {}: {error}", candidate.display()))?;
            }
        }
        Ok(())
    }
}

fn strip_verbatim_prefix(path: PathBuf) -> PathBuf {
    let display = path.as_os_str().to_string_lossy();
    display
        .strip_prefix(r"\\?\")
        .map(PathBuf::from)
        .unwrap_or(path)
}

fn verify_startup(release: &Path) -> Result<(), String> {
    let address: SocketAddr = "127.0.0.1:1420".parse().expect("literal socket address");
    if TcpStream::connect_timeout(&address, Duration::from_millis(250)).is_ok() {
        return Err(
            "Vite port 1420 is already listening; stop the development server before verification"
                .into(),
        );
    }
    let executable = release.join("QuantForge.exe");
    let mut child = Command::new(&executable)
        .current_dir(release)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| format!("could not start {}: {error}", executable.display()))?;
    let result = wait_and_check_startup(&mut child, &address);
    if child.try_wait().ok().flatten().is_none() {
        let _ = child.kill();
        let _ = child.wait();
    }
    result
}

fn wait_and_check_startup(child: &mut Child, address: &SocketAddr) -> Result<(), String> {
    thread::sleep(Duration::from_secs(6));
    if let Some(status) = child
        .try_wait()
        .map_err(|error| format!("could not inspect QuantForge startup process: {error}"))?
    {
        return Err(format!("QuantForge exited during startup with {status}"));
    }
    if TcpStream::connect_timeout(address, Duration::from_millis(250)).is_ok() {
        return Err("QuantForge startup opened Vite development port 1420".into());
    }
    println!(
        "PASS: {} remained running for six seconds without a Vite listener",
        child.id()
    );
    Ok(())
}

fn find_program(name: &str) -> Option<OsString> {
    let path = env::var_os("PATH")?;
    env::split_paths(&path)
        .map(|directory| directory.join(name))
        .find(|candidate| candidate.is_file())
        .map(PathBuf::into_os_string)
}

fn known_cmake() -> Option<PathBuf> {
    let temp = env::var_os("TEMP")?;
    let candidate = PathBuf::from(temp)
        .join("QuantForge-CMake-4.4.4-portable/extracted/PFiles64/CMake/bin/cmake.exe");
    candidate.is_file().then_some(candidate)
}

fn verify_manifest(release: &Path) -> Result<(), String> {
    let manifest_path = release.join("manifest.json");
    let manifest: serde_json::Value = serde_json::from_slice(
        &fs::read(&manifest_path).map_err(|e| format!("release manifest unavailable: {e}"))?,
    )
    .map_err(|e| format!("invalid release manifest: {e}"))?;
    if manifest["schema_version"] != 1 || manifest["product"]["name"] != "QuantForge" {
        return Err("release manifest schema/product mismatch".into());
    }
    let files = manifest["files"]
        .as_array()
        .ok_or("release manifest file inventory is missing")?;
    for entry in files {
        let relative = entry["path"]
            .as_str()
            .ok_or("manifest contains a non-string path")?;
        let path = Path::new(relative);
        if path.is_absolute()
            || path
                .components()
                .any(|component| matches!(component, std::path::Component::ParentDir))
        {
            return Err(format!("unsafe manifest path: {relative}"));
        }
        let file = release.join(path);
        let bytes = fs::read(&file).map_err(|e| format!("missing release file {relative}: {e}"))?;
        if entry["bytes"].as_u64() != Some(bytes.len() as u64) {
            return Err(format!("release size mismatch: {relative}"));
        }
        let expected = entry["sha256"]
            .as_str()
            .ok_or("manifest file hash missing")?;
        let actual = sha256(&bytes);
        if !actual.eq_ignore_ascii_case(expected) {
            return Err(format!("release hash mismatch: {relative}"));
        }
    }
    for required in [
        "QuantForge.exe",
        "resources/quantforge-cli.exe",
        "resources/quantforge-benchmark-worker.exe",
        "resources/onnxruntime.dll",
        "resources/quantization-worker/quantforge-quantization-worker.exe",
    ] {
        if !release.join(required).is_file() {
            return Err(format!("required release file is missing: {required}"));
        }
    }
    let mut pe_files = 0usize;
    for entry in files {
        let relative = entry["path"]
            .as_str()
            .ok_or("manifest contains a non-string path")?;
        if Path::new(relative)
            .extension()
            .and_then(OsStr::to_str)
            .is_some_and(|extension| {
                matches!(
                    extension.to_ascii_lowercase().as_str(),
                    "exe" | "dll" | "pyd"
                )
            })
        {
            verify_pe_x64(&release.join(relative))?;
            pe_files += 1;
        }
    }
    println!(
        "PASS: {} manifest files hash and size verified",
        files.len()
    );
    println!("PASS: {pe_files} PE runtime files are x64");
    Ok(())
}

fn verify_pe_x64(path: &Path) -> Result<(), String> {
    let bytes =
        fs::read(path).map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    if bytes.len() < 0x40 || &bytes[..2] != b"MZ" {
        return Err(format!("{} is not a PE executable", path.display()));
    }
    let pe_offset =
        u32::from_le_bytes(bytes[0x3c..0x40].try_into().expect("PE header offset")) as usize;
    let Some(pe_end) = pe_offset.checked_add(6) else {
        return Err(format!("{} has an invalid PE header", path.display()));
    };
    if pe_end > bytes.len() || &bytes[pe_offset..pe_offset + 4] != b"PE\0\0" {
        return Err(format!("{} has an invalid PE header", path.display()));
    }
    let machine = u16::from_le_bytes(
        bytes[pe_offset + 4..pe_offset + 6]
            .try_into()
            .expect("PE machine"),
    );
    if machine != 0x8664 {
        return Err(format!(
            "{} has PE machine 0x{machine:04x}; expected x64 0x8664",
            path.display()
        ));
    }
    Ok(())
}

fn sha256(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let action = match parse(&args) {
        Ok(action) => action,
        Err(error) => {
            eprintln!("error: {error}\n\n{HELP}");
            return ExitCode::from(2);
        }
    };
    if action == Action::Help {
        println!("{HELP}");
        return ExitCode::SUCCESS;
    }
    if env::consts::OS != "windows" || env::consts::ARCH != "x86_64" {
        eprintln!("QuantForge xtask supports native Windows x64 only.");
        return ExitCode::from(2);
    }
    let context = match Context::discover() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let result = match action {
        Action::BuildCli => context.build_cli(),
        Action::BuildDesktop => context.build_desktop(),
        Action::BuildAll => context.build_all(),
        Action::Test => context.tests(),
        Action::Package { allow_dirty } => context.package(allow_dirty),
        Action::Doctor => {
            context.doctor();
            Ok(())
        }
        Action::Verify => context.verify(),
        Action::Clean { dry_run } => context.clean(dry_run),
        Action::Help => Ok(()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }
    #[test]
    fn parses_build_targets() {
        assert_eq!(parse(&args(&["build", "cli"])).unwrap(), Action::BuildCli);
        assert_eq!(
            parse(&args(&["build", "desktop"])).unwrap(),
            Action::BuildDesktop
        );
        assert_eq!(parse(&args(&["build", "all"])).unwrap(), Action::BuildAll);
    }
    #[test]
    fn parses_package_and_clean_safety_flags() {
        assert_eq!(
            parse(&args(&["package"])).unwrap(),
            Action::Package { allow_dirty: false }
        );
        assert_eq!(
            parse(&args(&["package", "--allow-dirty"])).unwrap(),
            Action::Package { allow_dirty: true }
        );
        assert_eq!(
            parse(&args(&["clean", "--dry-run"])).unwrap(),
            Action::Clean { dry_run: true }
        );
    }
    #[test]
    fn rejects_unknown_and_extra_arguments() {
        assert!(parse(&args(&["build", "linux"])).is_err());
        assert!(parse(&args(&["verify", "--force"])).is_err());
        assert!(parse(&args(&["clean", "--all"])).is_err());
    }
    #[test]
    fn help_is_available_without_arguments() {
        assert_eq!(parse(&[]).unwrap(), Action::Help);
    }

    #[test]
    fn normalizes_extended_windows_paths_for_child_tools() {
        assert_eq!(
            strip_verbatim_prefix(PathBuf::from(r"\\?\C:\repo\QuantForge")),
            PathBuf::from(r"C:\repo\QuantForge")
        );
        let ordinary = PathBuf::from(r"C:\repo\QuantForge");
        assert_eq!(strip_verbatim_prefix(ordinary.clone()), ordinary);
    }

    #[test]
    fn release_verification_accepts_x64_pe_and_rejects_other_architectures() {
        let path = env::temp_dir().join(format!("qf-xtask-pe-{}.exe", std::process::id()));
        let mut image = vec![0; 0x80];
        image[..2].copy_from_slice(b"MZ");
        image[0x3c..0x40].copy_from_slice(&0x40u32.to_le_bytes());
        image[0x40..0x44].copy_from_slice(b"PE\0\0");
        image[0x44..0x46].copy_from_slice(&0x8664u16.to_le_bytes());
        fs::write(&path, &image).unwrap();
        assert!(verify_pe_x64(&path).is_ok());
        image[0x44..0x46].copy_from_slice(&0x14cu16.to_le_bytes());
        fs::write(&path, image).unwrap();
        assert!(verify_pe_x64(&path).unwrap_err().contains("expected x64"));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn manifest_verification_checks_hashes_and_rejects_path_traversal() {
        let root = env::temp_dir().join(format!("qf-xtask-manifest-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let bytes = b"fixture";
        fs::write(root.join("safe.bin"), bytes).unwrap();
        let manifest = serde_json::json!({
            "schema_version": 1,
            "product": { "name": "QuantForge" },
            "files": [{ "path": "../escape", "bytes": 7, "sha256": sha256(bytes) }]
        });
        fs::write(root.join("manifest.json"), manifest.to_string()).unwrap();
        assert!(verify_manifest(&root)
            .unwrap_err()
            .contains("unsafe manifest path"));
        fs::remove_dir_all(root).unwrap();
    }
}
