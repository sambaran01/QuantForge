//! Bounded subprocess execution for isolated QuantForge workers.

use std::ffi::OsString;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::protocol::{ProtocolCodecError, ProtocolViolation, WorkerRequest, WorkerResponse};

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(300);
const DEFAULT_OUTPUT_LIMIT: usize = 4 * 1024 * 1024;
const MAX_OUTPUT_LIMIT: usize = 16 * 1024 * 1024;
const MAX_REQUEST_BYTES: usize = 4 * 1024 * 1024;
const POLL_INTERVAL: Duration = Duration::from_millis(10);
type CapturedOutput = (Vec<u8>, bool);
type ReaderTask = JoinHandle<io::Result<CapturedOutput>>;

/// A cloneable cancellation signal shared with a running worker.
#[derive(Clone, Debug, Default)]
pub struct CancellationToken(Arc<AtomicU8>);

impl CancellationToken {
    /// Requests cancellation. The worker runner observes this and terminates the worker.
    pub fn cancel(&self) {
        let _ = self
            .0
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire);
    }

    /// Requests a deadline expiration distinct from user cancellation.
    pub fn expire_deadline(&self) {
        let _ = self
            .0
            .compare_exchange(0, 2, Ordering::AcqRel, Ordering::Acquire);
    }

    /// Returns true after cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire) != 0
    }

    /// Returns true when an experiment or candidate deadline expired.
    pub fn is_deadline_expired(&self) -> bool {
        self.0.load(Ordering::Acquire) == 2
    }
}

/// A worker executable and its resource bounds. Arguments are passed directly to
/// the process API; they are never interpreted by a shell.
#[derive(Clone, Debug)]
pub struct WorkerSpec {
    executable: PathBuf,
    arguments: Vec<OsString>,
    environment: Vec<(OsString, OsString)>,
    working_directory: PathBuf,
    timeout: Duration,
    stdout_limit: usize,
    stderr_limit: usize,
}

impl WorkerSpec {
    /// Creates a worker specification with a five-minute timeout and 4 MiB output caps.
    pub fn new(executable: impl Into<PathBuf>, working_directory: impl Into<PathBuf>) -> Self {
        Self {
            executable: executable.into(),
            arguments: Vec::new(),
            environment: Vec::new(),
            working_directory: working_directory.into(),
            timeout: DEFAULT_TIMEOUT,
            stdout_limit: DEFAULT_OUTPUT_LIMIT,
            stderr_limit: DEFAULT_OUTPUT_LIMIT,
        }
    }

    /// Adds one argument without shell parsing.
    pub fn arg(mut self, argument: impl Into<OsString>) -> Self {
        self.arguments.push(argument.into());
        self
    }

    /// Adds one child environment variable.
    pub fn env(mut self, key: impl Into<OsString>, value: impl Into<OsString>) -> Self {
        self.environment.push((key.into(), value.into()));
        self
    }

    /// Sets the wall-clock timeout.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Sets per-stream capture limits. Limits are capped at 16 MiB at runtime.
    pub fn output_limits(mut self, stdout_bytes: usize, stderr_bytes: usize) -> Self {
        self.stdout_limit = stdout_bytes.min(MAX_OUTPUT_LIMIT);
        self.stderr_limit = stderr_bytes.min(MAX_OUTPUT_LIMIT);
        self
    }

    /// Returns the configured executable path.
    pub fn executable(&self) -> &Path {
        &self.executable
    }

    /// Returns the process deadline configured for this worker.
    pub fn timeout_duration(&self) -> Duration {
        self.timeout
    }
}

/// The worker's observed completion condition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorkerTermination {
    Exited,
    TimedOut,
    Cancelled,
    OutputLimitExceeded(WorkerStream),
}

/// Which captured output stream exceeded its configured limit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorkerStream {
    Stdout,
    Stderr,
}

/// Captured process output and exit information.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WorkerOutput {
    pub termination: WorkerTermination,
    pub exit_code: Option<i32>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    /// Set when the worker closed stdin before consuming the complete request.
    pub stdin_error: Option<String>,
}

/// A successfully decoded protocol response and its diagnostic stderr bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct ProtocolWorkerOutput {
    pub response: WorkerResponse,
    pub stderr: Vec<u8>,
}

/// Failure to execute a protocol worker or validate its response.
#[derive(Debug)]
pub enum ProtocolWorkerError {
    Io(io::Error),
    InvalidRequest(ProtocolCodecError),
    Terminated(WorkerTermination),
    UnsuccessfulExit(Option<i32>),
    Stdin(String),
    InvalidOutput,
    InvalidResponse(ProtocolCodecError),
    InvalidCorrelation(ProtocolViolation),
}

impl std::fmt::Display for ProtocolWorkerError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "could not run worker: {error}"),
            Self::InvalidRequest(error) => write!(formatter, "invalid worker request: {error}"),
            Self::Terminated(reason) => write!(formatter, "worker terminated: {reason:?}"),
            Self::UnsuccessfulExit(code) => {
                write!(formatter, "worker exited unsuccessfully: {code:?}")
            }
            Self::Stdin(message) => write!(
                formatter,
                "worker did not consume its complete request: {message}"
            ),
            Self::InvalidOutput => {
                formatter.write_str("worker stdout must contain exactly one NDJSON response")
            }
            Self::InvalidResponse(error) => {
                write!(formatter, "worker returned an invalid response: {error}")
            }
            Self::InvalidCorrelation(error) => write!(
                formatter,
                "worker response did not match its request: {error}"
            ),
        }
    }
}

impl std::error::Error for ProtocolWorkerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::InvalidRequest(error) => Some(error),
            Self::InvalidResponse(error) => Some(error),
            Self::InvalidCorrelation(error) => Some(error),
            Self::Terminated(_)
            | Self::UnsuccessfulExit(_)
            | Self::Stdin(_)
            | Self::InvalidOutput => None,
        }
    }
}

/// Runs a worker using protocol v1 and validates that the sole response belongs
/// to the request. Structured worker errors remain available in `response`.
pub fn run_protocol_worker(
    specification: &WorkerSpec,
    request: &WorkerRequest,
    cancellation: &CancellationToken,
) -> Result<ProtocolWorkerOutput, ProtocolWorkerError> {
    let request_bytes = request
        .to_json_line()
        .map_err(ProtocolWorkerError::InvalidRequest)?;
    let output =
        run_worker(specification, &request_bytes, cancellation).map_err(ProtocolWorkerError::Io)?;
    if output.termination != WorkerTermination::Exited {
        return Err(ProtocolWorkerError::Terminated(output.termination));
    }
    if output.exit_code != Some(0) {
        return Err(ProtocolWorkerError::UnsuccessfulExit(output.exit_code));
    }
    if let Some(message) = output.stdin_error {
        return Err(ProtocolWorkerError::Stdin(message));
    }
    if !output.stdout.ends_with(b"\n")
        || output.stdout.iter().filter(|byte| **byte == b'\n').count() != 1
    {
        return Err(ProtocolWorkerError::InvalidOutput);
    }
    let response = WorkerResponse::from_json_line(&output.stdout)
        .map_err(ProtocolWorkerError::InvalidResponse)?;
    request
        .validate_response(&response)
        .map_err(ProtocolWorkerError::InvalidCorrelation)?;
    Ok(ProtocolWorkerOutput {
        response,
        stderr: output.stderr,
    })
}

/// Starts one isolated process, writes its request bytes to stdin, and captures
/// bounded stdout/stderr until exit, timeout, cancellation, or an output limit.
pub fn run_worker(
    specification: &WorkerSpec,
    request: &[u8],
    cancellation: &CancellationToken,
) -> io::Result<WorkerOutput> {
    if request.len() > MAX_REQUEST_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "worker request exceeds the 4 MiB limit",
        ));
    }

    let mut command = Command::new(&specification.executable);
    command
        .args(&specification.arguments)
        .current_dir(&specification.working_directory)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (key, value) in &specification.environment {
        command.env(key, value);
    }

    let mut child = command.spawn()?;
    let stdout = child.stdout.take().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::BrokenPipe,
            "worker stdout pipe was unavailable",
        )
    })?;
    let stderr = child.stderr.take().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::BrokenPipe,
            "worker stderr pipe was unavailable",
        )
    })?;

    let stdout_exceeded = Arc::new(AtomicBool::new(false));
    let stderr_exceeded = Arc::new(AtomicBool::new(false));
    let stdout_reader =
        match spawn_reader(stdout, specification.stdout_limit, stdout_exceeded.clone()) {
            Ok(reader) => reader,
            Err(error) => {
                terminate_process_tree(&mut child);
                return Err(error);
            }
        };
    let stderr_reader =
        match spawn_reader(stderr, specification.stderr_limit, stderr_exceeded.clone()) {
            Ok(reader) => reader,
            Err(error) => {
                terminate_process_tree(&mut child);
                let _ = stdout_reader.join();
                return Err(error);
            }
        };
    let stdin = child.stdin.take().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::BrokenPipe,
            "worker stdin pipe was unavailable",
        )
    })?;
    let request = request.to_vec();
    let stdin_writer = match thread::Builder::new()
        .name("quantforge-worker-stdin".to_owned())
        .spawn(move || write_request(stdin, &request))
    {
        Ok(writer) => writer,
        Err(error) => {
            terminate_process_tree(&mut child);
            let _ = stdout_reader.join();
            let _ = stderr_reader.join();
            return Err(error);
        }
    };

    let started = Instant::now();
    let (termination, status) = loop {
        let output_limit = if stdout_exceeded.load(Ordering::Acquire) {
            Some(WorkerStream::Stdout)
        } else if stderr_exceeded.load(Ordering::Acquire) {
            Some(WorkerStream::Stderr)
        } else {
            None
        };
        if let Some(stream) = output_limit {
            terminate_process_tree(&mut child);
            break (
                WorkerTermination::OutputLimitExceeded(stream),
                child.wait()?,
            );
        }
        if cancellation.is_deadline_expired() {
            terminate_process_tree(&mut child);
            break (WorkerTermination::TimedOut, child.wait()?);
        }
        if cancellation.is_cancelled() {
            terminate_process_tree(&mut child);
            break (WorkerTermination::Cancelled, child.wait()?);
        }
        if started.elapsed() >= specification.timeout {
            terminate_process_tree(&mut child);
            break (WorkerTermination::TimedOut, child.wait()?);
        }
        if let Some(status) = child.try_wait()? {
            break (WorkerTermination::Exited, status);
        }
        thread::sleep(POLL_INTERVAL);
    };

    let (stdout, stdout_was_limited) = join_reader(stdout_reader)?;
    let (stderr, stderr_was_limited) = join_reader(stderr_reader)?;
    let mut termination = termination;
    if stdout_was_limited {
        termination = WorkerTermination::OutputLimitExceeded(WorkerStream::Stdout);
    } else if stderr_was_limited {
        termination = WorkerTermination::OutputLimitExceeded(WorkerStream::Stderr);
    }
    let stdin_error = join_writer(stdin_writer)?;

    Ok(WorkerOutput {
        termination,
        exit_code: status.code(),
        stdout,
        stderr,
        stdin_error,
    })
}

fn spawn_reader<R: Read + Send + 'static>(
    mut reader: R,
    limit: usize,
    exceeded: Arc<AtomicBool>,
) -> io::Result<ReaderTask> {
    thread::Builder::new()
        .name("quantforge-worker-output".to_owned())
        .spawn(move || {
            let mut captured = Vec::with_capacity(limit.min(64 * 1024));
            let mut buffer = [0_u8; 8 * 1024];
            let mut was_limited = false;
            loop {
                let read = reader.read(&mut buffer)?;
                if read == 0 {
                    return Ok((captured, was_limited));
                }
                let remaining = limit.saturating_sub(captured.len());
                let retained = read.min(remaining);
                captured.extend_from_slice(&buffer[..retained]);
                if retained < read {
                    was_limited = true;
                    exceeded.store(true, Ordering::Release);
                }
            }
        })
}

fn write_request(mut stdin: impl Write, request: &[u8]) -> Option<String> {
    stdin
        .write_all(request)
        .err()
        .map(|error| error.to_string())
}

fn join_reader(reader: ReaderTask) -> io::Result<CapturedOutput> {
    reader
        .join()
        .map_err(|_| io::Error::other("worker output reader panicked"))?
}

fn join_writer(writer: JoinHandle<Option<String>>) -> io::Result<Option<String>> {
    writer
        .join()
        .map_err(|_| io::Error::other("worker input writer panicked"))
}

fn terminate_process_tree(child: &mut Child) {
    #[cfg(windows)]
    {
        let Some(system_root) = std::env::var_os("SystemRoot") else {
            let _ = child.kill();
            return;
        };
        let process_id = child.id().to_string();
        let taskkill = PathBuf::from(system_root)
            .join("System32")
            .join("taskkill.exe");
        let tree_termination = Command::new(taskkill)
            .args(["/PID", process_id.as_str(), "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success());
        if tree_termination {
            return;
        }
    }
    let _ = child.kill();
}

#[cfg(test)]
mod tests {
    #[cfg(windows)]
    use super::run_protocol_worker;
    use super::{run_worker, CancellationToken, WorkerSpec, WorkerStream, WorkerTermination};
    #[cfg(windows)]
    use crate::protocol::{JsonObject, WorkerRequest};
    use std::io::{Read, Write};
    use std::process;
    use std::thread;
    use std::time::Duration;

    const FIXTURE_ENV: &str = "QUANTFORGE_WORKER_FIXTURE";

    #[test]
    fn worker_fixture() {
        match std::env::var(FIXTURE_ENV).as_deref() {
            Ok("echo") => {
                let mut request = Vec::new();
                std::io::stdin()
                    .read_to_end(&mut request)
                    .expect("read fixture request");
                std::io::stdout()
                    .write_all(&request)
                    .expect("write fixture response");
                std::io::stderr()
                    .write_all(b"diagnostic")
                    .expect("write fixture diagnostic");
            }
            Ok("large") => {
                std::io::stdout()
                    .write_all(&vec![b'x'; 64 * 1024])
                    .expect("write fixture output");
            }
            Ok("sleep") => thread::sleep(Duration::from_secs(5)),
            Ok("failure") => process::exit(23),
            _ => {}
        }
    }

    fn fixture(mode: &str, timeout: Duration, output_limit: usize) -> WorkerSpec {
        WorkerSpec::new(
            std::env::current_exe().expect("test executable path"),
            std::env::current_dir().expect("current directory"),
        )
        .arg("--exact")
        .arg("worker::tests::worker_fixture")
        .arg("--nocapture")
        .env(FIXTURE_ENV, mode)
        .timeout(timeout)
        .output_limits(output_limit, output_limit)
    }

    #[cfg(windows)]
    fn protocol_fixture(mode: &str) -> (WorkerSpec, std::path::PathBuf) {
        let script_path = std::env::temp_dir().join(format!(
            "quantforge-protocol-fixture-{}-{mode}.ps1",
            process::id()
        ));
        std::fs::write(
            &script_path,
            include_str!("../tests/protocol-worker-fixture.ps1"),
        )
        .expect("write protocol fixture script");
        let powershell =
            std::path::PathBuf::from(std::env::var_os("SystemRoot").expect("Windows SystemRoot"))
                .join("System32/WindowsPowerShell/v1.0/powershell.exe");
        let specification = WorkerSpec::new(
            powershell,
            std::env::current_dir().expect("working directory"),
        )
        .arg("-NoProfile")
        .arg("-NonInteractive")
        .arg("-File")
        .arg(script_path.as_os_str())
        .env(FIXTURE_ENV, mode)
        .timeout(Duration::from_secs(5))
        .output_limits(1024, 1024);
        (specification, script_path)
    }

    #[cfg(windows)]
    fn protocol_request() -> WorkerRequest {
        WorkerRequest::new(
            "protocol-test",
            "inspect",
            JsonObject::new(),
            JsonObject::new(),
            5,
            "out",
        )
        .expect("valid request")
    }

    #[test]
    #[cfg(windows)]
    fn protocol_worker_parses_and_correlates_response() {
        let (specification, script_path) = protocol_fixture("protocol-response");
        let output = run_protocol_worker(
            &specification,
            &protocol_request(),
            &CancellationToken::default(),
        )
        .expect("well-formed worker response");
        let _ = std::fs::remove_file(script_path);
        assert_eq!(output.response.request_id(), "protocol-test");
        assert!(output
            .stderr
            .windows(b"protocol fixture diagnostic".len())
            .any(|part| part == b"protocol fixture diagnostic"));
    }

    #[test]
    #[cfg(windows)]
    fn protocol_worker_rejects_response_for_another_request() {
        let (specification, script_path) = protocol_fixture("protocol-mismatch");
        let error = run_protocol_worker(
            &specification,
            &protocol_request(),
            &CancellationToken::default(),
        )
        .expect_err("mismatched response ID must be rejected");
        let _ = std::fs::remove_file(script_path);
        assert!(matches!(
            error,
            super::ProtocolWorkerError::InvalidCorrelation(
                crate::protocol::ProtocolViolation::RequestIdMismatch
            )
        ));
    }

    #[test]
    fn captures_request_response_and_diagnostics() -> std::io::Result<()> {
        let token = CancellationToken::default();
        let result = run_worker(
            &fixture("echo", Duration::from_secs(5), 1024),
            b"{\"request_id\":\"test\"}\n",
            &token,
        )?;

        assert_eq!(result.termination, WorkerTermination::Exited);
        assert_eq!(result.exit_code, Some(0));
        assert!(result
            .stdout
            .windows(b"{\"request_id\":\"test\"}\n".len())
            .any(|window| window == b"{\"request_id\":\"test\"}\n"));
        assert!(result
            .stderr
            .windows(10)
            .any(|window| window == b"diagnostic"));
        assert!(result.stdin_error.is_none());
        Ok(())
    }

    #[test]
    fn preserves_nonzero_exit_status() -> std::io::Result<()> {
        let result = run_worker(
            &fixture("failure", Duration::from_secs(5), 1024),
            b"{}\n",
            &CancellationToken::default(),
        )?;

        assert_eq!(result.termination, WorkerTermination::Exited);
        assert_eq!(result.exit_code, Some(23));
        Ok(())
    }

    #[test]
    fn enforces_timeout_and_cancellation() -> std::io::Result<()> {
        let timed_out = run_worker(
            &fixture("sleep", Duration::from_millis(50), 1024),
            b"{}\n",
            &CancellationToken::default(),
        )?;
        assert_eq!(timed_out.termination, WorkerTermination::TimedOut);

        let token = CancellationToken::default();
        let cancel_signal = token.clone();
        let canceller = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            cancel_signal.cancel();
        });
        let cancelled = run_worker(
            &fixture("sleep", Duration::from_secs(5), 1024),
            b"{}\n",
            &token,
        )?;
        canceller.join().expect("cancellation helper thread");
        assert_eq!(cancelled.termination, WorkerTermination::Cancelled);

        let deadline = CancellationToken::default();
        let expire_signal = deadline.clone();
        let expirer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            expire_signal.expire_deadline();
        });
        let expired = run_worker(
            &fixture("sleep", Duration::from_secs(5), 1024),
            b"{}\n",
            &deadline,
        )?;
        expirer.join().expect("deadline helper thread");
        assert_eq!(expired.termination, WorkerTermination::TimedOut);

        let user_cancel = CancellationToken::default();
        user_cancel.cancel();
        user_cancel.expire_deadline();
        assert!(user_cancel.is_cancelled());
        assert!(!user_cancel.is_deadline_expired());
        let deadline_cancel = CancellationToken::default();
        deadline_cancel.expire_deadline();
        deadline_cancel.cancel();
        assert!(deadline_cancel.is_cancelled());
        assert!(deadline_cancel.is_deadline_expired());
        Ok(())
    }

    #[test]
    fn enforces_output_capture_limits() -> std::io::Result<()> {
        let result = run_worker(
            &fixture("large", Duration::from_secs(5), 32),
            b"{}\n",
            &CancellationToken::default(),
        )?;

        assert_eq!(
            result.termination,
            WorkerTermination::OutputLimitExceeded(WorkerStream::Stdout)
        );
        assert_eq!(result.stdout.len(), 32);
        Ok(())
    }

    #[test]
    fn rejects_oversized_request_before_starting_worker() {
        let error = run_worker(
            &fixture("failure", Duration::from_secs(5), 1024),
            &vec![b'x'; 4 * 1024 * 1024 + 1],
            &CancellationToken::default(),
        )
        .expect_err("oversized request must be rejected before process launch");

        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
    }
}
