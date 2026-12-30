//! Supervisor for the Python model worker (`training/inference_worker.py`).
//!
//! The worker is a single process that generates one request at a time. Previously every
//! HTTP handler locked it directly: a crash or hang made the server unusable until it was
//! restarted, a disconnected client kept the model busy until `max_tokens`, and requests
//! queued without bound behind the lock.
//!
//! Now one supervisor task owns the process:
//! * requests go through a bounded queue (`VESPER_WORKER_QUEUE`); when it is full the
//!   caller gets [`WorkerError::Busy`] (HTTP 503) instead of waiting indefinitely;
//! * every request carries an `id`, and when the client goes away the supervisor sends
//!   `{"cancel": id}` so the worker stops generating;
//! * a worker that exits, stops producing output for `VESPER_WORKER_FRAME_TIMEOUT_SECS`,
//!   or breaks the protocol is killed and restarted with exponential backoff.

use std::{
    env,
    ffi::OsString,
    fmt,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        atomic::{AtomicU64, AtomicU8, Ordering},
        Arc,
    },
    time::Duration,
};

use anyhow::{bail, Context, Result};
use axum::http::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::mpsc::{self, error::TrySendError},
    time::{timeout, timeout_at, Instant},
};

use crate::protocol::ChatMessage;

const DEFAULT_START_TIMEOUT_SECS: u64 = 600;
const DEFAULT_FRAME_TIMEOUT_SECS: u64 = 300;
const DEFAULT_QUEUE: usize = 16;
const INITIAL_RESTART_BACKOFF: Duration = Duration::from_secs(10);
const MAX_RESTART_BACKOFF: Duration = Duration::from_secs(300);

#[derive(Debug, Clone, Serialize)]
pub struct WorkerRequest {
    pub messages: Vec<ChatMessage>,
    pub max_tokens: u32,
    pub temperature: f64,
    pub top_p: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Value>>,
}

#[derive(Serialize)]
struct Envelope<'a> {
    id: u64,
    #[serde(flatten)]
    request: &'a WorkerRequest,
}

/// One stdout line of the worker protocol (see the docstring of inference_worker.py).
#[derive(Debug, Default, Deserialize)]
struct RawFrame {
    #[serde(default)]
    id: Option<u64>,
    #[serde(default)]
    ready: bool,
    #[serde(default)]
    start: bool,
    #[serde(default)]
    delta: Option<String>,
    #[serde(default)]
    done: bool,
    #[serde(default)]
    input_tokens: Option<u32>,
    #[serde(default)]
    completion_tokens: Option<u32>,
    #[serde(default)]
    cancelled: bool,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum WorkerFrame {
    Start { input_tokens: u32 },
    Delta(String),
    Done { completion_tokens: u32 },
}

#[derive(Debug, Clone, PartialEq)]
pub enum WorkerError {
    /// The request queue is full.
    Busy,
    /// The worker is starting, restarting, or shut down.
    Unavailable(String),
    /// The worker reported an error, crashed, or timed out while handling the request.
    Failed(String),
}

impl WorkerError {
    pub fn status(&self) -> StatusCode {
        match self {
            WorkerError::Busy | WorkerError::Unavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
            WorkerError::Failed(_) => StatusCode::BAD_GATEWAY,
        }
    }
}

impl fmt::Display for WorkerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WorkerError::Busy => write!(formatter, "model worker is busy; retry later"),
            WorkerError::Unavailable(reason) => write!(formatter, "model worker unavailable: {reason}"),
            WorkerError::Failed(reason) => write!(formatter, "model worker failed: {reason}"),
        }
    }
}

impl std::error::Error for WorkerError {}

pub type FrameSender = mpsc::UnboundedSender<Result<WorkerFrame, WorkerError>>;
pub type FrameReceiver = mpsc::UnboundedReceiver<Result<WorkerFrame, WorkerError>>;

/// A completed (non-streaming) generation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Generation {
    pub text: String,
    pub input_tokens: u32,
    pub completion_tokens: u32,
}

/// Collects a frame stream into a [`Generation`].
pub async fn collect(frames: &mut FrameReceiver) -> Result<Generation, WorkerError> {
    let mut generation = Generation::default();
    while let Some(frame) = frames.recv().await {
        match frame? {
            WorkerFrame::Start { input_tokens } => generation.input_tokens = input_tokens,
            WorkerFrame::Delta(text) => generation.text.push_str(&text),
            WorkerFrame::Done { completion_tokens } => {
                generation.completion_tokens = completion_tokens;
                return Ok(generation);
            }
        }
    }
    Err(WorkerError::Failed("the request was dropped".to_owned()))
}

#[derive(Debug, Clone)]
pub struct WorkerConfig {
    pub python: String,
    pub script: PathBuf,
    pub start_timeout: Duration,
    pub frame_timeout: Duration,
    pub queue: usize,
    pub initial_backoff: Duration,
    pub max_backoff: Duration,
}

impl WorkerConfig {
    pub fn from_env() -> Result<Self> {
        Ok(Self {
            python: env::var("VESPER_PYTHON").unwrap_or_else(|_| "python".to_owned()),
            script: worker_script_path(env::var_os("VESPER_WORKER_SCRIPT")),
            start_timeout: Duration::from_secs(env_number(
                "VESPER_WORKER_START_TIMEOUT_SECS",
                DEFAULT_START_TIMEOUT_SECS,
            )?),
            frame_timeout: Duration::from_secs(env_number(
                "VESPER_WORKER_FRAME_TIMEOUT_SECS",
                DEFAULT_FRAME_TIMEOUT_SECS,
            )?),
            queue: env_number("VESPER_WORKER_QUEUE", DEFAULT_QUEUE as u64)? as usize,
            initial_backoff: INITIAL_RESTART_BACKOFF,
            max_backoff: MAX_RESTART_BACKOFF,
        })
    }
}

fn env_number(name: &str, default: u64) -> Result<u64> {
    match env::var(name) {
        Ok(value) if !value.trim().is_empty() => {
            let number: u64 = value
                .trim()
                .parse()
                .with_context(|| format!("{name} must be a positive integer"))?;
            if number == 0 {
                bail!("{name} must be greater than 0");
            }
            Ok(number)
        }
        _ => Ok(default),
    }
}

pub fn worker_script_path(configured: Option<OsString>) -> PathBuf {
    configured.map(PathBuf::from).unwrap_or_else(|| {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("training")
            .join("inference_worker.py")
    })
}

// ---------------------------------------------------------------------------
// Handle
// ---------------------------------------------------------------------------

struct WorkerJob {
    request: WorkerRequest,
    frames: FrameSender,
}

const STATE_READY: u8 = 0;
const STATE_STARTING: u8 = 1;
const STATE_RESTARTING: u8 = 2;

#[derive(Default)]
struct WorkerStatus {
    state: AtomicU8,
    restarts: AtomicU64,
}

impl WorkerStatus {
    fn set(&self, state: u8) {
        self.state.store(state, Ordering::Relaxed);
    }

    fn state_name(&self) -> &'static str {
        match self.state.load(Ordering::Relaxed) {
            STATE_READY => "ready",
            STATE_STARTING => "starting",
            _ => "restarting",
        }
    }
}

#[derive(Clone)]
pub struct WorkerHandle {
    jobs: mpsc::Sender<WorkerJob>,
    status: Arc<WorkerStatus>,
}

impl WorkerHandle {
    /// Starts the worker and waits until the model is loaded (failing like before when it
    /// cannot load), then hands the process to the supervisor task.
    pub async fn start(config: WorkerConfig) -> Result<Self> {
        let process = spawn_worker(&config).await?;
        let (jobs, receiver) = mpsc::channel(config.queue.max(1));
        let status = Arc::new(WorkerStatus::default());
        tokio::spawn(supervise(config, process, receiver, status.clone()));
        Ok(Self { jobs, status })
    }

    pub fn is_ready(&self) -> bool {
        self.status.state.load(Ordering::Relaxed) == STATE_READY
    }

    /// Queues a request and returns its frame stream. Dropping the receiver cancels the
    /// generation.
    pub fn submit(&self, request: WorkerRequest) -> Result<FrameReceiver, WorkerError> {
        if !self.is_ready() {
            return Err(WorkerError::Unavailable(format!(
                "the model worker is {}",
                self.status.state_name()
            )));
        }
        let (frames, receiver) = mpsc::unbounded_channel();
        self.jobs
            .try_send(WorkerJob { request, frames })
            .map_err(|error| match error {
                TrySendError::Full(_) => WorkerError::Busy,
                TrySendError::Closed(_) => {
                    WorkerError::Unavailable("the model worker has shut down".to_owned())
                }
            })?;
        Ok(receiver)
    }

    pub async fn generate(&self, request: WorkerRequest) -> Result<Generation, WorkerError> {
        let mut frames = self.submit(request)?;
        collect(&mut frames).await
    }

    pub fn status_json(&self) -> Value {
        json!({
            "state": self.status.state_name(),
            "restarts": self.status.restarts.load(Ordering::Relaxed),
            "queued": self.jobs.max_capacity() - self.jobs.capacity(),
        })
    }
}

// ---------------------------------------------------------------------------
// Process
// ---------------------------------------------------------------------------

struct WorkerProcess {
    stdin: ChildStdin,
    /// Fed by a dedicated reader task so receiving a line is cancel-safe in `select!`
    /// (`read_line` on a `BufReader` is not). `None` means the worker closed stdout.
    lines: mpsc::Receiver<std::io::Result<String>>,
    _child: Child,
}

impl WorkerProcess {
    async fn send<T: Serialize>(&mut self, message: &T) -> Result<()> {
        let mut bytes = serde_json::to_vec(message)?;
        bytes.push(b'\n');
        self.stdin.write_all(&bytes).await?;
        self.stdin.flush().await?;
        Ok(())
    }
}

async fn read_lines(stdout: ChildStdout, lines: mpsc::Sender<std::io::Result<String>>) {
    let mut reader = BufReader::new(stdout);
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line).await {
            Ok(0) => return,
            Ok(_) => {
                if lines.send(Ok(line)).await.is_err() {
                    return;
                }
            }
            Err(error) => {
                let _ = lines.send(Err(error)).await;
                return;
            }
        }
    }
}

/// Parses a protocol line. Blank lines and stray non-JSON output (e.g. a library printing
/// to stdout) are skipped with a warning instead of failing the request.
fn parse_frame(line: &str) -> Option<RawFrame> {
    let line = line.trim();
    if line.is_empty() {
        return None;
    }
    match serde_json::from_str(line) {
        Ok(frame) => Some(frame),
        Err(_) => {
            let preview: String = line.chars().take(200).collect();
            eprintln!("model worker wrote a non-protocol line to stdout: {preview}");
            None
        }
    }
}

async fn spawn_worker(config: &WorkerConfig) -> Result<WorkerProcess> {
    // HF_HOME, VESPER_BASE_MODEL and VESPER_ADAPTER are inherited; the worker resolves
    // their defaults itself (training/chat_format.py), so they are defined in one place.
    let mut child = Command::new(&config.python)
        .arg("-u")
        .arg(&config.script)
        .env("TRANSFORMERS_VERBOSITY", "error")
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("Failed to start Python worker using {}", config.python))?;

    let stdin = child
        .stdin
        .take()
        .context("Python worker stdin unavailable")?;
    let stdout = child
        .stdout
        .take()
        .context("Python worker stdout unavailable")?;
    let (sender, lines) = mpsc::channel(64);
    tokio::spawn(read_lines(stdout, sender));
    let mut process = WorkerProcess {
        stdin,
        lines,
        _child: child,
    };

    let deadline = Instant::now() + config.start_timeout;
    loop {
        let line = timeout_at(deadline, process.lines.recv())
            .await
            .context("Timed out waiting for the model worker to load")?;
        let line = match line {
            None => bail!("Model worker exited before reporting readiness"),
            Some(line) => line.context("Failed to read the model worker output")?,
        };
        let Some(frame) = parse_frame(&line) else {
            continue;
        };
        if frame.ready {
            return Ok(process);
        }
        bail!(
            "Model worker failed to load: {}",
            frame
                .error
                .unwrap_or_else(|| "unspecified worker error".to_owned())
        );
    }
}

// ---------------------------------------------------------------------------
// Supervisor
// ---------------------------------------------------------------------------

async fn supervise(
    config: WorkerConfig,
    process: WorkerProcess,
    mut jobs: mpsc::Receiver<WorkerJob>,
    status: Arc<WorkerStatus>,
) {
    let mut process = Some(process);
    let mut backoff = config.initial_backoff;
    let mut next_id: u64 = 0;

    loop {
        let Some(worker) = process.as_mut() else {
            match restart(&config, &mut jobs, &status, &mut backoff).await {
                Some(worker) => {
                    process = Some(worker);
                    continue;
                }
                None => return,
            }
        };

        let job = tokio::select! {
            job = jobs.recv() => match job {
                Some(job) => job,
                None => return,
            },
            // Notice a crash while idle so the restart starts right away.
            line = worker.lines.recv() => {
                match line {
                    None | Some(Err(_)) => {
                        eprintln!("model worker exited while idle; restarting");
                        process = None;
                    }
                    Some(Ok(line)) => {
                        let _ = parse_frame(&line);
                    }
                }
                continue;
            }
        };

        if job.frames.is_closed() {
            // The client gave up while queued.
            continue;
        }
        next_id += 1;
        if let Err(reason) = run(worker, next_id, &job.request, &job.frames, config.frame_timeout).await {
            eprintln!("model worker failed: {reason}; restarting it");
            // Mark the worker down before the client hears about it, so a retry is
            // rejected quickly instead of being queued for a dead process.
            status.set(STATE_RESTARTING);
            let _ = job.frames.send(Err(WorkerError::Failed(reason)));
            process = None;
        }
    }
}

/// Waits out the backoff and starts a new worker, rejecting requests in the meantime.
/// Returns `None` once the server shuts down (the job queue is closed).
async fn restart(
    config: &WorkerConfig,
    jobs: &mut mpsc::Receiver<WorkerJob>,
    status: &WorkerStatus,
    backoff: &mut Duration,
) -> Option<WorkerProcess> {
    loop {
        status.set(STATE_RESTARTING);
        let sleep = tokio::time::sleep(*backoff);
        tokio::pin!(sleep);
        loop {
            tokio::select! {
                _ = &mut sleep => break,
                job = jobs.recv() => reject(job?, "the model worker is restarting"),
            }
        }

        status.set(STATE_STARTING);
        status.restarts.fetch_add(1, Ordering::Relaxed);
        let spawned = spawn_worker(config);
        tokio::pin!(spawned);
        let result = loop {
            tokio::select! {
                result = &mut spawned => break result,
                job = jobs.recv() => reject(job?, "the model worker is starting"),
            }
        };
        match result {
            Ok(process) => {
                eprintln!("model worker restarted");
                status.set(STATE_READY);
                *backoff = config.initial_backoff;
                return Some(process);
            }
            Err(error) => {
                *backoff = (*backoff * 2).min(config.max_backoff);
                eprintln!(
                    "model worker restart failed: {error:#}; retrying in {}s",
                    backoff.as_secs()
                );
            }
        }
    }
}

fn reject(job: WorkerJob, reason: &str) {
    let _ = job
        .frames
        .send(Err(WorkerError::Unavailable(reason.to_owned())));
}

/// Runs one request. Frames (including worker-reported errors) go to `frames`.
/// `Err` means the process is unusable (crashed, hung, or the pipe broke) and must be
/// replaced; the caller reports it to the client.
async fn run(
    worker: &mut WorkerProcess,
    id: u64,
    request: &WorkerRequest,
    frames: &FrameSender,
    frame_timeout: Duration,
) -> Result<(), String> {
    worker
        .send(&Envelope { id, request })
        .await
        .map_err(|error| format!("could not send the request: {error}"))?;

    let mut cancelled = false;
    loop {
        let line = tokio::select! {
            line = timeout(frame_timeout, worker.lines.recv()) => line,
            _ = frames.closed(), if !cancelled => {
                // The client went away: stop the generation, then drain its frames so the
                // next request starts from a clean stream.
                cancelled = true;
                worker
                    .send(&json!({ "cancel": id }))
                    .await
                    .map_err(|error| format!("could not send the cancel request: {error}"))?;
                continue;
            }
        };
        let line = match line {
            Err(_) => {
                return Err(format!(
                    "no output for {}s (VESPER_WORKER_FRAME_TIMEOUT_SECS)",
                    frame_timeout.as_secs()
                ))
            }
            Ok(None) => return Err("the worker exited while generating".to_owned()),
            Ok(Some(Err(error))) => return Err(format!("could not read the worker output: {error}")),
            Ok(Some(Ok(line))) => line,
        };
        let Some(frame) = parse_frame(&line) else {
            continue;
        };
        if frame.id.is_some_and(|frame_id| frame_id != id) {
            // A late frame of an earlier (cancelled or failed) request.
            continue;
        }
        if let Some(error) = frame.error {
            // The worker survives its own errors (bad input, CUDA OOM, ...).
            let _ = frames.send(Err(WorkerError::Failed(error)));
            return Ok(());
        }
        if frame.start {
            let _ = frames.send(Ok(WorkerFrame::Start {
                input_tokens: frame.input_tokens.unwrap_or(0),
            }));
        }
        if let Some(delta) = frame.delta.filter(|delta| !delta.is_empty()) {
            let _ = frames.send(Ok(WorkerFrame::Delta(delta)));
        }
        if frame.done {
            if frame.cancelled && !cancelled {
                eprintln!("model worker cancelled request {id} on its own");
            }
            let _ = frames.send(Ok(WorkerFrame::Done {
                completion_tokens: frame.completion_tokens.unwrap_or(0),
            }));
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_worker_script_is_project_relative() {
        let path = worker_script_path(None);
        assert!(path.ends_with(Path::new("training").join("inference_worker.py")));
        assert!(path.starts_with(env!("CARGO_MANIFEST_DIR")));
        assert!(path.is_absolute());
        assert!(path.is_file());
        assert_eq!(
            worker_script_path(Some(OsString::from("custom.py"))),
            PathBuf::from("custom.py")
        );
    }

    #[test]
    fn envelope_flattens_the_request() {
        let request = WorkerRequest {
            messages: vec![ChatMessage::text("user", "hi")],
            max_tokens: 8,
            temperature: 0.0,
            top_p: 1.0,
            tools: None,
        };
        let value = serde_json::to_value(Envelope { id: 3, request: &request }).unwrap();
        assert_eq!(value["id"], 3);
        assert_eq!(value["max_tokens"], 8);
        assert_eq!(value["messages"][0]["content"], "hi");
        assert!(value.get("tools").is_none());
    }

    #[test]
    fn worker_errors_map_to_http_statuses() {
        assert_eq!(WorkerError::Busy.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            WorkerError::Unavailable("x".into()).status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(WorkerError::Failed("x".into()).status(), StatusCode::BAD_GATEWAY);
    }

    /// A stand-in for inference_worker.py that speaks the same protocol:
    /// "crash" exits the process, "hang" stops responding until cancelled, anything else
    /// is echoed back in two deltas.
    const FAKE_WORKER: &str = r#"
import json, sys, threading, queue
def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n"); sys.stdout.flush()
cancelled = set()
requests = queue.Queue()
def reader():
    for line in sys.stdin:
        msg = json.loads(line)
        if "cancel" in msg:
            cancelled.add(msg["cancel"])
        else:
            requests.put(msg)
    requests.put(None)
threading.Thread(target=reader, daemon=True).start()
print("not json, should be skipped", flush=True)
emit({"ready": True})
while True:
    req = requests.get()
    if req is None:
        break
    rid = req["id"]
    text = req["messages"][-1]["content"]
    if text == "crash":
        sys.exit(3)
    emit({"id": rid, "start": True, "input_tokens": 5})
    if text == "hang":
        import time
        while rid not in cancelled:
            time.sleep(0.01)
        emit({"id": rid, "done": True, "completion_tokens": 0, "cancelled": True})
        continue
    if text == "fail":
        emit({"id": rid, "error": "boom", "done": True})
        continue
    emit({"id": rid - 1, "delta": "stale"})
    emit({"id": rid, "delta": "echo: "})
    emit({"id": rid, "delta": text})
    emit({"id": rid, "done": True, "completion_tokens": 2, "cancelled": False})
"#;

    fn find_python() -> Option<String> {
        let candidates = env::var("VESPER_PYTHON")
            .ok()
            .into_iter()
            .chain(["python3".to_owned(), "python".to_owned()]);
        for candidate in candidates {
            let ok = std::process::Command::new(&candidate)
                .arg("--version")
                .output()
                .map(|output| output.status.success())
                .unwrap_or(false);
            if ok {
                return Some(candidate);
            }
        }
        None
    }

    fn request(text: &str) -> WorkerRequest {
        WorkerRequest {
            messages: vec![ChatMessage::text("user", text)],
            max_tokens: 16,
            temperature: 0.0,
            top_p: 1.0,
            tools: None,
        }
    }

    async fn wait_ready(handle: &WorkerHandle) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !handle.is_ready() {
            assert!(Instant::now() < deadline, "worker did not restart");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    #[tokio::test]
    async fn supervisor_generates_cancels_and_restarts() {
        let Some(python) = find_python() else {
            eprintln!("skipping: python is not available");
            return;
        };
        let directory = env::temp_dir().join(format!("vesper-worker-test-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let script = directory.join("fake_worker.py");
        std::fs::write(&script, FAKE_WORKER).unwrap();

        let handle = WorkerHandle::start(WorkerConfig {
            python,
            script,
            start_timeout: Duration::from_secs(30),
            frame_timeout: Duration::from_secs(30),
            queue: 4,
            initial_backoff: Duration::from_millis(10),
            max_backoff: Duration::from_millis(50),
        })
        .await
        .unwrap();

        let generation = handle.generate(request("hello")).await.unwrap();
        assert_eq!(generation.text, "echo: hello");
        assert_eq!(generation.input_tokens, 5);
        assert_eq!(generation.completion_tokens, 2);

        // Worker-reported errors keep the process alive.
        assert_eq!(
            handle.generate(request("fail")).await.unwrap_err(),
            WorkerError::Failed("boom".to_owned())
        );
        assert!(handle.is_ready());

        // A client that disconnects mid-generation cancels it; the worker stays usable.
        let mut frames = handle.submit(request("hang")).unwrap();
        assert_eq!(
            frames.recv().await.unwrap().unwrap(),
            WorkerFrame::Start { input_tokens: 5 }
        );
        drop(frames);
        let generation = handle.generate(request("after cancel")).await.unwrap();
        assert_eq!(generation.text, "echo: after cancel");

        // A crash fails the request and the supervisor restarts the worker.
        assert!(matches!(
            handle.generate(request("crash")).await.unwrap_err(),
            WorkerError::Failed(_)
        ));
        wait_ready(&handle).await;
        let generation = handle.generate(request("again")).await.unwrap();
        assert_eq!(generation.text, "echo: again");
        assert_eq!(handle.status_json()["restarts"], 1);

        let _ = std::fs::remove_dir_all(&directory);
    }
}
