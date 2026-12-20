//! HTTP server with OpenAI-compatible API

use axum::{
    extract::State,
    http::StatusCode,
    response::{sse::Event, IntoResponse, Response, Sse},
    routing::{get, post},
    Json, Router,
};
use futures::stream;
use pcai_http_guard::{bind_listener, parse_bind_addr, pick_token, SecurityError, SecurityOptions, SecurityPolicy};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::{convert::Infallible, sync::Arc, sync::OnceLock};
use tokio::sync::mpsc;
use tokio::sync::RwLock;
use tower_http::trace::TraceLayer;
use uuid::Uuid;

use crate::{
    backends::{FinishReason, GenerateRequest, InferenceBackend},
    config::{RouterConfig, ServerConfig},
    Error, Result,
};

#[derive(Debug, Clone)]
struct RouterSettings {
    base_url: String,
    model: String,
    tools_path: String,
    strict: bool,
    force: bool,
    disable: bool,
    default_temperature: f64,
}

static ROUTER_SETTINGS: OnceLock<RouterSettings> = OnceLock::new();

fn map_router_settings(router: &RouterConfig) -> RouterSettings {
    let enabled = router.enabled;
    let base_url = router.base_url.trim().to_string();
    let disable = router.disable || !enabled || base_url.is_empty();

    RouterSettings {
        base_url,
        model: if router.model.trim().is_empty() {
            "functiongemma-270m-it".to_string()
        } else {
            router.model.trim().to_string()
        },
        tools_path: router.tools_path.trim().to_string(),
        strict: router.strict,
        force: router.force,
        disable,
        default_temperature: router.default_temperature,
    }
}

fn router_settings() -> &'static RouterSettings {
    ROUTER_SETTINGS.get_or_init(|| map_router_settings(&RouterConfig::default()))
}

/// Shared application state
pub struct AppState {
    backend: Arc<RwLock<Box<dyn InferenceBackend>>>,
    /// Why the backend cannot serve although a model may be loaded; `None` while nothing is known
    /// to be wrong. Set once at startup by [`run_server_probed`].
    not_ready: std::sync::RwLock<Option<NotReadyReason>>,
}

impl AppState {
    /// Wrap a backend in the shared state the routes read from.
    pub fn new(backend: Box<dyn InferenceBackend>) -> Self {
        Self {
            backend: Arc::new(RwLock::new(backend)),
            not_ready: std::sync::RwLock::new(None),
        }
    }

    /// Record why the server cannot serve inference. `/health` then reports `not_ready` with this
    /// reason's code and the inference routes answer 503.
    pub fn mark_not_ready(&self, reason: NotReadyReason) {
        if let Ok(mut slot) = self.not_ready.write() {
            *slot = Some(reason);
        }
    }

    /// The reason recorded by [`AppState::mark_not_ready`], if any.
    pub fn not_ready_reason(&self) -> Option<NotReadyReason> {
        self.not_ready.read().ok().and_then(|slot| *slot)
    }
}

/// Why the server is not ready, as published to callers.
///
/// `/health` is unauthenticated, also on a non-loopback bind, so the public reason is a closed set
/// of stable codes with fixed messages. It never carries text from the backend, whose errors can
/// hold absolute paths and driver diagnostics; the full error goes to the log only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotReadyReason {
    /// No model is loaded.
    ModelNotLoaded,
    /// The model loaded but its post-load test generation returned an error.
    GenerationProbeFailed,
    /// The model loaded but its post-load test generation did not finish in time.
    GenerationProbeTimedOut,
}

impl NotReadyReason {
    /// Stable machine-readable code, the `reason` field of `/health`.
    pub fn code(self) -> &'static str {
        match self {
            Self::ModelNotLoaded => "model_not_loaded",
            Self::GenerationProbeFailed => "generation_probe_failed",
            Self::GenerationProbeTimedOut => "generation_probe_timeout",
        }
    }

    /// Fixed human-readable message for the code.
    pub fn message(self) -> &'static str {
        match self {
            Self::ModelNotLoaded => "No model is loaded.",
            Self::GenerationProbeFailed => {
                "The model loaded but could not complete a test generation. See the server log."
            }
            Self::GenerationProbeTimedOut => {
                "The model loaded but a test generation did not finish in time. See the server log."
            }
        }
    }
}

impl From<&crate::backends::ProbeFailure> for NotReadyReason {
    fn from(failure: &crate::backends::ProbeFailure) -> Self {
        match failure {
            crate::backends::ProbeFailure::Failed(_) => Self::GenerationProbeFailed,
            crate::backends::ProbeFailure::TimedOut(_) => Self::GenerationProbeTimedOut,
        }
    }
}

/// The 503 an inference route returns while [`AppState::not_ready_reason`] is set.
fn not_ready_response(reason: NotReadyReason) -> Response {
    let body = Json(serde_json::json!({
        "error": {
            "message": format!("Model not ready: {}", reason.message()),
            "type": "server_error",
            "code": reason.code(),
        }
    }));
    (StatusCode::SERVICE_UNAVAILABLE, body).into_response()
}

/// Environment variable that supplies (and overrides) the bearer token.
pub const TOKEN_ENV_VAR: &str = "PCAI_INFERENCE_TOKEN";

/// Run the HTTP server
///
/// The bind address must be an IP literal (see [`pcai_http_guard::parse_bind_addr`]). Binding a
/// non-loopback address requires a bearer token, from `server.auth_token` or the
/// `PCAI_INFERENCE_TOKEN` environment variable (the variable wins). The call fails, naming the
/// address, if the configuration is unsafe or the socket cannot be bound; it never falls back to
/// another port.
pub async fn run_server(
    config: ServerConfig,
    router_config: RouterConfig,
    backend: Box<dyn InferenceBackend>,
) -> Result<()> {
    serve(config, router_config, backend, false).await
}

/// Like [`run_server`], but first proves the loaded model can generate.
///
/// One short deterministic request runs through [`crate::backends::probe_or_unload`] before the
/// socket is bound. If it fails, the failure is logged in full, the model is unloaded, and the
/// server still starts so a supervisor can see why: `GET /health` answers 503 with
/// `"status": "not_ready"` and the first line of the error as `"reason"`, and every inference
/// route answers 503. The process does not exit, and the state is never "ready" after a failed
/// probe.
///
/// # Errors
///
/// The same conditions as [`run_server`].
pub async fn run_server_probed(
    config: ServerConfig,
    router_config: RouterConfig,
    backend: Box<dyn InferenceBackend>,
) -> Result<()> {
    serve(config, router_config, backend, true).await
}

async fn serve(
    mut config: ServerConfig,
    router_config: RouterConfig,
    mut backend: Box<dyn InferenceBackend>,
    probe: bool,
) -> Result<()> {
    config.auth_token = pick_token(std::env::var(TOKEN_ENV_VAR).ok(), config.auth_token.take());
    if config.legacy_cors == Some(true) && config.cors_allowed_origins.is_empty() {
        tracing::warn!(
            "server.cors=true no longer enables CORS; list browser origins in server.cors_allowed_origins instead"
        );
    }

    let (addr, _) = security_policy(&config)?;
    tracing::info!("Starting HTTP server on {}", addr);

    let _ = ROUTER_SETTINGS.set(map_router_settings(&router_config));

    let failure = if probe {
        probe_startup(backend.as_mut()).await
    } else {
        None
    };
    let state = Arc::new(AppState::new(backend));
    if let Some(reason) = failure {
        tracing::error!(
            reason = reason.code(),
            "starting not ready: /health reports not_ready and inference returns 503"
        );
        state.mark_not_ready(reason);
    }
    let app = build_router(state, &config)?;

    let listener = bind_listener(addr).await.map_err(|e| Error::Other(e.into()))?;

    tracing::info!(
        "Server listening on {} (bearer auth {})",
        addr,
        if config.auth_token.is_some() { "required" } else { "off" }
    );

    axum::serve(listener, app).await.map_err(|e| Error::Other(e.into()))?;

    Ok(())
}

/// Probe a freshly loaded backend. `Some(reason)` means it cannot generate and has been
/// unloaded; the full error is logged and only a fixed [`NotReadyReason`] is returned.
async fn probe_startup(backend: &mut dyn InferenceBackend) -> Option<NotReadyReason> {
    if !backend.is_loaded() {
        return None;
    }
    match crate::backends::probe_or_unload(backend).await {
        Ok(()) => {
            tracing::info!("generation probe succeeded; the model is ready");
            None
        }
        Err(failure) => Some(NotReadyReason::from(&failure)),
    }
}

/// Parse the bind address and validate the security settings against it.
fn security_policy(config: &ServerConfig) -> Result<(SocketAddr, SecurityPolicy)> {
    let addr = parse_bind_addr(&config.host, config.port).map_err(|e| Error::Config(e.to_string()))?;
    let options = SecurityOptions {
        allowed_hosts: config.allowed_hosts.clone(),
        cors_allowed_origins: config.cors_allowed_origins.clone(),
        auth_token: config.auth_token.clone(),
    };
    let policy = SecurityPolicy::new(addr, &options).map_err(|e| match e {
        SecurityError::TokenRequired { .. } => Error::Config(format!(
            "{e}: set server.auth_token in the config or {TOKEN_ENV_VAR} in the environment"
        )),
        other => Error::Config(other.to_string()),
    })?;
    Ok((addr, policy))
}

/// Build the HTTP router with its middleware stack.
///
/// From the outside in: request tracing, the `Host` allow-list, the `Origin` check, CORS (only
/// when `cors_allowed_origins` is set) and the bearer token (only when one is configured; `GET
/// /health` stays open). `config.auth_token` is used as given; [`run_server`] merges in the
/// environment variable first.
///
/// # Errors
///
/// [`Error::Config`] when the bind address is not an IP literal, or the settings are unsafe for
/// it (a non-loopback bind without a token) or invalid (a bad origin or allowed host).
pub fn build_router(state: Arc<AppState>, config: &ServerConfig) -> Result<Router> {
    let (_, policy) = security_policy(config)?;
    let routes = Router::new()
        .route("/health", get(health_check))
        .route("/v1/models", get(list_models))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state);
    Ok(policy.apply(routes).layer(TraceLayer::new_for_http()))
}

/// Health check endpoint
///
/// Answers 200 with `"status": "ready"` only when a model is loaded and no startup failure was
/// recorded. Otherwise it answers 503 with `"status": "not_ready"`, a stable `"reason"` code and a
/// fixed `"message"`, so clients that only look at the HTTP status (every PowerShell caller does)
/// do not treat a server that cannot generate as healthy. The route is unauthenticated, so it
/// publishes a [`NotReadyReason`] and never text from the backend.
async fn health_check(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let backend = state.backend.read().await;
    let reason = state.not_ready_reason().or_else(|| {
        if backend.is_loaded() {
            None
        } else {
            Some(NotReadyReason::ModelNotLoaded)
        }
    });
    let (code, body) = match reason {
        None => (
            StatusCode::OK,
            serde_json::json!({ "status": "ready", "backend": backend.backend_name() }),
        ),
        Some(reason) => (
            StatusCode::SERVICE_UNAVAILABLE,
            serde_json::json!({
                "status": "not_ready",
                "backend": backend.backend_name(),
                "reason": reason.code(),
                "message": reason.message(),
            }),
        ),
    };
    (code, Json(body))
}

/// OpenAI-compatible models list endpoint
///
/// Answers 503 with the stable reason code once the startup probe has failed, like the inference
/// routes: `Test-PcaiInferenceConnection` and other clients treat a 200 here as a healthy server.
async fn list_models(State(state): State<Arc<AppState>>) -> Response {
    if let Some(reason) = state.not_ready_reason() {
        return not_ready_response(reason);
    }
    let backend = state.backend.read().await;
    let model_id = if backend.is_loaded() {
        backend.backend_name()
    } else {
        "pcai-inference"
    };

    Json(serde_json::json!({
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "owned_by": "pcai"
            }
        ]
    }))
    .into_response()
}

/// OpenAI-compatible completions endpoint
async fn completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CompletionRequest>,
) -> std::result::Result<Response, AppError> {
    if let Some(reason) = state.not_ready_reason() {
        return Ok(not_ready_response(reason));
    }
    let prompt_tokens = estimate_tokens(&req.prompt);
    let stop = req.stop.clone();
    let generate_req = GenerateRequest {
        prompt: req.prompt,
        max_tokens: req.max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        stop: stop.clone().unwrap_or_default(),
    };

    if req.stream.unwrap_or(false) {
        let created = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock is before UNIX_EPOCH")
            .as_secs();
        let id = format!("cmpl-{}", Uuid::new_v4());
        let model = req.model.unwrap_or_else(|| "pcai-inference".to_string());

        let sse = stream_completions(Arc::clone(&state.backend), generate_req, stop, id, model, created).await?;
        return Ok(sse.into_response());
    }

    let backend = state.backend.read().await;

    if !backend.is_loaded() {
        return Err(AppError::ModelNotLoaded);
    }

    let response = backend.generate(generate_req).await?;

    let (text, finish_reason) = apply_stop_sequences(&response.text, &stop, response.finish_reason);

    let completion_response = CompletionResponse {
        id: format!("cmpl-{}", Uuid::new_v4()),
        object: "text_completion".to_string(),
        created: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock is before UNIX_EPOCH")
            .as_secs(),
        model: req.model.unwrap_or_else(|| "pcai-inference".to_string()),
        choices: vec![Choice {
            text,
            index: 0,
            finish_reason: Some(finish_reason_to_string(finish_reason)),
        }],
        usage: Usage {
            prompt_tokens,
            completion_tokens: response.tokens_generated,
            total_tokens: prompt_tokens + response.tokens_generated,
        },
    };

    Ok(Json(completion_response).into_response())
}

/// Chat completions endpoint
async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> std::result::Result<Response, AppError> {
    if should_route_to_functiongemma(&req) {
        match call_functiongemma(&req).await {
            Ok(router_response) => {
                if req.stream.unwrap_or(false) {
                    let sse = stream_functiongemma_response(router_response)?;
                    return Ok(sse.into_response());
                }
                return Ok(Json(router_response).into_response());
            }
            Err(err) => {
                if router_settings().strict {
                    return Err(err);
                }
                tracing::warn!("Router failed, falling back to local inference: {}", err.0);
            }
        }
    }

    if let Some(reason) = state.not_ready_reason() {
        return Ok(not_ready_response(reason));
    }
    let prompt = build_chat_prompt(&req.messages)?;
    let prompt_tokens = estimate_tokens(&prompt);

    let stop = req.stop.clone();
    let generate_req = GenerateRequest {
        prompt,
        max_tokens: req.max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        stop: stop.clone().unwrap_or_default(),
    };

    if req.stream.unwrap_or(false) {
        let created = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock is before UNIX_EPOCH")
            .as_secs();
        let id = format!("chatcmpl-{}", Uuid::new_v4());
        let model = req.model.unwrap_or_else(|| "pcai-inference".to_string());

        let sse = stream_chat_completions(Arc::clone(&state.backend), generate_req, stop, id, model, created).await?;
        return Ok(sse.into_response());
    }

    let backend = state.backend.read().await;

    if !backend.is_loaded() {
        return Err(AppError::ModelNotLoaded);
    }

    let response = backend.generate(generate_req).await?;
    let (content, finish_reason) = apply_stop_sequences(&response.text, &stop, response.finish_reason);

    let completion_response = ChatCompletionResponse {
        id: format!("chatcmpl-{}", Uuid::new_v4()),
        object: "chat.completion".to_string(),
        created: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock is before UNIX_EPOCH")
            .as_secs(),
        model: req.model.unwrap_or_else(|| "pcai-inference".to_string()),
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessageResponse {
                role: "assistant".to_string(),
                content,
            },
            finish_reason: Some(finish_reason_to_string(finish_reason)),
        }],
        usage: Usage {
            prompt_tokens,
            completion_tokens: response.tokens_generated,
            total_tokens: prompt_tokens + response.tokens_generated,
        },
    };

    Ok(Json(completion_response).into_response())
}

// Request/Response types
#[derive(Debug, Deserialize)]
struct CompletionRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stop: Option<Vec<String>>,
    #[serde(default)]
    stream: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stop: Option<Vec<String>>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct CompletionResponse {
    id: String,
    object: String,
    created: u64,
    model: String,
    choices: Vec<Choice>,
    usage: Usage,
}

#[derive(Debug, Serialize)]
struct Choice {
    text: String,
    index: usize,
    finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Debug, Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: String,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: Usage,
}

#[derive(Debug, Serialize)]
struct ChatChoice {
    index: usize,
    message: ChatMessageResponse,
    finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
struct ChatMessageResponse {
    role: String,
    content: String,
}

// Error handling
#[derive(Debug)]
struct AppError(Error);

impl From<Error> for AppError {
    fn from(err: Error) -> Self {
        AppError(err)
    }
}

impl AppError {
    #[expect(
        non_upper_case_globals,
        reason = "constant intentionally uses PascalCase to mirror the error variant name for readable call sites"
    )]
    const ModelNotLoaded: Self = AppError(Error::ModelNotLoaded);
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let (status, message) = match &self.0 {
            Error::ModelNotLoaded => (StatusCode::SERVICE_UNAVAILABLE, "Model not loaded"),
            Error::Backend(msg) => (StatusCode::INTERNAL_SERVER_ERROR, msg.as_str()),
            Error::InvalidInput(msg) => (StatusCode::BAD_REQUEST, msg.as_str()),
            _ => (StatusCode::INTERNAL_SERVER_ERROR, "Internal server error"),
        };

        let body = Json(serde_json::json!({
            "error": {
                "message": message,
                "type": "server_error",
            }
        }));

        (status, body).into_response()
    }
}

fn build_chat_prompt(messages: &[ChatMessage]) -> std::result::Result<String, AppError> {
    if messages.is_empty() {
        return Err(AppError(Error::InvalidInput("messages must not be empty".to_string())));
    }

    let mut prompt = String::new();
    for message in messages {
        let role = message.role.to_lowercase();
        let role_label = match role.as_str() {
            "system" => "System",
            "user" => "User",
            "assistant" => "Assistant",
            "tool" => "Tool",
            _ => "User",
        };

        if !prompt.is_empty() {
            prompt.push('\n');
        }

        prompt.push_str(role_label);
        prompt.push_str(": ");
        prompt.push_str(message.content.trim());
    }

    prompt.push_str("\nAssistant: ");
    Ok(prompt)
}

fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }

    let char_count = text.chars().count();
    let char_tokens = char_count.div_ceil(4);
    let word_tokens = text.split_whitespace().count();
    char_tokens.max(word_tokens).max(1)
}

fn apply_stop_sequences(text: &str, stop: &Option<Vec<String>>, finish_reason: FinishReason) -> (String, FinishReason) {
    let Some(stops) = stop else {
        return (text.to_string(), finish_reason);
    };

    let mut earliest: Option<usize> = None;
    for stop_seq in stops {
        if stop_seq.is_empty() {
            continue;
        }
        if let Some(idx) = text.find(stop_seq) {
            earliest = Some(match earliest {
                Some(prev) => prev.min(idx),
                None => idx,
            });
        }
    }

    match earliest {
        Some(idx) => (text[..idx].to_string(), FinishReason::Stop),
        None => (text.to_string(), finish_reason),
    }
}

fn finish_reason_to_string(reason: FinishReason) -> String {
    match reason {
        FinishReason::Stop => "stop".to_string(),
        FinishReason::Length => "length".to_string(),
        FinishReason::Error => "error".to_string(),
    }
}

async fn stream_completions(
    backend: Arc<RwLock<Box<dyn InferenceBackend>>>,
    request: GenerateRequest,
    stop: Option<Vec<String>>,
    id: String,
    model: String,
    created: u64,
) -> std::result::Result<Sse<impl futures::Stream<Item = std::result::Result<Event, Infallible>>>, AppError> {
    let (tx, rx) = mpsc::unbounded_channel::<StreamItem>();
    let tx_tokens = tx.clone();

    tokio::spawn(async move {
        let backend_guard = backend.read().await;
        if !backend_guard.is_loaded() {
            let _ = tx.send(StreamItem::Error("Model not loaded".to_string()));
            let _ = tx.send(StreamItem::Done);
            return;
        }

        let mut tracker = StopTracker::new(stop.clone(), 64);
        let mut callback = |token: String| {
            for chunk in tracker.push(&token) {
                let _ = tx_tokens.send(StreamItem::Token(chunk));
            }
        };

        let result = backend_guard.generate_streaming(request, &mut callback).await;
        match result {
            Ok(response) => {
                let finish_reason = if tracker.stop_hit() {
                    FinishReason::Stop
                } else {
                    response.finish_reason
                };
                let _ = tx.send(StreamItem::Final(finish_reason));
            }
            Err(err) => {
                let _ = tx.send(StreamItem::Error(err.to_string()));
            }
        }

        let _ = tx.send(StreamItem::Done);
    });

    let id = Arc::new(id);
    let model = Arc::new(model);

    let stream = stream::unfold(rx, move |mut rx| {
        let id = Arc::clone(&id);
        let model = Arc::clone(&model);
        async move {
            match rx.recv().await {
                Some(item) => {
                    let data = match item {
                        StreamItem::Token(token) => serde_json::json!({
                            "id": id.as_str(),
                            "object": "text_completion.chunk",
                            "created": created,
                            "model": model.as_str(),
                            "choices": [
                                {
                                    "index": 0,
                                    "text": token,
                                    "finish_reason": null
                                }
                            ]
                        })
                        .to_string(),
                        StreamItem::Final(reason) => serde_json::json!({
                            "id": id.as_str(),
                            "object": "text_completion.chunk",
                            "created": created,
                            "model": model.as_str(),
                            "choices": [
                                {
                                    "index": 0,
                                    "text": "",
                                    "finish_reason": finish_reason_to_string(reason)
                                }
                            ]
                        })
                        .to_string(),
                        StreamItem::Error(msg) => serde_json::json!({
                            "error": {
                                "message": msg,
                                "type": "server_error"
                            }
                        })
                        .to_string(),
                        StreamItem::Done => "[DONE]".to_string(),
                    };
                    Some((Ok(Event::default().data(data)), rx))
                }
                None => None,
            }
        }
    });

    Ok(Sse::new(stream))
}

async fn stream_chat_completions(
    backend: Arc<RwLock<Box<dyn InferenceBackend>>>,
    request: GenerateRequest,
    stop: Option<Vec<String>>,
    id: String,
    model: String,
    created: u64,
) -> std::result::Result<Sse<impl futures::Stream<Item = std::result::Result<Event, Infallible>>>, AppError> {
    let (tx, rx) = mpsc::unbounded_channel::<StreamItem>();
    let tx_tokens = tx.clone();

    tokio::spawn(async move {
        let backend_guard = backend.read().await;
        if !backend_guard.is_loaded() {
            let _ = tx.send(StreamItem::Error("Model not loaded".to_string()));
            let _ = tx.send(StreamItem::Done);
            return;
        }

        let mut tracker = StopTracker::new(stop.clone(), 64);
        let mut callback = |token: String| {
            for chunk in tracker.push(&token) {
                let _ = tx_tokens.send(StreamItem::Token(chunk));
            }
        };

        let result = backend_guard.generate_streaming(request, &mut callback).await;
        match result {
            Ok(response) => {
                let finish_reason = if tracker.stop_hit() {
                    FinishReason::Stop
                } else {
                    response.finish_reason
                };
                let _ = tx.send(StreamItem::Final(finish_reason));
            }
            Err(err) => {
                let _ = tx.send(StreamItem::Error(err.to_string()));
            }
        }

        let _ = tx.send(StreamItem::Done);
    });

    let id = Arc::new(id);
    let model = Arc::new(model);

    let stream = stream::unfold(rx, move |mut rx| {
        let id = Arc::clone(&id);
        let model = Arc::clone(&model);
        async move {
            match rx.recv().await {
                Some(item) => {
                    let data = match item {
                        StreamItem::Token(token) => serde_json::json!({
                            "id": id.as_str(),
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model.as_str(),
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": { "content": token },
                                    "finish_reason": null
                                }
                            ]
                        })
                        .to_string(),
                        StreamItem::Final(reason) => serde_json::json!({
                            "id": id.as_str(),
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model.as_str(),
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": finish_reason_to_string(reason)
                                }
                            ]
                        })
                        .to_string(),
                        StreamItem::Error(msg) => serde_json::json!({
                            "error": {
                                "message": msg,
                                "type": "server_error"
                            }
                        })
                        .to_string(),
                        StreamItem::Done => "[DONE]".to_string(),
                    };
                    Some((Ok(Event::default().data(data)), rx))
                }
                None => None,
            }
        }
    });

    Ok(Sse::new(stream))
}

fn stream_functiongemma_response(
    response: serde_json::Value,
) -> std::result::Result<Sse<impl futures::Stream<Item = std::result::Result<Event, Infallible>>>, AppError> {
    let mut events: Vec<std::result::Result<Event, Infallible>> = Vec::new();

    if response.get("error").is_some() {
        events.push(Ok(Event::default().data(response.to_string())));
        events.push(Ok(Event::default().data("[DONE]")));
        return Ok(Sse::new(stream::iter(events)));
    }

    let id = response
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or("chatcmpl-functiongemma");
    let created = response.get("created").and_then(|v| v.as_u64()).unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock is before UNIX_EPOCH")
            .as_secs()
    });
    let model = response
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("functiongemma-270m-it");

    let choice = response
        .get("choices")
        .and_then(|v| v.as_array())
        .and_then(|v| v.first())
        .ok_or_else(|| AppError(Error::Backend("Router response missing choices".to_string())))?;

    let finish_reason = choice.get("finish_reason").and_then(|v| v.as_str()).unwrap_or_else(|| {
        if choice.get("message").and_then(|m| m.get("tool_calls")).is_some() {
            "tool_calls"
        } else {
            "stop"
        }
    });

    let message = choice
        .get("message")
        .ok_or_else(|| AppError(Error::Backend("Router response missing message".to_string())))?;

    // initial role delta
    let role_payload = serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": { "role": "assistant" },
                "finish_reason": null
            }
        ]
    });
    events.push(Ok(Event::default().data(role_payload.to_string())));

    if let Some(content) = message.get("content").and_then(|v| v.as_str()) {
        for chunk in chunk_text(content, 64) {
            let payload = serde_json::json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": { "content": chunk },
                        "finish_reason": null
                    }
                ]
            });
            events.push(Ok(Event::default().data(payload.to_string())));
        }
    }

    if let Some(tool_calls) = message.get("tool_calls").and_then(|v| v.as_array()) {
        for (index, tool_call) in tool_calls.iter().enumerate() {
            let id_value = tool_call.get("id").and_then(|v| v.as_str()).unwrap_or("call_0");
            let func = tool_call.get("function").cloned().unwrap_or_else(|| {
                serde_json::json!({
                    "name": "unknown",
                    "arguments": "{}"
                })
            });

            let payload = serde_json::json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": index,
                                    "id": id_value,
                                    "type": "function",
                                    "function": func
                                }
                            ]
                        },
                        "finish_reason": null
                    }
                ]
            });
            events.push(Ok(Event::default().data(payload.to_string())));
        }
    }

    let final_payload = serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason
            }
        ]
    });
    events.push(Ok(Event::default().data(final_payload.to_string())));
    events.push(Ok(Event::default().data("[DONE]")));

    Ok(Sse::new(stream::iter(events)))
}

fn should_route_to_functiongemma(req: &ChatCompletionRequest) -> bool {
    should_route_with(router_settings(), req)
}

/// Routing decision against an explicit settings value.
///
/// Split out from [`should_route_to_functiongemma`] so it can be tested: the
/// public entry point reads a process-global `OnceLock`, whose value is fixed
/// by whichever test touches it first, which would make these assertions
/// order-dependent.
fn should_route_with(settings: &RouterSettings, req: &ChatCompletionRequest) -> bool {
    if settings.disable {
        return false;
    }

    if settings.force {
        return true;
    }

    if let Some(tools) = &req.tools {
        if !tools.is_empty() {
            return true;
        }
    }

    let mut content = String::new();
    for message in &req.messages {
        content.push_str(&message.content);
        content.push('\n');
    }

    let content = content.to_lowercase();
    let keywords = [
        "diagnose",
        "diagnostic",
        "report",
        "usb",
        "disk",
        "drive",
        "wsl",
        "docker",
        "network",
        "latency",
        "performance",
        "gpu",
        "driver",
        "event log",
        "error",
        "smart",
    ];

    keywords.iter().any(|k| content.contains(k))
}

async fn call_functiongemma(req: &ChatCompletionRequest) -> std::result::Result<serde_json::Value, AppError> {
    let settings = router_settings();
    let base_url = settings.base_url.clone();
    let model = settings.model.clone();

    let tools = match &req.tools {
        Some(tools) => Some(tools.clone()),
        None => load_default_tools(),
    };

    let payload = serde_json::json!({
        "model": model,
        "messages": req.messages.iter().map(|m| serde_json::json!({
            "role": m.role,
            "content": m.content
        })).collect::<Vec<_>>(),
        "tools": tools,
        "tool_choice": req.tool_choice.clone().unwrap_or(serde_json::Value::String("auto".to_string())),
        "temperature": req.temperature.unwrap_or(settings.default_temperature as f32),
    });

    let client = reqwest::Client::new();
    let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
    let response = client
        .post(url)
        .json(&payload)
        .send()
        .await
        .map_err(|e| AppError(Error::Backend(format!("Router request failed: {}", e))))?;

    let status = response.status();
    let value = response
        .json::<serde_json::Value>()
        .await
        .map_err(|e| AppError(Error::Backend(format!("Router response invalid: {}", e))))?;

    if !status.is_success() {
        return Err(AppError(Error::Backend(format!(
            "Router returned {}: {}",
            status, value
        ))));
    }

    Ok(value)
}

fn load_default_tools() -> Option<Vec<serde_json::Value>> {
    load_tools_from(&router_settings().tools_path)
}

/// Read a tool schema from an explicit path.
///
/// Split out from [`load_default_tools`] for the same reason as
/// [`should_route_with`]: the caller's path comes from a process-global
/// `OnceLock`, so a test cannot point it at a fixture.
fn load_tools_from(path: &str) -> Option<Vec<serde_json::Value>> {
    let content = std::fs::read_to_string(path).ok()?;
    let doc: serde_json::Value = serde_json::from_str(&content).ok()?;
    doc.get("tools")
        .and_then(|tools| tools.as_array())
        .map(|arr| arr.to_vec())
}

#[derive(Debug)]
struct StopTracker {
    stops: Vec<String>,
    buffer: String,
    emitted_len: usize,
    stopped: bool,
    chunk_size: usize,
}

impl StopTracker {
    fn new(stops: Option<Vec<String>>, chunk_size: usize) -> Self {
        Self {
            stops: stops.unwrap_or_default(),
            buffer: String::new(),
            emitted_len: 0,
            stopped: false,
            chunk_size: chunk_size.max(1),
        }
    }

    fn stop_hit(&self) -> bool {
        self.stopped
    }

    fn push(&mut self, token: &str) -> Vec<String> {
        if self.stopped {
            return vec![];
        }

        self.buffer.push_str(token);

        if self.stops.is_empty() {
            let new_text = &self.buffer[self.emitted_len..];
            self.emitted_len = self.buffer.len();
            return chunk_text(new_text, self.chunk_size);
        }

        let mut earliest: Option<usize> = None;
        for stop in &self.stops {
            if stop.is_empty() {
                continue;
            }
            if let Some(idx) = self.buffer.find(stop) {
                earliest = Some(match earliest {
                    Some(prev) => prev.min(idx),
                    None => idx,
                });
            }
        }

        match earliest {
            Some(idx) => {
                let allowed = &self.buffer[..idx];
                let new_text = if self.emitted_len < allowed.len() {
                    &allowed[self.emitted_len..]
                } else {
                    ""
                };
                self.emitted_len = allowed.len();
                self.stopped = true;
                chunk_text(new_text, self.chunk_size)
            }
            None => {
                let new_text = &self.buffer[self.emitted_len..];
                self.emitted_len = self.buffer.len();
                chunk_text(new_text, self.chunk_size)
            }
        }
    }
}

#[derive(Debug)]
enum StreamItem {
    Token(String),
    Final(FinishReason),
    Error(String),
    Done,
}
fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    if text.is_empty() {
        return vec![];
    }

    let mut chunks = Vec::new();
    let mut current = String::new();

    for ch in text.chars() {
        current.push(ch);
        if current.len() >= max_chars {
            chunks.push(current);
            current = String::new();
        }
    }

    if !current.is_empty() {
        chunks.push(current);
    }

    chunks
}

#[cfg(test)]
mod tests {
    mod hardening;

    use super::*;
    use crate::backends::GenerateResponse;

    #[test]
    fn test_build_chat_prompt() {
        let messages = vec![
            ChatMessage {
                role: "system".to_string(),
                content: "You are helpful.".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "Hello".to_string(),
            },
        ];

        let prompt =
            build_chat_prompt(&messages).expect("test: build_chat_prompt must succeed for valid system+user messages");
        assert!(prompt.contains("System: You are helpful."));
        assert!(prompt.contains("User: Hello"));
        assert!(prompt.ends_with("Assistant: "));
    }

    #[test]
    fn test_estimate_tokens() {
        assert_eq!(estimate_tokens(""), 0);
        assert!(estimate_tokens("hello") >= 1);
        assert!(estimate_tokens("hello world") >= 2);
    }

    #[test]
    fn test_apply_stop_sequences() {
        let input = "Hello world STOP and more";
        let stops = Some(vec!["STOP".to_string()]);
        let (text, reason) = apply_stop_sequences(input, &stops, FinishReason::Length);
        assert_eq!(text.trim_end(), "Hello world");
        assert!(matches!(reason, FinishReason::Stop));
    }

    // === build_chat_prompt edge cases ===

    #[test]
    fn test_build_chat_prompt_empty_messages() {
        let messages: Vec<ChatMessage> = vec![];
        let result = build_chat_prompt(&messages);
        assert!(result.is_err());
    }

    #[test]
    fn test_build_chat_prompt_unknown_role() {
        let messages = vec![ChatMessage {
            role: "custom_role".to_string(),
            content: "Hi".to_string(),
        }];
        let prompt = build_chat_prompt(&messages)
            .expect("test: build_chat_prompt must succeed for a message with an unknown role");
        // Unknown role should map to "User"
        assert!(prompt.contains("User: Hi"));
        assert!(prompt.ends_with("Assistant: "));
    }

    #[test]
    fn test_build_chat_prompt_tool_role() {
        let messages = vec![ChatMessage {
            role: "tool".to_string(),
            content: "result data".to_string(),
        }];
        let prompt =
            build_chat_prompt(&messages).expect("test: build_chat_prompt must succeed for a message with role=tool");
        assert!(prompt.contains("Tool: result data"));
    }

    #[test]
    fn test_build_chat_prompt_single_user() {
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "What is 2+2?".to_string(),
        }];
        let prompt =
            build_chat_prompt(&messages).expect("test: build_chat_prompt must succeed for a single user message");
        assert_eq!(prompt, "User: What is 2+2?\nAssistant: ");
    }

    // === estimate_tokens edge cases ===

    #[test]
    fn test_estimate_tokens_long_text() {
        let short_tokens = estimate_tokens("hello");
        let long_tokens = estimate_tokens("hello world this is a much longer sentence with many words");
        assert!(long_tokens > short_tokens);
    }

    #[test]
    fn test_estimate_tokens_single_char() {
        let tokens = estimate_tokens("x");
        assert!(tokens >= 1);
    }

    // === apply_stop_sequences edge cases ===

    #[test]
    fn test_apply_stop_no_stops() {
        let (text, reason) = apply_stop_sequences("hello world", &None, FinishReason::Length);
        assert_eq!(text, "hello world");
        assert!(matches!(reason, FinishReason::Length));
    }

    #[test]
    fn test_apply_stop_empty_stop_list() {
        let stops = Some(vec![]);
        let (text, reason) = apply_stop_sequences("hello world", &stops, FinishReason::Length);
        assert_eq!(text, "hello world");
        assert!(matches!(reason, FinishReason::Length));
    }

    #[test]
    fn test_apply_stop_multiple_picks_earliest() {
        let stops = Some(vec!["LATE".to_string(), "EARLY".to_string()]);
        let input = "text EARLY then LATE end";
        let (text, reason) = apply_stop_sequences(input, &stops, FinishReason::Length);
        assert_eq!(text, "text ");
        assert!(matches!(reason, FinishReason::Stop));
    }

    #[test]
    fn test_apply_stop_at_beginning() {
        let stops = Some(vec!["STOP".to_string()]);
        let (text, reason) = apply_stop_sequences("STOP rest of text", &stops, FinishReason::Length);
        assert_eq!(text, "");
        assert!(matches!(reason, FinishReason::Stop));
    }

    // === chunk_text tests ===

    #[test]
    fn test_chunk_text_empty() {
        let chunks = chunk_text("", 10);
        assert!(chunks.is_empty());
    }

    #[test]
    fn test_chunk_text_exact_fit() {
        let chunks = chunk_text("abcde", 5);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0], "abcde");
    }

    #[test]
    fn test_chunk_text_splits() {
        let chunks = chunk_text("abcdefghij", 3);
        assert_eq!(chunks.len(), 4); // "abc", "def", "ghi", "j"
        assert_eq!(chunks[0], "abc");
        assert_eq!(chunks[1], "def");
        assert_eq!(chunks[2], "ghi");
        assert_eq!(chunks[3], "j");
    }

    #[test]
    fn test_chunk_text_remainder() {
        let chunks = chunk_text("abcdefg", 4);
        assert_eq!(chunks.len(), 2); // "abcd", "efg"
        assert_eq!(chunks[0], "abcd");
        assert_eq!(chunks[1], "efg");
    }

    // === StopTracker tests ===

    #[test]
    fn test_stop_tracker_no_stops() {
        let mut tracker = StopTracker::new(None, 64);
        let result = tracker.push("hello ");
        assert_eq!(result, vec!["hello "]);
        let result2 = tracker.push("world");
        assert_eq!(result2, vec!["world"]);
        assert!(!tracker.stop_hit());
    }

    #[test]
    fn test_stop_tracker_detects_stop() {
        let mut tracker = StopTracker::new(Some(vec!["STOP".to_string()]), 64);
        let result = tracker.push("hello STOP world");
        assert_eq!(result, vec!["hello "]);
        assert!(tracker.stop_hit());
    }

    #[test]
    fn test_stop_tracker_stop_across_tokens() {
        // StopTracker emits text eagerly - when "hello ST" arrives, the tracker
        // doesn't know "STOP" is coming, so it emits "hello ST". When "OP world"
        // arrives, the buffer becomes "hello STOP world" and the stop is found at
        // index 6. Since 8 chars were already emitted (past the stop point),
        // no new text is emitted on the second push.
        let mut tracker = StopTracker::new(Some(vec!["STOP".to_string()]), 64);
        let r1 = tracker.push("hello ST");
        assert!(!tracker.stop_hit());
        assert_eq!(r1, vec!["hello ST"]);
        let r2 = tracker.push("OP world");
        assert!(tracker.stop_hit());
        // No new text emitted after stop detected
        assert!(r2.is_empty());
    }

    #[test]
    fn test_stop_tracker_already_stopped() {
        let mut tracker = StopTracker::new(Some(vec!["X".to_string()]), 64);
        let _ = tracker.push("aXb");
        assert!(tracker.stop_hit());
        let result = tracker.push("more text");
        assert!(result.is_empty());
    }
    // ---------------------------------------------------------------
    // Test doubles and helpers
    // ---------------------------------------------------------------

    /// Minimal in-memory backend so the HTTP handlers can be exercised
    /// without a model file, a GPU, or a network listener.
    #[derive(Debug, Clone)]
    struct StubBackend {
        loaded: bool,
        text: String,
        tokens: usize,
        finish: FinishReason,
        fail_with: Option<String>,
    }

    impl StubBackend {
        fn loaded(text: &str) -> Self {
            Self {
                loaded: true,
                text: text.to_string(),
                tokens: 7,
                finish: FinishReason::Stop,
                fail_with: None,
            }
        }

        fn unloaded() -> Self {
            Self {
                loaded: false,
                text: String::new(),
                tokens: 0,
                finish: FinishReason::Stop,
                fail_with: None,
            }
        }

        fn failing(message: &str) -> Self {
            Self {
                loaded: true,
                text: String::new(),
                tokens: 0,
                finish: FinishReason::Error,
                fail_with: Some(message.to_string()),
            }
        }
    }

    #[async_trait::async_trait]
    impl InferenceBackend for StubBackend {
        async fn load_model(&mut self, _model_path: &str) -> Result<()> {
            self.loaded = true;
            Ok(())
        }

        async fn generate(&self, _request: GenerateRequest) -> Result<GenerateResponse> {
            if let Some(message) = &self.fail_with {
                return Err(Error::Backend(message.clone()));
            }
            Ok(GenerateResponse {
                text: self.text.clone(),
                tokens_generated: self.tokens,
                finish_reason: self.finish,
            })
        }

        async fn unload_model(&mut self) -> Result<()> {
            self.loaded = false;
            Ok(())
        }

        fn is_loaded(&self) -> bool {
            self.loaded
        }

        fn backend_name(&self) -> &'static str {
            "stub"
        }
    }

    fn state_with(backend: StubBackend) -> Arc<AppState> {
        Arc::new(AppState::new(Box::new(backend)))
    }

    async fn body_string(response: Response) -> String {
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("test: response body must be readable");
        String::from_utf8(bytes.to_vec()).expect("test: response body must be valid UTF-8")
    }

    fn completion_req(value: serde_json::Value) -> CompletionRequest {
        serde_json::from_value(value).expect("test: CompletionRequest fixture must deserialize")
    }

    fn chat_req(value: serde_json::Value) -> ChatCompletionRequest {
        serde_json::from_value(value).expect("test: ChatCompletionRequest fixture must deserialize")
    }

    fn router_settings_fixture() -> RouterSettings {
        RouterSettings {
            base_url: "http://router.invalid".to_string(),
            model: "functiongemma-270m-it".to_string(),
            tools_path: String::new(),
            strict: false,
            force: false,
            disable: false,
            default_temperature: 0.2,
        }
    }

    // ---------------------------------------------------------------
    // health_check / list_models
    // ---------------------------------------------------------------

    #[tokio::test]
    async fn test_health_check_reports_ready_when_loaded() {
        let response = health_check(State(state_with(StubBackend::loaded("hi"))))
            .await
            .into_response();
        assert_eq!(response.status(), StatusCode::OK);
        let body = body_string(response).await;
        assert!(body.contains("\"status\":\"ready\""), "body was {body}");
        assert!(body.contains("\"backend\":\"stub\""), "body was {body}");
    }

    #[tokio::test]
    async fn test_health_check_reports_not_ready_when_unloaded() {
        let response = health_check(State(state_with(StubBackend::unloaded())))
            .await
            .into_response();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = body_string(response).await;
        assert!(body.contains("\"status\":\"not_ready\""), "body was {body}");
        assert!(body.contains("\"reason\":\"model_not_loaded\""), "body was {body}");
    }

    // Error text a real backend can produce: absolute paths on both platforms on the FIRST line,
    // which is the part a first-line truncation would have published.
    const LEAKY_PROBE_ERROR: &str = "failed to read C:\\Users\\secret\\model.gguf and /home/x/secret/cache: device mismatch in rms-norm\n   0: backtrace frame";

    fn assert_no_leak(body: &str) {
        for fragment in ["secret", "model.gguf", "C:\\", "/home/", "rms-norm", "backtrace"] {
            assert!(!body.contains(fragment), "{fragment:?} leaked into: {body}");
        }
    }

    // Protects the unauthenticated boundary: after a failed probe /health publishes a stable code
    // and a fixed message, never text from the backend error. Detects the raw error (or its first
    // line, or any path inside it) reaching /health, and /health answering 200 or "ready".
    #[tokio::test]
    async fn test_health_check_publishes_a_fixed_code_not_the_probe_error() {
        let mut backend = StubBackend::failing(LEAKY_PROBE_ERROR);
        let reason = probe_startup(&mut backend)
            .await
            .expect("test: a failing backend must not be ready");
        let state = state_with(backend);
        state.mark_not_ready(reason);

        let response = health_check(State(state)).await.into_response();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = body_string(response).await;
        assert!(body.contains("\"status\":\"not_ready\""), "body was {body}");
        assert!(
            body.contains("\"reason\":\"generation_probe_failed\""),
            "body was {body}"
        );
        assert_no_leak(&body);
    }

    // Protects inference routes from serving after a failed probe (they used to answer 500 on
    // every request while /health said ready) and from echoing the probe error to a caller.
    // Detects a missing gate on either route and a raw error in either 503 body.
    #[tokio::test]
    async fn test_inference_routes_return_503_with_a_fixed_code_when_not_ready() {
        let mut backend = StubBackend::failing(LEAKY_PROBE_ERROR);
        let reason = probe_startup(&mut backend)
            .await
            .expect("test: a failing backend must not be ready");
        let state = state_with(backend);
        state.mark_not_ready(reason);

        let completion = completions(
            State(Arc::clone(&state)),
            Json(completion_req(serde_json::json!({"prompt": "p"}))),
        )
        .await
        .expect("test: a not-ready response is not an AppError");
        assert_eq!(completion.status(), StatusCode::SERVICE_UNAVAILABLE);
        let completion_body = body_string(completion).await;
        assert!(completion_body.contains("generation_probe_failed"), "{completion_body}");
        assert_no_leak(&completion_body);

        let chat = chat_completions(
            State(state),
            Json(chat_req(
                serde_json::json!({"messages": [{"role": "user", "content": "hi"}]}),
            )),
        )
        .await
        .expect("test: a not-ready response is not an AppError");
        assert_eq!(chat.status(), StatusCode::SERVICE_UNAVAILABLE);
        let chat_body = body_string(chat).await;
        assert!(chat_body.contains("generation_probe_failed"), "{chat_body}");
        assert_no_leak(&chat_body);
    }

    // Protects the first-party client check: /v1/models answered 200 with a placeholder model
    // after a failed probe, which Test-PcaiInferenceConnection reads as healthy. Detects a missing
    // gate, a 200, and any raw probe error or path in the body.
    #[tokio::test]
    async fn test_list_models_returns_503_with_a_fixed_code_after_a_failed_probe() {
        let mut backend = StubBackend::failing(LEAKY_PROBE_ERROR);
        let reason = probe_startup(&mut backend)
            .await
            .expect("test: a failing backend must not be ready");
        let state = state_with(backend);
        state.mark_not_ready(reason);

        let response = list_models(State(state)).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = body_string(response).await;
        assert!(body.contains("generation_probe_failed"), "{body}");
        assert_no_leak(&body);
    }

    // Protects the code table: each reason keeps its documented code, and a timed-out probe maps
    // to its own code rather than the generic failure.
    #[test]
    fn test_not_ready_reason_codes_are_stable() {
        use crate::backends::ProbeFailure;
        assert_eq!(NotReadyReason::ModelNotLoaded.code(), "model_not_loaded");
        assert_eq!(NotReadyReason::GenerationProbeFailed.code(), "generation_probe_failed");
        assert_eq!(
            NotReadyReason::GenerationProbeTimedOut.code(),
            "generation_probe_timeout"
        );
        let timed_out = ProbeFailure::TimedOut(std::time::Duration::from_secs(1));
        assert_eq!(
            NotReadyReason::from(&timed_out),
            NotReadyReason::GenerationProbeTimedOut
        );
        let failed = ProbeFailure::Failed(Error::Backend("x".to_string()));
        assert_eq!(NotReadyReason::from(&failed), NotReadyReason::GenerationProbeFailed);
    }

    // Protects the startup probe wiring: a backend whose first generation fails ends up unloaded
    // with a fixed reason, and a healthy one is left alone. Detects probing the wrong state.
    #[tokio::test]
    async fn test_probe_startup_reports_failure_and_unloads() {
        let mut failing = StubBackend::failing("device mismatch in rms-norm\nstack frame 0");
        let reason = probe_startup(&mut failing)
            .await
            .expect("test: a failing backend must not be ready");
        assert_eq!(reason, NotReadyReason::GenerationProbeFailed);
        assert!(!failing.is_loaded(), "a failed probe must unload the model");

        let mut healthy = StubBackend::loaded("ok");
        assert!(probe_startup(&mut healthy).await.is_none());
        assert!(healthy.is_loaded());

        let mut unloaded = StubBackend::unloaded();
        assert!(
            probe_startup(&mut unloaded).await.is_none(),
            "nothing to probe is not a probe failure"
        );
    }

    #[tokio::test]
    async fn test_list_models_uses_backend_name_when_loaded() {
        let response = list_models(State(state_with(StubBackend::loaded("hi"))))
            .await
            .into_response();
        assert_eq!(response.status(), StatusCode::OK);
        let body = body_string(response).await;
        assert!(body.contains("\"id\":\"stub\""), "body was {body}");
        assert!(body.contains("\"object\":\"list\""), "body was {body}");
    }

    #[tokio::test]
    async fn test_list_models_falls_back_when_unloaded() {
        let response = list_models(State(state_with(StubBackend::unloaded())))
            .await
            .into_response();
        let body = body_string(response).await;
        assert!(body.contains("\"id\":\"pcai-inference\""), "body was {body}");
    }

    // ---------------------------------------------------------------
    // completions
    // ---------------------------------------------------------------

    #[tokio::test]
    async fn test_completions_returns_generated_text_and_usage() {
        let state = state_with(StubBackend::loaded("a generated answer"));
        let req = completion_req(serde_json::json!({"prompt": "hello world", "model": "m1"}));
        let response = match completions(State(state), Json(req)).await {
            Ok(response) => response,
            Err(err) => panic!("test: completions must succeed, got {err:?}"),
        };
        assert_eq!(response.status(), StatusCode::OK);
        let body = body_string(response).await;
        assert!(body.contains("a generated answer"), "body was {body}");
        assert!(body.contains("\"object\":\"text_completion\""), "body was {body}");
        assert!(body.contains("\"model\":\"m1\""), "body was {body}");
        assert!(body.contains("\"completion_tokens\":7"), "body was {body}");
    }

    #[tokio::test]
    async fn test_completions_defaults_model_when_absent() {
        let state = state_with(StubBackend::loaded("x"));
        let req = completion_req(serde_json::json!({"prompt": "hello"}));
        let response = match completions(State(state), Json(req)).await {
            Ok(response) => response,
            Err(err) => panic!("test: completions must succeed, got {err:?}"),
        };
        let body = body_string(response).await;
        assert!(body.contains("\"model\":\"pcai-inference\""), "body was {body}");
    }

    #[tokio::test]
    async fn test_completions_applies_stop_sequence() {
        let state = state_with(StubBackend::loaded("keep this STOP drop this"));
        let req = completion_req(serde_json::json!({"prompt": "p", "stop": ["STOP"]}));
        let response = match completions(State(state), Json(req)).await {
            Ok(response) => response,
            Err(err) => panic!("test: completions must succeed, got {err:?}"),
        };
        let body = body_string(response).await;
        assert!(body.contains("keep this "), "body was {body}");
        assert!(!body.contains("drop this"), "stop sequence not applied: {body}");
    }

    #[tokio::test]
    async fn test_completions_unloaded_backend_is_503() {
        let state = state_with(StubBackend::unloaded());
        let req = completion_req(serde_json::json!({"prompt": "p"}));
        let response = match completions(State(state), Json(req)).await {
            Ok(_) => panic!("test: completions must fail when no model is loaded"),
            Err(err) => err.into_response(),
        };
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = body_string(response).await;
        assert!(body.contains("Model not loaded"), "body was {body}");
    }

    #[tokio::test]
    async fn test_completions_backend_error_is_500() {
        let state = state_with(StubBackend::failing("gpu exploded"));
        let req = completion_req(serde_json::json!({"prompt": "p"}));
        let response = match completions(State(state), Json(req)).await {
            Ok(_) => panic!("test: completions must propagate a backend error"),
            Err(err) => err.into_response(),
        };
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = body_string(response).await;
        assert!(body.contains("gpu exploded"), "body was {body}");
    }

    #[tokio::test]
    async fn test_completions_streaming_emits_sse_chunks_and_done() {
        let state = state_with(StubBackend::loaded("streamed text"));
        let req = completion_req(serde_json::json!({"prompt": "p", "stream": true}));
        let response = match completions(State(state), Json(req)).await {
            Ok(response) => response,
            Err(err) => panic!("test: streaming completions must succeed, got {err:?}"),
        };
        let body = tokio::time::timeout(std::time::Duration::from_secs(10), body_string(response))
            .await
            .expect("test: SSE stream must terminate");
        assert!(body.contains("streamed text"), "body was {body}");
        assert!(body.contains("text_completion.chunk"), "body was {body}");
        assert!(body.contains("[DONE]"), "stream must end with [DONE]: {body}");
    }

    #[tokio::test]
    async fn test_completions_streaming_reports_unloaded_model() {
        let state = state_with(StubBackend::unloaded());
        let req = completion_req(serde_json::json!({"prompt": "p", "stream": true}));
        let response = match completions(State(state), Json(req)).await {
            Ok(response) => response,
            Err(err) => panic!("test: streaming completions must return a stream, got {err:?}"),
        };
        let body = tokio::time::timeout(std::time::Duration::from_secs(10), body_string(response))
            .await
            .expect("test: SSE stream must terminate");
        assert!(body.contains("Model not loaded"), "body was {body}");
        assert!(body.contains("[DONE]"), "body was {body}");
    }

    // ---------------------------------------------------------------
    // chat_completions
    // ---------------------------------------------------------------

    #[tokio::test]
    async fn test_chat_completions_returns_assistant_message() {
        let state = state_with(StubBackend::loaded("assistant reply"));
        let req = chat_req(serde_json::json!({
            "model": "chat-1",
            "messages": [{"role": "user", "content": "hello"}]
        }));
        let response = match chat_completions(State(state), Json(req)).await {
            Ok(response) => response,
            Err(err) => panic!("test: chat_completions must succeed, got {err:?}"),
        };
        assert_eq!(response.status(), StatusCode::OK);
        let body = body_string(response).await;
        assert!(body.contains("assistant reply"), "body was {body}");
        assert!(body.contains("\"object\":\"chat.completion\""), "body was {body}");
        assert!(body.contains("\"role\":\"assistant\""), "body was {body}");
    }

    #[tokio::test]
    async fn test_chat_completions_empty_messages_is_400() {
        let state = state_with(StubBackend::loaded("x"));
        let req = chat_req(serde_json::json!({"messages": []}));
        let response = match chat_completions(State(state), Json(req)).await {
            Ok(_) => panic!("test: chat_completions must reject an empty message list"),
            Err(err) => err.into_response(),
        };
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = body_string(response).await;
        assert!(body.contains("messages must not be empty"), "body was {body}");
    }

    #[tokio::test]
    async fn test_chat_completions_unloaded_backend_is_503() {
        let state = state_with(StubBackend::unloaded());
        let req = chat_req(serde_json::json!({"messages": [{"role": "user", "content": "hi"}]}));
        let response = match chat_completions(State(state), Json(req)).await {
            Ok(_) => panic!("test: chat_completions must fail when no model is loaded"),
            Err(err) => err.into_response(),
        };
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn test_chat_completions_streaming_emits_done() {
        let state = state_with(StubBackend::loaded("chat stream"));
        let req = chat_req(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        }));
        let response = match chat_completions(State(state), Json(req)).await {
            Ok(response) => response,
            Err(err) => panic!("test: streaming chat must succeed, got {err:?}"),
        };
        let body = tokio::time::timeout(std::time::Duration::from_secs(10), body_string(response))
            .await
            .expect("test: SSE stream must terminate");
        assert!(
            body.contains("chat.completion.chunk") || body.contains("chat stream"),
            "body was {body}"
        );
        assert!(body.contains("[DONE]"), "body was {body}");
    }

    // ---------------------------------------------------------------
    // AppError -> HTTP status mapping
    // ---------------------------------------------------------------

    #[tokio::test]
    async fn test_app_error_model_not_loaded_maps_to_503() {
        let response = AppError::ModelNotLoaded.into_response();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn test_app_error_backend_maps_to_500_with_message() {
        let response = AppError(Error::Backend("boom".to_string())).into_response();
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert!(body_string(response).await.contains("boom"));
    }

    #[tokio::test]
    async fn test_app_error_invalid_input_maps_to_400() {
        let response = AppError(Error::InvalidInput("bad".to_string())).into_response();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(body_string(response).await.contains("bad"));
    }

    #[tokio::test]
    async fn test_app_error_other_maps_to_generic_500() {
        let response = AppError(Error::Config("nope".to_string())).into_response();
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert!(body_string(response).await.contains("Internal server error"));
    }

    #[test]
    fn test_app_error_from_error_conversion() {
        let err: AppError = Error::Backend("converted".to_string()).into();
        assert!(matches!(err.0, Error::Backend(ref m) if m == "converted"));
    }

    // ---------------------------------------------------------------
    // Router settings mapping
    // ---------------------------------------------------------------

    #[test]
    fn test_map_router_settings_disables_on_empty_base_url() {
        let config = RouterConfig {
            enabled: true,
            base_url: "   ".to_string(),
            ..RouterConfig::default()
        };
        assert!(
            map_router_settings(&config).disable,
            "empty base_url must disable routing"
        );
    }

    #[test]
    fn test_map_router_settings_disables_when_not_enabled() {
        let config = RouterConfig {
            enabled: false,
            base_url: "http://router.invalid".to_string(),
            ..RouterConfig::default()
        };
        assert!(map_router_settings(&config).disable);
    }

    #[test]
    fn test_map_router_settings_respects_explicit_disable() {
        let config = RouterConfig {
            enabled: true,
            disable: true,
            base_url: "http://router.invalid".to_string(),
            ..RouterConfig::default()
        };
        assert!(map_router_settings(&config).disable);
    }

    #[test]
    fn test_map_router_settings_enabled_path_trims_and_defaults() {
        let config = RouterConfig {
            enabled: true,
            base_url: "  http://router.invalid  ".to_string(),
            model: "   ".to_string(),
            tools_path: "  tools.json  ".to_string(),
            strict: true,
            force: true,
            ..RouterConfig::default()
        };
        let settings = map_router_settings(&config);
        assert!(!settings.disable);
        assert_eq!(settings.base_url, "http://router.invalid");
        assert_eq!(
            settings.model, "functiongemma-270m-it",
            "blank model must fall back to the default"
        );
        assert_eq!(settings.tools_path, "tools.json");
        assert!(settings.strict);
        assert!(settings.force);
    }

    #[test]
    fn test_map_router_settings_keeps_explicit_model() {
        let config = RouterConfig {
            enabled: true,
            base_url: "http://router.invalid".to_string(),
            model: "  custom-model  ".to_string(),
            ..RouterConfig::default()
        };
        assert_eq!(map_router_settings(&config).model, "custom-model");
    }

    #[test]
    fn test_router_settings_global_is_initialised() {
        // Whichever test reaches the OnceLock first fixes its value, so assert
        // only the invariant that holds for any initialisation.
        let settings = router_settings();
        assert!(!settings.model.is_empty(), "router model must never be empty");
    }

    // ---------------------------------------------------------------
    // Routing decision
    // ---------------------------------------------------------------

    #[test]
    fn test_should_route_false_when_disabled() {
        let mut settings = router_settings_fixture();
        settings.disable = true;
        let req = chat_req(serde_json::json!({
            "messages": [{"role": "user", "content": "please diagnose my disk"}]
        }));
        assert!(!should_route_with(&settings, &req));
    }

    #[test]
    fn test_should_route_true_when_forced() {
        let mut settings = router_settings_fixture();
        settings.force = true;
        let req = chat_req(serde_json::json!({
            "messages": [{"role": "user", "content": "tell me a joke"}]
        }));
        assert!(should_route_with(&settings, &req));
    }

    #[test]
    fn test_should_route_true_when_tools_supplied() {
        let settings = router_settings_fixture();
        let req = chat_req(serde_json::json!({
            "messages": [{"role": "user", "content": "tell me a joke"}],
            "tools": [{"type": "function"}]
        }));
        assert!(should_route_with(&settings, &req));
    }

    #[test]
    fn test_should_route_false_for_empty_tool_list() {
        let settings = router_settings_fixture();
        let req = chat_req(serde_json::json!({
            "messages": [{"role": "user", "content": "tell me a joke"}],
            "tools": []
        }));
        assert!(!should_route_with(&settings, &req));
    }

    #[test]
    fn test_should_route_matches_diagnostic_keyword_case_insensitively() {
        let settings = router_settings_fixture();
        for keyword in ["Diagnose", "USB", "disk", "GPU", "event log", "SMART"] {
            let req = chat_req(serde_json::json!({
                "messages": [{"role": "user", "content": format!("help with {keyword}")}]
            }));
            assert!(should_route_with(&settings, &req), "keyword {keyword} must route");
        }
    }

    #[test]
    fn test_should_route_false_for_unrelated_chat() {
        let settings = router_settings_fixture();
        let req = chat_req(serde_json::json!({
            "messages": [{"role": "user", "content": "write me a poem about the sea"}]
        }));
        assert!(!should_route_with(&settings, &req));
    }

    // ---------------------------------------------------------------
    // Tool schema loading
    // ---------------------------------------------------------------

    #[test]
    fn test_load_tools_from_missing_file_is_none() {
        assert!(load_tools_from("this/path/does/not/exist.json").is_none());
    }

    #[test]
    fn test_load_tools_from_valid_schema() {
        let dir = tempfile::tempdir().expect("test: temp dir must be creatable");
        let path = dir.path().join("tools.json");
        std::fs::write(&path, r#"{"tools": [{"name": "a"}, {"name": "b"}]}"#).expect("test: fixture must be writable");
        let tools = load_tools_from(&path.to_string_lossy()).expect("test: valid schema must load");
        assert_eq!(tools.len(), 2);
    }

    #[test]
    fn test_load_tools_from_malformed_json_is_none() {
        let dir = tempfile::tempdir().expect("test: temp dir must be creatable");
        let path = dir.path().join("bad.json");
        std::fs::write(&path, "{not json").expect("test: fixture must be writable");
        assert!(load_tools_from(&path.to_string_lossy()).is_none());
    }

    #[test]
    fn test_load_tools_from_rejects_utf8_bom() {
        // serde_json does NOT skip a UTF-8 BOM -- it fails to parse. Because
        // load_tools_from swallows that with `.ok()?`, a BOM makes the router
        // silently load ZERO tools instead of reporting a problem. This test
        // pins the failure mode so the next person sees it named.
        let dir = tempfile::tempdir().expect("test: temp dir must be creatable");
        let path = dir.path().join("bom.json");
        let mut bytes = vec![0xEF, 0xBB, 0xBF];
        bytes.extend_from_slice(br#"{"tools": [{"name": "a"}]}"#);
        std::fs::write(&path, bytes).expect("test: fixture must be writable");
        assert!(
            load_tools_from(&path.to_string_lossy()).is_none(),
            "a BOM must not silently parse -- if this ever starts passing, the guard below can be relaxed"
        );
    }

    #[test]
    fn test_repo_tool_schema_actually_loads() {
        // Regression guard for a real defect: Config\pcai-tools.json was
        // committed WITH a UTF-8 BOM, so every one of its tool definitions was
        // silently discarded at runtime by the `.ok()?` above. Nothing failed
        // loudly; the router just behaved as though no tools existed.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("Config")
            .join("pcai-tools.json");
        assert!(
            path.exists(),
            "expected the committed tool schema at {} -- if the repo layout moved, update this path rather than deleting the test",
            path.display()
        );
        let tools = load_tools_from(&path.to_string_lossy())
            .expect("Config/pcai-tools.json must parse; a UTF-8 BOM or malformed JSON silently disables every tool");
        assert!(
            !tools.is_empty(),
            "the shipped tool schema must declare at least one tool"
        );
    }

    #[test]
    fn test_load_tools_from_schema_without_tools_key_is_none() {
        let dir = tempfile::tempdir().expect("test: temp dir must be creatable");
        let path = dir.path().join("empty.json");
        std::fs::write(&path, r#"{"other": []}"#).expect("test: fixture must be writable");
        assert!(load_tools_from(&path.to_string_lossy()).is_none());
    }

    // ---------------------------------------------------------------
    // Serde contracts for the wire types
    // ---------------------------------------------------------------

    #[test]
    fn test_completion_request_defaults() {
        let req = completion_req(serde_json::json!({"prompt": "only prompt"}));
        assert_eq!(req.prompt, "only prompt");
        assert!(req.model.is_none());
        assert!(req.max_tokens.is_none());
        assert!(req.temperature.is_none());
        assert!(req.top_p.is_none());
        assert!(req.stop.is_none());
        assert!(req.stream.is_none());
    }

    #[test]
    fn test_completion_request_full() {
        let req = completion_req(serde_json::json!({
            "prompt": "p", "model": "m", "max_tokens": 64,
            "temperature": 0.5, "top_p": 0.9, "stop": ["A"], "stream": true
        }));
        assert_eq!(req.max_tokens, Some(64));
        assert_eq!(req.stop, Some(vec!["A".to_string()]));
        assert_eq!(req.stream, Some(true));
    }

    #[test]
    fn test_chat_completion_request_defaults() {
        let req = chat_req(serde_json::json!({"messages": [{"role": "user", "content": "c"}]}));
        assert_eq!(req.messages.len(), 1);
        assert!(req.tools.is_none());
        assert!(req.tool_choice.is_none());
        assert!(req.stream.is_none());
    }

    #[test]
    fn test_completion_response_serializes_expected_shape() {
        let response = CompletionResponse {
            id: "cmpl-1".to_string(),
            object: "text_completion".to_string(),
            created: 1,
            model: "m".to_string(),
            choices: vec![Choice {
                text: "t".to_string(),
                index: 0,
                finish_reason: Some("stop".to_string()),
            }],
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 2,
                total_tokens: 3,
            },
        };
        let json = serde_json::to_string(&response).expect("test: CompletionResponse must serialize");
        assert!(json.contains("\"total_tokens\":3"), "json was {json}");
        assert!(json.contains("\"finish_reason\":\"stop\""), "json was {json}");
    }

    #[test]
    fn test_chat_completion_response_serializes_expected_shape() {
        let response = ChatCompletionResponse {
            id: "chatcmpl-1".to_string(),
            object: "chat.completion".to_string(),
            created: 1,
            model: "m".to_string(),
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessageResponse {
                    role: "assistant".to_string(),
                    content: "hi".to_string(),
                },
                finish_reason: Some("length".to_string()),
            }],
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
        };
        let json = serde_json::to_string(&response).expect("test: ChatCompletionResponse must serialize");
        assert!(json.contains("\"role\":\"assistant\""), "json was {json}");
        assert!(json.contains("\"content\":\"hi\""), "json was {json}");
    }

    #[test]
    fn test_finish_reason_to_string_all_variants() {
        assert_eq!(finish_reason_to_string(FinishReason::Stop), "stop");
        assert_eq!(finish_reason_to_string(FinishReason::Length), "length");
        assert_eq!(finish_reason_to_string(FinishReason::Error), "error");
    }
}
