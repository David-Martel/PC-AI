mod tool_policy;

use std::fs;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use tool_policy::{output_within, Progress, ToolCatalog};

/// Resolve the Ollama API base URL from environment or well-known default.
fn default_ollama_url() -> String {
    std::env::var("OLLAMA_HOST").unwrap_or_else(|_| {
        // Ollama's documented default; overridden via OLLAMA_HOST env var or --base-url flag.
        format!("http://{}:{}", "127.0.0.1", 11434)
    })
}

use anyhow::{anyhow, bail, Context, Result};
use mimalloc::MiMalloc;
use ollama_rs::generation::chat::request::ChatMessageRequest;
use ollama_rs::generation::chat::{ChatMessage, MessageRole};
use ollama_rs::generation::parameters::{KeepAlive, TimeUnit};
use ollama_rs::generation::tools::{ToolCall, ToolCallFunction};
use ollama_rs::models::{LocalModel, ModelOptions};
use ollama_rs::Ollama;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::{Host, Url};

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

#[derive(Debug, Deserialize, Default)]
struct RootConfig {
    #[serde(default)]
    ollama: OllamaConfig,
    #[serde(default)]
    providers: ProvidersConfig,
    #[serde(default)]
    router: RouterConfig,
}

#[derive(Debug, Deserialize, Default)]
struct ProvidersConfig {
    #[serde(default, rename = "ollama")]
    ollama_provider: ProviderConfig,
}

#[derive(Debug, Deserialize, Default)]
struct ProviderConfig {
    #[serde(default, rename = "baseUrl")]
    base_url: String,
    #[serde(default, rename = "defaultModel")]
    default_model: String,
    #[serde(default)]
    timeout: u64,
}

#[derive(Debug, Deserialize, Default)]
struct RouterConfig {
    #[serde(default, rename = "toolsPath")]
    tools_path: String,
}

#[derive(Debug, Deserialize, Default, Clone)]
struct OllamaConfig {
    #[serde(default)]
    model: String,
    #[serde(default, rename = "base_url")]
    base_url: String,
    #[serde(default, rename = "timeout_ms")]
    timeout_ms: u64,
    #[serde(default)]
    temperature: f32,
    #[serde(default, rename = "num_ctx")]
    num_ctx: u64,
    #[serde(default, rename = "num_gpu")]
    num_gpu: i32,
    #[serde(default, rename = "num_thread")]
    num_thread: u32,
    #[serde(default, rename = "num_predict")]
    num_predict: i32,
    #[serde(default, rename = "keep_alive_seconds")]
    keep_alive_seconds: i64,
    #[serde(default, rename = "adaptive_ctx_enabled")]
    adaptive_ctx_enabled: bool,
    #[serde(default, rename = "adaptive_ctx_min")]
    adaptive_ctx_min: u64,
    #[serde(default, rename = "adaptive_ctx_max")]
    adaptive_ctx_max: u64,
    #[serde(default, rename = "adaptive_ctx_chars_per_token")]
    adaptive_ctx_chars_per_token: usize,
    #[serde(default, rename = "adaptive_ctx_base_headroom")]
    adaptive_ctx_base_headroom: usize,
    #[serde(default, rename = "adaptive_ctx_step_tokens")]
    adaptive_ctx_step_tokens: u64,
    #[serde(default, rename = "top_p")]
    top_p: f32,
    #[serde(default, rename = "top_k")]
    top_k: u32,
    #[serde(default, rename = "repeat_last_n")]
    repeat_last_n: i32,
    #[serde(default, rename = "repeat_penalty")]
    repeat_penalty: f32,
    #[serde(default, rename = "tfs_z")]
    tfs_z: f32,
    #[serde(default, rename = "seed")]
    seed: i32,
    #[serde(default, rename = "auto_pull_missing_models")]
    auto_pull_missing_models: bool,
    #[serde(default, rename = "strict_model_selection")]
    strict_model_selection: bool,
    #[serde(default, rename = "toolInvokerPath")]
    tool_invoker_path: String,
    /// Time limit for one tool. The whole chat has `timeout_ms`.
    #[serde(default)]
    tool_timeout_seconds: u64,
    /// Whether a thinking model thinks before it picks a tool. Missing: the model's own default.
    #[serde(default)]
    think: Option<bool>,
}

impl OllamaConfig {
    fn apply_defaults(&mut self, providers: &ProvidersConfig) {
        if self.base_url.trim().is_empty() {
            self.base_url = if !providers.ollama_provider.base_url.trim().is_empty() {
                providers.ollama_provider.base_url.clone()
            } else {
                default_ollama_url()
            };
        }
        if self.model.trim().is_empty() {
            self.model = if !providers.ollama_provider.default_model.trim().is_empty() {
                providers.ollama_provider.default_model.clone()
            } else {
                "qwen2.5-coder:3b".to_string()
            };
        }
        if self.timeout_ms == 0 {
            self.timeout_ms = if providers.ollama_provider.timeout > 0 {
                providers.ollama_provider.timeout
            } else {
                90_000
            };
        }
        if self.temperature == 0.0 {
            self.temperature = 0.15;
        }
        if self.num_ctx == 0 {
            // Default context window. Ollama manages GPU memory — let it use
            // the model's full context if possible, fall back if OOM.
            self.num_ctx = 32768;
        }
        if self.num_predict == 0 {
            // Allow substantial output by default. -1 = unlimited (until EOS).
            self.num_predict = 16384;
        }
        if self.keep_alive_seconds == 0 {
            self.keep_alive_seconds = 1800;
        }
        if self.adaptive_ctx_min == 0 {
            self.adaptive_ctx_min = 8192;
        }
        if self.adaptive_ctx_max == 0 {
            self.adaptive_ctx_max = self.num_ctx;
        }
        if self.adaptive_ctx_chars_per_token == 0 {
            self.adaptive_ctx_chars_per_token = 4;
        }
        if self.adaptive_ctx_base_headroom == 0 {
            self.adaptive_ctx_base_headroom = 1024;
        }
        if self.adaptive_ctx_step_tokens == 0 {
            self.adaptive_ctx_step_tokens = 4096;
        }
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct HealthResponse {
    ok: bool,
    base_url: String,
    configured_model: String,
    resolved_model: String,
    available_models: Vec<String>,
    runner: &'static str,
    error: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ModelsResponse {
    ok: bool,
    models: Vec<String>,
    runner: &'static str,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
struct ChatRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    max_tokens: Option<i32>,
    #[serde(default, rename = "numCtx")]
    num_ctx: Option<u64>,
    #[serde(default, rename = "numThread")]
    num_thread: Option<u32>,
    #[serde(default, rename = "topP")]
    top_p: Option<f32>,
    #[serde(default, rename = "topK")]
    top_k: Option<u32>,
    #[serde(default, rename = "repeatLastN")]
    repeat_last_n: Option<i32>,
    #[serde(default, rename = "repeatPenalty")]
    repeat_penalty: Option<f32>,
    #[serde(default, rename = "tfsZ")]
    tfs_z: Option<f32>,
    #[serde(default, rename = "seed")]
    seed: Option<i32>,
    #[serde(default)]
    enable_tools: bool,
    #[serde(default)]
    max_tool_rounds: usize,
    #[serde(default)]
    tools_path: Option<String>,
    messages: Vec<RequestMessage>,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
struct RequestMessage {
    role: String,
    content: String,
    #[serde(default, alias = "tool_call_id")]
    tool_call_id: Option<String>,
    #[serde(default, alias = "tool_name")]
    tool_name: Option<String>,
    #[serde(default)]
    tool_calls: Vec<RequestToolCall>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct RequestToolCall {
    name: String,
    arguments: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    index: Option<u32>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ChatResponse {
    ok: bool,
    provider: &'static str,
    model: String,
    content: String,
    tool_calls: Vec<RequestToolCall>,
    executed_tools: Vec<ExecutedTool>,
    /// Calls that the catalog does not mark read-only. They did not run; the user decides.
    proposed_tools: Vec<RequestToolCall>,
    /// Calls that did not run because their arguments do not fit the tool.
    rejected_tools: Vec<RequestToolCall>,
    timing: Option<TimingSummary>,
    error: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ExecutedTool {
    #[serde(flatten)]
    call: RequestToolCall,
    result: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct TimingSummary {
    total_duration_ns: u64,
    prompt_eval_count: u64,
    eval_count: u64,
    eval_duration_ns: u64,
}

fn read_json_text(path: &Path) -> Result<String> {
    let content = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    Ok(content.trim_start_matches('\u{feff}').to_string())
}

#[tokio::main]
async fn main() {
    let exit_code = match run().await {
        Ok(()) => 0,
        Err(err) => {
            eprintln!("{err:#}");
            1
        }
    };
    std::process::exit(exit_code);
}

async fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let command = args.get(1).map(String::as_str).unwrap_or("");
    if command.is_empty() {
        bail!("usage: pcai-ollama-rs <health|models|chat> --config <path> [--request-file <path>]");
    }

    let config_path = resolve_config_path(arg_value(&args, "--config"))?;
    let repo_root = config_path
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| anyhow!("failed to resolve repo root from config path"))?
        .to_path_buf();
    let config = load_config(&config_path)?;
    let client = build_client(&config.ollama.base_url)?;

    match command {
        "health" => {
            let models = client.list_local_models().await.unwrap_or_default();
            let model_names = model_names(&models);
            let resolved_model = resolve_model_name(&config.ollama, &model_names, None, false)
                .await
                .unwrap_or_else(|_| config.ollama.model.clone());
            let response = HealthResponse {
                ok: !model_names.is_empty(),
                base_url: config.ollama.base_url.clone(),
                configured_model: config.ollama.model.clone(),
                resolved_model,
                available_models: model_names,
                runner: "ollama-rs",
                error: None,
            };
            println!("{}", serde_json::to_string(&response)?);
        }
        "models" => {
            let models = client.list_local_models().await?;
            let response = ModelsResponse {
                ok: true,
                models: model_names(&models),
                runner: "ollama-rs",
            };
            println!("{}", serde_json::to_string(&response)?);
        }
        "chat" => {
            let request_path = arg_value(&args, "--request-file")
                .map(PathBuf::from)
                .ok_or_else(|| anyhow!("chat requires --request-file"))?;
            let request: ChatRequest = serde_json::from_str(
                &read_json_text(&request_path)
                    .with_context(|| format!("read chat request file: {}", request_path.display()))?,
            )?;

            let response = run_chat(&client, &config, &repo_root, request).await?;
            println!("{}", serde_json::to_string(&response)?);
        }
        other => bail!("unsupported command: {other}"),
    }

    Ok(())
}

/// The AI settings of a PC-AI folder. The user's own `llm-config.local.json` is not tracked. When it exists it is used
/// whole instead of the public defaults. `Get-PcaiLlmConfigPath` applies the same rule in PowerShell.
fn llm_config_in(root: &Path) -> Option<PathBuf> {
    let config = root.join("Config");
    ["llm-config.local.json", "llm-config.json"]
        .into_iter()
        .map(|name| config.join(name))
        .find(|path| path.exists())
}

fn resolve_config_path(arg: Option<String>) -> Result<PathBuf> {
    if let Some(path) = arg {
        return Ok(PathBuf::from(path));
    }

    let mut current = std::env::current_dir().context("resolve current directory")?;
    loop {
        if let Some(path) = llm_config_in(&current) {
            return Ok(path);
        }
        if !current.pop() {
            break;
        }
    }

    bail!("could not locate Config/llm-config.json; pass --config explicitly")
}

fn load_config(path: &Path) -> Result<RootConfig> {
    let mut config: RootConfig =
        serde_json::from_str(&read_json_text(path)?).with_context(|| format!("parse {}", path.display()))?;
    config.ollama.apply_defaults(&config.providers);
    Ok(config)
}

fn arg_value(args: &[String], name: &str) -> Option<String> {
    args.windows(2)
        .find(|window| window[0] == name)
        .map(|window| window[1].clone())
}

/// Parse an Ollama endpoint, tolerating the scheme-less `host:port` form.
///
/// `OLLAMA_HOST` is conventionally written the way Ollama documents it --
/// `0.0.0.0:11434`, with no scheme -- which `Url::parse` rejects outright.
/// The `has_host` guard matters for the other direction: `localhost:11434`
/// *does* parse, as scheme `localhost` with path `11434` and no host at all,
/// so accepting it unchecked would yield a client pointed at nothing.
fn parse_ollama_url(raw: &str) -> Option<Url> {
    let accept = |url: Url| url.has_host().then_some(url);
    Url::parse(raw)
        .ok()
        .and_then(accept)
        .or_else(|| Url::parse(&format!("http://{raw}")).ok().and_then(accept))
}

/// `OLLAMA_HOST` does double duty: it tells the server what to bind and tells
/// clients where to connect. `0.0.0.0` is the unspecified address -- meaningful
/// as "bind every interface", not as a destination -- so a client reading it
/// verbatim is relying on the OS to reinterpret it. Resolve it to loopback.
fn client_host(host: Host<&str>) -> String {
    match host {
        Host::Ipv4(addr) if addr.is_unspecified() => Ipv4Addr::LOCALHOST.to_string(),
        Host::Ipv6(addr) if addr.is_unspecified() => format!("[{}]", Ipv6Addr::LOCALHOST),
        other => other.to_string(),
    }
}

/// Split an Ollama base URL into the `scheme://host` and port that the client
/// builder expects, falling back to the default URL if `base_url` is unusable.
///
/// Uses `Url::host()` rather than `host_str()`: the latter returns a bare `::1`
/// for an IPv6 literal, so pasting it into `"{}://{}"` yields `http://::1`,
/// which is not a valid URL. `Host`'s `Display` re-adds the brackets.
fn split_base_url(base_url: &str) -> Result<(String, u16)> {
    let parsed = parse_ollama_url(base_url)
        .or_else(|| parse_ollama_url(&default_ollama_url()))
        .ok_or_else(|| anyhow!("neither '{base_url}' nor OLLAMA_HOST is a usable Ollama endpoint"))?;
    let host = parsed
        .host()
        .map(|host| format!("{}://{}", parsed.scheme(), client_host(host)))
        .unwrap_or_else(|| format!("{}://{}", parsed.scheme(), Ipv4Addr::LOCALHOST));
    Ok((host, parsed.port().unwrap_or(11434)))
}

fn build_client(base_url: &str) -> Result<Ollama> {
    let (host, port) = split_base_url(base_url)?;
    // ollama-rs 0.3.6 deprecated `Ollama::new` in favour of the builder, and
    // `-D warnings` turns that deprecation into a build error. `build()`
    // returns `Ollama` directly, not a Result.
    Ok(Ollama::builder().host(host).port(port).build())
}

fn model_names(models: &[LocalModel]) -> Vec<String> {
    models.iter().map(|model| model.name.clone()).collect()
}

async fn resolve_model_name(
    config: &OllamaConfig,
    local_models: &[String],
    requested: Option<&str>,
    allow_pull: bool,
) -> Result<String> {
    let requested = requested
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(config.model.as_str());

    if let Some(found) = match_model_name(local_models, requested) {
        return Ok(found.to_string());
    }

    if config.auto_pull_missing_models && allow_pull {
        let client = build_client(&config.base_url)?;
        client
            .pull_model(requested.to_string(), false)
            .await
            .with_context(|| format!("pull missing ollama model {requested}"))?;
        let refreshed = model_names(&client.list_local_models().await?);
        if let Some(found) = match_model_name(&refreshed, requested) {
            return Ok(found.to_string());
        }
    }

    if config.strict_model_selection {
        bail!("configured ollama model '{requested}' is not installed locally")
    }

    if let Some(first) = local_models.first() {
        return Ok(first.clone());
    }

    bail!("no local Ollama models are installed")
}

fn match_model_name<'a>(local_models: &'a [String], requested: &str) -> Option<&'a str> {
    if let Some(found) = local_models
        .iter()
        .find(|candidate| candidate.eq_ignore_ascii_case(requested))
    {
        return Some(found.as_str());
    }

    let requested_family = requested.split(':').next().unwrap_or(requested);
    local_models
        .iter()
        .find(|candidate| {
            let family = candidate.split(':').next().unwrap_or(candidate.as_str());
            family.eq_ignore_ascii_case(requested_family)
        })
        .map(|candidate| candidate.as_str())
}

async fn run_chat(
    client: &Ollama,
    config: &RootConfig,
    repo_root: &Path,
    request: ChatRequest,
) -> Result<ChatResponse> {
    let local_models = model_names(&client.list_local_models().await?);
    let resolved_model = resolve_model_name(&config.ollama, &local_models, request.model.as_deref(), true).await?;
    let tools_path = request
        .tools_path
        .as_ref()
        .map(|path| resolve_repo_path(repo_root, path))
        .or_else(|| {
            if config.router.tools_path.trim().is_empty() {
                None
            } else {
                Some(resolve_repo_path(repo_root, &config.router.tools_path))
            }
        })
        .unwrap_or_else(|| repo_root.join("Config").join("pcai-tools.json"));
    let catalog = if request.enable_tools && tools_path.exists() {
        load_tools(&tools_path)?
    } else {
        ToolCatalog::default()
    };
    run_chat_with_tools(client, config, repo_root, request, resolved_model, &tools_path, catalog).await
}

const DEFAULT_TOOL_TIMEOUT_SECS: u64 = 60;
/// The PowerShell path (`Invoke-FunctionGemmaReAct -ResultLimit`) uses the same limit.
const MAX_RESULT_CHARS: usize = 8192;

fn cap(text: String) -> String {
    match text.char_indices().nth(MAX_RESULT_CHARS) {
        None => text,
        Some((end, _)) => format!("{}\n[CUT: the result was longer]", &text[..end]),
    }
}

async fn run_chat_with_tools(
    client: &Ollama,
    config: &RootConfig,
    repo_root: &Path,
    request: ChatRequest,
    resolved_model: String,
    tools_path: &Path,
    catalog: ToolCatalog,
) -> Result<ChatResponse> {
    let limit = |value: u64, default: u64| if value == 0 { default } else { value };
    let deadline = Instant::now() + Duration::from_millis(limit(config.ollama.timeout_ms, 90_000));
    let tool_limit = Duration::from_secs(limit(config.ollama.tool_timeout_seconds, DEFAULT_TOOL_TIMEOUT_SECS));
    let mut progress = Progress::default();
    let mut rejected_tools = Vec::new();
    let tool_invoker_path = resolve_repo_path(repo_root, &config.ollama.tool_invoker_path);
    let mut messages = convert_messages(request.messages.clone());
    let mut executed_tools = Vec::new();
    let mut proposed_tools = Vec::new();
    let max_tool_rounds = request.max_tool_rounds.max(1);

    for round in 0..max_tool_rounds {
        // The first round always offers the tools. Later ones do until the model stops making progress, and the last
        // one does not, so that a chat ends with an answer in words and not with one more call.
        let offer_tools = round == 0 || !(progress.stop || round + 1 == max_tool_rounds);
        let tool_chars = if offer_tools { catalog.chars } else { 0 };
        let prompt_chars = tool_chars + messages.iter().map(|message| message.content.len()).sum::<usize>();
        let mut chat_request = ChatMessageRequest::new(resolved_model.clone(), messages.clone())
            .options(build_options(config, &request, prompt_chars));
        chat_request = apply_keep_alive(chat_request, config.ollama.keep_alive_seconds);
        if offer_tools && !catalog.tools.is_empty() {
            chat_request = chat_request.tools(catalog.tools.clone());
        }
        if let Some(think) = config.ollama.think {
            chat_request = chat_request.think(think);
        }

        let response = tokio::time::timeout_at(deadline.into(), client.send_chat_messages(chat_request))
            .await
            .context("the chat reached its time limit (ollama.timeout_ms)")?
            .context("ollama-rs chat request failed")?;
        let tool_calls = response
            .message
            .tool_calls
            .iter()
            .map(|call| RequestToolCall {
                name: call.function.name.clone(),
                arguments: call.function.arguments.clone(),
                id: call.id.clone(),
                index: call.function.index,
            })
            .collect::<Vec<_>>();
        let timing = response.final_data.as_ref().map(|data| TimingSummary {
            total_duration_ns: data.total_duration,
            prompt_eval_count: data.prompt_eval_count,
            eval_count: data.eval_count,
            eval_duration_ns: data.eval_duration,
        });
        let msg = response.message;

        // Return early when no more tool rounds are needed.  Move `content`
        // out of `msg` instead of cloning — `messages` is not updated on this
        // path since the loop is exiting anyway.
        if tool_calls.is_empty() || !offer_tools || catalog.tools.is_empty() || round + 1 >= max_tool_rounds {
            return Ok(ChatResponse {
                ok: true,
                provider: "ollama",
                model: resolved_model,
                content: msg.content,
                tool_calls,
                executed_tools,
                proposed_tools,
                rejected_tools,
                timing,
                error: None,
            });
        }

        // Only push the assistant turn when the loop continues with tool calls.
        messages.push(msg);

        let (mut ran, mut wrong) = (0, 0);
        for call in tool_calls {
            // The model picks the call, so the default is not to run it. An unmarked or unknown tool is proposed.
            let reply = if let Some(problem) = catalog.argument_problem(&call.name, &call.arguments) {
                wrong += 1;
                rejected_tools.push(call.clone());
                format!("NOT RUN: {problem}. Correct the call, or ask the user for what is missing.")
            } else if !catalog.read_only.contains(&call.name) {
                proposed_tools.push(call.clone());
                format!(
                    "NOT RUN: '{}' is not marked read-only in the tool catalog. Tell the user what you propose and why; \
                     only the user can run it.",
                    call.name
                )
            } else if !progress.is_new(&call.name, &call.arguments) {
                "NOT RUN AGAIN: the result of this call is above. Use it.".to_string()
            } else {
                ran += 1;
                let left = deadline.saturating_duration_since(Instant::now());
                let (root, invoker, tools_file, picked) = (
                    repo_root.to_path_buf(),
                    tool_invoker_path.clone(),
                    tools_path.to_path_buf(),
                    call.clone(),
                );
                // Offload synchronous PowerShell execution so sibling tasks, loopback HTTP
                // fixtures, and timeout futures keep running on the Tokio runtime.
                let outcome = tokio::task::spawn_blocking(move || {
                    invoke_pcai_tool(
                        &root,
                        &invoker,
                        &tools_file,
                        &picked.name,
                        &picked.arguments,
                        tool_limit.min(left),
                    )
                })
                .await
                .context("pcai tool worker task panicked")?;
                // A tool that fails or is too slow is something to tell the user, not a reason to lose the chat.
                let result = cap(outcome.unwrap_or_else(|error| format!("FAILED: {error:#}")));
                executed_tools.push(ExecutedTool {
                    call: call.clone(),
                    result: result.clone(),
                });
                result
            };
            messages.push(ChatMessage {
                tool_call_id: call.id,
                tool_name: Some(call.name),
                ..ChatMessage::tool(reply)
            });
        }
        progress.end_round(ran, wrong);
    }
    bail!("ollama tool loop exhausted without producing a final response")
}

fn convert_messages(messages: Vec<RequestMessage>) -> Vec<ChatMessage> {
    messages
        .into_iter()
        .map(|message| ChatMessage {
            role: match message.role.as_str() {
                "assistant" => MessageRole::Assistant,
                "system" => MessageRole::System,
                "tool" => MessageRole::Tool,
                _ => MessageRole::User,
            },
            content: message.content,
            tool_calls: message
                .tool_calls
                .into_iter()
                .map(|call| ToolCall {
                    id: call.id,
                    function: ToolCallFunction {
                        name: call.name,
                        arguments: call.arguments,
                        index: call.index,
                    },
                })
                .collect(),
            images: None,
            thinking: None,
            tool_call_id: message.tool_call_id,
            tool_name: message.tool_name,
        })
        .collect()
}

fn build_options(config: &RootConfig, request: &ChatRequest, prompt_chars: usize) -> ModelOptions {
    let mut options = ModelOptions::default();
    let num_ctx = request
        .num_ctx
        .unwrap_or_else(|| select_num_ctx(&config.ollama, prompt_chars));
    options = options.num_ctx(num_ctx);

    let temperature = request.temperature.unwrap_or(config.ollama.temperature);
    options = options.temperature(temperature);

    let max_tokens = request.max_tokens.unwrap_or(config.ollama.num_predict);
    options = options.num_predict(max_tokens);

    // num_gpu: -1 = all layers on GPU (Ollama convention), 0 = omit (Ollama
    // defaults to full offload), >0 = explicit layer count.  The ollama-rs
    // ModelOptions::num_gpu takes u32, so map -1 to 999 (Ollama caps at the
    // actual layer count).
    if config.ollama.num_gpu != 0 {
        let gpu_layers = if config.ollama.num_gpu < 0 {
            999_u32
        } else {
            config.ollama.num_gpu as u32
        };
        options = options.num_gpu(gpu_layers);
    }
    let num_thread = request.num_thread.unwrap_or(config.ollama.num_thread);
    if num_thread > 0 {
        options = options.num_thread(num_thread);
    }
    let top_p = request.top_p.unwrap_or(config.ollama.top_p);
    if top_p.is_finite() && top_p > 0.0 && top_p <= 1.0 {
        options = options.top_p(top_p);
    }
    let top_k = request.top_k.unwrap_or(config.ollama.top_k);
    if top_k > 0 {
        options = options.top_k(top_k);
    }
    let repeat_last_n = request.repeat_last_n.unwrap_or(config.ollama.repeat_last_n);
    if repeat_last_n != 0 {
        options = options.repeat_last_n(repeat_last_n);
    }
    let repeat_penalty = request.repeat_penalty.unwrap_or(config.ollama.repeat_penalty);
    if repeat_penalty.is_finite() && repeat_penalty > 0.0 {
        options = options.repeat_penalty(repeat_penalty);
    }
    let tfs_z = request.tfs_z.unwrap_or(config.ollama.tfs_z);
    if tfs_z.is_finite() && tfs_z > 0.0 {
        options = options.tfs_z(tfs_z);
    }
    let seed = request.seed.unwrap_or(config.ollama.seed);
    if seed != 0 {
        options = options.seed(seed);
    }

    options
}

fn select_num_ctx(config: &OllamaConfig, prompt_chars: usize) -> u64 {
    if !config.adaptive_ctx_enabled {
        return config.num_ctx.max(1024);
    }

    let chars_per_token = config.adaptive_ctx_chars_per_token.max(1);
    let prompt_tokens = prompt_chars.div_ceil(chars_per_token) as u64;
    let requested = prompt_tokens
        .saturating_add(config.num_predict.max(0) as u64)
        .saturating_add(config.adaptive_ctx_base_headroom as u64);
    let rounded = round_up_to_step(requested, config.adaptive_ctx_step_tokens.max(1));
    rounded.clamp(
        config.adaptive_ctx_min.max(1024),
        config.adaptive_ctx_max.max(config.adaptive_ctx_min.max(1024)),
    )
}

fn round_up_to_step(value: u64, step: u64) -> u64 {
    if step <= 1 {
        return value;
    }
    let rem = value % step;
    if rem == 0 {
        value
    } else {
        value + (step - rem)
    }
}

fn apply_keep_alive(request: ChatMessageRequest, keep_alive_seconds: i64) -> ChatMessageRequest {
    match keep_alive_seconds {
        i64::MIN..=-1 => request.keep_alive(KeepAlive::Indefinitely),
        0 => request.keep_alive(KeepAlive::UnloadOnCompletion),
        seconds => request.keep_alive(KeepAlive::Until {
            time: seconds as u64,
            unit: TimeUnit::Seconds,
        }),
    }
}

fn load_tools(path: &Path) -> Result<ToolCatalog> {
    let content = read_json_text(path)?;
    let catalog: Value =
        serde_json::from_str(&content).with_context(|| format!("parse tool catalog {}", path.display()))?;
    let tools_value = catalog
        .get("tools")
        .cloned()
        .ok_or_else(|| anyhow!("tool catalog missing top-level 'tools' array"))?;
    ToolCatalog::from_value(tools_value)
}

fn tool_arguments_directory() -> Result<tempfile::TempDir> {
    let mut builder = tempfile::Builder::new();
    builder.prefix("pcai-tool-");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(fs::Permissions::from_mode(0o700));
    }
    builder.tempdir().context("create tool argument directory")
}

fn invoke_pcai_tool(
    repo_root: &Path,
    tool_invoker_path: &Path,
    tools_path: &Path,
    tool_name: &str,
    arguments: &Value,
    limit: Duration,
) -> Result<String> {
    let args_dir = tool_arguments_directory()?;
    let args_file = args_dir.path().join("arguments.json");
    fs::write(&args_file, serde_json::to_vec(arguments)?).with_context(|| format!("write {}", args_file.display()))?;

    let mut command = Command::new("pwsh");
    command
        .arg("-NoLogo")
        .arg("-NoProfile")
        .arg("-File")
        .arg(tool_invoker_path)
        .arg("-RepoRoot")
        .arg(repo_root)
        .arg("-ToolsPath")
        .arg(tools_path)
        .arg("-ToolName")
        .arg(tool_name)
        .arg("-ArgumentsPath")
        .arg(&args_file);
    let output = output_within(&mut command, limit).with_context(|| format!("run tool invoker for {tool_name}"))?;

    if !output.status.success() {
        bail!(
            "tool invoker failed for {}: {}",
            tool_name,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }

    let response: Value = serde_json::from_slice(&output.stdout).context("parse tool invoker response json")?;
    if response.get("ok").and_then(Value::as_bool).unwrap_or(false) {
        Ok(response
            .get("result")
            .map(|value| {
                if let Some(text) = value.as_str() {
                    text.to_string()
                } else {
                    value.to_string()
                }
            })
            .unwrap_or_default())
    } else {
        bail!(
            "tool '{}' returned error: {}",
            tool_name,
            response.get("error").and_then(Value::as_str).unwrap_or("unknown error")
        )
    }
}

fn resolve_repo_path(repo_root: &Path, raw: &str) -> PathBuf {
    let path = PathBuf::from(raw);
    if path.is_absolute() {
        path
    } else {
        repo_root.join(path)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        build_client, convert_messages, invoke_pcai_tool, llm_config_in, load_tools, run_chat_with_tools,
        split_base_url, RequestMessage, RootConfig, ToolCatalog,
    };
    use serde_json::{json, Value};
    use std::{fs, thread};
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::time::{timeout, Duration};

    // Protects: settings that a user keeps out of the repository. Detects: a private file that is ignored, or a file
    // invented where there is none. Needs: a temporary folder. Breadcrumb: llm_config_in.
    #[test]
    fn private_settings_win_over_public_defaults() {
        let root = tempfile::tempdir().unwrap();
        let config = root.path().join("Config");
        std::fs::create_dir(&config).unwrap();
        assert_eq!(llm_config_in(root.path()), None);
        for name in ["llm-config.json", "llm-config.local.json"] {
            std::fs::write(config.join(name), "{}").unwrap();
            assert_eq!(llm_config_in(root.path()), Some(config.join(name)));
        }
    }

    // Protects: caller-supplied tool identity survives conversion to Ollama JSON.
    // Detects: a call ID or index disappearing or being assigned to a different result.
    // Needs: JSON fixtures only.
    // Breadcrumb: Native/pcai_core/pcai_ollama_rs/src/main.rs (convert_messages)
    #[test]
    fn caller_tool_messages_keep_distinct_ids_and_positions() {
        let messages: Vec<RequestMessage> = serde_json::from_value(json!([
            {"role": "assistant", "content": "", "toolCalls": [
                {"id": "id-first", "index": 0, "name": "fixture", "arguments": {"value": "first"}},
                {"id": "id-second", "index": 1, "name": "fixture", "arguments": {"value": "second"}}
            ]},
            {"role": "tool", "content": "second", "toolCallId": "id-second", "toolName": "fixture"},
            {"role": "tool", "content": "first", "tool_call_id": "id-first", "tool_name": "fixture"}
        ]))
        .unwrap();
        let wire = serde_json::to_value(convert_messages(messages)).unwrap();
        let calls = &wire[0]["tool_calls"];
        assert_eq!(calls[0]["id"], "id-first");
        assert_eq!(calls[0]["function"]["index"], 0);
        assert_eq!(calls[1]["id"], "id-second");
        assert_eq!(calls[1]["function"]["index"], 1);
        assert_eq!(wire[1]["tool_call_id"], "id-second");
        assert_eq!(wire[1]["tool_name"], "fixture");
        assert_eq!(wire[2]["tool_call_id"], "id-first");
        assert_eq!(wire[2]["tool_name"], "fixture");
    }

    // Protects: overlapping benign invocations of the same tool read their own inputs.
    // Detects: mixed or missing results when two callers submit different arguments.
    // Needs: pwsh and a private temporary directory with a synthetic echo script.
    // Breadcrumb: Native/pcai_core/pcai_ollama_rs/src/main.rs (invoke_pcai_tool)
    #[test]
    fn simultaneous_tool_invocations_return_their_own_arguments() {
        let fixture = tempfile::tempdir().unwrap();
        let root = fixture.path();
        let first = root.join("first.ps1");
        let second = root.join("second.ps1");
        let tools = root.join("tools.json");
        let invoker = r#"
param($RepoRoot, $ToolsPath, $ToolName, $ArgumentsPath)
$ErrorActionPreference = 'Stop'
$name = [IO.Path]::GetFileNameWithoutExtension($PSCommandPath)
function Wait-FixturePhase($Phase) {
    [IO.File]::WriteAllText((Join-Path $RepoRoot "$name.$Phase"), '')
    $deadline = [DateTime]::UtcNow.AddSeconds(15)
    while (-not ((Test-Path -LiteralPath (Join-Path $RepoRoot "first.$Phase")) -and
                 (Test-Path -LiteralPath (Join-Path $RepoRoot "second.$Phase")))) {
        if ([DateTime]::UtcNow -ge $deadline) { throw "Fixture timed out in $Phase" }
        Start-Sleep -Milliseconds 20
    }
}
Wait-FixturePhase ready
$value = (Get-Content -LiteralPath $ArgumentsPath -Raw | ConvertFrom-Json).value
Wait-FixturePhase read
@{ ok = $true; result = $value } | ConvertTo-Json -Compress
"#;
        fs::write(&first, invoker).unwrap();
        fs::write(&second, invoker).unwrap();
        let tool_name = format!("fixture_{}", root.file_name().unwrap().to_string_lossy());
        let (first_result, second_result) = thread::scope(|scope| {
            let a = scope.spawn(|| {
                invoke_pcai_tool(
                    root,
                    &first,
                    &tools,
                    &tool_name,
                    &json!({"value": "first"}),
                    Duration::from_secs(60),
                )
            });
            let b = scope.spawn(|| {
                invoke_pcai_tool(
                    root,
                    &second,
                    &tools,
                    &tool_name,
                    &json!({"value": "second"}),
                    Duration::from_secs(60),
                )
            });
            (a.join().unwrap().unwrap(), b.join().unwrap().unwrap())
        });
        assert_eq!((first_result.as_str(), second_result.as_str()), ("first", "second"));
    }

    async fn answer(socket: TcpStream, expected_request: &str, reply: Value) -> Value {
        let mut reader = BufReader::new(socket);
        let mut line = String::new();
        reader.read_line(&mut line).await.unwrap();
        assert_eq!(line.trim_end(), expected_request);
        let mut length = 0;
        loop {
            line.clear();
            assert!(reader.read_line(&mut line).await.unwrap() > 0);
            if line == "\r\n" {
                break;
            }
            if let Some((name, value)) = line.split_once(':') {
                if name.eq_ignore_ascii_case("content-length") {
                    length = value.trim().parse::<usize>().unwrap();
                }
            }
        }
        assert!(length <= 65536);
        let mut body = vec![0; length];
        reader.read_exact(&mut body).await.unwrap();
        let reply = reply.to_string();
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            reply.len(),
            reply
        );
        reader.get_mut().write_all(response.as_bytes()).await.unwrap();
        if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&body).unwrap()
        }
    }

    // Protects: a runner chat continuation keeps same-name result messages paired by ID
    // and returns optional model metadata to the caller.
    // Detects: mislabeled replies, lost indices, or changing the legacy ID-less response shape.
    // Needs: loopback HTTP, pwsh and a typed synthetic echo tool catalog.
    // Breadcrumb: Native/pcai_core/pcai_ollama_rs/src/main.rs (run_chat_with_tools)
    #[tokio::test]
    async fn tool_round_trips_retain_model_identities() {
        let fixture = tempfile::tempdir().unwrap();
        let root = fixture.path();
        fs::write(
            root.join("echo.ps1"),
            r#"
param($RepoRoot, $ToolsPath, $ToolName, $ArgumentsPath)
$ErrorActionPreference = 'Stop'
$value = (Get-Content -LiteralPath $ArgumentsPath -Raw | ConvertFrom-Json).value
@{ ok = $true; result = $value } | ConvertTo-Json -Compress
"#,
        )
        .unwrap();
        let tools = ToolCatalog::from_value(json!([
            {"type": "function", "read_only": true, "function": {
                "name": "fixture", "description": "Echo a fixture value", "parameters": {"type": "object"}
            }}
        ]))
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = build_client(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
        let server = tokio::spawn(async move {
            answer(
                listener.accept().await.unwrap().0,
                "POST /api/chat HTTP/1.1",
                json!({"model": "fixture", "created_at": "", "done": false, "message": {
                    "role": "assistant", "content": "", "tool_calls": [
                        {"id": "id-first", "function": {"index": 0, "name": "fixture", "arguments": {"value": "first"}}},
                        {"id": "id-second", "function": {"index": 1, "name": "fixture", "arguments": {"value": "second"}}}
                    ]
                }}),
            )
            .await;
            answer(
                listener.accept().await.unwrap().0,
                "POST /api/chat HTTP/1.1",
                json!({"model": "fixture", "created_at": "", "done": false, "message": {
                    "role": "assistant", "content": "terminal", "tool_calls": [
                        {"id": "id-next", "function": {"index": 0, "name": "fixture", "arguments": {}}},
                        {"function": {"name": "fixture", "arguments": {}}}
                    ]
                }}),
            )
            .await
        });
        let mut config = RootConfig::default();
        config.ollama.tool_invoker_path = "echo.ps1".into();
        let request = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "fixture"}],
            "enableTools": true, "maxToolRounds": 2
        }))
        .unwrap();
        // Under heavy CI contention on 4-core containers (minisforum-ms01 PR #624/#626),
        // cold nested pwsh launches reached 43.8 s, 45.7 s, and 91.7 s. With tool execution
        // moved to spawn_blocking, this generous bound accommodates load spikes without
        // blocking the runtime or losing cancellation responsiveness.
        let result = timeout(
            Duration::from_secs(120),
            run_chat_with_tools(
                &client,
                &config,
                root,
                request,
                "fixture".into(),
                &root.join("tools.json"),
                tools,
            ),
        )
        .await
        .unwrap()
        .unwrap();
        let result = serde_json::to_value(result).unwrap();
        let sent = timeout(Duration::from_secs(2), server).await.unwrap().unwrap();
        let assistant_calls = &sent["messages"][1]["tool_calls"];
        assert_eq!(assistant_calls[0]["id"], "id-first");
        assert_eq!(assistant_calls[0]["function"]["index"], 0);
        assert_eq!(assistant_calls[1]["id"], "id-second");
        assert_eq!(assistant_calls[1]["function"]["index"], 1);
        assert_eq!(sent["messages"][2]["tool_call_id"], "id-first");
        assert_eq!(sent["messages"][2]["tool_name"], "fixture");
        assert_eq!(sent["messages"][2]["content"], "first");
        assert_eq!(sent["messages"][3]["tool_call_id"], "id-second");
        assert_eq!(sent["messages"][3]["tool_name"], "fixture");
        assert_eq!(sent["messages"][3]["content"], "second");
        assert_eq!(result["toolCalls"][0]["id"], "id-next");
        assert_eq!(result["toolCalls"][0]["index"], 0);
        assert_eq!(result["toolCalls"][1], json!({"name": "fixture", "arguments": {}}));
        assert_eq!(
            result["executedTools"],
            json!([
                {"id": "id-first", "index": 0, "name": "fixture", "arguments": {"value": "first"}, "result": "first"},
                {"id": "id-second", "index": 1, "name": "fixture", "arguments": {"value": "second"}, "result": "second"}
            ])
        );
    }

    // Protects: blocking PowerShell tool execution does not stall the Tokio event loop.
    // Detects: calling synchronous Command::output() directly inside async run_chat_with_tools
    // (on a current_thread runtime a sibling ticker records 0 ticks while the tool sleeps).
    // Needs: loopback HTTP, pwsh and a private temporary directory with a sleeping echo script.
    // Breadcrumb: Native/pcai_core/pcai_ollama_rs/src/main.rs (run_chat_with_tools)
    #[tokio::test(flavor = "current_thread")]
    async fn run_chat_with_tools_does_not_block_current_thread_runtime() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let fixture = tempfile::tempdir().unwrap();
        let root = fixture.path();
        fs::write(
            root.join("slow_echo.ps1"),
            r#"
param($RepoRoot, $ToolsPath, $ToolName, $ArgumentsPath)
$ErrorActionPreference = 'Stop'
Start-Sleep -Milliseconds 400
@{ ok = $true; result = 'ok' } | ConvertTo-Json -Compress
"#,
        )
        .unwrap();
        let tools = ToolCatalog::from_value(json!([
            {"type": "function", "read_only": true, "function": {
                "name": "slow_fixture", "description": "Sleep then echo", "parameters": {"type": "object"}
            }}
        ]))
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = build_client(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
        let server = tokio::spawn(async move {
            answer(
                listener.accept().await.unwrap().0,
                "POST /api/chat HTTP/1.1",
                json!({"model": "fixture", "created_at": "", "done": false, "message": {
                    "role": "assistant", "content": "", "tool_calls": [
                        {"id": "id-slow", "function": {"index": 0, "name": "slow_fixture", "arguments": {}}}
                    ]
                }}),
            )
            .await;
            answer(
                listener.accept().await.unwrap().0,
                "POST /api/chat HTTP/1.1",
                json!({"model": "fixture", "created_at": "", "done": true, "message": {
                    "role": "assistant", "content": "done"
                }}),
            )
            .await
        });

        let ticks = Arc::new(AtomicUsize::new(0));
        let ticker_ticks = Arc::clone(&ticks);
        let ticker = tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_millis(25)).await;
                ticker_ticks.fetch_add(1, Ordering::Relaxed);
            }
        });

        let mut config = RootConfig::default();
        config.ollama.tool_invoker_path = "slow_echo.ps1".into();
        let request = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "fixture"}],
            "enableTools": true, "maxToolRounds": 2
        }))
        .unwrap();

        let result = timeout(
            Duration::from_secs(60),
            run_chat_with_tools(
                &client,
                &config,
                root,
                request,
                "fixture".into(),
                &root.join("tools.json"),
                tools,
            ),
        )
        .await
        .unwrap()
        .unwrap();
        ticker.abort();
        let _ = timeout(Duration::from_secs(5), server).await.unwrap().unwrap();
        assert_eq!(result.content, "done");
        assert!(
            ticks.load(Ordering::Relaxed) >= 3,
            "expected sibling task to tick during blocking tool execution, got {}",
            ticks.load(Ordering::Relaxed)
        );
    }

    // Protects: the user's machine from a model's choice. Only a tool marked read-only may run without the user.
    // Detects: a state-changing, unmarked, text-marked or unknown tool being executed, or a proposal that is lost.
    // Needs: loopback HTTP, pwsh and a fake invoker that records each tool it runs. No real tool is called.
    // Breadcrumb: Native/pcai_core/pcai_ollama_rs/src/main.rs (run_chat_with_tools, read_only_names)
    #[tokio::test]
    async fn only_tools_marked_read_only_run() {
        let fixture = tempfile::tempdir().unwrap();
        let root = fixture.path();
        fs::write(
            root.join("record.ps1"),
            r#"
param($RepoRoot, $ToolsPath, $ToolName, $ArgumentsPath)
[IO.File]::WriteAllText((Join-Path $RepoRoot "$ToolName.ran"), '')
@{ ok = $true; result = 'ran' } | ConvertTo-Json -Compress
"#,
        )
        .unwrap();
        let tool = |name: &str, mark: Value| {
            let mut tool = json!({"type": "function", "function": {
                "name": name, "description": "fake", "parameters": {"type": "object"}
            }});
            if !mark.is_null() {
                tool["read_only"] = mark;
            }
            tool
        };
        let tools_path = root.join("tools.json");
        let catalog = json!({"tools": [
            tool("fake_read", json!(true)),
            tool("fake_change", json!(false)),
            tool("fake_unmarked", Value::Null),
            tool("fake_text_mark", json!("true")),
        ]});
        fs::write(&tools_path, catalog.to_string()).unwrap();

        let refused = ["fake_change", "fake_unmarked", "fake_text_mark", "fake_unknown"];
        let calls = std::iter::once("fake_read")
            .chain(refused)
            .map(|name| json!({"function": {"name": name, "arguments": {"value": name}}}))
            .collect::<Vec<_>>();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = build_client(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
        let server = tokio::spawn(async move {
            answer(
                listener.accept().await.unwrap().0,
                "POST /api/chat HTTP/1.1",
                json!({"model": "fixture", "created_at": "", "done": false, "message": {
                    "role": "assistant", "content": "", "tool_calls": calls
                }}),
            )
            .await;
            answer(
                listener.accept().await.unwrap().0,
                "POST /api/chat HTTP/1.1",
                json!({"model": "fixture", "created_at": "", "done": true, "message": {
                    "role": "assistant", "content": "done"
                }}),
            )
            .await
        });
        let mut config = RootConfig::default();
        config.ollama.tool_invoker_path = "record.ps1".into();
        let request = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "fixture"}],
            "enableTools": true, "maxToolRounds": 2
        }))
        .unwrap();
        let result = timeout(
            Duration::from_secs(120),
            run_chat_with_tools(
                &client,
                &config,
                root,
                request,
                "fixture".into(),
                &tools_path,
                load_tools(&tools_path).unwrap(),
            ),
        )
        .await
        .unwrap()
        .unwrap();
        let sent = timeout(Duration::from_secs(5), server).await.unwrap().unwrap();

        assert!(
            root.join("fake_read.ran").exists(),
            "positive control: the marked tool runs"
        );
        for (position, name) in refused.iter().enumerate() {
            assert!(!root.join(format!("{name}.ran")).exists(), "{name} must not run");
            assert_eq!(result.proposed_tools[position].name, *name);
            assert_eq!(result.proposed_tools[position].arguments, json!({"value": name}));
            let told = sent["messages"][position + 3]["content"].as_str().unwrap();
            assert!(
                told.starts_with("NOT RUN"),
                "the model must learn that {name} did not run: {told}"
            );
        }
        assert_eq!(result.proposed_tools.len(), refused.len());
        assert_eq!(result.executed_tools.len(), 1);
    }

    // Protects: benchmarks that offer the whole catalog and only record what the model picks (RecordToolCallsOnly).
    // Detects: a call of the only round being run. Needs: loopback HTTP; the invoker path does not exist.
    // Breadcrumb: Native/pcai_core/pcai_ollama_rs/src/main.rs (run_chat_with_tools)
    #[tokio::test]
    async fn one_round_records_calls_without_running_them() {
        let fixture = tempfile::tempdir().unwrap();
        let root = fixture.path();
        let tools_path = root.join("tools.json");
        let catalog = json!({"tools": [{"type": "function", "read_only": true, "function": {
            "name": "fake_read", "description": "fake", "parameters": {"type": "object"}
        }}]});
        fs::write(&tools_path, catalog.to_string()).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = build_client(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
        let server = tokio::spawn(async move {
            answer(
                listener.accept().await.unwrap().0,
                "POST /api/chat HTTP/1.1",
                json!({"model": "fixture", "created_at": "", "done": true, "message": {
                    "role": "assistant", "content": "",
                    "tool_calls": [{"function": {"name": "fake_read", "arguments": {}}}]
                }}),
            )
            .await
        });
        let mut config = RootConfig::default();
        config.ollama.tool_invoker_path = "missing.ps1".into();
        let request = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "fixture"}],
            "enableTools": true, "maxToolRounds": 1
        }))
        .unwrap();
        let catalog = load_tools(&tools_path).unwrap();
        let result = run_chat_with_tools(&client, &config, root, request, "fixture".into(), &tools_path, catalog)
            .await
            .unwrap();
        timeout(Duration::from_secs(5), server).await.unwrap().unwrap();
        assert_eq!(result.tool_calls[0].name, "fake_read");
        assert!(result.executed_tools.is_empty() && result.proposed_tools.is_empty());
    }

    // Protects: tool use as a whole. The client could not load the shipped catalog: it changed "function" to
    // "Function", which ollama-rs 0.3.7 rejects. Detects: a catalog that the client's types refuse, or lost marks.
    // Needs: Config/pcai-tools.json. Breadcrumb: Native/pcai_core/pcai_ollama_rs/src/main.rs (load_tools)
    #[test]
    fn the_shipped_catalog_loads_with_its_marks() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../Config/pcai-tools.json");
        let catalog = load_tools(&path).unwrap();
        assert!(catalog.tools.len() > catalog.read_only.len());
        assert!(catalog.read_only.contains("pcai_get_disk_status"));
        assert!(!catalog.read_only.contains("pcai_restart_wsl"));
    }

    // Protects: a chat from a model that calls tools badly: one correction, no repeat, and an answer in words at the
    // end, also when the tool itself fails. Detects: a wrong call that runs, a failed tool that ends the chat, a
    // repeated call that runs again, or tools still offered after the model stopped making progress.
    // Needs: loopback HTTP, pwsh and a fake invoker that fails and counts its runs.
    // Breadcrumb: Native/pcai_core/pcai_ollama_rs/src/main.rs (run_chat_with_tools), tool_policy.rs (Progress)
    #[tokio::test]
    async fn a_chat_ends_in_words_after_one_correction_and_no_repeat() {
        let fixture = tempfile::tempdir().unwrap();
        let root = fixture.path();
        fs::write(
            root.join("broken.ps1"),
            "param($RepoRoot, $ToolsPath, $ToolName, $ArgumentsPath)\n\
             Add-Content -LiteralPath (Join-Path $RepoRoot 'runs.txt') -Value $ToolName\n\
             [Console]::Error.WriteLine('fixture is broken')\nexit 1\n",
        )
        .unwrap();
        let catalog = ToolCatalog::from_value(json!([{"type": "function", "read_only": true, "function": {
            "name": "fake_read", "description": "fake",
            "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}
        }}]))
        .unwrap();
        let call = |arguments: Value| json!([{"function": {"name": "fake_read", "arguments": arguments}}]);
        let replies = [
            json!({"role": "assistant", "content": "", "tool_calls": call(json!({"n": "one"}))}),
            json!({"role": "assistant", "content": "", "tool_calls": call(json!({"n": 1}))}),
            json!({"role": "assistant", "content": "", "tool_calls": call(json!({"n": 1}))}),
            json!({"role": "assistant", "content": "The tool is broken."}),
        ];
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = build_client(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
        let server = tokio::spawn(async move {
            let mut requests = Vec::new();
            for message in replies {
                let reply = json!({"model": "fixture", "created_at": "", "done": true, "message": message});
                let socket = listener.accept().await.unwrap().0;
                requests.push(answer(socket, "POST /api/chat HTTP/1.1", reply).await);
            }
            requests
        });
        let mut config = RootConfig::default();
        config.ollama.tool_invoker_path = "broken.ps1".into();
        config.ollama.think = Some(false);
        let request = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "fixture"}],
            "enableTools": true, "maxToolRounds": 8
        }))
        .unwrap();
        let tools_path = root.join("tools.json");
        let result = run_chat_with_tools(&client, &config, root, request, "fixture".into(), &tools_path, catalog)
            .await
            .unwrap();
        let requests = timeout(Duration::from_secs(5), server).await.unwrap().unwrap();

        assert_eq!(result.content, "The tool is broken.");
        assert_eq!(result.rejected_tools.len(), 1);
        assert_eq!(result.executed_tools.len(), 1);
        assert_eq!(fs::read_to_string(root.join("runs.txt")).unwrap().lines().count(), 1);
        let told = |round: usize| {
            let messages = requests[round]["messages"].as_array().unwrap();
            messages.last().unwrap()["content"].as_str().unwrap().to_string()
        };
        assert!(told(1).contains("'n' must be of type"), "{}", told(1));
        assert!(told(2).contains("fixture is broken"), "{}", told(2));
        assert!(told(3).starts_with("NOT RUN AGAIN"), "{}", told(3));
        let offered: Vec<bool> = requests.iter().map(|request| request["tools"].is_array()).collect();
        assert_eq!(offered, [true, true, true, false]);
        assert_eq!(requests[0]["think"], false);
    }

    // Protects: temporary tool arguments are inaccessible to other Unix users.
    // Detects: group or other permissions on the directory, or lost drop cleanup.
    // Needs: a Unix temporary filesystem supporting permission modes.
    // Breadcrumb: Native/pcai_core/pcai_ollama_rs/src/main.rs (tool_arguments_directory)
    #[cfg(unix)]
    #[test]
    fn tool_arguments_directory_is_private_and_removed_on_drop() {
        use std::os::unix::fs::PermissionsExt;

        let directory = super::tool_arguments_directory().unwrap();
        let path = directory.path().to_owned();
        let metadata = fs::metadata(&path).unwrap();
        assert!(metadata.is_dir());
        assert_eq!(metadata.permissions().mode() & 0o077, 0);
        drop(directory);
        assert!(!path.exists());
    }

    #[test]
    fn splits_ipv4_host_and_explicit_port() {
        let (host, port) = split_base_url("http://127.0.0.1:11434").unwrap();
        assert_eq!(host, "http://127.0.0.1");
        assert_eq!(port, 11434);
    }

    #[test]
    fn keeps_brackets_around_ipv6_literals() {
        // host_str() returns a bare `::1` here, which would produce `http://::1`.
        let (host, port) = split_base_url("http://[::1]:11434").unwrap();
        assert_eq!(host, "http://[::1]");
        assert_eq!(port, 11434);
    }

    #[test]
    fn defaults_the_port_when_the_url_omits_it() {
        let (host, port) = split_base_url("http://ollama.internal").unwrap();
        assert_eq!(host, "http://ollama.internal");
        assert_eq!(port, 11434);
    }

    #[test]
    fn preserves_a_non_default_scheme_and_port() {
        let (host, port) = split_base_url("https://gpu-box.lan:8443").unwrap();
        assert_eq!(host, "https://gpu-box.lan");
        assert_eq!(port, 8443);
    }

    #[test]
    fn accepts_the_scheme_less_form_ollama_documents() {
        // `OLLAMA_HOST=0.0.0.0:11434` is how Ollama documents it, and it is what
        // this workstation actually sets. `Url::parse` rejects it outright, so
        // before the http:// retry this returned Err and no client could be built.
        // 0.0.0.0 is a bind address, so it resolves to loopback for a client.
        let (host, port) = split_base_url("0.0.0.0:11434").unwrap();
        assert_eq!(host, "http://127.0.0.1");
        assert_eq!(port, 11434);
    }

    #[test]
    fn resolves_the_unspecified_ipv6_address_to_loopback() {
        let (host, port) = split_base_url("http://[::]:11434").unwrap();
        assert_eq!(host, "http://[::1]");
        assert_eq!(port, 11434);
    }

    #[test]
    fn leaves_a_routable_address_alone() {
        // Only the unspecified address is rewritten; a real remote host is not.
        let (host, port) = split_base_url("http://192.0.2.2:11434").unwrap();
        assert_eq!(host, "http://192.0.2.2");
        assert_eq!(port, 11434);
    }

    #[test]
    fn treats_localhost_port_as_a_host_not_a_scheme() {
        // `localhost:11434` parses cleanly as scheme `localhost`, path `11434`,
        // and *no host*. Without the has_host guard it would be accepted and
        // point the client at nothing.
        let (host, port) = split_base_url("localhost:11434").unwrap();
        assert_eq!(host, "http://localhost");
        assert_eq!(port, 11434);
    }

    #[test]
    fn falls_back_to_the_default_url_when_parsing_fails() {
        // Not a URL at all, and not rescuable by prefixing a scheme either,
        // so the OLLAMA_HOST/default fallback branch is taken.
        let (host, port) = split_base_url("not a url").unwrap();
        assert!(host.starts_with("http://"), "unexpected fallback host: {host}");
        assert!(port > 0);
    }
}
