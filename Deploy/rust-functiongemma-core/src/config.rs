/// Shared configuration loader for the FunctionGemma subsystem.
///
/// Loads `Config/pcai-functiongemma.json` from the working directory (or the
/// path supplied via the `PCAI_CONFIG_PATH` environment variable) and makes
/// the validated values available to all three crates (core, train, runtime).
///
/// # Environment variable overrides
///
/// | Variable            | Field overridden                        |
/// |---------------------|-----------------------------------------|
/// | `PCAI_CONFIG_PATH`  | Path to the JSON file itself            |
/// | `PCAI_ROUTER_ADDR`  | `runtime.router_addr`                   |
/// | `PCAI_ROUTER_MODEL` | `runtime.router_model`                  |
///
/// # Examples
///
/// ```rust,no_run
/// use rust_functiongemma_core::PcaiConfig;
///
/// let cfg = PcaiConfig::load().expect("failed to load config");
/// println!("router addr: {}", cfg.runtime.router_addr);
/// ```
use crate::error::PcaiError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Top-level config file shape
// ---------------------------------------------------------------------------

/// Full contents of `pcai-functiongemma.json`.
///
/// Only the `runtime` section is fully typed; `train` is kept as a raw
/// [`Value`] because the training crate owns its own strongly-typed
/// representation and may diverge independently.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PcaiConfig {
    /// Router runtime settings.
    #[serde(default)]
    pub runtime: RuntimeConfig,

    /// Training settings (kept opaque; the train crate owns the schema).
    #[serde(default)]
    pub train: Value,
}

// ---------------------------------------------------------------------------
// Runtime section
// ---------------------------------------------------------------------------

/// Settings for the FunctionGemma router runtime process.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeConfig {
    /// Socket address the router listens on (e.g. `"127.0.0.1:8000"`).
    pub router_addr: String,

    /// Human-readable model identifier.
    pub router_model: String,

    /// File-system path to the model directory.
    pub router_model_path: String,

    /// Routing engine: `"model"` or `"heuristic"`.
    pub router_engine: String,

    /// Path to the tools JSON schema file.
    pub tools_path: String,

    /// Enable the KV cache.
    pub router_kv_cache: bool,

    /// KV cache quantisation scheme (`"int8"` or `null`).
    pub router_kv_cache_quant: Option<String>,

    /// Maximum KV cache sequence length.
    pub router_kv_cache_max_len: Option<usize>,

    /// Where to store KV cache entries: `"gpu"` or `"cpu"`.
    pub router_kv_cache_store: String,

    /// Default maximum tokens to generate per request.
    pub router_default_max_tokens: u32,

    /// Default sampling temperature.
    pub router_default_temperature: f64,

    /// Optional seed for deterministic generation.
    ///
    /// When set, the runtime uses this seed as the default for requests that do
    /// not supply their own `seed` parameter.  With greedy decoding (argmax)
    /// the output is already deterministic regardless of seed, but recording a
    /// seed ensures reproducibility if temperature-based sampling is enabled in
    /// the future.
    #[serde(default)]
    pub router_seed: Option<u64>,

    /// Maximum sequence length accepted by the model.
    pub router_max_seq_len: Option<usize>,

    /// Enable flash attention (requires the `flash-attn` feature).
    pub router_flash_attn: bool,

    /// Enable candle QMatMul quantised projection.
    pub router_candle_qmatmul: bool,

    /// Dtype for candle QMatMul (e.g. `"q4_0"`).
    pub router_candle_qmatmul_dtype: Option<String>,

    /// Device selection: `"auto"`, `"cpu"`, or `"cuda:N"`.
    pub router_device: String,

    /// Explicit CUDA device index (overrides auto-detection).
    pub router_gpu: Option<usize>,

    /// Path to the LoRA adapter directory.
    pub router_lora_path: String,

    /// Allowed CUDA device indices (empty = all).
    pub cuda_visible_devices: Vec<usize>,

    /// Minimum VRAM (MiB) required to use a GPU.
    pub min_vram_mb: Option<u64>,

    /// Enable the CUDA memory pool.
    pub router_cuda_mem_pool: bool,

    /// Release threshold for the CUDA memory pool (MiB).
    pub router_cuda_mem_pool_release_threshold_mb: Option<u64>,

    /// Trim the CUDA memory pool to this size (MiB).
    pub router_cuda_mem_pool_trim_mb: Option<u64>,

    /// Log CUDA memory snapshots around key events.
    pub router_cuda_mem_snapshot: bool,

    /// Enable verbose structured logging.
    pub verbose: bool,

    /// `tracing` filter string (e.g. `"info"`, `"debug,hyper=warn"`).
    pub log_filter: String,

    /// Maximum concurrent inference requests (router queue depth).
    pub router_queue_depth: usize,

    /// Per-request timeout in seconds.
    pub router_request_timeout_secs: u64,

    /// Optional bearer token for API authentication.
    /// Leave empty (the default) to disable authentication.
    #[serde(default)]
    pub api_key: String,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            router_addr: "127.0.0.1:8000".to_string(),
            router_model: "functiongemma-270m-it".to_string(),
            router_model_path: String::new(),
            router_engine: "heuristic".to_string(),
            tools_path: "Config/pcai-tools.json".to_string(),
            router_kv_cache: true,
            router_kv_cache_quant: None,
            router_kv_cache_max_len: None,
            router_kv_cache_store: "gpu".to_string(),
            router_default_max_tokens: 64,
            router_default_temperature: 0.1,
            router_seed: None,
            router_max_seq_len: None,
            router_flash_attn: false,
            router_candle_qmatmul: false,
            router_candle_qmatmul_dtype: None,
            router_device: "auto".to_string(),
            router_gpu: None,
            router_lora_path: String::new(),
            cuda_visible_devices: Vec::new(),
            min_vram_mb: None,
            router_cuda_mem_pool: false,
            router_cuda_mem_pool_release_threshold_mb: None,
            router_cuda_mem_pool_trim_mb: None,
            router_cuda_mem_snapshot: false,
            verbose: false,
            log_filter: "info".to_string(),
            router_queue_depth: 4,
            router_request_timeout_secs: 30,
            api_key: String::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Loading logic
// ---------------------------------------------------------------------------

impl PcaiConfig {
    /// Resolve the config file path.
    ///
    /// Respects the `PCAI_CONFIG_PATH` env var; otherwise falls back to
    /// `Config/pcai-functiongemma.json` relative to the current working
    /// directory.
    pub fn config_path() -> PathBuf {
        if let Ok(p) = std::env::var("PCAI_CONFIG_PATH") {
            let p = p.trim().to_string();
            if !p.is_empty() {
                return PathBuf::from(p);
            }
        }
        PathBuf::from("Config/pcai-functiongemma.json")
    }

    /// Load and validate the configuration.
    ///
    /// If the file does not exist the function returns a fully-defaulted
    /// config rather than an error, matching the runtime's behaviour.
    ///
    /// Returns `Err(PcaiError)` only if the file exists but cannot be parsed.
    pub fn load() -> Result<Self, PcaiError> {
        Self::load_from(&Self::config_path())
    }

    /// Load from an explicit path.
    ///
    /// If the file does not exist, a fully-defaulted config is returned.
    pub fn load_from(path: &Path) -> Result<Self, PcaiError> {
        let mut cfg = match std::fs::read_to_string(path) {
            Ok(raw) => serde_json::from_str::<PcaiConfig>(&raw)?,
            // Missing file → use defaults (mirrors runtime behaviour)
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => PcaiConfig::default(),
            Err(e) => return Err(e.into()),
        };
        cfg.apply_env_overrides();
        Ok(cfg)
    }

    /// Apply any environment variable overrides to a loaded config.
    fn apply_env_overrides(&mut self) {
        if let Ok(addr) = std::env::var("PCAI_ROUTER_ADDR") {
            let addr = addr.trim().to_string();
            if !addr.is_empty() {
                self.runtime.router_addr = addr;
            }
        }
        if let Ok(model) = std::env::var("PCAI_ROUTER_MODEL") {
            let model = model.trim().to_string();
            if !model.is_empty() {
                self.runtime.router_model = model;
            }
        }
    }
}

impl Default for PcaiConfig {
    fn default() -> Self {
        Self {
            runtime: RuntimeConfig::default(),
            train: Value::Null,
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::sync::{Mutex, MutexGuard};

    static ROUTER_ENV_LOCK: Mutex<()> = Mutex::new(());
    const ROUTER_ENV_KEYS: [&str; 2] = ["PCAI_ROUTER_ADDR", "PCAI_ROUTER_MODEL"];

    // Protects: isolation of all config-loading fixtures that use router environment overrides.
    // Detects: inheriting an operator override or observing a concurrent test's override.
    // Needs: the test process environment. The JSON-loading tests also use the checked-in config.
    // Breadcrumb: PcaiConfig::load_from and PcaiConfig::apply_env_overrides.
    // Selectors: load_real_config_file, real_config_train_section_is_object, missing_file_returns_defaults,
    // env_override_router_addr, env_override_router_model, and empty_env_var_does_not_override.
    struct RouterTestEnv {
        _guard: MutexGuard<'static, ()>,
        previous: [Option<OsString>; ROUTER_ENV_KEYS.len()],
    }

    impl RouterTestEnv {
        fn isolate() -> Self {
            let guard = ROUTER_ENV_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let previous = ROUTER_ENV_KEYS.map(std::env::var_os);
            for key in ROUTER_ENV_KEYS {
                std::env::remove_var(key);
            }
            Self {
                _guard: guard,
                previous,
            }
        }
    }

    impl Drop for RouterTestEnv {
        fn drop(&mut self) {
            for (key, previous) in ROUTER_ENV_KEYS.into_iter().zip(&self.previous) {
                match previous {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }

    /// Path to the real config file, relative to the crate root at compile time.
    ///
    /// `cargo test` runs with the working directory set to the crate root, so
    /// `../../Config/pcai-functiongemma.json` is correct for
    /// `Deploy/rust-functiongemma-core/`.
    const REAL_CONFIG_RELATIVE: &str = "../../Config/pcai-functiongemma.json";

    // ------------------------------------------------------------------
    // Loading the actual config file
    // ------------------------------------------------------------------

    #[test]
    fn load_real_config_file() {
        let _env = RouterTestEnv::isolate();
        let path = PathBuf::from(REAL_CONFIG_RELATIVE);
        if !path.exists() {
            eprintln!("skipping: config file not found at {}", path.display());
            return;
        }
        let cfg = PcaiConfig::load_from(&path).expect("config should parse");
        // Spot-check a few known values from the JSON.
        assert_eq!(cfg.runtime.router_addr, "127.0.0.1:8000");
        assert_eq!(cfg.runtime.router_model, "functiongemma-270m-it");
        assert_eq!(cfg.runtime.router_default_max_tokens, 64);
        assert!((cfg.runtime.router_default_temperature - 0.1).abs() < f64::EPSILON);
        assert!(cfg.runtime.router_kv_cache);
        assert_eq!(cfg.runtime.router_device, "auto");
    }

    /// Keys of a `runtime` object that `RuntimeConfig` has no field for.
    ///
    /// `RuntimeConfig` uses `#[serde(default)]` without `deny_unknown_fields`,
    /// so serde drops such keys silently: a misspelt or retired key in a
    /// shipped config would look configured while doing nothing.
    fn unknown_runtime_keys(runtime: &Value) -> Vec<String> {
        let known = serde_json::to_value(RuntimeConfig::default()).expect("default serializes");
        let known = known.as_object().expect("RuntimeConfig serializes to an object");
        runtime
            .as_object()
            .expect("runtime section is an object")
            .keys()
            .filter(|k| !known.contains_key(*k))
            .cloned()
            .collect()
    }

    /// Why: the shipped configs carried `router_kv_cache_streaming` and
    /// `router_kv_cache_block_len` long after nothing read them. Every key in a
    /// shipped `runtime` section must name a `RuntimeConfig` field.
    #[test]
    fn shipped_configs_have_no_unknown_runtime_keys() {
        for rel in [
            "../../Config/pcai-functiongemma.json",
            "../../Config/pcai-functiongemma-eval.json",
        ] {
            let raw = std::fs::read_to_string(rel).unwrap_or_else(|e| panic!("read {rel}: {e}"));
            let doc: Value = serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {rel}: {e}"));
            let unknown = unknown_runtime_keys(&doc["runtime"]);
            assert!(
                unknown.is_empty(),
                "{rel} has runtime keys RuntimeConfig ignores: {unknown:?}"
            );
        }
    }

    /// Positive control: the check above reports a key the struct lacks.
    #[test]
    fn unknown_runtime_keys_reports_an_unread_key() {
        let runtime = serde_json::json!({ "router_addr": "127.0.0.1:8000", "router_not_a_field": 1 });
        assert_eq!(unknown_runtime_keys(&runtime), vec!["router_not_a_field".to_string()]);
    }

    #[test]
    fn real_config_train_section_is_object() {
        let _env = RouterTestEnv::isolate();
        let path = PathBuf::from(REAL_CONFIG_RELATIVE);
        if !path.exists() {
            return;
        }
        let cfg = PcaiConfig::load_from(&path).expect("config should parse");
        // The `train` section should deserialise as a JSON object.
        assert!(
            cfg.train.is_object(),
            "expected train to be a JSON object, got: {:?}",
            cfg.train
        );
    }

    // ------------------------------------------------------------------
    // Env var overrides
    // ------------------------------------------------------------------

    #[test]
    fn env_override_router_addr() {
        let _env = RouterTestEnv::isolate();
        std::env::set_var("PCAI_ROUTER_ADDR", "0.0.0.0:9999");
        // Load from a non-existent path to get defaults, then apply env.
        let cfg = PcaiConfig::load_from(Path::new("/nonexistent/config.json"))
            .expect("should return defaults on missing file");
        assert_eq!(cfg.runtime.router_addr, "0.0.0.0:9999");
    }

    #[test]
    fn env_override_router_model() {
        let _env = RouterTestEnv::isolate();
        std::env::set_var("PCAI_ROUTER_MODEL", "my-custom-model");
        let cfg = PcaiConfig::load_from(Path::new("/nonexistent/config.json"))
            .expect("should return defaults on missing file");
        assert_eq!(cfg.runtime.router_model, "my-custom-model");
    }

    #[test]
    fn empty_env_var_does_not_override() {
        let _env = RouterTestEnv::isolate();
        std::env::set_var("PCAI_ROUTER_ADDR", "");
        let cfg = PcaiConfig::load_from(Path::new("/nonexistent/config.json")).expect("defaults");
        // Empty override must not replace the default.
        assert_eq!(cfg.runtime.router_addr, RuntimeConfig::default().router_addr);
    }

    // ------------------------------------------------------------------
    // Default values
    // ------------------------------------------------------------------

    #[test]
    fn defaults_are_sensible() {
        let cfg = PcaiConfig::default();
        assert_eq!(cfg.runtime.router_addr, "127.0.0.1:8000");
        assert_eq!(cfg.runtime.router_engine, "heuristic");
        assert_eq!(cfg.runtime.router_default_max_tokens, 64);
        assert!(!cfg.runtime.router_flash_attn);
        assert!(!cfg.runtime.verbose);
        assert!(cfg.runtime.cuda_visible_devices.is_empty());
        assert!(cfg.runtime.router_gpu.is_none());
        assert!(cfg.train.is_null());
    }

    #[test]
    fn missing_file_returns_defaults() {
        let _env = RouterTestEnv::isolate();
        let cfg = PcaiConfig::load_from(Path::new("/nonexistent/path/config.json"))
            .expect("should return defaults, not an error");
        assert_eq!(cfg.runtime.router_addr, RuntimeConfig::default().router_addr);
    }

    // ------------------------------------------------------------------
    // Partial JSON (missing optional fields) should not error
    // ------------------------------------------------------------------

    #[test]
    fn partial_json_uses_field_defaults() {
        let json = r#"{"runtime": {"router_addr": "127.0.0.1:1234"}}"#;
        let cfg: PcaiConfig = serde_json::from_str(json).expect("partial config should parse");
        assert_eq!(cfg.runtime.router_addr, "127.0.0.1:1234");
        // Fields not present in the JSON get their defaults.
        assert_eq!(cfg.runtime.router_model, RuntimeConfig::default().router_model);
        assert_eq!(
            cfg.runtime.router_default_max_tokens,
            RuntimeConfig::default().router_default_max_tokens
        );
    }

    #[test]
    fn train_section_absent_is_null() {
        let json = r#"{"runtime": {}}"#;
        let cfg: PcaiConfig = serde_json::from_str(json).expect("should parse");
        assert!(cfg.train.is_null());
    }
}
