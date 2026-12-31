//! What the client does with a tool call that a model asks for: which calls may run, and when to stop.

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use ollama_rs::generation::tools::ToolInfo;
use serde_json::Value;

/// The tools offered to the model, with what is needed to judge a call.
#[derive(Default)]
pub struct ToolCatalog {
    pub tools: Vec<ToolInfo>,
    /// Names of the tools that may run without the user.
    pub read_only: HashSet<String>,
    schemas: HashMap<String, Value>,
    /// Size of the definitions. They fill the context like any other text.
    pub chars: usize,
}

impl ToolCatalog {
    pub fn from_value(tools: Value) -> Result<Self> {
        let mut schemas = HashMap::new();
        let mut chars = 0;
        for function in tools.as_array().into_iter().flatten().filter_map(|t| t.get("function")) {
            chars += function.to_string().len();
            if let Some(name) = function["name"].as_str() {
                schemas.insert(name.to_string(), function["parameters"].clone());
            }
        }
        Ok(Self {
            read_only: read_only_names(&tools),
            schemas,
            chars,
            tools: serde_json::from_value(tools).context("deserialize tools into ollama-rs format")?,
        })
    }

    /// Why the arguments do not fit the tool. An unknown tool has no schema and is judged by `read_only` alone.
    pub fn argument_problem(&self, name: &str, arguments: &Value) -> Option<String> {
        let schema = self.schemas.get(name)?;
        let none = serde_json::Map::new();
        let arguments = match arguments {
            Value::Object(arguments) => arguments,
            Value::Null => &none,
            _ => return Some("the arguments are not a JSON object".to_string()),
        };
        let required = schema["required"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str);
        for key in required {
            let blank = match arguments.get(key) {
                None | Some(Value::Null) => true,
                Some(Value::String(text)) => text.trim().is_empty(),
                Some(_) => false,
            };
            if blank {
                return Some(format!("the required argument '{key}' is missing"));
            }
        }
        // A schema without `properties` says nothing about names. An empty one allows none.
        let Some(properties) = schema.get("properties") else {
            return None;
        };
        for (key, value) in arguments {
            let Some(property) = properties.get(key) else {
                return Some(format!("there is no argument '{key}'"));
            };
            let fits = match property["type"].as_str() {
                Some("string") => value.is_string(),
                Some("boolean") => value.is_boolean(),
                Some("integer") => value.as_f64().is_some_and(|n| n.fract() == 0.0),
                Some("number") => value.is_number(),
                _ => true,
            };
            if !fits {
                return Some(format!("the argument '{key}' must be of type {}", property["type"]));
            }
            if let Some(allowed) = property["enum"].as_array() {
                if !allowed.contains(value) {
                    return Some(format!("the argument '{key}' must be one of {}", property["enum"]));
                }
            }
        }
        None
    }
}

/// Names whose every definition carries `"read_only": true`. A missing mark, `false` or a text value is not enough.
fn read_only_names(tools: &Value) -> HashSet<String> {
    let mut marked = HashSet::new();
    let mut unmarked = HashSet::new();
    for tool in tools.as_array().into_iter().flatten() {
        if let Some(name) = tool.pointer("/function/name").and_then(Value::as_str) {
            if tool.get("read_only") == Some(&Value::Bool(true)) {
                marked.insert(name.to_string());
            } else {
                unmarked.insert(name.to_string());
            }
        }
    }
    marked.retain(|name| !unmarked.contains(name));
    marked
}

/// Decides after each round whether the model may ask for tools again.
///
/// A model that keeps asking for the same call, for calls that the user must decide, or for calls that do not fit
/// their schema makes no progress. It gets one chance to correct wrong arguments. After that the next request offers
/// no tools, so the model has to answer in words.
#[derive(Default)]
pub struct Progress {
    done: HashSet<String>,
    corrected_once: bool,
    pub stop: bool,
}

impl Progress {
    /// False when the same call has already run in this chat.
    pub fn is_new(&mut self, name: &str, arguments: &Value) -> bool {
        self.done.insert(format!("{name} {arguments}"))
    }

    pub fn end_round(&mut self, ran: usize, wrong_arguments: usize) {
        if ran > 0 {
            return;
        }
        if wrong_arguments > 0 && !self.corrected_once {
            self.corrected_once = true;
        } else {
            self.stop = true;
        }
    }
}

/// Runs a program and gives up at the limit. The program is killed then; children that it started are not.
pub fn output_within(command: &mut Command, limit: Duration) -> Result<Output> {
    let end = Instant::now() + limit;
    let mut child = command.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    // Read both pipes while waiting. A full pipe would otherwise stop the program for good.
    let read = |pipe: Option<Box<dyn Read + Send>>| {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            if let Some(mut pipe) = pipe {
                let _ = pipe.read_to_end(&mut bytes);
            }
            bytes
        })
    };
    let stdout = read(child.stdout.take().map(|p| Box::new(p) as _));
    let stderr = read(child.stderr.take().map(|p| Box::new(p) as _));
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if Instant::now() >= end {
            let _ = child.kill();
            let _ = child.wait();
            bail!("no result within {} s", limit.as_secs());
        }
        std::thread::sleep(Duration::from_millis(25));
    };
    Ok(Output {
        status,
        stdout: stdout.join().unwrap_or_default(),
        stderr: stderr.join().unwrap_or_default(),
    })
}

#[cfg(test)]
mod tests {
    use super::{output_within, read_only_names, Progress, ToolCatalog};
    use serde_json::{json, Value};
    use std::process::Command;
    use std::time::{Duration, Instant};

    // Protects: a second, unmarked definition cannot hide behind a marked one of the same name.
    // Detects: a name counted as read-only after its first definition. Needs: JSON only.
    // Breadcrumb: tool_policy.rs (read_only_names)
    #[test]
    fn a_name_is_read_only_only_when_every_definition_is_marked() {
        let tools = json!([
            {"read_only": true, "function": {"name": "twice"}},
            {"function": {"name": "twice"}},
            {"read_only": true, "function": {"name": "once"}}
        ]);
        assert_eq!(read_only_names(&tools), ["once".to_string()].into());
    }

    fn shipped_catalog() -> ToolCatalog {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../Config/pcai-tools.json");
        let raw: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        ToolCatalog::from_value(raw["tools"].clone()).unwrap()
    }

    // Protects: a tool from arguments it does not have. PowerShell would convert or ignore some of them silently.
    // Detects: each kind of misfit being accepted, and a good call being refused (positive control).
    // Needs: the shipped catalog. Breadcrumb: tool_policy.rs (argument_problem)
    #[test]
    fn arguments_must_fit_the_shipped_schemas() {
        let catalog = shipped_catalog();
        let problem = |name: &str, arguments: Value| catalog.argument_problem(name, &arguments).unwrap_or_default();
        assert_eq!(
            problem("pcai_get_top_processes", json!({"sort_by": "cpu", "top": 5})),
            ""
        );
        assert_eq!(problem("pcai_get_memory_stats", json!({})), "");
        assert!(problem("GetSystemInfo", json!({})).contains("'category' is missing"));
        assert!(problem("SearchDocs", json!({"query": "  "})).contains("'query' is missing"));
        assert!(problem("GetSystemInfo", json!({"category": "Astrology"})).contains("must be one of"));
        assert!(problem("pcai_get_system_events", json!({"days": "three"})).contains("must be of type"));
        assert!(problem("pcai_get_memory_stats", json!({"unit": "GB"})).contains("no argument 'unit'"));
        assert!(problem("pcai_get_memory_stats", json!("text")).contains("not a JSON object"));
    }

    // Protects: the stop rule. Detects: an endless repeat, or no chance to correct a slip. Needs: nothing.
    // Breadcrumb: tool_policy.rs (Progress)
    #[test]
    fn a_model_may_correct_arguments_once_and_then_must_answer() {
        let mut progress = Progress::default();
        assert!(progress.is_new("a", &json!({"n": 1})));
        assert!(progress.is_new("a", &json!({"n": 2})));
        assert!(!progress.is_new("a", &json!({"n": 1})));
        progress.end_round(1, 0);
        progress.end_round(0, 1);
        assert!(!progress.stop, "one correction is allowed");
        progress.end_round(0, 1);
        assert!(progress.stop, "a second wrong round ends tool use");

        let mut only_proposals = Progress::default();
        only_proposals.end_round(0, 0);
        assert!(only_proposals.stop, "nothing ran, so the model must tell the user");
    }

    // Protects: the chat from a tool that hangs. Detects: waiting for the program instead of the limit.
    // Needs: pwsh. Breadcrumb: tool_policy.rs (output_within)
    #[test]
    fn a_program_is_stopped_at_the_limit() {
        let started = Instant::now();
        let mut sleeper = Command::new("pwsh");
        sleeper.args(["-NoLogo", "-NoProfile", "-Command", "Start-Sleep -Seconds 120"]);
        let error = output_within(&mut sleeper, Duration::from_secs(1)).unwrap_err();
        assert!(error.to_string().contains("no result within 1 s"), "{error}");
        assert!(started.elapsed() < Duration::from_secs(60));
    }
}
