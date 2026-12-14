//! Black-box contract for `prepare-cache` chat-template resolution.
//!
//! Why: the runtime renders every prompt through the model's `chat_template.jinja`.
//! `prepare-cache` used to drop an unreadable `--chat-template` and a missing default
//! template without a word, then tokenize the hand-built fallback prompt instead, so a
//! cache could train the router on a format it never sees when serving. These tests
//! pin the contract: an unreadable explicit template or no template at all is a
//! failing exit naming the path, and a readable template builds the cache.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use tokenizers::models::wordlevel::WordLevel;
use tokenizers::pre_tokenizers::whitespace::Whitespace;
use tokenizers::Tokenizer;

const TEMPLATE: &str = "{% for m in messages %}<{{ m.role }}> {{ m.content }} </{{ m.role }}> {% endfor %}";

/// A scratch directory holding a word-level tokenizer and a one-item dataset.
struct Fixture {
    dir: PathBuf,
}

impl Fixture {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("fg-prepare-cache-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("fixture dir");

        let words = [
            "[UNK]", "<user>", "</user>", "<model>", "</model>", "list", "the", "drive", "ok",
        ];
        let vocab: HashMap<String, u32> = words
            .iter()
            .enumerate()
            .map(|(i, w)| ((*w).to_string(), i as u32))
            .collect();
        let model = WordLevel::builder()
            .vocab(vocab.into_iter().collect())
            .unk_token("[UNK]".to_string())
            .build()
            .expect("word-level model");
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Whitespace {}));
        tokenizer
            .save(dir.join("tokenizer.json"), false)
            .expect("save tokenizer");

        let item =
            r#"{"messages":[{"role":"user","content":"list the drive"},{"role":"model","content":"ok"}],"tools":[]}"#;
        std::fs::write(dir.join("data.jsonl"), format!("{item}\n")).expect("write dataset");
        Self { dir }
    }

    fn run(&self, template: Option<&Path>) -> std::process::Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_rust-functiongemma-train"));
        cmd.arg("prepare-cache")
            .arg("--input")
            .arg(self.dir.join("data.jsonl"))
            .arg("--tokenizer")
            .arg(self.dir.join("tokenizer.json"))
            .arg("--output-dir")
            .arg(self.dir.join("cache"));
        if let Some(t) = template {
            cmd.arg("--chat-template").arg(t);
        }
        cmd.output().expect("run prepare-cache")
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn stderr(out: &std::process::Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Positive control: a readable explicit template builds the cache.
#[test]
fn readable_explicit_template_builds_the_cache() {
    let fx = Fixture::new("explicit");
    let template = fx.dir.join("custom.jinja");
    std::fs::write(&template, TEMPLATE).expect("write template");
    let out = fx.run(Some(&template));
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(fx.dir.join("cache").join("tokens.meta.json").exists());
}

/// The tokenizer directory's `chat_template.jinja` is the default.
#[test]
fn default_template_next_to_the_tokenizer_builds_the_cache() {
    let fx = Fixture::new("default");
    std::fs::write(fx.dir.join("chat_template.jinja"), TEMPLATE).expect("write template");
    let out = fx.run(None);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
}

/// A misspelt `--chat-template` fails and names the path, even when a default exists.
#[test]
fn unreadable_explicit_template_fails_and_names_it() {
    let fx = Fixture::new("misspelt");
    std::fs::write(fx.dir.join("chat_template.jinja"), TEMPLATE).expect("write default");
    let out = fx.run(Some(&fx.dir.join("misspelt.jinja")));
    assert!(!out.status.success(), "a misspelt template must not build a cache");
    assert!(stderr(&out).contains("misspelt.jinja"), "stderr: {}", stderr(&out));
    assert!(!fx.dir.join("cache").join("tokens.meta.json").exists());
}

/// With no template anywhere the command fails instead of using the fallback prompt.
#[test]
fn missing_template_fails_instead_of_using_the_fallback_prompt() {
    let fx = Fixture::new("none");
    let out = fx.run(None);
    assert!(!out.status.success(), "no template must not build a cache");
    assert!(stderr(&out).contains("chat_template.jinja"), "stderr: {}", stderr(&out));
}
