//! `pcai-settings`: see, create and import the private settings files that PC-AI tools read.
//!
//! Guide: `docs/settings.md`. The rules are in the library.

use pcai_settings::{catalog, Report, Setting, State};
use std::process::ExitCode;

const USAGE: &str = "\
Usage:
  pcai-settings status [--json]                 every settings file: where it is and whether it is valid
  pcai-settings init <name>                     create a private file from the example, never over another one
  pcai-settings import <name> <file> [--replace]  use an existing file; --replace keeps the old one beside it
  pcai-settings path <name>                     print the file in use

Values are never printed. Exit: 0 done; 1 a file is invalid, missing or was not written; 2 bad usage.";

fn print_status(reports: &[Report], settings: &[Setting]) {
    let width = settings.iter().map(|setting| setting.name.len()).max().unwrap_or(0);
    for (report, setting) in reports.iter().zip(settings) {
        let (state, detail) = match (report.state, &report.path) {
            (State::Ok, Some(path)) => ("ok", path.display().to_string()),
            (State::Invalid, Some(path)) => ("INVALID", path.display().to_string()),
            (State::NotUsedHere, _) => ("not used", "on this system".to_owned()),
            _ => ("not set", format!("to create it: pcai-settings init {}", report.name)),
        };
        println!("{:width$}  {state:8}  {detail}", report.name);
        println!(
            "{:width$}            {}. Read by {}.",
            "", report.purpose, setting.read_by
        );
        for note in &report.notes {
            println!("{:width$}            - {note}", "");
        }
        if let (State::Ok, Some(command)) = (report.state, &setting.full_check) {
            println!("{:width$}            - full check: {command}", "");
        }
    }
}

/// The PC-AI folder around the current one. The variable `PCAI_ROOT` wins over it, as in the other tools.
fn pcai_root() -> Option<std::ffi::OsString> {
    let current = std::env::current_dir().ok()?;
    let root = current.ancestors().find(|folder| folder.join("PC-AI.ps1").is_file())?;
    Some(root.into())
}

fn run(args: &[&str]) -> Result<ExitCode, String> {
    let env = |name: &str| std::env::var_os(name).or_else(|| (name == "PCAI_ROOT").then(pcai_root).flatten());
    let windows = cfg!(windows);
    let settings = catalog();
    let find = |name: &str| {
        settings.iter().find(|setting| setting.name == name).ok_or_else(|| {
            let names: Vec<_> = settings.iter().map(|setting| setting.name.as_str()).collect();
            format!("no setting is called {name:?}. Choose one of: {}", names.join(", "))
        })
    };
    match args {
        ["status"] | ["status", "--json"] => {
            let reports: Vec<_> = settings.iter().map(|setting| setting.report(windows, &env)).collect();
            if args.len() == 2 {
                let text = serde_json::to_string_pretty(&reports).map_err(|error| error.to_string())?;
                println!("{text}");
            } else {
                print_status(&reports, &settings);
            }
            let invalid = reports.iter().any(|report| report.state == State::Invalid);
            return Ok(ExitCode::from(u8::from(invalid)));
        }
        ["path", name] => {
            let report = find(name)?.report(windows, &env);
            let path = report.path.ok_or_else(|| format!("{name} is not set"))?;
            println!("{}", path.display());
        }
        ["init", name] => {
            let setting = find(name)?;
            let path = setting.store(setting.example_text(), false, windows, &env)?;
            println!(
                "Created {} from the example. Replace its sample values.",
                path.display()
            );
        }
        ["import", name, file] | ["import", name, file, "--replace"] => {
            let text = std::fs::read_to_string(file).map_err(|error| format!("{file}: {error}"))?;
            let path = find(name)?.store(&text, args.len() == 4, windows, &env)?;
            println!("Stored {}", path.display());
        }
        _ => {
            eprintln!("{USAGE}");
            return Ok(ExitCode::from(2));
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args_os()
        .skip(1)
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    if matches!(args[..], ["-h" | "--help" | "help"]) {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    run(&args).unwrap_or_else(|message| {
        eprintln!("pcai-settings: {message}");
        ExitCode::FAILURE
    })
}
