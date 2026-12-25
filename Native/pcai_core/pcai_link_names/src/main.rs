//! `pcai-link-names`: give each verified USB4 peer a `<name>-tb` host name on this Windows computer.

use anyhow::{bail, Context, Result};
use pcai_link_names::{address, render, Map};
use serde_json::{json, Value};

/// Reads one observation and a hosts text from stdin and prints the result. It never touches the system file.
fn fixture() -> Result<Value> {
    let data: Value = serde_json::from_reader(std::io::stdin())?;
    let name = data["name"].as_str().context("name")?;
    let peers = Map::from([(name.into(), address(name, &data["observation"])?)]);
    let hosts = data["hosts"].as_str().context("hosts")?;
    Ok(json!({"hosts": render(hosts, &peers, &[])?}))
}

#[cfg(windows)]
use pcai_link_names::windows::reconcile;

#[cfg(not(windows))]
fn reconcile(_apply: bool) -> Result<Value> {
    bail!("runs on Windows only")
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let result = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["--fixture"] => fixture()?,
        ["--check"] => reconcile(false)?,
        ["--apply"] => reconcile(true)?,
        _ => bail!("use --check or --apply"),
    };
    println!("{result}");
    Ok(())
}
