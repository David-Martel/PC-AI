# Private settings

PC-AI is public, and your machine names, addresses and accounts are not. Files in this repository fall into three groups:

- **Defaults and structure** are public. The tools read them as they are, for example
  [`Config/pcai-tools.json`](../Config/pcai-tools.json).
- **Your settings** are private. The repository has an example with made-up values. Your file has the same name and
  format, and lives in your own folders.
- **Passwords and keys** go in no settings file. A settings file may name the vault entry that holds one.

## See, create and change them

```powershell
pcai-settings status                                # every file: where it is and whether it is valid
pcai-settings init fleet-inventory                  # start from the example
pcai-settings import fleet-inventory .\mine.json    # or use a file you already have
pcai-settings path fleet-inventory                  # the file to edit
```

`status` shows paths and key names but never a value, so its output is safe to share with an agent. It also points out a
second copy that no tool reads. Add `--json` for scripts. `init` never overwrites a file. `import --replace` keeps the
old one beside it as `.json.old1`.

## The files

| Name | What it holds | Example |
|---|---|---|
| `llm-config` | Models and servers for the AI commands; run `pcai-settings` inside the PC-AI folder ([below](#ai-settings)) | [`Config/llm-config.json`](../Config/llm-config.json) |
| `fleet-inventory` | Every machine you manage, with its routes and ports ([guide](networking/fleet-inventory.md)) | [`Config/fleet-inventory.example.json`](../Config/fleet-inventory.example.json) |
| `thunderbolt-peers` | Machines joined by USB4 or Thunderbolt cables ([guide](usb4/peer-networking.md)) | [`Config/thunderbolt-peers.example.json`](../Config/thunderbolt-peers.example.json) |
| `fleet-paths` | Measured network paths between machines | [`Tools/SystemScripts/Networking/fleet-paths.example.json`](../Tools/SystemScripts/Networking/fleet-paths.example.json) |
| `rdp-credentials` | Which vault entry signs in to each machine over Remote Desktop ([guide](windows-fleet-rdp.md)) | [`Tools/SystemScripts/Machine/rdp-credentials.example.json`](../Tools/SystemScripts/Machine/rdp-credentials.example.json) |
| `nuc-storage-peer` | The file share reached over a USB4 cable | [`Tools/SystemScripts/Machine/nuc-storage-peer.example.json`](../Tools/SystemScripts/Machine/nuc-storage-peer.example.json) |
| `link-names` | USB4 peers that get a short host name, with their key fingerprints; needs an administrator ([guide](../Native/pcai_core/pcai_link_names/README.md)) | [`Native/pcai_core/pcai_link_names/link-names.example.json`](../Native/pcai_core/pcai_link_names/link-names.example.json) |
| `reliability-policy` | What the reliability checks watch, and whom they alert | [`Modules/PC-AI.Reliability/fleet-reliability.policy.example.json`](../Modules/PC-AI.Reliability/fleet-reliability.policy.example.json) |

### AI settings

[`Config/llm-config.json`](../Config/llm-config.json) holds the public defaults for models and servers. To use your own,
run `pcai-settings init llm-config` and edit `Config/llm-config.local.json`. Git ignores it, and releases leave it out. Every
program then uses your copy whole, so keep every section you need. Commands that change settings, such as
`Set-LLMConfig`, save the complete result to your copy and never touch the public file.

Without a private copy, the `llm` part of the public `Config/settings.json` changes the defaults of the `PC-AI.LLM`
module. With one, the module ignores that part.

For a graphics card with 8 GB, `qwen3:8b` is a good choice for `model`, `tool_model` and `summary_model` under `ollama`.
In [40 requests that need the right tool](https://github.com/David-Martel/homeassistant/pull/283), run on December 26,
2026, it got 39, `qwen3.5:9b` 36 and `qwen3.5:4b` 34. Those were requests to a smart home, not Windows diagnostics.

The section `knowledge` names the servers behind the [memory and document search](../Native/pcai_core/pcai_knowledge/README.md)
that a local model may use. Document search is off until you set its command.

Every file is optional. A tool that needs one says so. The USB4 policies in `Config/` have no default place, because you
pass their path on the command line.

## Where the tools look

A path on the command line wins, then the environment variable, then the folders in order. The first file found is used
whole, and nothing is merged. The places still differ from file to file.
[`Config/settings-catalog.json`](../Config/settings-catalog.json) records them as they are, and `status --json` lists
the ones it searched.

## Add a setting

1. Add the example, using documentation addresses such as `192.0.2.10`.
2. Add its entry to the catalog, its row above, and its text to `EXAMPLES` in
   [`pcai_settings`](../Native/pcai_core/pcai_settings/src/lib.rs).
3. Add the private name to `.gitignore`, in case someone fills in a copy here.

The [tests](../Native/pcai_core/pcai_settings/tests/catalog.rs) fail when the catalog, this page and the tools disagree.

## Build and test

```powershell
cd Native/pcai_core
cargo build --release -p pcai_settings
cargo test -p pcai_settings
```

The program needs no checkout. Copy it to any machine and run `pcai-settings status`.
