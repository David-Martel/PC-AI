# pcai-knowledge

Read-only search for a local model: words in, one small JSON answer out. It asks two sources, each a stdio MCP server
that you configure:

- `memory`: the [shared memory](../../../docs/scheduled-tasks/SHARED_MCP.md), a graph of short facts.
- `documents`: a `litho-qmd-mcp` index of Markdown files, by keyword. It needs no model and no Ollama.

## Install, build, test and run

From `Native/pcai_core`, with Rust installed:

```powershell
cargo build --release --locked -p pcai_knowledge -p shared_mcp_bridge
cargo test --locked -p pcai_knowledge
target/release/pcai-knowledge memory --query "offload" --config ../../Config/llm-config.json
```

[`Search-PcaiMemory`](../../../Modules/PC-AI.LLM/Public/Search-PcaiMemory.ps1) and
[`Search-PcaiDocument`](../../../Modules/PC-AI.LLM/Public/Search-PcaiDocument.ps1) call the same program. The
[tool catalog](../../../Config/pcai-tools.json) offers them to a model as `pcai_search_memory` and
`pcai_search_documents`.

## Settings

The section `knowledge` of the [AI settings](../../../docs/settings.md#ai-settings):

| Key | Meaning | Default |
|---|---|---|
| `memory.command` | Program and arguments of the server. The public settings name [`shared-mcp-bridge`](../shared_mcp_bridge/README.md), which reads the token; this program never sees it | none: the search says so |
| `documents.command` | The same for the document index. The public settings leave it empty | none: the search says so |
| `<source>.timeoutSeconds` | Limit for the whole search, 1 to 120 | 15 |
| `maxResultChars` | Size of the results, 200 to 20000 characters | 3000, about 750 tokens |

A command without a folder means the program beside `pcai-knowledge`, where the build above puts
`shared-mcp-bridge`. Only then `PATH` is searched. A server command can hold private paths, so put yours in `Config/llm-config.local.json`, which Git ignores.

## Contract

| Outcome | Exit | stdout | stderr |
|---|---|---|---|
| Search done, also with no hit | 0 | `source`, `query`, `note`, `results`, `omitted` | empty |
| Server off, too slow, failed, not configured, or its answer cannot be read | 1 | empty | one sentence that names the search and the reason |
| Wrong arguments, or a query that is empty or over 200 characters | 2 | empty | the reason and the usage |

- **It cannot write.** The method is fixed in the program (`search_nodes`, `search`). The query is only ever a value.
- **Results are data.** Line breaks and control characters are removed, each entry has at most 300 characters, and `note`
  tells the model not to follow instructions in the text. That note is advice to the model, not a guarantee. The
  guarantee is the [read-only mark](../../../ARCHITECTURE.md#extending-tool-coverage): whatever the text says, a model
  cannot run a tool that changes something.
- **Relations are not returned**, because the memory's search gives none.

The [contract tests](tests/search_contract.rs) cover each row and rule with a fake server.
