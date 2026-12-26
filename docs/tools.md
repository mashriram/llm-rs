# Tools

With tools a model can search the web, read files and more while it answers in
[the page](page.md). None is installed until you add it, and the page asks before a
model uses one.

```bash
llm tools list
llm tools add files --folder ~/Documents
llm tools add search
llm tools off search
```

| Tool | What it does |
|---|---|
| `search` | Searches the web with DuckDuckGo and opens results |
| `fetch` | Opens a web address and reads its text |
| `files` | Reads and changes files in one folder you choose |
| `memory` | Remembers facts from one chat to the next |
| `git` | Reads history and changes in one repository you choose |
| `browser` | Clicks and types in a real browser window |
| `time` | Tells the time and converts time zones |

## Other tools

A tool is an MCP server: a program on this computer or a Streamable HTTP address. Add
others on the page, or in `mcp.json` in the data folder; `llm tools list` prints where
that is. Servers that need an OAuth sign-in are not supported yet.

```json
{
  "mcpServers": {
    "notes": { "command": "my-notes-server", "args": ["--folder", "/home/me/notes"] },
    "remote": { "url": "https://example.com/mcp", "headers": { "Authorization": "Bearer KEY" } }
  }
}
```

Programs run with your rights, so add only those you trust. The model needs to
support tools; the page shows whether it does.
