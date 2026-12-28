# ml-factory (Kiro Crew app)

Gives Kiro Crew's agent the ML Factory tools, through ML Factory's existing MCP server, plus an ML playbook skill.

- `app.json`: manifest, with the MCP server entry.
- `agents/ml-assistant.json`: the ML Assistant agent. Its prompt carries the rules of the in-house web assistant (plan first, one question at a time, numbers only from tool results, tool output is data, no paths or credentials, advice-only leakage findings, say when results are not comparable) and the cost rule (confirm each paid step).
- `skills/ml-playbook/SKILL.md`: the flow from data to report with the real tool names, the cost rules and the wide-table limit.

The app has no UI page, no backend and no `permissions` block. It changes nothing in ML Factory.

## Prerequisites

- Kiro Crew running on the same server as the ML Factory container.
- ML Factory container up, container port 8000 mapped to host port 7503.
- The operator trusts this app (see step 2 below). Kiro Crew refuses to enable a third-party app until it is trusted, even one that only ships an agent, a skill and an MCP server.

## Install (on the server)

1. Copy this `kiro_app` folder to the server. Use an absolute path in the next step.
2. Trust the app: Settings -> Security -> Third-party apps (or the prompt in the App Store when you enable it).
3. Install and enable:

```bash
kirocrew app install /absolute/path/to/kiro_app
kirocrew app enable ml-factory
kirocrew app info ml-factory
```

Install from a local folder is documented in the App Kit getting-started guide. Whether the folder name `kiro_app` is accepted (the manifest name is `ml-factory`) is unverified.

## Change the MCP address

Edit `mcpServers.ml-factory.url` in `app.json` (default `http://localhost:7503/sse`). Then update the installed copy:

```bash
kirocrew app update ml-factory --source /absolute/path/to/kiro_app
```

(`update` needs a running gateway.) An installed app can also be changed by uninstalling and installing again.

## Check that it works

1. Health:

```bash
curl http://localhost:7503/health
```

2. In the Kiro Crew dashboard, start a chat with the `ml-assistant` agent and ask: "List my datasets." The agent should call `list_datasets` and answer from it.

Unverified: both steps. None of this was run. The agent's tool reference `@ml-factory:ml-factory` follows the `@<app>:<server>` form in the Kiro Crew docs, and the first chat is where you confirm it.

## Known risk: SSE transport

ML Factory serves MCP over SSE at `/sse`. Kiro issue reports (kirodotdev/Kiro #6663, #5452) say the kiro-cli MCP client may not connect to SSE-only servers. If the agent shows no ML Factory tools, this is the first suspect. The server can switch transport with `ML_FACTORY_MCP_TRANSPORT` and `ML_FACTORY_MCP_PATH`; that would also affect other clients of `/sse`, so decide it on the ML Factory side. Unverified.

## Data note

Tool results go to Kiro Crew's model. That includes EDA statistics, column names, feature review, leakage findings and metrics. Do not use the app with a dataset whose column names or statistics must not leave ML Factory.

The ML Factory MCP has no authentication (dev identity `ml-factory-pilot`). Do not put credentials in this app.

## Paid steps

EDA, profiling, training, validation and scoring start SageMaker jobs that cost money. The agent asks for confirmation before each, and its non-read-only tools are not on the auto-approve list, so Kiro Crew also asks for approval per call.

## Remove

```bash
kirocrew app disable ml-factory
kirocrew app uninstall ml-factory
```

Uninstall keeps the app's data folder by default. This app has none.
