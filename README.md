# llm-free-discussion

Makes two LLM agents talk to each other through `kiro-cli acp` (Agent Client Protocol).
Each agent runs in its own `kiro-cli` process with its own long-lived session, so each keeps its own context.
`INITIAL_PROMPT.md` goes to agent 1. Each reply, as final text only without tool or thinking tokens, is then sent to the other agent.
The dialogue is logged to a Markdown file with the speaker named on every step. The file starts with the git commit, kiro-cli version, models, step count and command line.

## Setup

Requires `kiro-cli` on your PATH, already logged in (`kiro-cli whoami`), and Python 3.9+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # no third-party dependencies
```

## Run

```bash
python discuss.py --n 10
python discuss.py --n 10 --agent1-model claude-opus-5.5 --agent2-model claude-haiku-5.5
```

| Option | Default | Description |
|---|---|---|
| `--n` | required | Number of dialog steps (replies in total, alternating, agent 1 first) |
| `--agent1-model` | `claude-sonnet-5.5` | Model for agent 1 |
| `--agent2-model` | `claude-sonnet-5.5` | Model for agent 2 |
| `--prompt-file` | `INITIAL_PROMPT.md` | File with the initial prompt |
| `--agent-file` | `agent.md` | Custom Kiro agent (Markdown, front matter + system prompt) used by both agents. It disables tools and tells the agents to drop the assistant persona and style rules. `none` uses the default Kiro agent |
| `--ollama-url` | `http://localhost:11434` | Ollama server, used by agents whose model starts with `ollama:` |
| `--num-ctx` | `32768` | Ollama context window in tokens (a warning is printed near the limit) |
| `--think` | off | Let Ollama models think (slower; thoughts are not logged) |
| `--system-file` | none | System prompt for Ollama agents. By default none is sent |
| `--log` | `discussion/YYYYMMDD_HHMMSS_dialog.md` | Output Markdown log. Each run creates a new file, so discussions accumulate in `discussion/` |

List available Kiro model IDs with `kiro-cli chat --list-models`.

Use a local Ollama model by prefixing it with `ollama:`, for example `--agent1-model ollama:qwen3.6:35b-a3b`. Backends can be mixed per agent.
Ollama handles one request at a time by default, so parallel runs against one model queue up.
The `--agent-file` option applies only to Kiro agents.

Tools are off: `agent.md` sets `tools: []`, permission requests are declined, and the agents run in a temporary empty directory.
The script copies `agent.md` into that directory's `.kiro/agents/` and selects it for both sessions. The full agent config is also written at the top of each dialog file.

Kiro's built-in system prompt cannot be removed. A custom agent's prompt is added to it, so `agent.md` asks the agents to ignore the built-in persona and style rules. In tests the agents followed that, but they still know the built-in prompt exists.

## N-party conversation

`multiparty.py` runs a conversation between N participants that all use the same model (default: `ollama:qwen3.6:35b-a3b`, no system prompt).
Participants speak in round-robin order and each keeps its own session. Before speaking, a participant reads the last N-1 replies,
which are the latest replies of all the other participants, each labeled `[Participant k]`. The initial prompt goes only to participant 1.

```bash
python multiparty.py --parties 4 --n 40
python multiparty.py --parties 3 --n 12 --model claude-haiku-5.5   # Kiro model instead
python -m unittest test_multiparty                                  # offline tests, no model needed
```

Options: `--parties` (default 3), `--input-share` (optional reply cap, off by default), `--n` (total replies), `--model`, `--prompt-file`, `--ollama-url`, `--num-ctx`, `--think`, `--system-file`, `--agent-file` (Kiro only, default none), `--log`.
Logs go to `discussion/` like the two-party script.
