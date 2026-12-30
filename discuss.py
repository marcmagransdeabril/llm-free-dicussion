#!/usr/bin/env python3
"""Make two kiro-cli (ACP) agents talk to each other and log the dialogue to Markdown.

Each agent runs in its own `kiro-cli acp` process with its own long-lived session.
Only the final reply text (no tool/thought chunks) is forwarded to the other agent.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

DEFAULT_MODEL = "claude-sonnet-5.5"
AGENT_NAME = "discussion"  # name derived from the installed file name


class AcpAgent:
    def __init__(self, name, model, cwd, agent=None):
        self.name = name
        self._id = 0
        self.proc = subprocess.Popen(
            ["kiro-cli", "acp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self._request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        res = self._request("session/new", {"cwd": cwd, "mcpServers": []})
        self.session_id = res["sessionId"]
        self._request("session/set_config_option",
                      {"sessionId": self.session_id, "configId": "model", "value": model})
        if agent:
            self._request("session/set_config_option",
                          {"sessionId": self.session_id, "configId": "mode", "value": agent})

    def _send(self, obj):
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", **obj}) + "\n")
        self.proc.stdin.flush()

    def _request(self, method, params, chunks=None):
        self._id += 1
        rid = self._id
        self._send({"id": rid, "method": method, "params": params})
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.name}: kiro-cli exited unexpectedly")
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "method" in msg:
                self._handle_incoming(msg, chunks)
            elif msg.get("id") == rid:
                if "error" in msg:
                    raise RuntimeError(f"{self.name}: {method} failed: {msg['error']}")
                return msg.get("result", {})

    def _handle_incoming(self, msg, chunks):
        method = msg["method"]
        if method == "session/update" and chunks is not None:
            u = msg["params"]["update"]
            if u.get("sessionUpdate") == "agent_message_chunk":
                c = u.get("content", {})
                if c.get("type") == "text":
                    chunks.append(c["text"])
        elif method == "session/request_permission":
            # Pure conversation: never allow tools.
            self._send({"id": msg["id"], "result": {"outcome": {"outcome": "cancelled"}}})
        elif "id" in msg:  # unknown agent->client request
            self._send({"id": msg["id"], "error": {"code": -32601, "message": "Method not found"}})

    def say(self, text):
        chunks = []
        self._request("session/prompt", {
            "sessionId": self.session_id,
            "prompt": [{"type": "text", "text": text}],
        }, chunks)
        return "".join(chunks).strip()

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


class OllamaAgent:
    """Agent backed by an Ollama HTTP server (/api/chat). Keeps its own message history.

    No system prompt is sent unless one is given, so the model sees only the dialogue.
    """

    def __init__(self, name, model, url, system=None, num_ctx=32768, think=False, timeout=3600,
                 max_tokens=None):
        self.name, self.model, self.url = name, model, url.rstrip("/")
        self.num_ctx, self.think, self.timeout = num_ctx, think, timeout
        self.max_tokens = max_tokens  # hard cap on reply length, enforced server-side
        self.last_truncated = False   # True if the last reply hit max_tokens
        self.history = [{"role": "system", "content": system}] if system else []

    def _post(self, req, waits=(10, 30, 90, 300)):
        """POST with retries on server errors (HTTP 5xx) and connection failures,
        e.g. the first request after the machine woke from suspend."""
        for attempt in range(len(waits) + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code < 500 or attempt == len(waits):
                    raise
                err = f"HTTP {e.code}"
            except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                if attempt == len(waits):
                    raise
                err = repr(e)
            print(f"warning: {self.name}: Ollama request failed ({err}); "
                  f"retrying in {waits[attempt]}s", file=sys.stderr)
            time.sleep(waits[attempt])

    def say(self, text):
        self.history.append({"role": "user", "content": text})
        options = {"num_ctx": self.num_ctx}
        if self.max_tokens:
            options["num_predict"] = self.max_tokens
        body = json.dumps({
            "model": self.model, "messages": self.history, "stream": False,
            "think": self.think, "options": options,
        }).encode()
        req = urllib.request.Request(f"{self.url}/api/chat", body, {"Content-Type": "application/json"})
        res = self._post(req)
        reply = res["message"]["content"].strip()
        self.last_truncated = res.get("done_reason") == "length"
        used = res.get("prompt_eval_count", 0) + res.get("eval_count", 0)
        if used > 0.9 * self.num_ctx:
            print(f"warning: {self.name} used {used}/{self.num_ctx} context tokens; "
                  "oldest turns may be dropped. Raise --num-ctx.", file=sys.stderr)
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def close(self):
        pass


def run(*cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def git_info():
    commit = run("git", "rev-parse", "HEAD")
    if not commit:
        return "unknown (no git commit)"
    branch = run("git", "rev-parse", "--abbrev-ref", "HEAD")
    dirty = " (uncommitted changes)" if run("git", "status", "--porcelain") else ""
    return f"`{commit}` on `{branch}`{dirty}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, required=True, help="number of dialog steps (replies)")
    ap.add_argument("--agent1-model", default=DEFAULT_MODEL,
                    help="Kiro model ID, or ollama:<model> to use an Ollama server (e.g. ollama:qwen3.6:35b-a3b)")
    ap.add_argument("--agent2-model", default=DEFAULT_MODEL, help="same as --agent1-model")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--num-ctx", type=int, default=32768, help="Ollama context window in tokens")
    ap.add_argument("--think", action="store_true", help="let Ollama models think (slower; thoughts are not logged)")
    ap.add_argument("--system-file", default=None,
                    help="optional system prompt for Ollama agents (default: none, no system prompt at all)")
    ap.add_argument("--prompt-file", default="INITIAL_PROMPT.md")
    ap.add_argument("--agent-file", default="agent.md",
                    help="custom agent config (Markdown with front matter) used by both agents; "
                         "'none' uses the default Kiro agent")
    ap.add_argument("--log", default=None, help="output .md (default: discussion/YYYYMMDD_HHMMSS_dialog.md)")
    a = ap.parse_args()

    prompt = Path(a.prompt_file).read_text().strip()
    now = datetime.now()
    log = Path(a.log) if a.log else Path("discussion") / f"{now:%Y%m%d_%H%M%S}_dialog.md"
    log.parent.mkdir(parents=True, exist_ok=True)
    if not a.log:  # reserve a unique name so parallel runs never share a file
        for k in range(1, 1000):
            cand = log if k == 1 else log.with_name(f"{log.stem}_{k}{log.suffix}")
            try:
                cand.open("x").close()
                log = cand
                break
            except FileExistsError:
                continue
    labels = [f"Agent 1 ({a.agent1_model})", f"Agent 2 ({a.agent2_model})"]

    models = [a.agent1_model, a.agent2_model]
    uses_kiro = any(not m.startswith("ollama:") for m in models)
    uses_ollama = any(m.startswith("ollama:") for m in models)
    system_text = Path(a.system_file).read_text().strip() if a.system_file else None

    agent_text = None
    agent_name = None
    if uses_kiro and a.agent_file.lower() != "none":
        agent_text = Path(a.agent_file).read_text().strip()
        agent_name = AGENT_NAME

    with tempfile.TemporaryDirectory(prefix="kiro-discuss-") as cwd:
        if agent_text:
            agent_dir = Path(cwd) / ".kiro" / "agents"
            agent_dir.mkdir(parents=True)
            (agent_dir / f"{AGENT_NAME}.md").write_text(agent_text + "\n")
        agents = []
        try:
            for k, m in enumerate(models, 1):
                if m.startswith("ollama:"):
                    agents.append(OllamaAgent(f"agent{k}", m[len("ollama:"):], a.ollama_url,
                                              system_text, a.num_ctx, a.think))
                else:
                    agents.append(AcpAgent(f"agent{k}", m, cwd, agent_name))
            with log.open("w") as f:
                f.write(
                    f"# Dialog {now:%Y-%m-%d %H:%M:%S}\n\n"
                    f"- Git commit: {git_info()}\n"
                    + (f"- kiro-cli: {run('kiro-cli', '--version') or 'unknown'}\n" if uses_kiro else "")
                    + (f"- Ollama: {run('ollama', '--version') or 'unknown'} at {a.ollama_url}"
                       f" (num_ctx {a.num_ctx}, think {a.think}, "
                       f"system prompt {'`' + a.system_file + '`' if system_text else 'none'})\n" if uses_ollama else "")
                    + f"- Agent 1 model: `{a.agent1_model}`\n"
                    f"- Agent 2 model: `{a.agent2_model}`\n"
                    f"- Steps: {a.n}\n"
                    f"- Prompt file: `{a.prompt_file}`\n"
                    + (f"- Agent config: {'`' + a.agent_file + '`' if agent_text else 'none (default Kiro agent)'}\n" if uses_kiro else "")
                    + f"- Command: `{' '.join(sys.argv)}`\n\n"
                    + (f"## Agent config\n\nBoth agents ran with this custom agent:\n\n````markdown\n{agent_text}\n````\n\n" if agent_text else "")
                    + (f"## System prompt (Ollama agents)\n\n````markdown\n{system_text}\n````\n\n" if system_text else "")
                    + f"## Initial prompt\n\n{prompt}\n\n---\n")
                f.flush()
                message = prompt
                for step in range(a.n):
                    i = step % 2
                    reply = agents[i].say(message)
                    f.write(f"\n## Step {step + 1}: {labels[i]}\n\n{reply}\n")
                    f.flush()
                    print(f"[{step + 1}/{a.n}] {labels[i]}: {reply[:100]!r}", file=sys.stderr)
                    message = reply
        finally:
            for ag in agents:
                ag.close()
    print(f"Log written to {log}", file=sys.stderr)


if __name__ == "__main__":
    main()
