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
from datetime import datetime
from pathlib import Path

DEFAULT_MODEL = "claude-sonnet-5.5"


class AcpAgent:
    def __init__(self, name, model, cwd):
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
    ap.add_argument("--agent1-model", default=DEFAULT_MODEL)
    ap.add_argument("--agent2-model", default=DEFAULT_MODEL)
    ap.add_argument("--prompt-file", default="INITIAL_PROMPT.md")
    ap.add_argument("--log", default=None, help="output .md (default: discussion/YYYYMMDD_HHMMSS_dialog.md)")
    a = ap.parse_args()

    prompt = Path(a.prompt_file).read_text().strip()
    now = datetime.now()
    log = Path(a.log) if a.log else Path("discussion") / f"{now:%Y%m%d_%H%M%S}_dialog.md"
    log.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"Agent 1 ({a.agent1_model})", f"Agent 2 ({a.agent2_model})"]

    with tempfile.TemporaryDirectory(prefix="kiro-discuss-") as cwd:
        agents = [AcpAgent("agent1", a.agent1_model, cwd), AcpAgent("agent2", a.agent2_model, cwd)]
        try:
            with log.open("w") as f:
                f.write(
                    f"# Dialog {now:%Y-%m-%d %H:%M:%S}\n\n"
                    f"- Git commit: {git_info()}\n"
                    f"- kiro-cli: {run('kiro-cli', '--version') or 'unknown'}\n"
                    f"- Agent 1 model: `{a.agent1_model}`\n"
                    f"- Agent 2 model: `{a.agent2_model}`\n"
                    f"- Steps: {a.n}\n"
                    f"- Prompt file: `{a.prompt_file}`\n"
                    f"- Command: `{' '.join(sys.argv)}`\n\n"
                    f"## Initial prompt\n\n{prompt}\n\n---\n")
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
