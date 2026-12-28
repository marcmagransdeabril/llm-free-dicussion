#!/usr/bin/env python3
"""N-party conversation between LLM agents that all use the same model.

Participants speak in round-robin order. Each participant keeps its own session
(its own message history). Before it speaks, it reads the last N-1 replies, which in
round-robin order are the latest replies of all the other participants, each labeled
with its speaker. The initial prompt goes only to participant 1 (as in discuss.py).

The default backend is the local Ollama server with no system prompt. A model name
without the `ollama:` prefix is treated as a Kiro model ID (via `kiro-cli acp`).
"""
import argparse
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from discuss import AcpAgent, OllamaAgent, git_info, run

DEFAULT_MODEL = "ollama:qwen3.6:35b-a3b"
AGENT_NAME = "discussion"


def reserve_log(path):
    """Create the log file under a unique name, so parallel runs never share one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for k in range(1, 1000):
        cand = path if k == 1 else path.with_name(f"{path.stem}_{k}{path.suffix}")
        try:
            cand.open("x").close()
            return cand
        except FileExistsError:
            continue
    raise RuntimeError("could not reserve a log file name")


def reply_cap(num_ctx, input_share, parties):
    """Max tokens per reply so that the N-1 replies one participant reads fit in
    `input_share` of the context window. 0 or less disables the cap."""
    if input_share <= 0:
        return None
    return max(1, int(num_ctx * input_share / (parties - 1)))


def window_message(history, n_parties):
    """The last N-1 replies, each labeled with its speaker."""
    last = history[-(n_parties - 1):]
    return "\n\n".join(f"[Participant {who}]\n{text}" for who, text in last)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parties", type=int, default=3, help="number of participants (>= 2, default 3)")
    ap.add_argument("--n", type=int, required=True, help="total number of replies (steps)")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help=f"model for every participant (default {DEFAULT_MODEL}); "
                         "use ollama:<model> for Ollama, or a plain Kiro model ID")
    ap.add_argument("--prompt-file", default="INITIAL_PROMPT.md")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--num-ctx", type=int, default=32768, help="Ollama context window in tokens")
    ap.add_argument("--input-share", type=float, default=0.0,
                    help="fraction of --num-ctx that the N-1 replies read per turn may fill; each reply is "
                         "capped at num_ctx*share/(N-1) tokens, enforced on the server and not told to the "
                         "participants (Ollama only; default 0 = no cap, nothing extra is sent)")
    ap.add_argument("--think", action="store_true", help="let Ollama models think (slower; thoughts are not logged)")
    ap.add_argument("--system-file", default=None,
                    help="optional system prompt for Ollama participants (default: none)")
    ap.add_argument("--agent-file", default="none",
                    help="custom Kiro agent file for Kiro participants (default: none, the default Kiro agent)")
    ap.add_argument("--log", default=None, help="output .md (default: discussion/YYYYMMDD_HHMMSS_dialog.md)")
    a = ap.parse_args()
    if a.parties < 2:
        ap.error("--parties must be at least 2")

    prompt = Path(a.prompt_file).read_text().strip()
    now = datetime.now()
    ollama = a.model.startswith("ollama:")
    system_text = Path(a.system_file).read_text().strip() if a.system_file and ollama else None
    agent_text = None
    if not ollama and a.agent_file.lower() != "none":
        agent_text = Path(a.agent_file).read_text().strip()

    cap = reply_cap(a.num_ctx, a.input_share, a.parties) if ollama else None
    if cap and a.think:
        print("warning: with --think, thinking tokens also count toward the reply cap", file=sys.stderr)
    if not ollama and a.input_share:
        print("warning: --input-share only applies to Ollama participants", file=sys.stderr)

    log = Path(a.log) if a.log else reserve_log(Path("discussion") / f"{now:%Y%m%d_%H%M%S}_dialog.md")
    log.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="kiro-multiparty-") as cwd:
        agents = []
        try:
            if agent_text:
                agent_dir = Path(cwd) / ".kiro" / "agents"
                agent_dir.mkdir(parents=True)
                (agent_dir / f"{AGENT_NAME}.md").write_text(agent_text + "\n")
            for k in range(1, a.parties + 1):
                if ollama:
                    agents.append(OllamaAgent(f"participant{k}", a.model[len("ollama:"):], a.ollama_url,
                                              system_text, a.num_ctx, a.think, max_tokens=cap))
                else:
                    agents.append(AcpAgent(f"participant{k}", a.model, cwd, AGENT_NAME if agent_text else None))

            with log.open("w") as f:
                f.write(
                    f"# Dialog {now:%Y-%m-%d %H:%M:%S}\n\n"
                    f"- Git commit: {git_info()}\n"
                    + (f"- Ollama: {run('ollama', '--version') or 'unknown'} at {a.ollama_url}"
                       f" (num_ctx {a.num_ctx}, think {a.think}, "
                       f"system prompt {'`' + a.system_file + '`' if system_text else 'none'})\n"
                       + (f"- Reply cap: {cap} tokens per reply (num_ctx x {a.input_share} / {a.parties - 1}), "
                          "enforced silently\n" if cap else "- Reply cap: none\n") if ollama
                       else f"- kiro-cli: {run('kiro-cli', '--version') or 'unknown'}\n"
                            f"- Agent config: {'`' + a.agent_file + '`' if agent_text else 'none (default Kiro agent)'}\n")
                    + f"- Parties: {a.parties}\n"
                    f"- Model (all participants): `{a.model}`\n"
                    f"- Steps: {a.n}\n"
                    f"- Prompt file: `{a.prompt_file}`\n"
                    f"- Reading rule: each participant reads the last {a.parties - 1} replies, labeled by speaker\n"
                    f"- Command: `{' '.join(sys.argv)}`\n\n"
                    + (f"## System prompt (Ollama participants)\n\n````markdown\n{system_text}\n````\n\n" if system_text else "")
                    + f"## Initial prompt\n\n{prompt}\n\n---\n")
                f.flush()

                history = []  # (participant number, reply text) in order
                for step in range(a.n):
                    who = step % a.parties
                    message = prompt if step == 0 else window_message(history, a.parties)
                    reply = agents[who].say(message)
                    history.append((who + 1, reply))
                    cut = getattr(agents[who], "last_truncated", False)
                    f.write(f"\n## Step {step + 1}: Participant {who + 1} ({a.model})\n\n{reply}\n"
                            + ("\n*[log note: reply was cut at the token cap]*\n" if cut else ""))
                    f.flush()
                    print(f"[{step + 1}/{a.n}] Participant {who + 1}: {reply[:100]!r}", file=sys.stderr)
        finally:
            for ag in agents:
                ag.close()
    print(f"Log written to {log}", file=sys.stderr)


if __name__ == "__main__":
    main()
