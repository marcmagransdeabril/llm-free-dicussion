"""Offline tests for multiparty.py: what each participant reads, using a fake backend."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import multiparty


class FakeAgent:
    inbox = {}  # participant name -> list of messages it received

    def __init__(self, name, *args, **kwargs):
        self.name = name
        FakeAgent.inbox[name] = []

    last_truncated = False

    def say(self, text):
        FakeAgent.inbox[self.name].append(text)
        return f"reply-from-{self.name}-{len(FakeAgent.inbox[self.name])}"

    def close(self):
        pass


def run_main(parties, n, prompt="PROMPT"):
    FakeAgent.inbox = {}
    with tempfile.TemporaryDirectory() as d:
        pf = Path(d) / "p.md"
        pf.write_text(prompt)
        log = Path(d) / "log.md"
        argv = ["multiparty.py", "--parties", str(parties), "--n", str(n),
                "--prompt-file", str(pf), "--log", str(log)]
        with mock.patch.object(multiparty, "OllamaAgent", FakeAgent), mock.patch.object(sys, "argv", argv):
            multiparty.main()
        return FakeAgent.inbox, log.read_text()


class MultipartyTest(unittest.TestCase):
    def test_no_cap_by_default(self):
        seen = {}

        class Capture(FakeAgent):
            def __init__(self, name, *args, **kwargs):
                super().__init__(name, *args, **kwargs)
                seen[name] = kwargs.get("max_tokens")

        with tempfile.TemporaryDirectory() as d:
            pf = Path(d) / "p.md"
            pf.write_text("PROMPT")
            argv = ["multiparty.py", "--parties", "3", "--n", "3", "--prompt-file", str(pf),
                    "--log", str(Path(d) / "log.md")]
            with mock.patch.object(multiparty, "OllamaAgent", Capture), mock.patch.object(sys, "argv", argv):
                multiparty.main()
            log = (Path(d) / "log.md").read_text()
        self.assertEqual(set(seen.values()), {None})
        self.assertIn("Reply cap: none", log)

    def test_reply_cap_is_share_of_context_split_over_n_minus_1(self):
        self.assertEqual(multiparty.reply_cap(32768, 0.5, 3), 8192)
        self.assertEqual(multiparty.reply_cap(32768, 0.5, 5), 4096)
        self.assertEqual(multiparty.reply_cap(32768, 0.5, 2), 16384)
        self.assertIsNone(multiparty.reply_cap(32768, 0, 3))

    def test_cap_is_passed_to_backend_but_not_shown_to_participants(self):
        seen = {}

        class Capture(FakeAgent):
            def __init__(self, name, *args, **kwargs):
                super().__init__(name, *args, **kwargs)
                seen[name] = kwargs.get("max_tokens")

        FakeAgent.inbox = {}
        with tempfile.TemporaryDirectory() as d:
            pf = Path(d) / "p.md"
            pf.write_text("PROMPT")
            argv = ["multiparty.py", "--parties", "4", "--n", "6", "--prompt-file", str(pf),
                    "--log", str(Path(d) / "log.md"), "--num-ctx", "24000", "--input-share", "0.5"]
            with mock.patch.object(multiparty, "OllamaAgent", Capture), mock.patch.object(sys, "argv", argv):
                multiparty.main()
            log = (Path(d) / "log.md").read_text()
        self.assertEqual(set(seen.values()), {4000})  # 24000 * 0.5 / 3
        self.assertIn("Reply cap: 4000 tokens", log)
        for msgs in FakeAgent.inbox.values():
            for m in msgs:
                self.assertNotIn("token", m.lower())

    def test_three_parties_read_last_two_replies(self):
        inbox, _ = run_main(3, 7)
        p1, p2, p3 = (inbox[f"participant{k}"] for k in (1, 2, 3))
        self.assertEqual(p1[0], "PROMPT")
        # participant 2 has only one reply to read at step 2
        self.assertEqual(p2[0], "[Participant 1]\nreply-from-participant1-1")
        # participant 3 reads the last two replies, oldest first
        self.assertEqual(p3[0], "[Participant 1]\nreply-from-participant1-1\n\n[Participant 2]\nreply-from-participant2-1")
        # participant 1 (second turn) reads the other two participants
        self.assertEqual(p1[1], "[Participant 2]\nreply-from-participant2-1\n\n[Participant 3]\nreply-from-participant3-1")
        # participant 1 (third turn, step 7) again reads 2 and 3
        self.assertEqual(p1[2], "[Participant 2]\nreply-from-participant2-2\n\n[Participant 3]\nreply-from-participant3-2")

    def test_never_reads_more_than_n_minus_1_and_never_own_reply(self):
        inbox, _ = run_main(5, 20)
        for name, msgs in inbox.items():
            for m in msgs[1:] if name == "participant1" else msgs:
                self.assertLessEqual(m.count("[Participant "), 4)
                self.assertNotIn(f"[Participant {name[-1]}]", m)

    def test_log_names_speaker_each_step(self):
        _, text = run_main(4, 6)
        for step, who in enumerate([1, 2, 3, 4, 1, 2], 1):
            self.assertIn(f"## Step {step}: Participant {who} (", text)
        self.assertIn("- Parties: 4", text)


if __name__ == "__main__":
    unittest.main()
