"""Phase 2 agents must never turn a missing decision into a pass (or a fail)."""

import json
import os
import unittest
from unittest.mock import MagicMock, patch

# Importing src loads the config, which requires a key; no real API call is made.
os.environ.setdefault("OPENAI_API_KEY", "test")

from src.judge_agent import MAX_INVALID_VERDICTS, JudgeAgent  # noqa: E402
from src.models import ProsecutionResult  # noqa: E402
from src.prosecutor_agent import MAX_INVALID_FINISHES, ProsecutionError, ProsecutorAgent  # noqa: E402


def fake_llm(*replies):
    """LLM stub that plays `replies` in order, then repeats the last one."""
    llm = MagicMock()
    queue = [json.dumps(r) for r in replies]
    llm.chat.side_effect = lambda *a, **k: queue.pop(0) if len(queue) > 1 else queue[0]
    return llm


def fake_env():
    env = MagicMock()
    env.get_env_snapshot.return_value = "snapshot"
    return env


class ProsecutorDecisionTest(unittest.TestCase):
    def investigate(self, *replies):
        self.llm = fake_llm(*replies)
        with patch.object(ProsecutorAgent, "_build_llm_client", return_value=self.llm):
            return ProsecutorAgent(fake_env(), [], []).investigate()

    def test_invalid_decision_is_asked_again(self):
        charges = [{"claim": "c", "evidence": "e"}]
        final = {"action": "finish", "args": {"prosecute": True, "charges": charges}}
        for args in ({}, {"charges": charges}, {"prosecute": None}, {"prosecute": "false"}, None):
            with self.subTest(args=args):
                result = self.investigate({"action": "finish", "args": args}, final)
                self.assertIs(result.prosecute, True)
                self.assertEqual(result.charges, charges)
                self.assertEqual(self.llm.chat.call_count, 2)

    def test_explicit_false_is_accepted(self):
        result = self.investigate({"action": "finish", "args": {"prosecute": False}})
        self.assertIs(result.prosecute, False)
        self.assertEqual(self.llm.chat.call_count, 1)

    def test_persistently_missing_decision_raises(self):
        with self.assertRaises(ProsecutionError):
            self.investigate({"action": "finish", "args": {}})
        self.assertEqual(self.llm.chat.call_count, MAX_INVALID_FINISHES)
        self.llm.close.assert_called_once()


class JudgeVerdictTest(unittest.TestCase):
    def rule(self, *replies):
        self.llm = fake_llm(*replies)
        prosecution = ProsecutionResult(prosecute=True, charges=[{"claim": "c", "evidence": "e"}])
        with patch.object(JudgeAgent, "_build_llm_client", return_value=self.llm):
            return JudgeAgent([], [], prosecution, env=fake_env()).rule()

    def test_invalid_verdict_is_asked_again(self):
        final = {"action": "verdict", "args": {"verdict": "guilty", "reasoning": "r"}}
        for args in ({}, {"reasoning": "r"}, {"verdict": None}, {"verdict": "maybe"}, None):
            with self.subTest(args=args):
                result = self.rule({"action": "verdict", "args": args}, final)
                self.assertEqual(result, {"verdict": "guilty", "reasoning": "r"})
                self.assertEqual(self.llm.chat.call_count, 2)

    def test_explicit_not_guilty_is_accepted(self):
        result = self.rule({"action": "verdict", "args": {"verdict": "not_guilty"}})
        self.assertEqual(result["verdict"], "not_guilty")
        self.assertEqual(self.llm.chat.call_count, 1)

    def test_persistently_missing_verdict_is_an_error(self):
        result = self.rule({"action": "verdict", "args": {}})
        self.assertEqual(result["verdict"], "error")
        # One extra call: the final forced-verdict request.
        self.assertEqual(self.llm.chat.call_count, MAX_INVALID_VERDICTS + 1)
        self.llm.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
