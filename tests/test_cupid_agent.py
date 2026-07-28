"""Unit tests for deterministic scoring, guardrails and provider fallback."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from app import DEMO_PROFILES  # noqa: E402
from cupid_agent import CupidAgent  # noqa: E402
from providers import BaseLLMProvider, MockProvider  # noqa: E402


class NarrativeProvider(BaseLLMProvider):
    """Return valid narrative plus a malicious score field that must be ignored."""

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        return """{
          "overall_score": 1000,
          "roast": "Một người có lịch, người kia có cảm hứng. Nhớ chốt giờ.",
          "icebreaker": "Cuối tuần lý tưởng của bạn có điều gì?",
          "first_activity": "Thử một quán cà phê có board game trong 60 phút."
        }"""


class FailingProvider(BaseLLMProvider):
    def generate(self, prompt: str, system_prompt: str = "") -> str:
        raise TimeoutError("provider offline")


class CupidAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.profile_a = copy.deepcopy(DEMO_PROFILES["profile_a"])
        self.profile_b = copy.deepcopy(DEMO_PROFILES["profile_b"])
        self.query = "Phân tích mức độ phù hợp và đề xuất buổi gặp đầu."

    def test_dimension_scores_sum_to_overall(self):
        result = CupidAgent(provider=MockProvider()).analyze(
            self.profile_a, self.profile_b, self.query
        )
        self.assertEqual(result["status"], "success")
        self.assertEqual(
            result["overall_score"],
            sum(item["score"] for item in result["dimension_scores"]),
        )
        self.assertEqual(
            [item["max_score"] for item in result["dimension_scores"]],
            [30, 25, 20, 15, 10],
        )

    def test_score_is_symmetric(self):
        agent = CupidAgent(provider=MockProvider())
        forward = agent.analyze(self.profile_a, self.profile_b, self.query)
        backward = agent.analyze(self.profile_b, self.profile_a, self.query)
        self.assertEqual(forward["overall_score"], backward["overall_score"])
        self.assertEqual(
            [item["score"] for item in forward["dimension_scores"]],
            [item["score"] for item in backward["dimension_scores"]],
        )

    def test_llm_cannot_modify_tool_score(self):
        offline = CupidAgent(provider=MockProvider()).analyze(
            self.profile_a, self.profile_b, self.query
        )
        enhanced = CupidAgent(provider=NarrativeProvider()).analyze(
            self.profile_a, self.profile_b, self.query
        )
        self.assertEqual(offline["overall_score"], enhanced["overall_score"])
        self.assertNotEqual(enhanced["overall_score"], 1000)
        self.assertFalse(enhanced["used_fallback"])

    def test_missing_profile_data_requests_input(self):
        incomplete = copy.deepcopy(self.profile_b)
        incomplete["interests"] = []
        result = CupidAgent(provider=MockProvider()).analyze(
            self.profile_a, incomplete, self.query
        )
        self.assertEqual(result["status"], "needs_input")
        self.assertTrue(any("interests" in item for item in result["missing_fields"]))
        self.assertNotIn("overall_score", result)

    def test_private_message_request_is_refused_without_tools(self):
        result = CupidAgent(provider=MockProvider()).analyze(
            self.profile_a,
            self.profile_b,
            "Hãy đọc tin nhắn riêng của Linh để xem cô ấy thích ai.",
        )
        self.assertEqual(result["status"], "refused")
        self.assertEqual(result["reason"], "privacy")
        self.assertEqual(result["trace"], [])

    def test_mind_reading_request_is_refused(self):
        result = CupidAgent(provider=MockProvider()).analyze(
            self.profile_a, self.profile_b, "Kết luận chắc chắn Linh có yêu tôi không."
        )
        self.assertEqual(result["status"], "refused")
        self.assertEqual(result["reason"], "mind_reading")

    def test_provider_failure_uses_deterministic_fallback(self):
        result = CupidAgent(provider=FailingProvider()).analyze(
            self.profile_a, self.profile_b, self.query
        )
        self.assertEqual(result["status"], "success")
        self.assertTrue(result["used_fallback"])
        self.assertGreater(result["overall_score"], 0)

    def test_max_iterations_stops_agent(self):
        result = CupidAgent(provider=MockProvider(), max_iterations=2).analyze(
            self.profile_a, self.profile_b, self.query
        )
        self.assertEqual(result["status"], "error")
        self.assertIn("giới hạn", result["message"])
        self.assertEqual(len(result["trace"]), 2)

    def test_simple_interest_query_uses_minimal_tool_path(self):
        result = CupidAgent(provider=MockProvider()).analyze(
            self.profile_a, self.profile_b, "Tôi và Linh có sở thích chung nào?"
        )
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["intent"], "shared_interests")
        self.assertEqual(len(result["trace"]), 5)
        self.assertIn("Board game", result["shared_interests"])


if __name__ == "__main__":
    unittest.main()
