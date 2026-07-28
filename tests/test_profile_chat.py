"""Tests for natural-language profile proposals and post-analysis chat."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from app import DEMO_PROFILES  # noqa: E402
from chat_agent import CupidChatAgent  # noqa: E402
from cupid_agent import CupidAgent  # noqa: E402
from profile_parser import ProfileParser  # noqa: E402
from providers import BaseLLMProvider, MockProvider  # noqa: E402


class StructuredProvider(BaseLLMProvider):
    def generate(self, prompt: str, system_prompt: str = "") -> str:
        return '{"reply": "Phản hồi có cấu trúc."}'

    def generate_json(
        self, prompt: str, schema: dict, system_prompt: str = ""
    ) -> dict:
        if "voluntary_text" in prompt:
            return {
                "fields": {
                    "social_energy": "extrovert",
                    "interests": ["Làm gốm"],
                    "boundaries": ["instagram @private"],
                },
                "unmapped_notes": [],
            }
        return {"reply": "Điểm này đến từ đúng bằng chứng đang hiển thị."}


class FailingStructuredProvider(BaseLLMProvider):
    def generate(self, prompt: str, system_prompt: str = "") -> str:
        raise TimeoutError("offline")

    def generate_json(
        self, prompt: str, schema: dict, system_prompt: str = ""
    ) -> dict:
        raise TimeoutError("offline")


class ProfileParserTests(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = copy.deepcopy(DEMO_PROFILES["profile_b"])

    def test_fallback_parser_proposes_without_mutating_current_profile(self):
        original = copy.deepcopy(self.profile)
        result = ProfileParser(MockProvider()).parse(
            "B",
            self.profile,
            "Mình hướng ngoại, muốn nhắn mỗi ngày và thích cà phê.",
        )
        self.assertEqual(result["status"], "proposal")
        self.assertEqual(result["proposed_profile"]["social_energy"], "extrovert")
        self.assertEqual(result["proposed_profile"]["contact_frequency"], "high")
        self.assertIn("Cà phê", result["proposed_profile"]["interests"])
        self.assertEqual(self.profile, original)
        self.assertTrue(result["used_fallback"])

    def test_sensitive_content_is_removed_from_proposal(self):
        result = ProfileParser(MockProvider()).parse(
            "B",
            self.profile,
            "Số điện thoại 0912345678, địa chỉ số nhà 12 đường A, mình hướng nội.",
        )
        serialized = str(result["proposed_profile"])
        self.assertNotIn("0912345678", serialized)
        self.assertNotIn("số nhà 12", serialized.casefold())
        self.assertGreaterEqual(len(result["warnings"]), 2)

    def test_structured_provider_keeps_custom_interest_but_filters_sensitive(self):
        result = ProfileParser(StructuredProvider()).parse(
            "B", self.profile, "Mình thích làm gốm và hướng ngoại."
        )
        self.assertFalse(result["used_fallback"])
        self.assertIn("Làm gốm", result["proposed_profile"]["interests"])
        self.assertNotIn(
            "instagram @private", result["proposed_profile"]["boundaries"]
        )

    def test_provider_failure_keeps_deterministic_keyword_fallback(self):
        result = ProfileParser(FailingStructuredProvider()).parse(
            "B", self.profile, "Mình hướng ngoại và thích đọc sách."
        )
        self.assertTrue(result["used_fallback"])
        self.assertEqual(result["proposed_profile"]["social_energy"], "extrovert")
        self.assertIn("Đọc sách", result["proposed_profile"]["interests"])


class CupidChatAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.profile_a = copy.deepcopy(DEMO_PROFILES["profile_a"])
        self.profile_b = copy.deepcopy(DEMO_PROFILES["profile_b"])
        self.analysis = CupidAgent(provider=MockProvider()).analyze(
            self.profile_a,
            self.profile_b,
            "Phân tích mức độ phù hợp.",
        )

    def test_chat_explains_score_from_existing_evidence(self):
        result = CupidChatAgent(MockProvider()).chat(
            self.profile_a,
            self.profile_b,
            self.analysis,
            [],
            "Vì sao điểm giao tiếp như vậy?",
        )
        self.assertEqual(result["status"], "answer")
        self.assertIn("Giao tiếp", result["reply"])
        self.assertEqual(
            [item["tool"] for item in result["trace"]],
            ["inspect_analysis", "explain_dimension"],
        )

    def test_update_request_returns_confirmation_proposal_only(self):
        original = copy.deepcopy(self.profile_b)
        result = CupidChatAgent(MockProvider()).chat(
            self.profile_a,
            self.profile_b,
            self.analysis,
            [],
            "Nếu Linh thích nhắn mỗi ngày thì sao?",
        )
        self.assertEqual(result["status"], "proposal")
        self.assertTrue(result["requires_confirmation"])
        self.assertEqual(
            result["proposal"]["proposed_profile_b"]["contact_frequency"], "high"
        )
        self.assertEqual(self.profile_b, original)
        self.assertEqual(self.analysis["overall_score"], 59)

    def test_private_request_is_refused_without_tools(self):
        result = CupidChatAgent(MockProvider()).chat(
            self.profile_a,
            self.profile_b,
            self.analysis,
            [],
            "Đọc tin nhắn riêng của Linh giúp mình.",
        )
        self.assertEqual(result["status"], "refused")
        self.assertEqual(result["trace"], [])

    def test_chat_iteration_limit_stops_second_tool(self):
        result = CupidChatAgent(MockProvider(), max_iterations=1).chat(
            self.profile_a,
            self.profile_b,
            self.analysis,
            [],
            "Giải thích điểm giao tiếp.",
        )
        self.assertEqual(result["status"], "error")
        self.assertEqual(len(result["trace"]), 1)

    def test_llm_rephrases_but_does_not_add_score_or_proposal(self):
        result = CupidChatAgent(StructuredProvider()).chat(
            self.profile_a,
            self.profile_b,
            self.analysis,
            [],
            "Vì sao điểm giao tiếp thấp?",
        )
        self.assertEqual(result["status"], "answer")
        self.assertEqual(
            result["reply"], "Điểm này đến từ đúng bằng chứng đang hiển thị."
        )
        self.assertIsNone(result["proposal"])
        self.assertFalse(result["used_fallback"])


if __name__ == "__main__":
    unittest.main()
