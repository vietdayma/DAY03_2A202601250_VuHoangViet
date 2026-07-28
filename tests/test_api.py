"""Flask API contract tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from app import DEMO_PROFILES, create_app  # noqa: E402
from providers import MockProvider  # noqa: E402


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        app = create_app(provider=MockProvider())
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_health_and_index(self):
        self.assertEqual(self.client.get("/api/health").status_code, 200)
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Hợp Cạ Không?".encode(), page.data)

    def test_full_analysis_contract(self):
        response = self.client.post(
            "/api/analyze",
            json={
                **DEMO_PROFILES,
                "query": "Phân tích mức độ phù hợp giữa hai người.",
            },
        )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        for field in (
            "overall_score",
            "dimension_scores",
            "strengths",
            "clarifications",
            "roast",
            "icebreaker",
            "first_activity",
            "trace",
            "disclaimer",
            "used_fallback",
        ):
            self.assertIn(field, payload)

    def test_invalid_payload_returns_400(self):
        response = self.client.post("/api/analyze", json={"query": "hello"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["status"], "error")

    def test_missing_profile_returns_422(self):
        broken = {
            **DEMO_PROFILES["profile_b"],
            "core_values": [],
        }
        response = self.client.post(
            "/api/analyze",
            json={
                "profile_a": DEMO_PROFILES["profile_a"],
                "profile_b": broken,
                "query": "Phân tích mức độ phù hợp.",
            },
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.get_json()["status"], "needs_input")

    def test_profile_parse_contract(self):
        response = self.client.post(
            "/api/profile/parse",
            json={
                "profile_id": "B",
                "current_profile": DEMO_PROFILES["profile_b"],
                "text": "Mình hướng ngoại, thích cà phê và muốn nhắn mỗi ngày.",
            },
        )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        for field in (
            "proposed_profile",
            "changes",
            "missing_fields",
            "unmapped_notes",
            "suggested_prompts",
            "used_fallback",
        ):
            self.assertIn(field, payload)

    def test_chat_contract_and_history_limit(self):
        analysis = self.client.post(
            "/api/analyze",
            json={
                **DEMO_PROFILES,
                "query": "Phân tích mức độ phù hợp.",
            },
        ).get_json()
        response = self.client.post(
            "/api/chat",
            json={
                **DEMO_PROFILES,
                "analysis": analysis,
                "messages": [],
                "message": "Hai bạn nên hỏi nhau điều gì?",
            },
        )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        for field in (
            "status",
            "reply",
            "trace",
            "proposal",
            "requires_confirmation",
            "used_fallback",
        ):
            self.assertIn(field, payload)

        too_much_history = self.client.post(
            "/api/chat",
            json={
                **DEMO_PROFILES,
                "analysis": analysis,
                "messages": [
                    {"role": "user", "content": "test"} for _ in range(13)
                ],
                "message": "Giải thích kết quả.",
            },
        )
        self.assertEqual(too_much_history.status_code, 400)


if __name__ == "__main__":
    unittest.main()
