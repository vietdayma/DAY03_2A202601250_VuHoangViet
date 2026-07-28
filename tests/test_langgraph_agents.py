"""Regression tests proving LangGraph receives real model tool calls."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from langchain_core.messages import AIMessage  # noqa: E402

from app import DEMO_PROFILES  # noqa: E402
from chat_agent import CupidChatAgent  # noqa: E402
from cupid_agent import CupidAgent  # noqa: E402
from providers import MockProvider  # noqa: E402


def tool_call(name: str, call_id: str, **args):
    return {
        "name": name,
        "args": args,
        "id": call_id,
        "type": "tool_call",
    }


class ScriptedToolModel:
    """Small bind_tools-compatible model used without network access."""

    def __init__(
        self,
        responses=None,
        error: Exception | None = None,
        model_name: str = "gemini-test-tool-model",
    ):
        self.responses = list(responses or [])
        self.error = error
        self.model_name = model_name
        self.calls = 0
        self.bound_tool_names: set[str] = set()

    def bind_tools(self, tools):
        self.bound_tool_names.update(item.name for item in tools)
        return self

    def invoke(self, _messages):
        self.calls += 1
        if self.error:
            raise self.error
        if not self.responses:
            return AIMessage(content="Đã xong.")
        response = self.responses.pop(0)
        response.response_metadata["model_name"] = self.model_name
        return response


def full_analysis_script(premature=False):
    responses = []
    if premature:
        responses.append(AIMessage(content="Tôi đoán hai bạn khá hợp."))
    responses.extend(
        [
            AIMessage(
                content="",
                tool_calls=[
                    tool_call("get_user_profile", "a-get", user_id="A"),
                    tool_call("validate_profile", "a-check", user_id="A"),
                    tool_call("get_user_profile", "b-get", user_id="B"),
                    tool_call("validate_profile", "b-check", user_id="B"),
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    tool_call("compare_core_values", "core"),
                    tool_call("compare_communication_styles", "communication"),
                    tool_call("find_shared_interests", "interests"),
                    tool_call(
                        "compare_lifestyle_and_boundaries", "lifestyle-boundaries"
                    ),
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[tool_call("detect_potential_conflicts", "conflicts")],
            ),
            AIMessage(
                content="",
                tool_calls=[tool_call("recommend_connection", "recommendation")],
            ),
            AIMessage(content="Đã phân tích đủ evidence từ các tool."),
        ]
    )
    return responses


class LangGraphAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.profile_a = copy.deepcopy(DEMO_PROFILES["profile_a"])
        self.profile_b = copy.deepcopy(DEMO_PROFILES["profile_b"])

    def test_model_tool_calls_reach_toolnode_and_return_to_model(self):
        model = ScriptedToolModel(full_analysis_script())
        result = CupidAgent(
            provider=MockProvider(),
            tool_models=[("gemini-test-tool-model", model)],
        ).analyze(
            self.profile_a,
            self.profile_b,
            "Phân tích mức độ phù hợp.",
        )
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["overall_score"], 59)
        self.assertEqual(result["agent_runtime"]["framework"], "langgraph")
        self.assertEqual(result["agent_runtime"]["orchestration"], "llm")
        self.assertEqual(result["agent_runtime"]["model"], "gemini-test-tool-model")
        self.assertEqual(len(result["trace"]), 10)
        self.assertTrue(
            all(item["decision_source"] == "llm" for item in result["trace"])
        )
        self.assertIn("compare_core_values", model.bound_tool_names)
        self.assertGreaterEqual(model.calls, 3)

    def test_verifier_rejects_premature_final_answer(self):
        model = ScriptedToolModel(full_analysis_script(premature=True))
        result = CupidAgent(
            provider=MockProvider(),
            tool_models=[("gemini-test-tool-model", model)],
        ).analyze(
            self.profile_a,
            self.profile_b,
            "Phân tích mức độ phù hợp.",
        )
        self.assertEqual(result["status"], "success")
        self.assertEqual(len(result["trace"]), 10)
        self.assertGreaterEqual(model.calls, 4)

    def test_duplicate_calls_in_one_parallel_batch_execute_once(self):
        script = full_analysis_script()
        script[-2] = AIMessage(
            content="",
            tool_calls=[
                tool_call("recommend_connection", "recommendation-1"),
                tool_call("recommend_connection", "recommendation-2"),
            ],
        )
        model = ScriptedToolModel(script)
        result = CupidAgent(
            provider=MockProvider(),
            tool_models=[("gemini-test-tool-model", model)],
        ).analyze(
            self.profile_a,
            self.profile_b,
            "Phân tích mức độ phù hợp.",
        )
        self.assertEqual(result["status"], "success")
        self.assertEqual(
            [item["tool"] for item in result["trace"]].count(
                "recommend_connection"
            ),
            1,
        )

    def test_primary_failure_uses_online_fallback_model(self):
        primary = ScriptedToolModel(
            error=RuntimeError("429 quota"), model_name="gemini-2.5-pro"
        )
        flash = ScriptedToolModel(
            full_analysis_script(), model_name="gemini-2.5-flash"
        )
        result = CupidAgent(
            provider=MockProvider(),
            tool_models=[
                ("gemini-2.5-pro", primary),
                ("gemini-2.5-flash", flash),
            ],
        ).analyze(
            self.profile_a,
            self.profile_b,
            "Phân tích mức độ phù hợp.",
        )
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["agent_runtime"]["orchestration"], "llm")
        self.assertEqual(result["agent_runtime"]["model"], "gemini-2.5-flash")
        self.assertEqual(result["agent_runtime"]["fallback_reason"], "quota")

    def test_no_models_runs_same_langgraph_with_labelled_offline_calls(self):
        result = CupidAgent(provider=MockProvider()).analyze(
            self.profile_a,
            self.profile_b,
            "Phân tích mức độ phù hợp.",
        )
        self.assertEqual(result["status"], "success")
        self.assertEqual(
            result["agent_runtime"]["orchestration"], "deterministic_fallback"
        )
        self.assertTrue(
            all(
                item["decision_source"] == "deterministic_fallback"
                for item in result["trace"]
            )
        )


class LangGraphChatTests(unittest.TestCase):
    def setUp(self):
        self.profile_a = copy.deepcopy(DEMO_PROFILES["profile_a"])
        self.profile_b = copy.deepcopy(DEMO_PROFILES["profile_b"])
        self.analysis = CupidAgent(provider=MockProvider()).analyze(
            self.profile_a,
            self.profile_b,
            "Phân tích mức độ phù hợp.",
        )

    def test_mixed_emotion_question_gets_boundary_and_respectful_tips(self):
        result = CupidChatAgent(MockProvider()).chat(
            self.profile_a,
            self.profile_b,
            self.analysis,
            [],
            "Không rõ bạn ấy thích mình ko, làm sao ghi điểm?",
        )
        self.assertEqual(result["status"], "answer")
        self.assertEqual(result["intent"], "connection_tips")
        self.assertIn("không thể biết chắc", result["reply"].casefold())
        self.assertIn("Board game", result["reply"])
        self.assertNotIn("Nhịp sống: 6/15", result["reply"])
        self.assertEqual(
            [item["tool"] for item in result["trace"]],
            ["inspect_analysis", "suggest_connection_tips"],
        )

    def test_activity_followup_avoids_previous_options(self):
        first = CupidChatAgent(MockProvider()).chat(
            self.profile_a,
            self.profile_b,
            self.analysis,
            [],
            "Gợi ý một hoạt động vui hơn.",
        )
        second = CupidChatAgent(MockProvider()).chat(
            self.profile_a,
            self.profile_b,
            self.analysis,
            [
                {"role": "user", "content": "Gợi ý một hoạt động vui hơn."},
                {
                    "role": "assistant",
                    "content": first["reply"],
                    "intent": first["intent"],
                },
            ],
            "Còn cái khác ko?",
        )
        self.assertEqual(second["intent"], "activity_options")
        first_lines = {line for line in first["reply"].splitlines() if ". " in line}
        second_lines = {line for line in second["reply"].splitlines() if ". " in line}
        self.assertTrue(first_lines.isdisjoint(second_lines))

    def test_llm_drives_chat_toolnode(self):
        model = ScriptedToolModel(
            [
                AIMessage(
                    content="",
                    tool_calls=[tool_call("inspect_analysis", "inspect")],
                ),
                AIMessage(
                    content="",
                    tool_calls=[tool_call("suggest_connection_tips", "tips")],
                ),
                AIMessage(
                    content=(
                        "Hãy bắt đầu từ sở thích chung và hỏi nhịp liên lạc "
                        "mà cả hai thấy thoải mái."
                    )
                ),
            ]
        )
        result = CupidChatAgent(
            MockProvider(),
            tool_models=[("gemini-test-tool-model", model)],
        ).chat(
            self.profile_a,
            self.profile_b,
            self.analysis,
            [],
            "Làm sao để kết nối tự nhiên hơn?",
        )
        self.assertEqual(result["status"], "answer")
        self.assertEqual(result["agent_runtime"]["orchestration"], "llm")
        self.assertEqual(
            [item["tool"] for item in result["trace"]],
            ["inspect_analysis", "suggest_connection_tips"],
        )
        self.assertTrue(
            all(item["decision_source"] == "llm" for item in result["trace"])
        )


if __name__ == "__main__":
    unittest.main()
