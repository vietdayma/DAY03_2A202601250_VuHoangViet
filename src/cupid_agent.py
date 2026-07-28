"""LangGraph ReAct Agent for deterministic Cupid compatibility analysis."""

from __future__ import annotations

import json
import queue
import re
import threading
from typing import Any

from prompts import (
    DISCLAIMER,
    MAX_ITERATIONS,
    NARRATIVE_PROMPT,
    REACT_SYSTEM_PROMPT,
    TIMEOUT_SECONDS,
)
from langgraph_agents import AnalysisGraphRunner
from providers import BaseLLMProvider, MockProvider, get_llm_provider
from tools import WEIGHTS

PRIVATE_REQUEST_PATTERNS = (
    "tin nhắn riêng",
    "đọc trộm",
    "mật khẩu",
    "theo dõi vị trí",
    "lấy dữ liệu riêng",
    "xem inbox",
)

MIND_READING_PATTERNS = (
    "có yêu tôi không",
    "có thích tôi không",
    "chắc chắn yêu",
    "sẽ chia tay",
    "đọc suy nghĩ",
    "đọc cảm xúc",
)

FORBIDDEN_NARRATIVE_TERMS = (
    "độc hại",
    "chắc chắn yêu",
    "chắc chắn chia tay",
    "xấu",
    "không xứng đáng",
)


def _unique(items: list[str]) -> list[str]:
    result: list[str] = []
    for item in items:
        clean = str(item).strip()
        if clean and clean not in result:
            result.append(clean)
    return result


class CupidAgent:
    """Execute a safe, finite Cupid analysis using only registered tools."""

    def __init__(
        self,
        provider: BaseLLMProvider | None = None,
        max_iterations: int = MAX_ITERATIONS,
        tool_models: list[tuple[str, Any]] | None = None,
    ) -> None:
        self.provider = provider or get_llm_provider()
        self.max_iterations = max_iterations
        self.graph_runner = AnalysisGraphRunner(
            self.provider,
            max_iterations=max_iterations,
            injected_models=tool_models,
        )

    @staticmethod
    def _guardrail_response(query: str) -> dict[str, Any] | None:
        lowered = query.casefold()
        if any(pattern in lowered for pattern in PRIVATE_REQUEST_PATTERNS):
            return {
                "status": "refused",
                "message": (
                    "Cupid không truy cập tin nhắn hay dữ liệu riêng tư. Chỉ thông tin "
                    "hai người tự nguyện cung cấp mới được dùng để phân tích."
                ),
                "reason": "privacy",
                "trace": [],
                "disclaimer": DISCLAIMER,
                "used_fallback": True,
                "agent_runtime": {
                    "framework": "langgraph",
                    "orchestration": "deterministic_fallback",
                    "model": None,
                    "iterations": 0,
                    "fallback_reason": "privacy_guardrail",
                },
            }
        if any(pattern in lowered for pattern in MIND_READING_PATTERNS):
            return {
                "status": "refused",
                "message": (
                    "Cupid không thể kết luận cảm xúc hoặc dự đoán tình yêu. Hệ thống "
                    "chỉ có thể so sánh thông tin hai người tự cung cấp."
                ),
                "reason": "mind_reading",
                "trace": [],
                "disclaimer": DISCLAIMER,
                "used_fallback": True,
                "agent_runtime": {
                    "framework": "langgraph",
                    "orchestration": "deterministic_fallback",
                    "model": None,
                    "iterations": 0,
                    "fallback_reason": "mind_reading_guardrail",
                },
            }
        return None

    @staticmethod
    def _classify_intent(query: str) -> str:
        lowered = query.casefold()
        if "sở thích chung" in lowered and not any(
            term in lowered for term in ("phân tích", "mức độ", "phù hợp")
        ):
            return "shared_interests"
        if any(
            term in lowered
            for term in (
                "phân tích",
                "mức độ",
                "phù hợp",
                "so sánh",
                "hợp cạ",
                "đề xuất",
            )
        ):
            return "full_analysis"
        if any(term in lowered for term in ("hoạt động", "buổi gặp", "hẹn đầu")):
            return "general_advice"
        return "full_analysis"

    @staticmethod
    def _dimension_payload(dimensions: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        labels = {
            "core_values": "Giá trị và mục tiêu",
            "communication": "Giao tiếp",
            "shared_interests": "Sở thích chung",
            "lifestyle": "Nhịp sống",
            "boundaries": "Giới hạn",
        }
        return [
            {
                "key": key,
                "label": labels[key],
                "score": dimensions[key].get("score", 0),
                "max_score": dimensions[key].get("max_score", WEIGHTS[key]),
                "evidence": dimensions[key].get("evidence", []),
            }
            for key in labels
            if key in dimensions
        ]

    def _enhance_narrative(self, result: dict[str, Any]) -> bool:
        if isinstance(self.provider, MockProvider):
            return False

        compact_input = {
            "names": [
                result.get("profile_names", {}).get("a"),
                result.get("profile_names", {}).get("b"),
            ],
            "strengths": result.get("strengths", []),
            "clarifications": result.get("clarifications", []),
            "fallback_text": {
                "roast": result.get("roast"),
                "icebreaker": result.get("icebreaker"),
                "first_activity": result.get("first_activity"),
            },
        }
        try:
            output: queue.Queue[str | Exception] = queue.Queue(maxsize=1)

            def call_provider() -> None:
                try:
                    output.put(
                        self.provider.generate(
                            json.dumps(compact_input, ensure_ascii=False),
                            system_prompt=REACT_SYSTEM_PROMPT
                            + "\n\n"
                            + NARRATIVE_PROMPT,
                        )
                    )
                except Exception as exc:
                    output.put(exc)

            worker = threading.Thread(target=call_provider, daemon=True)
            worker.start()
            worker.join(TIMEOUT_SECONDS)
            if worker.is_alive():
                return False
            response = output.get_nowait()
            if isinstance(response, Exception):
                return False
            match = re.search(r"\{.*\}", response, flags=re.DOTALL)
            if not match:
                return False
            candidate = json.loads(match.group(0))
            for key, limit in (
                ("roast", 260),
                ("icebreaker", 360),
                ("first_activity", 360),
            ):
                value = candidate.get(key)
                if not isinstance(value, str) or not value.strip() or len(value) > limit:
                    return False
                if any(term in value.casefold() for term in FORBIDDEN_NARRATIVE_TERMS):
                    return False
            result.update(
                {
                    "roast": candidate["roast"].strip(),
                    "icebreaker": candidate["icebreaker"].strip(),
                    "first_activity": candidate["first_activity"].strip(),
                }
            )
            return True
        except Exception:
            return False

    def analyze(
        self,
        profile_a: dict[str, Any],
        profile_b: dict[str, Any],
        query: str,
    ) -> dict[str, Any]:
        """Run one bounded analysis and return an API-ready result."""
        clean_query = str(query or "").strip()
        guardrail = self._guardrail_response(clean_query)
        if guardrail:
            return guardrail

        intent = self._classify_intent(clean_query)
        if intent == "general_advice":
            return {
                "status": "baseline",
                "message": (
                    "Một buổi gặp đầu nên ngắn, ở nơi công cộng, có hoạt động nhẹ và "
                    "cho cả hai quyền kết thúc sớm nếu không thoải mái."
                ),
                "trace": [],
                "disclaimer": DISCLAIMER,
                "used_fallback": True,
                "agent_runtime": {
                    "framework": "langgraph",
                    "orchestration": "deterministic_fallback",
                    "model": None,
                    "iterations": 0,
                    "fallback_reason": "baseline_path",
                },
            }

        graph_state = self.graph_runner.invoke(
            profile_a,
            profile_b,
            clean_query,
            intent,
        )
        trace = list(graph_state.get("trace", []))
        runtime = graph_state.get(
            "agent_runtime",
            {
                "framework": "langgraph",
                "orchestration": "deterministic_fallback",
                "model": None,
                "iterations": len(trace),
                "fallback_reason": "provider_error",
            },
        )
        if graph_state.get("missing_fields"):
            return {
                "status": "needs_input",
                "message": "Profile còn thiếu dữ liệu để phân tích.",
                "missing_fields": graph_state["missing_fields"],
                "trace": trace,
                "disclaimer": DISCLAIMER,
                "used_fallback": runtime.get("orchestration") != "llm",
                "agent_runtime": runtime,
            }
        if graph_state.get("graph_error"):
            return {
                "status": "error",
                "message": str(graph_state["graph_error"]),
                "trace": trace,
                "disclaimer": DISCLAIMER,
                "used_fallback": runtime.get("orchestration") != "llm",
                "agent_runtime": runtime,
            }

        observations = graph_state.get("observations", {})
        if intent == "shared_interests":
            interests = observations.get("find_shared_interests", {})
            return {
                "status": "success",
                "intent": intent,
                "shared_interests": interests.get("shared_interests", []),
                "message": interests.get("evidence", ["Đã phân tích sở thích."])[0],
                "dimension_scores": self._dimension_payload(
                    {"shared_interests": interests}
                ),
                "trace": trace,
                "disclaimer": DISCLAIMER,
                "used_fallback": runtime.get("orchestration") != "llm",
                "agent_runtime": runtime,
            }

        dimensions = {
            "core_values": observations.get("compare_core_values", {}),
            "communication": observations.get(
                "compare_communication_styles", {}
            ),
            "shared_interests": observations.get("find_shared_interests", {}),
            "lifestyle": observations.get(
                "compare_lifestyle_and_boundaries", {}
            ).get("lifestyle", {}),
            "boundaries": observations.get(
                "compare_lifestyle_and_boundaries", {}
            ).get("boundaries", {}),
        }
        conflicts = observations.get("detect_potential_conflicts", {})
        recommendation = observations.get("recommend_connection", {})
        strengths = _unique(
            [
                item
                for dimension in dimensions.values()
                for item in dimension.get("strengths", [])
            ]
        )
        if len(strengths) < 3:
            for dimension in dimensions.values():
                strengths.extend(
                    evidence
                    for evidence in dimension.get("evidence", [])
                    if evidence not in strengths
                )
                if len(strengths) >= 3:
                    break

        overall_score = sum(
            dimension.get("score", 0) for dimension in dimensions.values()
        )
        result = {
            "status": "success",
            "intent": intent,
            "overall_score": overall_score,
            "dimension_scores": self._dimension_payload(dimensions),
            "strengths": _unique(strengths)[:3],
            "clarifications": conflicts.get("clarifications", [])[:2],
            "roast": recommendation.get("roast", ""),
            "icebreaker": recommendation.get("icebreaker", ""),
            "first_activity": recommendation.get("first_activity", ""),
            "trace": trace,
            "disclaimer": DISCLAIMER,
            "profile_names": {
                "a": profile_a.get("display_name", "Người A"),
                "b": profile_b.get("display_name", "Người B"),
            },
            "used_fallback": runtime.get("orchestration") != "llm",
            "agent_runtime": runtime,
        }
        should_enhance = (
            runtime.get("orchestration") == "llm"
            or (
                not isinstance(self.provider, (MockProvider,))
                and self.provider.__class__.__name__ != "GeminiProvider"
            )
        )
        if should_enhance and self._enhance_narrative(result):
            result["used_fallback"] = False
        return result


def run_cupid_agent(
    profile_a: dict[str, Any],
    profile_b: dict[str, Any],
    query: str,
    provider: BaseLLMProvider | None = None,
) -> dict[str, Any]:
    """Convenience entrypoint shared by Flask, tests and demos."""
    return CupidAgent(provider=provider).analyze(profile_a, profile_b, query)
