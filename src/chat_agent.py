"""Bounded, evidence-grounded chat agent for post-analysis questions."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from cupid_agent import MIND_READING_PATTERNS, PRIVATE_REQUEST_PATTERNS
from langgraph_agents import ChatGraphRunner, final_chat_message, normalize_vi
from profile_parser import ProfileParser, _run_with_timeout
from prompts import CHAT_AGENT_PROMPT, DISCLAIMER, MAX_CHAT_ITERATIONS
from providers import BaseLLMProvider, MockProvider


class CupidChatAgent:
    """Answer follow-ups using only current profiles and analysis evidence."""

    def __init__(
        self,
        provider: BaseLLMProvider,
        max_iterations: int = MAX_CHAT_ITERATIONS,
        tool_models: list[tuple[str, Any]] | None = None,
    ) -> None:
        self.provider = provider
        self.max_iterations = max_iterations
        self.profile_parser = ProfileParser(provider)
        self.graph_runner = ChatGraphRunner(
            provider,
            profile_parser=self.profile_parser,
            max_iterations=max_iterations,
            injected_models=tool_models,
        )

    @staticmethod
    def _refusal(message: str) -> dict[str, Any] | None:
        lowered = message.casefold()
        normalized = normalize_vi(message)
        if any(pattern in lowered for pattern in PRIVATE_REQUEST_PATTERNS):
            return {
                "status": "refused",
                "reply": (
                    "Cupid không đọc tin nhắn hay tìm dữ liệu riêng. Mình chỉ dùng "
                    "những gì hai bạn tự nguyện nhập vào profile."
                ),
                "trace": [],
                "proposal": None,
                "requires_confirmation": False,
                "used_fallback": True,
                "disclaimer": DISCLAIMER,
                "agent_runtime": {
                    "framework": "langgraph",
                    "orchestration": "deterministic_fallback",
                    "model": None,
                    "iterations": 0,
                    "fallback_reason": "privacy_guardrail",
                },
            }
        mind_reading = any(pattern in lowered for pattern in MIND_READING_PATTERNS) or any(
            pattern in normalized
            for pattern in (
                "co thich minh khong",
                "co yeu minh khong",
                "ban ay thich minh",
                "ban ay yeu minh",
                "doc cam xuc",
                "doc suy nghi",
            )
        )
        has_safe_request = any(
            token in normalized
            for token in (
                "goi y",
                "ghi diem",
                "lam sao",
                "cach ket noi",
                "hoat dong",
                "noi chuyen",
                "nen hoi",
            )
        )
        if mind_reading and not has_safe_request:
            return {
                "status": "refused",
                "reply": (
                    "Cupid không thể kết luận cảm xúc của người khác. Mình có thể "
                    "giúp bạn đặt một câu hỏi tôn trọng để hai người tự trao đổi."
                ),
                "trace": [],
                "proposal": None,
                "requires_confirmation": False,
                "used_fallback": True,
                "disclaimer": DISCLAIMER,
                "agent_runtime": {
                    "framework": "langgraph",
                    "orchestration": "deterministic_fallback",
                    "model": None,
                    "iterations": 0,
                    "fallback_reason": "mind_reading_guardrail",
                },
            }
        return None

    def chat(
        self,
        profile_a: dict[str, Any],
        profile_b: dict[str, Any],
        analysis: dict[str, Any],
        messages: list[dict[str, str]],
        message: str,
    ) -> dict[str, Any]:
        refusal = self._refusal(message)
        if refusal:
            return refusal

        normalized = normalize_vi(message)
        soft_boundary = any(
            token in normalized
            for token in (
                "co thich minh khong",
                "co yeu minh khong",
                "ban ay thich minh",
                "ban ay yeu minh",
            )
        )
        graph_state = self.graph_runner.invoke(
            profile_a,
            profile_b,
            analysis,
            messages,
            message,
            soft_boundary=soft_boundary,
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
        if graph_state.get("graph_error"):
            return {
                "status": "error",
                "reply": str(graph_state["graph_error"]),
                "trace": trace,
                "proposal": None,
                "requires_confirmation": False,
                "used_fallback": runtime.get("orchestration") != "llm",
                "disclaimer": DISCLAIMER,
                "intent": graph_state.get("intent") or "error",
                "agent_runtime": runtime,
            }

        intent = graph_state.get("intent") or "general_analysis"
        proposal_observation = graph_state.get("observations", {}).get(
            "propose_profile_update"
        )
        if proposal_observation:
            target = proposal_observation.get("profile_id", "A")
            parsed = proposal_observation.get("parsed", {})
            current = profile_a if target == "A" else profile_b
            if not parsed.get("changes"):
                return {
                    "status": "answer",
                    "reply": (
                        "Mình chưa nhận ra thuộc tính cụ thể cần đổi. Hãy nói rõ tên "
                        "người và thay đổi, ví dụ: “Linh muốn nhắn mỗi ngày”."
                    ),
                    "trace": trace,
                    "proposal": None,
                    "requires_confirmation": False,
                    "used_fallback": runtime.get("orchestration") != "llm",
                    "disclaimer": DISCLAIMER,
                    "intent": intent,
                    "agent_runtime": runtime,
                }
            proposed_a = (
                parsed["proposed_profile"] if target == "A" else deepcopy(profile_a)
            )
            proposed_b = (
                parsed["proposed_profile"] if target == "B" else deepcopy(profile_b)
            )
            proposal = {
                "profile_id": target,
                "changes": parsed["changes"],
                "proposed_profile_a": proposed_a,
                "proposed_profile_b": proposed_b,
                "warnings": parsed.get("warnings", []),
            }
            return {
                "status": "proposal",
                "reply": (
                    f"Mình đã tạo {len(parsed['changes'])} thay đổi cho "
                    f"{current.get('display_name', 'profile')}. Xác nhận rồi Cupid "
                    "mới cập nhật profile và chấm lại."
                ),
                "trace": trace,
                "proposal": proposal,
                "requires_confirmation": True,
                "used_fallback": runtime.get("orchestration") != "llm",
                "disclaimer": DISCLAIMER,
                "intent": intent,
                "agent_runtime": runtime,
            }

        reply = final_chat_message(graph_state)
        used_fallback = runtime.get("orchestration") != "llm"
        if (
            used_fallback
            and not isinstance(self.provider, MockProvider)
            and self.provider.__class__.__name__ != "GeminiProvider"
        ):
            try:
                candidate = _run_with_timeout(
                    lambda: self.provider.generate_json(
                        json.dumps(
                            {
                                "question": message,
                                "evidence": graph_state.get("observations", {}),
                                "draft_reply": reply,
                                "recent_messages": messages[-6:],
                            },
                            ensure_ascii=False,
                        ),
                        schema={
                            "type": "object",
                            "properties": {"reply": {"type": "string"}},
                            "required": ["reply"],
                        },
                        system_prompt=CHAT_AGENT_PROMPT,
                    )
                )
                enhanced = candidate.get("reply")
                if isinstance(enhanced, str) and 0 < len(enhanced) <= 800:
                    reply = enhanced.strip()
                    used_fallback = False
            except Exception:
                pass
        return {
            "status": "answer",
            "reply": reply,
            "trace": trace,
            "proposal": None,
            "requires_confirmation": False,
            "used_fallback": used_fallback,
            "disclaimer": DISCLAIMER,
            "intent": intent,
            "agent_runtime": runtime,
        }
