"""Real LangGraph orchestration for Cupid analysis and follow-up chat.

The online path is driven by Gemini function calling:
AIMessage(tool_calls) -> ToolNode -> ToolMessage -> model.
If every configured model fails, an explicitly labelled offline planner emits
the same kind of tool calls so the classroom demo can still finish.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
import uuid
from copy import deepcopy
from typing import Any, Literal

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool, tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, ToolRuntime

from profile_parser import ProfileParser
from providers import BaseLLMProvider, GeminiProvider
from tools import (
    CONTACT_LABELS,
    ENERGY_LABELS,
    PLANNING_LABELS,
    STYLE_LABELS,
    compare_communication_styles,
    compare_core_values,
    compare_lifestyle_and_boundaries,
    detect_potential_conflicts,
    find_shared_interests,
    get_user_profile,
    recommend_connection,
    validate_profile,
)


ANALYSIS_TOOL_LABELS = {
    "get_user_profile": "Đang lấy profile",
    "validate_profile": "Đang kiểm tra dữ liệu",
    "compare_core_values": "Đang so sánh giá trị",
    "compare_communication_styles": "Đang đối chiếu giao tiếp",
    "find_shared_interests": "Đang tìm sở thích chung",
    "compare_lifestyle_and_boundaries": "Đang kiểm tra nhịp sống và giới hạn",
    "detect_potential_conflicts": "Đang tìm điểm cần làm rõ",
    "recommend_connection": "Đang tạo gợi ý kết nối",
}

CHAT_TOOL_LABELS = {
    "inspect_analysis": "Đọc kết quả hiện tại",
    "explain_dimension": "Giải thích một chiều điểm",
    "rank_dimensions": "Xếp hạng các chiều",
    "suggest_connection_tips": "Tạo cách kết nối tôn trọng",
    "recommend_activity_options": "Tạo hoạt động thay thế",
    "suggest_conversation_topics": "Tạo chủ đề trò chuyện",
    "propose_profile_update": "Tạo bản thay đổi profile",
}

DIMENSION_LABELS = {
    "core_values": "Giá trị và mục tiêu",
    "communication": "Giao tiếp",
    "shared_interests": "Sở thích chung",
    "lifestyle": "Nhịp sống",
    "boundaries": "Giới hạn",
}

ANALYSIS_REQUIRED = (
    "get_user_profile:A",
    "validate_profile:A",
    "get_user_profile:B",
    "validate_profile:B",
    "compare_core_values",
    "compare_communication_styles",
    "find_shared_interests",
    "compare_lifestyle_and_boundaries",
    "detect_potential_conflicts",
    "recommend_connection",
)

SHARED_INTEREST_REQUIRED = (
    "get_user_profile:A",
    "validate_profile:A",
    "get_user_profile:B",
    "validate_profile:B",
    "find_shared_interests",
)

ANALYSIS_SYSTEM_PROMPT = """Bạn là bộ điều phối Cupid Agent chạy trong LangGraph.
Bạn phải dùng tool để lấy evidence; không được tự tính hay sửa điểm.

Với phân tích đầy đủ, lần lượt bảo đảm:
1) lấy và validate cả profile A/B;
2) gọi đủ bốn scoring tool (tool lifestyle trả hai chiều);
3) phát hiện điểm cần làm rõ;
4) tạo recommendation.

Graph chỉ mở các tool hợp lệ cho pha hiện tại. Có thể gọi song song các tool
độc lập đang được cung cấp, nhưng không gọi lại cùng tool với cùng args.
Khi tool trả lỗi hoặc thiếu dữ liệu, dừng và giải thích ngắn. Khi đủ evidence,
trả một câu xác nhận ngắn, không tiết lộ suy luận nội bộ.
"""

CHAT_SYSTEM_PROMPT = """Bạn là Cupid Agent sau màn reveal, chạy trong LangGraph.
Hãy tự chọn tool phù hợp để trả lời câu hỏi từ evidence hiện tại.

Quy tắc:
- Luôn gọi ít nhất một tool; câu cụ thể nên gọi inspect_analysis trước rồi tool chuyên biệt.
- Không tự tạo hoặc sửa điểm. Không suy đoán cảm xúc của người khác.
- Không đưa mẹo thao túng, gây ghen hay xâm phạm riêng tư.
- Câu hỏi lẫn suy đoán cảm xúc và một yêu cầu an toàn: nêu giới hạn rồi vẫn giúp
  phần an toàn bằng evidence.
- Thay đổi profile chỉ qua propose_profile_update và luôn cần người dùng xác nhận.
- Trả lời tiếng Việt tự nhiên, tối đa 550 ký tự, có thể dùng 2-3 dòng đánh số.
- Không dùng Markdown như **, heading hoặc code fence vì UI hiển thị plain text.
- Không tiết lộ chain-of-thought.
"""


def _json_content(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _parse_tool_content(content: Any) -> dict[str, Any]:
    if isinstance(content, dict):
        return content
    if isinstance(content, list):
        texts = [
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict)
        ]
        content = "".join(texts)
    try:
        parsed = json.loads(str(content))
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except (TypeError, ValueError, json.JSONDecodeError):
        return {"value": str(content)}


def _message_text(message: AIMessage | BaseMessage | None) -> str:
    if message is None:
        return ""
    text_property = getattr(message, "text", None)
    if isinstance(text_property, str) and text_property.strip():
        return text_property.strip()
    content = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            str(block.get("text", "")).strip()
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ).strip()
    return str(content).strip()


def _runtime(
    orchestration: str,
    model: str | None,
    iterations: int,
    fallback_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "framework": "langgraph",
        "orchestration": orchestration,
        "model": model,
        "iterations": iterations,
        "fallback_reason": fallback_reason,
    }


def _error_category(exc: Exception) -> str:
    text = str(exc).casefold()
    if "429" in text or "resource_exhausted" in text or "quota" in text:
        return "quota"
    if "timeout" in text or "timed out" in text or "thời gian" in text:
        return "timeout"
    if "404" in text or "not found" in text or "model" in text and "không" in text:
        return "model_unavailable"
    if any(token in text for token in ("network", "connect", "dns", "name resolution")):
        return "network"
    if any(token in text for token in ("401", "403", "api key", "permission")):
        return "authentication"
    return "provider_error"


class ToolCallingCascade:
    """Try Pro then Flash and expose which model actually produced the message."""

    def __init__(
        self,
        provider: BaseLLMProvider,
        injected_models: list[tuple[str, Any]] | None = None,
    ) -> None:
        self.provider = provider
        self.models = injected_models if injected_models is not None else self._models()

    def _models(self) -> list[tuple[str, Any]]:
        if not isinstance(self.provider, GeminiProvider):
            return []
        if not self.provider.api_key:
            return []
        primary = self.provider.model_name or "gemini-2.5-pro"
        fallback = os.getenv("LLM_FALLBACK_MODEL", "gemini-2.5-flash").strip()
        names = [primary]
        if fallback and fallback not in names:
            names.append(fallback)
        return [
            (
                name,
                ChatGoogleGenerativeAI(
                    model=name,
                    api_key=self.provider.api_key,
                    temperature=0.1,
                    thinking_budget=512,
                    retries=0,
                    # Gemini rejects manually configured deadlines below 10s.
                    request_timeout=10.0,
                ),
            )
            for name in names
        ]

    def invoke(
        self, messages: list[BaseMessage], tools: list[BaseTool]
    ) -> tuple[AIMessage, str, str | None]:
        if not self.models:
            raise RuntimeError("Không có model tool-calling được cấu hình.")
        failures: list[str] = []
        for model_name, model in self.models:
            try:
                response = model.bind_tools(tools).invoke(messages)
                if not isinstance(response, AIMessage):
                    response = AIMessage(content=str(response))
                actual = str(
                    response.response_metadata.get("model_name")
                    or response.response_metadata.get("model")
                    or model_name
                )
                return response, actual, failures[-1] if failures else None
            except Exception as exc:  # provider-specific failures
                failures.append(_error_category(exc))
        raise RuntimeError(failures[-1] if failures else "provider_error")


class AnalysisState(MessagesState):
    profile_a: dict[str, Any]
    profile_b: dict[str, Any]
    intent: str
    observations: dict[str, Any]
    trace: list[dict[str, Any]]
    seen_actions: list[str]
    iterations: int
    decision_source: str
    agent_runtime: dict[str, Any]
    graph_error: str | None
    missing_fields: list[str]


@tool("get_user_profile")
def graph_get_user_profile(
    user_id: Literal["A", "B"], runtime: ToolRuntime
) -> dict[str, Any]:
    """Load profile A or B from request-scoped graph state."""
    store = {
        "A": runtime.state["profile_a"],
        "B": runtime.state["profile_b"],
    }
    return get_user_profile(user_id, store)


@tool("validate_profile")
def graph_validate_profile(
    user_id: Literal["A", "B"], runtime: ToolRuntime
) -> dict[str, Any]:
    """Validate one supplied profile before any comparison."""
    profile = (
        runtime.state["profile_a"]
        if user_id == "A"
        else runtime.state["profile_b"]
    )
    return validate_profile(profile)


@tool("compare_core_values")
def graph_compare_core_values(runtime: ToolRuntime) -> dict[str, Any]:
    """Score core values and connection goals with the fixed 30-point rubric."""
    return compare_core_values(runtime.state["profile_a"], runtime.state["profile_b"])


@tool("compare_communication_styles")
def graph_compare_communication(runtime: ToolRuntime) -> dict[str, Any]:
    """Score communication style and contact rhythm with the fixed 25-point rubric."""
    return compare_communication_styles(
        runtime.state["profile_a"], runtime.state["profile_b"]
    )


@tool("find_shared_interests")
def graph_find_shared_interests(runtime: ToolRuntime) -> dict[str, Any]:
    """Find and score interests shared by the two profiles."""
    return find_shared_interests(
        runtime.state["profile_a"], runtime.state["profile_b"]
    )


@tool("compare_lifestyle_and_boundaries")
def graph_compare_lifestyle(runtime: ToolRuntime) -> dict[str, Any]:
    """Score lifestyle (15) and boundaries (10) using fixed rubrics."""
    return compare_lifestyle_and_boundaries(
        runtime.state["profile_a"], runtime.state["profile_b"]
    )


@tool("detect_potential_conflicts")
def graph_detect_conflicts(runtime: ToolRuntime) -> dict[str, Any]:
    """Collect evidence-backed differences after dimension tools have run."""
    observations = runtime.state.get("observations", {})
    dimensions: dict[str, Any] = {}
    mapping = {
        "compare_core_values": "core_values",
        "compare_communication_styles": "communication",
        "find_shared_interests": "shared_interests",
    }
    for tool_name, key in mapping.items():
        if tool_name in observations:
            dimensions[key] = observations[tool_name]
    lifestyle = observations.get("compare_lifestyle_and_boundaries", {})
    if isinstance(lifestyle, dict):
        dimensions.update(
            {
                "lifestyle": lifestyle.get("lifestyle", {}),
                "boundaries": lifestyle.get("boundaries", {}),
            }
        )
    if len(dimensions) < 5:
        return {
            "ok": False,
            "error": "Cần chạy đủ scoring tools trước khi phát hiện khác biệt.",
        }
    return detect_potential_conflicts(
        runtime.state["profile_a"],
        runtime.state["profile_b"],
        dimensions,
    )


@tool("recommend_connection")
def graph_recommend_connection(runtime: ToolRuntime) -> dict[str, Any]:
    """Create an evidence-grounded activity, icebreaker and gentle roast."""
    observations = runtime.state.get("observations", {})
    interest_result = observations.get("find_shared_interests", {})
    conflicts = observations.get("detect_potential_conflicts", {})
    if not interest_result or not conflicts or conflicts.get("ok") is False:
        return {
            "ok": False,
            "error": "Cần sở thích chung và conflicts trước khi tạo recommendation.",
        }
    return recommend_connection(
        runtime.state["profile_a"],
        runtime.state["profile_b"],
        interest_result.get("shared_interests", []),
        conflicts.get("clarifications", []),
    )


ANALYSIS_TOOLS: list[BaseTool] = [
    graph_get_user_profile,
    graph_validate_profile,
    graph_compare_core_values,
    graph_compare_communication,
    graph_find_shared_interests,
    graph_compare_lifestyle,
    graph_detect_conflicts,
    graph_recommend_connection,
]


def _analysis_action_key(name: str, args: dict[str, Any]) -> str:
    if name in {"get_user_profile", "validate_profile"}:
        return f"{name}:{args.get('user_id', '')}"
    return name


def _analysis_summary(name: str, result: dict[str, Any]) -> str:
    if result.get("ok") is False:
        return str(result.get("error", "Tool không hoàn tất."))
    if name == "get_user_profile":
        profile = result.get("profile", {})
        return f"Đã lấy dữ liệu tự nguyện của {profile.get('display_name', 'profile')}."
    if name == "validate_profile":
        return str(result.get("summary", "Đã kiểm tra profile."))
    if name in {
        "compare_core_values",
        "compare_communication_styles",
        "find_shared_interests",
    }:
        evidence = result.get("evidence", [])
        suffix = f" {evidence[0]}" if evidence else ""
        return f"Kết quả {result.get('score', 0)}/{result.get('max_score', 0)}.{suffix}"
    if name == "compare_lifestyle_and_boundaries":
        lifestyle = result.get("lifestyle", {})
        boundaries = result.get("boundaries", {})
        return (
            f"Nhịp sống {lifestyle.get('score', 0)}/15, "
            f"giới hạn {boundaries.get('score', 0)}/10."
        )
    if name == "detect_potential_conflicts":
        return str(result.get("summary", "Đã tổng hợp điểm cần làm rõ."))
    return "Đã tạo hoạt động và câu mở đầu từ dữ liệu có bằng chứng."


def _last_ai_message(state: AnalysisState) -> AIMessage | None:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, AIMessage):
            return message
    return None


class AnalysisGraphRunner:
    """Compile and invoke the analysis StateGraph."""

    def __init__(
        self,
        provider: BaseLLMProvider,
        max_iterations: int,
        injected_models: list[tuple[str, Any]] | None = None,
    ) -> None:
        self.max_iterations = max_iterations
        self.cascade = ToolCallingCascade(provider, injected_models)
        self.graph = self._build_graph()

    def _required(self, state: AnalysisState) -> tuple[str, ...]:
        return (
            SHARED_INTEREST_REQUIRED
            if state.get("intent") == "shared_interests"
            else ANALYSIS_REQUIRED
        )

    def _missing(self, state: AnalysisState) -> list[str]:
        observations = state.get("observations", {})
        return [
            key
            for key in self._required(state)
            if key not in observations
            or (
                isinstance(observations.get(key), dict)
                and observations[key].get("ok") is False
            )
        ]

    def _available_tools(self, state: AnalysisState) -> list[BaseTool]:
        """Expose only independent tools whose prerequisites are satisfied.

        Gemini may issue every visible function call in one parallel batch.
        Restricting the schemas by graph phase prevents a dependent tool from
        reading stale state before ToolNode observations have been reduced.
        """
        missing = set(self._missing(state))
        profile_actions = {
            "get_user_profile:A",
            "validate_profile:A",
            "get_user_profile:B",
            "validate_profile:B",
        }
        if missing & profile_actions:
            return [graph_get_user_profile, graph_validate_profile]

        scoring_names = {
            "compare_core_values",
            "compare_communication_styles",
            "find_shared_interests",
            "compare_lifestyle_and_boundaries",
        }
        missing_scoring = missing & scoring_names
        if missing_scoring:
            return [
                item for item in ANALYSIS_TOOLS if item.name in missing_scoring
            ]
        post_scoring_names = {
            "detect_potential_conflicts",
            "recommend_connection",
        }
        missing_post = missing & post_scoring_names
        if missing_post:
            return [
                item for item in ANALYSIS_TOOLS if item.name in missing_post
            ]
        return []

    def _offline_call(self, state: AnalysisState, reason: str | None) -> AIMessage:
        missing = self._missing(state)
        if not missing:
            return AIMessage(content="Đã thu đủ evidence deterministic.")
        action = missing[0]
        if ":" in action:
            name, user_id = action.split(":", 1)
            args: dict[str, Any] = {"user_id": user_id}
        else:
            name, args = action, {}
        state["decision_source"] = "deterministic_fallback"
        state["agent_runtime"] = _runtime(
            "deterministic_fallback",
            None,
            state.get("iterations", 0),
            reason or state.get("agent_runtime", {}).get("fallback_reason"),
        )
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": name,
                    "args": args,
                    "id": f"call_offline_{len(state.get('trace', [])) + 1}",
                    "type": "tool_call",
                }
            ],
        )

    def _agent_node(self, state: AnalysisState) -> dict[str, Any]:
        if len(state.get("trace", [])) >= self.max_iterations:
            return {
                "graph_error": (
                    f"Guardrail: đã đạt giới hạn {self.max_iterations} tool actions."
                )
            }
        if state.get("decision_source") == "deterministic_fallback":
            return {"messages": [self._offline_call(state, None)]}
        try:
            available_tools = self._available_tools(state)
            if not available_tools:
                return {"messages": [AIMessage(content="Đã thu đủ evidence.")]}
            response, model, prior_failure = self.cascade.invoke(
                list(state["messages"]), available_tools
            )
            runtime = _runtime(
                "llm",
                model,
                state.get("iterations", 0),
                prior_failure,
            )
            return {
                "messages": [response],
                "decision_source": "llm",
                "agent_runtime": runtime,
            }
        except Exception as exc:
            reason = _error_category(exc)
            return {
                "messages": [self._offline_call(state, reason)],
                "decision_source": "deterministic_fallback",
                "agent_runtime": state["agent_runtime"],
            }

    @staticmethod
    def _after_agent(state: AnalysisState) -> str:
        if state.get("graph_error"):
            return "finish"
        last = _last_ai_message(state)
        return "tool_guard" if last and last.tool_calls else "verify"

    def _tool_guard(self, state: AnalysisState) -> dict[str, Any]:
        last = _last_ai_message(state)
        if not last:
            return {"graph_error": "LangGraph không nhận được AIMessage."}
        known = {item.name for item in ANALYSIS_TOOLS}
        seen = set(state.get("seen_actions", []))
        pending: list[str] = []
        deduplicated_calls: list[dict[str, Any]] = []
        for call in last.tool_calls:
            name = str(call.get("name", ""))
            args = call.get("args", {})
            if name not in known:
                return {"graph_error": f"Tool không hợp lệ: {name}."}
            if not isinstance(args, dict):
                return {"graph_error": f"Args của {name} phải là object."}
            action_key = _analysis_action_key(name, args)
            if action_key in seen or action_key in pending:
                # Gemini occasionally repeats a function call in one parallel batch
                # or across graph turns. Skip duplicate calls instead of failing
                # the graph with a hard guardrail error.
                continue
            pending.append(action_key)
            deduplicated_calls.append(call)
        if len(state.get("trace", [])) + len(pending) > self.max_iterations:
            return {
                "graph_error": (
                    f"Guardrail: đã đạt giới hạn {self.max_iterations} tool actions."
                )
            }
        update: dict[str, Any] = {
            "seen_actions": [*state.get("seen_actions", []), *pending],
            "iterations": state.get("iterations", 0) + len(pending),
        }
        if len(deduplicated_calls) != len(last.tool_calls):
            update["messages"] = [
                AIMessage(
                    content=last.content,
                    tool_calls=deduplicated_calls,
                    id=last.id,
                    additional_kwargs=last.additional_kwargs,
                    response_metadata=last.response_metadata,
                )
            ]
        return update

    @staticmethod
    def _after_guard(state: AnalysisState) -> str:
        if state.get("graph_error"):
            return "finish"
        last = _last_ai_message(state)
        return "tools" if last and last.tool_calls else "verify"

    def _observe(self, state: AnalysisState) -> dict[str, Any]:
        last_ai = _last_ai_message(state)
        if not last_ai:
            return {"graph_error": "Thiếu AIMessage trước ToolMessage."}
        tool_messages = {
            message.tool_call_id: message
            for message in state["messages"]
            if isinstance(message, ToolMessage)
        }
        observations = dict(state.get("observations", {}))
        trace = list(state.get("trace", []))
        missing_fields = list(state.get("missing_fields", []))
        for call in last_ai.tool_calls:
            tool_message = tool_messages.get(str(call.get("id", "")))
            if not tool_message:
                return {"graph_error": f"Không nhận được Observation cho {call['name']}."}
            result = _parse_tool_content(tool_message.content)
            action_key = _analysis_action_key(call["name"], call.get("args", {}))
            observations[action_key] = result
            if call["name"] not in {"get_user_profile", "validate_profile"}:
                observations[call["name"]] = result
            if call["name"] == "validate_profile" and not result.get("ok", False):
                missing_fields.extend(result.get("missing_fields", []))
            trace.append(
                {
                    "step": len(trace) + 1,
                    "node": "analysis_tools",
                    "tool": call["name"],
                    "label": ANALYSIS_TOOL_LABELS.get(call["name"], call["name"]),
                    "status": "error" if result.get("ok") is False else "success",
                    "tool_call_id": call.get("id"),
                    "decision_source": state.get(
                        "decision_source", "deterministic_fallback"
                    ),
                    "observation": _analysis_summary(call["name"], result),
                }
            )
        runtime = dict(state.get("agent_runtime", {}))
        runtime["iterations"] = len(trace)
        return {
            "observations": observations,
            "trace": trace,
            "missing_fields": sorted(set(missing_fields)),
            "agent_runtime": runtime,
        }

    def _verify(self, state: AnalysisState) -> dict[str, Any]:
        if state.get("missing_fields"):
            return {}
        missing = self._missing(state)
        if not missing:
            return {}
        if len(state.get("trace", [])) >= self.max_iterations:
            return {
                "graph_error": (
                    f"Guardrail: đã đạt giới hạn {self.max_iterations} tool actions."
                )
            }
        if state.get("decision_source") == "llm":
            return {
                "messages": [
                    SystemMessage(
                        content=(
                            "Bạn chưa thu đủ evidence. Hãy tiếp tục và chỉ gọi một "
                            f"hoặc nhiều tool còn thiếu: {', '.join(missing)}."
                        )
                    )
                ]
            }
        return {}

    def _after_verify(self, state: AnalysisState) -> str:
        if (
            state.get("graph_error")
            or state.get("missing_fields")
            or not self._missing(state)
        ):
            return "finish"
        return "agent"

    def _build_graph(self):
        builder = StateGraph(AnalysisState)
        builder.add_node("agent", self._agent_node)
        builder.add_node("tool_guard", self._tool_guard)
        builder.add_node(
            "tools", ToolNode(ANALYSIS_TOOLS, handle_tool_errors=True)
        )
        builder.add_node("observe", self._observe)
        builder.add_node("verify", self._verify)
        builder.add_node("finish", lambda _state: {})
        builder.add_edge(START, "agent")
        builder.add_conditional_edges(
            "agent",
            self._after_agent,
            {"tool_guard": "tool_guard", "verify": "verify", "finish": "finish"},
        )
        builder.add_conditional_edges(
            "tool_guard",
            self._after_guard,
            {"tools": "tools", "finish": "finish"},
        )
        builder.add_edge("tools", "observe")
        builder.add_edge("observe", "verify")
        builder.add_conditional_edges(
            "verify",
            self._after_verify,
            {"agent": "agent", "finish": "finish"},
        )
        builder.add_edge("finish", END)
        return builder.compile()

    def invoke(
        self,
        profile_a: dict[str, Any],
        profile_b: dict[str, Any],
        query: str,
        intent: str,
    ) -> AnalysisState:
        return self.graph.invoke(
            {
                "messages": [
                    SystemMessage(content=ANALYSIS_SYSTEM_PROMPT),
                    HumanMessage(content=query),
                ],
                "profile_a": deepcopy(profile_a),
                "profile_b": deepcopy(profile_b),
                "intent": intent,
                "observations": {},
                "trace": [],
                "seen_actions": [],
                "iterations": 0,
                "decision_source": "llm",
                "agent_runtime": _runtime("llm", None, 0),
                "graph_error": None,
                "missing_fields": [],
            },
            config={"recursion_limit": max(40, self.max_iterations * 6 + 10)},
        )


class ChatState(MessagesState):
    profile_a: dict[str, Any]
    profile_b: dict[str, Any]
    analysis: dict[str, Any]
    current_message: str
    history_intent: str | None
    observations: dict[str, Any]
    trace: list[dict[str, Any]]
    seen_actions: list[str]
    iterations: int
    decision_source: str
    agent_runtime: dict[str, Any]
    graph_error: str | None
    intent: str
    soft_boundary: bool


def inspect_analysis_data(analysis: dict[str, Any]) -> dict[str, Any]:
    return {
        "score": analysis.get("overall_score"),
        "dimensions": analysis.get("dimension_scores", []),
        "strengths": analysis.get("strengths", []),
        "clarifications": analysis.get("clarifications", []),
        "first_activity": analysis.get("first_activity", ""),
        "icebreaker": analysis.get("icebreaker", ""),
    }


def explain_dimension_data(
    analysis: dict[str, Any], key: str
) -> dict[str, Any]:
    for dimension in analysis.get("dimension_scores", []):
        if dimension.get("key") == key:
            return {
                "found": True,
                "key": key,
                "label": dimension.get("label"),
                "score": dimension.get("score"),
                "max_score": dimension.get("max_score"),
                "evidence": dimension.get("evidence", []),
            }
    return {"found": False, "key": key}


def rank_dimensions_data(analysis: dict[str, Any]) -> dict[str, Any]:
    ranked = sorted(
        analysis.get("dimension_scores", []),
        key=lambda item: (
            float(item.get("score", 0)) / max(1, float(item.get("max_score", 1))),
            item.get("score", 0),
        ),
        reverse=True,
    )
    return {
        "ranked": [
            {
                "key": item.get("key"),
                "label": item.get("label"),
                "score": item.get("score"),
                "max_score": item.get("max_score"),
                "ratio": round(
                    100
                    * float(item.get("score", 0))
                    / max(1, float(item.get("max_score", 1)))
                ),
                "evidence": item.get("evidence", []),
            }
            for item in ranked
        ]
    }


def connection_tips_data(
    profile_a: dict[str, Any],
    profile_b: dict[str, Any],
    analysis: dict[str, Any],
) -> dict[str, Any]:
    names = (
        profile_a.get("display_name", "Người A"),
        profile_b.get("display_name", "Người B"),
    )
    shared = sorted(
        set(profile_a.get("interests", [])) & set(profile_b.get("interests", []))
    )
    tips: list[str] = []
    if shared:
        tips.append(
            f"Rủ một hoạt động xoay quanh {shared[0]}, vì đây là sở thích chung đã xác nhận."
        )
    frequency_a = CONTACT_LABELS.get(
        str(profile_a.get("contact_frequency")), "nhịp phù hợp"
    )
    frequency_b = CONTACT_LABELS.get(
        str(profile_b.get("contact_frequency")), "nhịp phù hợp"
    )
    tips.append(
        f"Hỏi thẳng nhịp liên lạc thoải mái; dữ liệu hiện tại là {frequency_a} / {frequency_b}."
    )
    clarifications = analysis.get("clarifications", [])
    if clarifications:
        tips.append(
            "Biến điểm khác biệt thành câu hỏi tò mò, không thành bài kiểm tra: "
            + str(clarifications[0])
        )
    else:
        tips.append("Giữ lời mời cụ thể, nhẹ áp lực và cho nhau quyền từ chối.")
    return {
        "names": list(names),
        "tips": tips[:3],
        "principle": "Kết nối bằng sự chú ý và tôn trọng, không thao túng cảm xúc.",
    }


ACTIVITY_CATALOG = (
    ("Board game mini tại quán yên tĩnh", {"board game", "game"}),
    ("Photo walk 45 phút quanh khuôn viên", {"nhiếp ảnh", "du lịch", "đi bộ"}),
    ("Workshop làm đồ thủ công ngắn", {"sáng tạo", "workshop"}),
    ("Thử thách chọn ba món ăn vặt rồi chấm điểm", {"nấu ăn", "ăn vặt"}),
    ("Đổi playlist và nghe ba bài mỗi người chọn", {"âm nhạc"}),
    ("Đi triển lãm rồi mỗi người chọn một tác phẩm", {"nhiếp ảnh", "triển lãm"}),
    ("Đi bộ và chơi bộ câu hỏi vui 30 phút", {"đi bộ", "đọc sách"}),
    ("Xem một phim ngắn rồi tranh luận phe yêu thích", {"điện ảnh", "xem phim"}),
)


def activity_options_data(
    profile_a: dict[str, Any],
    profile_b: dict[str, Any],
    analysis: dict[str, Any],
    excluded_text: str = "",
) -> dict[str, Any]:
    interests = {
        str(item).casefold()
        for item in [
            *profile_a.get("interests", []),
            *profile_b.get("interests", []),
            *profile_a.get("preferred_activities", []),
            *profile_b.get("preferred_activities", []),
        ]
    }
    excluded = excluded_text.casefold() + " " + str(
        analysis.get("first_activity", "")
    ).casefold()
    scored: list[tuple[int, str]] = []
    for activity, tags in ACTIVITY_CATALOG:
        if activity.casefold() in excluded:
            continue
        score = len(interests & tags)
        if (
            "introvert" in {
                profile_a.get("social_energy"),
                profile_b.get("social_energy"),
            }
            and any(token in activity.casefold() for token in ("yên tĩnh", "45 phút", "30 phút"))
        ):
            score += 1
        scored.append((score, activity))
    scored.sort(key=lambda item: (-item[0], item[1]))
    options = [activity for _score, activity in scored[:3]]
    return {
        "options": options,
        "reason": "Ưu tiên sở thích đã cung cấp, ít áp lực và khác gợi ý hiện tại.",
    }


def conversation_topics_data(analysis: dict[str, Any]) -> dict[str, Any]:
    topics: list[str] = []
    for strength in analysis.get("strengths", [])[:2]:
        topics.append(f"Điều gì khiến bạn thấy {str(strength).rstrip('.').lower()}?")
    for item in analysis.get("clarifications", [])[:2]:
        topics.append(f"Hai bạn muốn thống nhất thế nào về việc {str(item).rstrip('.').lower()}?")
    if not topics:
        topics.append("Một cuối tuần thoải mái nhất của mỗi bạn trông như thế nào?")
    return {"topics": topics[:3]}


def _chat_tools(profile_parser: ProfileParser) -> list[BaseTool]:
    @tool("inspect_analysis")
    def inspect_analysis_tool(runtime: ToolRuntime) -> dict[str, Any]:
        """Read the current deterministic score, dimensions and evidence."""
        return inspect_analysis_data(runtime.state["analysis"])

    @tool("explain_dimension")
    def explain_dimension_tool(
        key: Literal[
            "core_values",
            "communication",
            "shared_interests",
            "lifestyle",
            "boundaries",
        ],
        runtime: ToolRuntime,
    ) -> dict[str, Any]:
        """Explain one score dimension using only existing evidence."""
        return explain_dimension_data(runtime.state["analysis"], key)

    @tool("rank_dimensions")
    def rank_dimensions_tool(runtime: ToolRuntime) -> dict[str, Any]:
        """Rank dimensions by percentage of their fixed maximum."""
        return rank_dimensions_data(runtime.state["analysis"])

    @tool("suggest_connection_tips")
    def suggest_connection_tips_tool(runtime: ToolRuntime) -> dict[str, Any]:
        """Suggest respectful ways to connect; never manipulate emotions."""
        return connection_tips_data(
            runtime.state["profile_a"],
            runtime.state["profile_b"],
            runtime.state["analysis"],
        )

    @tool("recommend_activity_options")
    def recommend_activity_options_tool(runtime: ToolRuntime) -> dict[str, Any]:
        """Return three fresh, low-pressure activities and avoid recent repeats."""
        recent = " ".join(
            _message_text(message)
            for message in runtime.state.get("messages", [])[-8:]
            if isinstance(message, (AIMessage, HumanMessage))
        )
        return activity_options_data(
            runtime.state["profile_a"],
            runtime.state["profile_b"],
            runtime.state["analysis"],
            recent,
        )

    @tool("suggest_conversation_topics")
    def suggest_conversation_topics_tool(runtime: ToolRuntime) -> dict[str, Any]:
        """Create evidence-grounded questions the two people can discuss."""
        return conversation_topics_data(runtime.state["analysis"])

    @tool("propose_profile_update")
    def propose_profile_update_tool(
        profile_id: Literal["A", "B"],
        change_request: str,
        runtime: ToolRuntime,
    ) -> dict[str, Any]:
        """Create a profile proposal; never apply it without confirmation."""
        current = (
            runtime.state["profile_a"]
            if profile_id == "A"
            else runtime.state["profile_b"]
        )
        parsed = profile_parser.parse(profile_id, current, change_request)
        return {
            "profile_id": profile_id,
            "parsed": parsed,
        }

    return [
        inspect_analysis_tool,
        explain_dimension_tool,
        rank_dimensions_tool,
        suggest_connection_tips_tool,
        recommend_activity_options_tool,
        suggest_conversation_topics_tool,
        propose_profile_update_tool,
    ]


def normalize_vi(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", str(text).casefold())
    ascii_text = "".join(
        char for char in decomposed if unicodedata.category(char) != "Mn"
    ).replace("đ", "d")
    replacements = {
        r"\bko\b|\bkhongg?\b|\bkhum\b|\bk\b": "khong",
        r"\bbn\b": "ban",
        r"\bmk\b|\bminh\b": "minh",
        r"\btui\b|\bt\b": "toi",
        r"\bntn\b": "nhu the nao",
    }
    for pattern, replacement in replacements.items():
        ascii_text = re.sub(pattern, replacement, ascii_text)
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", ascii_text)).strip()


def _dimension_from_text(normalized: str) -> str:
    if any(token in normalized for token in ("giao tiep", "nhan tin", "nhan moi")):
        return "communication"
    if "so thich" in normalized:
        return "shared_interests"
    if any(token in normalized for token in ("gia tri", "muc tieu")):
        return "core_values"
    if any(token in normalized for token in ("gioi han", "ranh gioi")):
        return "boundaries"
    return "lifestyle"


def _offline_intent(message: str, history_intent: str | None) -> str:
    text = normalize_vi(message)
    if any(token in text for token in ("neu ", "doi ", "thay ", "cap nhat", "them ")):
        return "profile_update"
    if any(token in text for token in ("hoat dong", "di dau", "hen dau", "vui hon")):
        return "activity_options"
    if any(token in text for token in ("con cai khac", "cai khac", "khac khong")):
        return history_intent or "activity_options"
    if any(token in text for token in ("ghi diem", "lam sao", "cach ket noi", "tan do")):
        return "connection_tips"
    if any(token in text for token in ("diem nao", "tot nhat", "manh nhat", "xep hang")):
        return "rank_dimensions"
    if any(token in text for token in ("noi chuyen gi", "hoi nhau", "chu de", "ban khoan")):
        return "conversation_topics"
    if any(token in text for token in ("vi sao", "giai thich", "diem")):
        return "explain_dimension"
    return "general_analysis"


def _target_profile(
    message: str, profile_a: dict[str, Any], profile_b: dict[str, Any]
) -> str:
    normalized = normalize_vi(message)
    name_a = normalize_vi(profile_a.get("display_name", ""))
    name_b = normalize_vi(profile_b.get("display_name", ""))
    if name_b and name_b in normalized:
        return "B"
    if name_a and name_a in normalized:
        return "A"
    return "B" if any(token in normalized for token in ("nguoi b", "ban b")) else "A"


def _chat_summary(name: str, result: dict[str, Any]) -> str:
    if name == "inspect_analysis":
        return (
            f"Đã đọc điểm {result.get('score', 0)}/100 và "
            f"{len(result.get('dimensions', []))} chiều evidence."
        )
    if name == "explain_dimension":
        return (
            f"{result.get('label', 'Chiều điểm')}: "
            f"{result.get('score', 0)}/{result.get('max_score', 0)}."
        )
    if name == "rank_dimensions":
        ranked = result.get("ranked", [])
        return (
            f"Chiều mạnh nhất: {ranked[0].get('label')}."
            if ranked
            else "Chưa có chiều điểm để xếp hạng."
        )
    if name == "suggest_connection_tips":
        return f"Đã tạo {len(result.get('tips', []))} gợi ý kết nối."
    if name == "recommend_activity_options":
        return f"Đã tạo {len(result.get('options', []))} hoạt động mới."
    if name == "suggest_conversation_topics":
        return f"Đã tạo {len(result.get('topics', []))} chủ đề."
    parsed = result.get("parsed", {})
    return f"Đề xuất {len(parsed.get('changes', []))} thay đổi profile."


def _draft_chat_reply(
    intent: str,
    observations: dict[str, Any],
    soft_boundary: bool,
) -> str:
    prefix = (
        "Cupid không thể biết chắc người kia có thích bạn hay không. "
        if soft_boundary
        else ""
    )
    if intent == "explain_dimension":
        detail = observations.get("explain_dimension", {})
        return (
            prefix
            + f"{detail.get('label', 'Chiều điểm')}: {detail.get('score', 0)}/"
            f"{detail.get('max_score', 0)}. "
            + " ".join(detail.get("evidence", []))
        ).strip()
    if intent == "rank_dimensions":
        ranked = observations.get("rank_dimensions", {}).get("ranked", [])
        if not ranked:
            return prefix + "Chưa có dữ liệu để xếp hạng."
        return (
            prefix
            + "Chiều mạnh nhất là "
            + f"{ranked[0]['label']} ({ranked[0]['score']}/{ranked[0]['max_score']}, "
            + f"{ranked[0]['ratio']}%). "
            + " ".join(ranked[0].get("evidence", []))
        ).strip()
    if intent == "connection_tips":
        detail = observations.get("suggest_connection_tips", {})
        tips = detail.get("tips", [])
        return (
            prefix
            + "Bạn có thể “ghi điểm” bằng sự chú ý, không phải thủ thuật:\n"
            + "\n".join(f"{index + 1}. {tip}" for index, tip in enumerate(tips))
        ).strip()
    if intent == "activity_options":
        options = observations.get("recommend_activity_options", {}).get(
            "options", []
        )
        return (
            prefix
            + "Ba phương án vui hơn và vẫn ít áp lực:\n"
            + "\n".join(
                f"{index + 1}. {option}" for index, option in enumerate(options)
            )
        ).strip()
    if intent == "conversation_topics":
        topics = observations.get("suggest_conversation_topics", {}).get(
            "topics", []
        )
        return (
            prefix
            + "Ba câu có thể mở cuộc trò chuyện:\n"
            + "\n".join(
                f"{index + 1}. {topic}" for index, topic in enumerate(topics)
            )
        ).strip()
    inspected = observations.get("inspect_analysis", {})
    return (
        prefix
        + f"Kết quả hiện tại là {inspected.get('score', 0)}/100. "
        + "Bạn có thể hỏi về chiều mạnh nhất, cách kết nối, hoạt động hoặc điều cần nói rõ."
    ).strip()


class ChatGraphRunner:
    """Compile and invoke the follow-up chat StateGraph."""

    def __init__(
        self,
        provider: BaseLLMProvider,
        profile_parser: ProfileParser,
        max_iterations: int,
        injected_models: list[tuple[str, Any]] | None = None,
    ) -> None:
        self.max_iterations = max_iterations
        self.cascade = ToolCallingCascade(provider, injected_models)
        self.tools = _chat_tools(profile_parser)
        self.graph = self._build_graph()

    @staticmethod
    def _last_ai(state: ChatState) -> AIMessage | None:
        for message in reversed(state.get("messages", [])):
            if isinstance(message, AIMessage):
                return message
        return None

    def _offline_call(self, state: ChatState, reason: str | None) -> AIMessage:
        observations = state.get("observations", {})
        intent = state.get("intent") or _offline_intent(
            state["current_message"], state.get("history_intent")
        )
        state["intent"] = intent
        state["decision_source"] = "deterministic_fallback"
        state["agent_runtime"] = _runtime(
            "deterministic_fallback",
            None,
            len(state.get("trace", [])),
            reason or state.get("agent_runtime", {}).get("fallback_reason"),
        )
        if "inspect_analysis" not in observations:
            name, args = "inspect_analysis", {}
        else:
            mapping = {
                "explain_dimension": (
                    "explain_dimension",
                    {"key": _dimension_from_text(normalize_vi(state["current_message"]))},
                ),
                "rank_dimensions": ("rank_dimensions", {}),
                "connection_tips": ("suggest_connection_tips", {}),
                "activity_options": ("recommend_activity_options", {}),
                "conversation_topics": ("suggest_conversation_topics", {}),
                "profile_update": (
                    "propose_profile_update",
                    {
                        "profile_id": _target_profile(
                            state["current_message"],
                            state["profile_a"],
                            state["profile_b"],
                        ),
                        "change_request": state["current_message"],
                    },
                ),
            }
            planned = mapping.get(intent)
            if planned and planned[0] not in observations:
                name, args = planned
            else:
                return AIMessage(
                    content=_draft_chat_reply(
                        intent, observations, state.get("soft_boundary", False)
                    )
                )
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": name,
                    "args": args,
                    "id": f"offline-{uuid.uuid4().hex[:10]}",
                    "type": "tool_call",
                }
            ],
        )

    def _agent(self, state: ChatState) -> dict[str, Any]:
        if len(state.get("trace", [])) >= self.max_iterations:
            return {
                "graph_error": (
                    f"Chat Agent đã đạt giới hạn {self.max_iterations} tool actions."
                )
            }
        if state.get("decision_source") == "deterministic_fallback":
            return {"messages": [self._offline_call(state, None)]}
        try:
            response, model, prior_failure = self.cascade.invoke(
                list(state["messages"]), self.tools
            )
            return {
                "messages": [response],
                "decision_source": "llm",
                "agent_runtime": _runtime(
                    "llm", model, len(state.get("trace", [])), prior_failure
                ),
            }
        except Exception as exc:
            reason = _error_category(exc)
            return {
                "messages": [self._offline_call(state, reason)],
                "decision_source": "deterministic_fallback",
                "agent_runtime": state["agent_runtime"],
            }

    def _after_agent(self, state: ChatState) -> str:
        if state.get("graph_error"):
            return "finish"
        last = self._last_ai(state)
        return "tool_guard" if last and last.tool_calls else "verify"

    def _guard(self, state: ChatState) -> dict[str, Any]:
        last = self._last_ai(state)
        if not last:
            return {"graph_error": "LangGraph không nhận được AIMessage chat."}
        known = {item.name for item in self.tools}
        seen = set(state.get("seen_actions", []))
        pending: list[str] = []
        for call in last.tool_calls:
            name = str(call.get("name", ""))
            args = call.get("args", {})
            if name not in known:
                return {"graph_error": f"Tool chat không hợp lệ: {name}."}
            if not isinstance(args, dict):
                return {"graph_error": f"Args của {name} phải là object."}
            signature = f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
            if signature in seen or signature in pending:
                return {"graph_error": f"Chat Agent chặn tool lặp: {name}."}
            pending.append(signature)
        if len(state.get("trace", [])) + len(pending) > self.max_iterations:
            return {
                "graph_error": (
                    f"Chat Agent đã đạt giới hạn {self.max_iterations} tool actions."
                )
            }
        return {
            "seen_actions": [*state.get("seen_actions", []), *pending],
            "iterations": state.get("iterations", 0) + len(pending),
        }

    @staticmethod
    def _after_guard(state: ChatState) -> str:
        return "finish" if state.get("graph_error") else "tools"

    def _observe(self, state: ChatState) -> dict[str, Any]:
        last_ai = self._last_ai(state)
        if not last_ai:
            return {"graph_error": "Thiếu AIMessage trước ToolMessage chat."}
        messages = {
            item.tool_call_id: item
            for item in state["messages"]
            if isinstance(item, ToolMessage)
        }
        observations = dict(state.get("observations", {}))
        trace = list(state.get("trace", []))
        intent = state.get("intent") or _offline_intent(
            state["current_message"], state.get("history_intent")
        )
        intent_by_tool = {
            "explain_dimension": "explain_dimension",
            "rank_dimensions": "rank_dimensions",
            "suggest_connection_tips": "connection_tips",
            "recommend_activity_options": "activity_options",
            "suggest_conversation_topics": "conversation_topics",
            "propose_profile_update": "profile_update",
        }
        for call in last_ai.tool_calls:
            tool_message = messages.get(str(call.get("id", "")))
            if not tool_message:
                return {"graph_error": f"Thiếu Observation cho {call['name']}."}
            result = _parse_tool_content(tool_message.content)
            observations[call["name"]] = result
            intent = intent_by_tool.get(call["name"], intent)
            trace.append(
                {
                    "step": len(trace) + 1,
                    "node": "chat_tools",
                    "tool": call["name"],
                    "label": CHAT_TOOL_LABELS.get(call["name"], call["name"]),
                    "status": "success",
                    "tool_call_id": call.get("id"),
                    "decision_source": state.get(
                        "decision_source", "deterministic_fallback"
                    ),
                    "observation": _chat_summary(call["name"], result),
                }
            )
        runtime = dict(state.get("agent_runtime", {}))
        runtime["iterations"] = len(trace)
        return {
            "observations": observations,
            "trace": trace,
            "intent": intent,
            "agent_runtime": runtime,
        }

    def _verify(self, state: ChatState) -> dict[str, Any]:
        if state.get("graph_error"):
            return {}
        last = self._last_ai(state)
        if last and not last.tool_calls and _message_text(last):
            if state.get("trace"):
                return {}
        if len(state.get("trace", [])) >= self.max_iterations:
            return {
                "graph_error": (
                    f"Chat Agent đã đạt giới hạn {self.max_iterations} tool actions."
                )
            }
        if state.get("decision_source") == "llm":
            return {
                "messages": [
                    SystemMessage(
                        content=(
                            "Bạn chưa gọi tool evidence hoặc chưa trả final answer. "
                            "Hãy gọi tool phù hợp, sau đó trả lời từ Observation."
                        )
                    )
                ]
            }
        return {}

    def _after_verify(self, state: ChatState) -> str:
        if state.get("graph_error"):
            return "finish"
        last = self._last_ai(state)
        if last and not last.tool_calls and _message_text(last) and state.get("trace"):
            return "finish"
        return "agent"

    def _build_graph(self):
        builder = StateGraph(ChatState)
        builder.add_node("agent", self._agent)
        builder.add_node("tool_guard", self._guard)
        builder.add_node("tools", ToolNode(self.tools, handle_tool_errors=True))
        builder.add_node("observe", self._observe)
        builder.add_node("verify", self._verify)
        builder.add_node("finish", lambda _state: {})
        builder.add_edge(START, "agent")
        builder.add_conditional_edges(
            "agent",
            self._after_agent,
            {"tool_guard": "tool_guard", "verify": "verify", "finish": "finish"},
        )
        builder.add_conditional_edges(
            "tool_guard",
            self._after_guard,
            {"tools": "tools", "finish": "finish"},
        )
        builder.add_edge("tools", "observe")
        builder.add_edge("observe", "agent")
        builder.add_conditional_edges(
            "verify",
            self._after_verify,
            {"agent": "agent", "finish": "finish"},
        )
        builder.add_edge("finish", END)
        return builder.compile()

    def invoke(
        self,
        profile_a: dict[str, Any],
        profile_b: dict[str, Any],
        analysis: dict[str, Any],
        messages: list[dict[str, str]],
        message: str,
        soft_boundary: bool,
    ) -> ChatState:
        history: list[BaseMessage] = [SystemMessage(content=CHAT_SYSTEM_PROMPT)]
        history_intent: str | None = None
        for item in messages[-12:]:
            role = item.get("role")
            content = str(item.get("content", ""))
            if role == "assistant":
                history.append(AIMessage(content=content))
            elif role == "user":
                history.append(HumanMessage(content=content))
            history_intent = str(item.get("intent") or history_intent or "") or None
        history.append(HumanMessage(content=message))
        return self.graph.invoke(
            {
                "messages": history,
                "profile_a": deepcopy(profile_a),
                "profile_b": deepcopy(profile_b),
                "analysis": deepcopy(analysis),
                "current_message": message,
                "history_intent": history_intent,
                "observations": {},
                "trace": [],
                "seen_actions": [],
                "iterations": 0,
                "decision_source": "llm",
                "agent_runtime": _runtime("llm", None, 0),
                "graph_error": None,
                "intent": "",
                "soft_boundary": soft_boundary,
            },
            config={"recursion_limit": max(24, self.max_iterations * 5)},
        )


def final_chat_message(state: ChatState) -> str:
    last = None
    for message in reversed(state.get("messages", [])):
        if isinstance(message, AIMessage) and not message.tool_calls:
            last = message
            break
    if last and _message_text(last):
        text = _message_text(last).replace("**", "").replace("__", "")
        if state.get("soft_boundary") and "khong the" not in normalize_vi(text):
            text = (
                "Cupid không thể biết chắc người kia có thích bạn hay không. " + text
            )
        if len(text) > 800:
            shortened = text[:797]
            boundary = max(
                shortened.rfind(". "),
                shortened.rfind("\n"),
                shortened.rfind("; "),
            )
            text = (shortened[:boundary] if boundary > 560 else shortened).rstrip()
            text += "…"
        return text
    draft = _draft_chat_reply(
        state.get("intent", "general_analysis"),
        state.get("observations", {}),
        state.get("soft_boundary", False),
    )
    return draft if len(draft) <= 800 else draft[:797].rstrip() + "…"
