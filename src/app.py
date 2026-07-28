"""Flask entrypoint for the Hợp Cạ Không? classroom game-show."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
LAB_ROOT = PROJECT_ROOT.parent
sys.path.append(str(SRC_DIR))

from cupid_agent import CupidAgent  # noqa: E402
from chat_agent import CupidChatAgent  # noqa: E402
from profile_parser import ProfileParser  # noqa: E402
from providers import BaseLLMProvider, get_llm_provider  # noqa: E402
from prompts import CHATBOT_BASELINE_PROMPT  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")
if not (PROJECT_ROOT / ".env").exists():
    load_dotenv(LAB_ROOT / ".env")


PROFILE_OPTIONS = {
    "relationship_goals": [
        {"value": "friendship", "label": "Kết bạn"},
        {"value": "explore", "label": "Tìm hiểu tự nhiên"},
        {"value": "serious", "label": "Kết nối nghiêm túc"},
    ],
    "core_values": [
        "Phát triển bản thân",
        "Gia đình",
        "Trung thực",
        "Tự do",
        "Sáng tạo",
        "Ổn định",
        "Tử tế",
        "Trách nhiệm",
    ],
    "interests": [
        "Công nghệ",
        "Du lịch",
        "Board game",
        "Âm nhạc",
        "Điện ảnh",
        "Thể thao",
        "Nấu ăn",
        "Nhiếp ảnh",
        "Đọc sách",
        "Game",
    ],
    "communication_styles": [
        {"value": "direct", "label": "Thẳng thắn"},
        {"value": "thoughtful", "label": "Cần thời gian suy nghĩ"},
        {"value": "expressive", "label": "Biểu cảm"},
        {"value": "gentle", "label": "Nhẹ nhàng"},
    ],
    "contact_frequencies": [
        {"value": "low", "label": "Nhắn khi có chuyện"},
        {"value": "medium", "label": "Liên lạc vừa phải"},
        {"value": "high", "label": "Trò chuyện mỗi ngày"},
    ],
    "social_energies": [
        {"value": "introvert", "label": "Hướng nội"},
        {"value": "ambivert", "label": "Hướng trung"},
        {"value": "extrovert", "label": "Hướng ngoại"},
    ],
    "planning_styles": [
        {"value": "planner", "label": "Lên kế hoạch"},
        {"value": "flexible", "label": "Linh hoạt"},
        {"value": "spontaneous", "label": "Ngẫu hứng"},
    ],
    "activities": [
        "Cà phê",
        "Workshop",
        "Đi bộ",
        "Board game",
        "Triển lãm",
        "Ăn vặt",
        "Xem phim",
        "Thể thao nhẹ",
    ],
    "boundaries": [
        "Tôn trọng thời gian riêng",
        "Hẹn trước",
        "Giao tiếp thẳng",
        "Đúng giờ",
        "Không hút thuốc",
        "Không ép trả lời ngay",
    ],
}


DEMO_PROFILES = {
    "profile_a": {
        "user_id": "A",
        "display_name": "Tuấn",
        "relationship_goal": "serious",
        "core_values": ["Phát triển bản thân", "Trung thực"],
        "interests": ["Công nghệ", "Du lịch", "Board game"],
        "communication_style": "thoughtful",
        "contact_frequency": "medium",
        "social_energy": "ambivert",
        "planning_style": "planner",
        "preferred_activities": ["Cà phê", "Workshop"],
        "boundaries": ["Tôn trọng thời gian riêng", "Hẹn trước"],
    },
    "profile_b": {
        "user_id": "B",
        "display_name": "Linh",
        "relationship_goal": "explore",
        "core_values": ["Phát triển bản thân", "Tử tế"],
        "interests": ["Du lịch", "Board game", "Nhiếp ảnh"],
        "communication_style": "gentle",
        "contact_frequency": "medium",
        "social_energy": "introvert",
        "planning_style": "spontaneous",
        "preferred_activities": ["Cà phê", "Triển lãm"],
        "boundaries": ["Tôn trọng thời gian riêng", "Không ép trả lời ngay"],
    },
}


def load_test_cases() -> list[dict[str, Any]]:
    """Load the Role 1 test-case artifact from config/test_cases.json."""
    config_path = PROJECT_ROOT / "config" / "test_cases.json"
    with config_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError("config/test_cases.json phải chứa một JSON array.")
    return data


def run_baseline_chatbot(
    user_query: str,
    provider: BaseLLMProvider | None = None,
) -> dict[str, Any]:
    """Run the no-tool Chatbot baseline required by the lab comparison."""
    query = str(user_query or "").strip()
    if not query:
        return {
            "mode": "chatbot_baseline",
            "status": "error",
            "answer": "Câu hỏi không được để trống.",
            "trace": [],
        }
    selected_provider = provider or get_llm_provider()
    try:
        answer = selected_provider.generate(
            query,
            system_prompt=CHATBOT_BASELINE_PROMPT,
        )
        used_fallback = False
    except Exception:
        answer = (
            "Chatbot baseline không có profile hoặc tool nên chỉ có thể đưa "
            "lời khuyên chung, không thể chấm một cặp cụ thể."
        )
        used_fallback = True
    return {
        "mode": "chatbot_baseline",
        "status": "success",
        "answer": answer,
        "trace": [],
        "used_fallback": used_fallback,
    }


def run_react_agent(
    user_query: str,
    profile_a: dict[str, Any] | None = None,
    profile_b: dict[str, Any] | None = None,
    provider: BaseLLMProvider | None = None,
) -> dict[str, Any]:
    """Run the real LangGraph ReAct Agent with observable tool trace."""
    selected_provider = provider or get_llm_provider()
    agent = CupidAgent(provider=selected_provider)
    return agent.analyze(
        dict(profile_a or DEMO_PROFILES["profile_a"]),
        dict(profile_b or DEMO_PROFILES["profile_b"]),
        str(user_query or "").strip(),
    )


def _validate_request_payload(payload: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(payload, dict):
        return None, "Body phải là một object JSON."
    profile_a = payload.get("profile_a")
    profile_b = payload.get("profile_b")
    if not isinstance(profile_a, dict) or not isinstance(profile_b, dict):
        return None, "profile_a và profile_b phải là object JSON."
    query = str(payload.get("query") or "").strip()
    if not query:
        return None, "query không được để trống."
    if len(query) > 500:
        return None, "query tối đa 500 ký tự."

    normalized = {
        "profile_a": {**profile_a, "user_id": "A"},
        "profile_b": {**profile_b, "user_id": "B"},
        "query": query,
    }
    return normalized, None


def _validate_profile_parse_payload(
    payload: Any,
) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(payload, dict):
        return None, "Body phải là một object JSON."
    profile_id = str(payload.get("profile_id") or "").strip().upper()
    current_profile = payload.get("current_profile")
    text = str(payload.get("text") or "").strip()
    if profile_id not in {"A", "B"}:
        return None, "profile_id chỉ nhận A hoặc B."
    if not isinstance(current_profile, dict):
        return None, "current_profile phải là object JSON."
    if not text:
        return None, "Hãy nhập một mô tả trước khi nhờ Cupid đọc."
    if len(text) > 800:
        return None, "Mô tả profile tối đa 800 ký tự."
    return {
        "profile_id": profile_id,
        "current_profile": {**current_profile, "user_id": profile_id},
        "text": text,
    }, None


def _validate_chat_payload(
    payload: Any,
) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(payload, dict):
        return None, "Body phải là một object JSON."
    profile_a = payload.get("profile_a")
    profile_b = payload.get("profile_b")
    analysis = payload.get("analysis")
    messages = payload.get("messages", [])
    message = str(payload.get("message") or "").strip()
    if not all(isinstance(item, dict) for item in (profile_a, profile_b, analysis)):
        return None, "profile_a, profile_b và analysis phải là object JSON."
    if not isinstance(messages, list):
        return None, "messages phải là array."
    if len(messages) > 12:
        return None, "Chat chỉ nhận tối đa 12 tin nhắn gần nhất."
    safe_messages: list[dict[str, str]] = []
    for item in messages:
        if not isinstance(item, dict):
            return None, "Mỗi tin nhắn phải là object."
        role = str(item.get("role") or "")
        content = str(item.get("content") or "").strip()
        if role not in {"user", "assistant", "system"} or len(content) > 800:
            return None, "Tin nhắn có role hoặc độ dài không hợp lệ."
        intent = str(item.get("intent") or "").strip()
        if len(intent) > 60:
            return None, "Intent lịch sử chat không hợp lệ."
        safe_message = {"role": role, "content": content}
        if intent:
            safe_message["intent"] = intent
        safe_messages.append(safe_message)
    if not message:
        return None, "Tin nhắn không được để trống."
    if len(message) > 500:
        return None, "Tin nhắn tối đa 500 ký tự."
    if analysis.get("status") != "success":
        return None, "Chat chỉ mở sau một kết quả phân tích thành công."
    return {
        "profile_a": {**profile_a, "user_id": "A"},
        "profile_b": {**profile_b, "user_id": "B"},
        "analysis": analysis,
        "messages": safe_messages,
        "message": message,
    }, None


def create_app(provider: BaseLLMProvider | None = None) -> Flask:
    """Application factory used by the local server and API tests."""
    app = Flask(
        __name__,
        template_folder=str(PROJECT_ROOT / "templates"),
        static_folder=str(PROJECT_ROOT / "static"),
    )
    app.config["JSON_AS_ASCII"] = False
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    selected_provider = provider or get_llm_provider()
    cupid_agent = CupidAgent(provider=selected_provider)
    profile_parser = ProfileParser(provider=selected_provider)
    chat_agent = CupidChatAgent(provider=selected_provider)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/favicon.ico")
    def favicon():
        return "", 204

    @app.get("/api/health")
    def health():
        return jsonify({"ok": True, "service": "cupid-agent"})

    @app.get("/api/options")
    def options():
        return jsonify(PROFILE_OPTIONS)

    @app.get("/api/demo-profiles")
    def demo_profiles():
        return jsonify(DEMO_PROFILES)

    @app.post("/api/analyze")
    def analyze():
        payload, error = _validate_request_payload(request.get_json(silent=True))
        if error:
            return jsonify({"status": "error", "message": error}), 400
        result = cupid_agent.analyze(
            payload["profile_a"], payload["profile_b"], payload["query"]
        )
        status_code = 422 if result.get("status") == "needs_input" else 200
        return jsonify(result), status_code

    @app.post("/api/profile/parse")
    def parse_profile():
        payload, error = _validate_profile_parse_payload(
            request.get_json(silent=True)
        )
        if error:
            return jsonify({"status": "error", "message": error}), 400
        result = profile_parser.parse(
            payload["profile_id"],
            payload["current_profile"],
            payload["text"],
        )
        return jsonify(result)

    @app.post("/api/chat")
    def chat():
        payload, error = _validate_chat_payload(request.get_json(silent=True))
        if error:
            return jsonify({"status": "error", "reply": error}), 400
        result = chat_agent.chat(
            payload["profile_a"],
            payload["profile_b"],
            payload["analysis"],
            payload["messages"],
            payload["message"],
        )
        status_code = 500 if result.get("status") == "error" else 200
        return jsonify(result), status_code

    @app.errorhandler(413)
    def payload_too_large(_error):
        return jsonify({"status": "error", "message": "Dữ liệu gửi lên quá lớn."}), 413

    @app.errorhandler(500)
    def internal_error(_error):
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Cupid gặp lỗi nội bộ. Hãy dùng lại profile mẫu.",
                }
            ),
            500,
        )

    return app


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    print("Hợp Cạ Không? đang chạy tại http://127.0.0.1:" + str(port))
    create_app().run(host="127.0.0.1", port=port, debug=False)
