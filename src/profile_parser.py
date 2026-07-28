"""Natural-language profile proposals with deterministic fallback.

The parser never mutates a profile. It returns a proposed profile and a human
readable diff which the UI must explicitly confirm before analysis.
"""

from __future__ import annotations

import json
import queue
import re
import threading
from copy import deepcopy
from typing import Any

from prompts import PROFILE_PARSE_PROMPT, REACT_SYSTEM_PROMPT, TIMEOUT_SECONDS
from providers import BaseLLMProvider, MockProvider
from tools import validate_profile


SINGLE_FIELDS = {
    "relationship_goal": {"friendship", "explore", "serious"},
    "communication_style": {"direct", "thoughtful", "expressive", "gentle"},
    "contact_frequency": {"low", "medium", "high"},
    "social_energy": {"introvert", "ambivert", "extrovert"},
    "planning_style": {"planner", "flexible", "spontaneous"},
}

LIST_FIELDS = {
    "core_values",
    "interests",
    "preferred_activities",
    "boundaries",
}

FIELD_LABELS = {
    "display_name": "Tên hiển thị",
    "relationship_goal": "Mục tiêu kết nối",
    "core_values": "Giá trị quan trọng",
    "interests": "Sở thích",
    "communication_style": "Phong cách giao tiếp",
    "contact_frequency": "Nhịp liên lạc",
    "social_energy": "Năng lượng xã hội",
    "planning_style": "Cách lên kế hoạch",
    "preferred_activities": "Hoạt động thoải mái",
    "boundaries": "Giới hạn cá nhân",
}

MISSING_PROMPTS = {
    "display_name": "Bạn này muốn được gọi là gì?",
    "relationship_goal": "Bạn này đang muốn kết bạn, tìm hiểu hay kết nối nghiêm túc?",
    "core_values": "Hai điều bạn này coi trọng nhất là gì?",
    "interests": "Kể thêm ba sở thích của bạn này nhé.",
    "communication_style": "Bạn này thường giao tiếp thẳng, nhẹ nhàng hay cần thời gian suy nghĩ?",
    "contact_frequency": "Bạn này muốn liên lạc với tần suất nào?",
    "social_energy": "Bạn này hướng nội, hướng trung hay hướng ngoại?",
    "planning_style": "Bạn này thích lên kế hoạch hay ngẫu hứng?",
    "preferred_activities": "Hoạt động nào khiến bạn này thấy thoải mái?",
    "boundaries": "Có giới hạn nào cần được tôn trọng?",
}

SENSITIVE_PATTERNS = {
    "tuổi chính xác": re.compile(r"\b(?:tuổi\s*)?\d{1,2}\s*tuổi\b", re.I),
    "số điện thoại": re.compile(r"(?:\+?84|0)[\s.-]?\d(?:[\s.-]?\d){8,10}"),
    "địa chỉ": re.compile(
        r"\b(?:địa chỉ|số nhà|phường|quận|đường)\b[^,.;\n]*", re.I
    ),
    "tài chính": re.compile(
        r"\b(?:lương|thu nhập|tài khoản ngân hàng|số dư)\b[^,.;\n]*", re.I
    ),
    "tôn giáo hoặc chính trị": re.compile(
        r"\b(?:tôn giáo|đảng phái|quan điểm chính trị|chính trị)\b[^,.;\n]*", re.I
    ),
    "mạng xã hội": re.compile(
        r"\b(?:facebook|instagram|tiktok|zalo|mạng xã hội)\b[^,.;\n]*", re.I
    ),
    "tin nhắn riêng": re.compile(
        r"\b(?:tin nhắn riêng|inbox|đọc trộm|mật khẩu)\b[^,.;\n]*", re.I
    ),
}

KEYWORD_ALIASES: dict[str, dict[str, tuple[str, ...]]] = {
    "relationship_goal": {
        "friendship": ("kết bạn", "bạn bè"),
        "explore": ("tìm hiểu", "tự nhiên", "xem sao"),
        "serious": ("nghiêm túc", "lâu dài"),
    },
    "communication_style": {
        "direct": ("thẳng thắn", "nói thẳng", "trực tiếp"),
        "thoughtful": ("cần thời gian suy nghĩ", "suy nghĩ kỹ", "chậm trả lời"),
        "expressive": ("biểu cảm", "nhiều cảm xúc", "hay chia sẻ"),
        "gentle": ("nhẹ nhàng", "mềm mỏng"),
    },
    "contact_frequency": {
        "low": ("nhắn khi có chuyện", "ít nhắn", "không nhắn nhiều"),
        "medium": ("vừa phải", "thỉnh thoảng", "không cần mỗi ngày"),
        "high": ("mỗi ngày", "nhắn nhiều", "thường xuyên"),
    },
    "social_energy": {
        "introvert": ("hướng nội", "ít người", "yên tĩnh"),
        "ambivert": ("hướng trung", "cân bằng"),
        "extrovert": ("hướng ngoại", "đông người", "giao lưu"),
    },
    "planning_style": {
        "planner": ("lên kế hoạch", "có lịch", "chuẩn bị trước"),
        "flexible": ("linh hoạt", "tùy tình hình"),
        "spontaneous": ("ngẫu hứng", "tự phát", "tùy mood"),
    },
}

LIST_KEYWORDS: dict[str, dict[str, tuple[str, ...]]] = {
    "core_values": {
        "Phát triển bản thân": ("phát triển bản thân", "học hỏi"),
        "Gia đình": ("gia đình",),
        "Trung thực": ("trung thực", "thành thật"),
        "Tự do": ("tự do",),
        "Sáng tạo": ("sáng tạo",),
        "Ổn định": ("ổn định",),
        "Tử tế": ("tử tế",),
        "Trách nhiệm": ("trách nhiệm",),
    },
    "interests": {
        "Công nghệ": ("công nghệ", "lập trình"),
        "Du lịch": ("du lịch", "đi phượt"),
        "Board game": ("board game", "boardgame"),
        "Âm nhạc": ("âm nhạc", "nghe nhạc"),
        "Điện ảnh": ("điện ảnh", "xem phim"),
        "Thể thao": ("thể thao",),
        "Nấu ăn": ("nấu ăn",),
        "Nhiếp ảnh": ("nhiếp ảnh", "chụp ảnh"),
        "Đọc sách": ("đọc sách",),
        "Game": ("chơi game", "gaming"),
        "Cà phê": ("cà phê", "cafe"),
    },
    "preferred_activities": {
        "Cà phê": ("cà phê", "cafe"),
        "Workshop": ("workshop",),
        "Đi bộ": ("đi bộ",),
        "Board game": ("board game", "boardgame"),
        "Triển lãm": ("triển lãm",),
        "Ăn vặt": ("ăn vặt",),
        "Xem phim": ("xem phim", "điện ảnh"),
        "Thể thao nhẹ": ("thể thao nhẹ",),
    },
    "boundaries": {
        "Tôn trọng thời gian riêng": (
            "thời gian riêng",
            "không gian riêng",
            "cần ở một mình",
        ),
        "Hẹn trước": ("hẹn trước", "báo trước"),
        "Giao tiếp thẳng": ("giao tiếp thẳng", "nói thẳng"),
        "Đúng giờ": ("đúng giờ",),
        "Không hút thuốc": ("không hút thuốc",),
        "Không ép trả lời ngay": (
            "không ép trả lời",
            "không cần trả lời ngay",
            "chậm trả lời",
        ),
    },
}

PROFILE_SCHEMA = {
    "type": "object",
    "properties": {
        "fields": {
            "type": "object",
            "properties": {
                "display_name": {"type": "string"},
                **{
                    field: {"type": "string", "enum": sorted(values)}
                    for field, values in SINGLE_FIELDS.items()
                },
                **{
                    field: {"type": "array", "items": {"type": "string"}}
                    for field in LIST_FIELDS
                },
            },
        },
        "unmapped_notes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["fields", "unmapped_notes"],
}


def _unique(values: list[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        clean = str(value).strip()
        if clean and clean.casefold() not in {item.casefold() for item in result}:
            result.append(clean)
    return result


def _without_sensitive(text: str) -> tuple[str, list[str]]:
    clean = text
    warnings: list[str] = []
    for label, pattern in SENSITIVE_PATTERNS.items():
        if pattern.search(clean):
            warnings.append(label)
            clean = pattern.sub(" ", clean)
    return re.sub(r"\s+", " ", clean).strip(" ,.;"), warnings


def _contains_sensitive(text: str) -> bool:
    return any(pattern.search(text) for pattern in SENSITIVE_PATTERNS.values())


def _run_with_timeout(function, timeout: int = TIMEOUT_SECONDS):
    output: queue.Queue[Any] = queue.Queue(maxsize=1)

    def worker() -> None:
        try:
            output.put(function())
        except Exception as exc:  # pragma: no cover - provider-specific
            output.put(exc)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise TimeoutError("Provider vượt quá thời gian chờ.")
    result = output.get_nowait()
    if isinstance(result, Exception):
        raise result
    return result


class ProfileParser:
    """Create explicit profile-change proposals from voluntary text."""

    def __init__(self, provider: BaseLLMProvider) -> None:
        self.provider = provider

    @staticmethod
    def _deterministic_fields(text: str) -> dict[str, Any]:
        lowered = text.casefold()
        fields: dict[str, Any] = {}
        for field, choices in KEYWORD_ALIASES.items():
            for canonical, aliases in choices.items():
                if any(alias in lowered for alias in aliases):
                    fields[field] = canonical
                    break
        for field, choices in LIST_KEYWORDS.items():
            found = [
                canonical
                for canonical, aliases in choices.items()
                if any(alias in lowered for alias in aliases)
            ]
            if found:
                fields[field] = found
        return fields

    @staticmethod
    def _sanitize_fields(candidate: Any) -> dict[str, Any]:
        if not isinstance(candidate, dict):
            return {}
        safe: dict[str, Any] = {}
        display_name = candidate.get("display_name")
        if (
            isinstance(display_name, str)
            and 0 < len(display_name.strip()) <= 32
            and not _contains_sensitive(display_name)
        ):
            safe["display_name"] = display_name.strip()
        for field, values in SINGLE_FIELDS.items():
            value = candidate.get(field)
            if isinstance(value, str) and value in values:
                safe[field] = value
        for field in LIST_FIELDS:
            values = candidate.get(field)
            if isinstance(values, list):
                cleaned = [
                    str(item).strip()
                    for item in values
                    if str(item).strip()
                    and len(str(item).strip()) <= 60
                    and not _contains_sensitive(str(item))
                ]
                if cleaned:
                    safe[field] = _unique(cleaned)[:8]
        return safe

    @staticmethod
    def _merge(profile: dict[str, Any], fields: dict[str, Any]) -> dict[str, Any]:
        proposed = deepcopy(profile)
        for field, value in fields.items():
            if field in LIST_FIELDS:
                proposed[field] = _unique(
                    [*proposed.get(field, []), *value]
                )
            else:
                proposed[field] = value
        return proposed

    @staticmethod
    def _changes(
        current: dict[str, Any], proposed: dict[str, Any]
    ) -> list[dict[str, Any]]:
        changes: list[dict[str, Any]] = []
        for field in FIELD_LABELS:
            before = current.get(field, [] if field in LIST_FIELDS else "")
            after = proposed.get(field, [] if field in LIST_FIELDS else "")
            if before != after:
                changes.append(
                    {
                        "field": field,
                        "label": FIELD_LABELS[field],
                        "before": before,
                        "after": after,
                    }
                )
        return changes

    def parse(
        self,
        profile_id: str,
        current_profile: dict[str, Any],
        text: str,
    ) -> dict[str, Any]:
        clean_text, warnings = _without_sensitive(text)
        fallback_fields = self._deterministic_fields(clean_text)
        fields = fallback_fields
        unmapped_notes: list[str] = []
        used_fallback = True

        if clean_text and not isinstance(self.provider, MockProvider):
            try:
                candidate = _run_with_timeout(
                    lambda: self.provider.generate_json(
                        json.dumps(
                            {
                                "profile_id": profile_id,
                                "current_profile": current_profile,
                                "voluntary_text": clean_text,
                            },
                            ensure_ascii=False,
                        ),
                        schema=PROFILE_SCHEMA,
                        system_prompt=REACT_SYSTEM_PROMPT
                        + "\n\n"
                        + PROFILE_PARSE_PROMPT,
                    )
                )
                fields = {
                    **fallback_fields,
                    **self._sanitize_fields(candidate.get("fields")),
                }
                raw_notes = candidate.get("unmapped_notes", [])
                if isinstance(raw_notes, list):
                    unmapped_notes = _unique(
                        [
                            str(note)[:180]
                            for note in raw_notes
                            if isinstance(note, str) and note.strip()
                        ]
                    )[:4]
                used_fallback = False
            except Exception:
                used_fallback = True

        if clean_text and not fields and not unmapped_notes:
            unmapped_notes = [clean_text[:180]]

        proposed = self._merge(current_profile, fields)
        proposed["user_id"] = profile_id
        validation = validate_profile(proposed)
        missing_fields = validation["missing_fields"]
        suggested_prompts: list[str] = []
        for missing in missing_fields:
            key = missing.split(" ", 1)[0]
            prompt = MISSING_PROMPTS.get(key)
            if prompt and prompt not in suggested_prompts:
                suggested_prompts.append(prompt)

        return {
            "status": "proposal",
            "profile_id": profile_id,
            "proposed_profile": proposed,
            "changes": self._changes(current_profile, proposed),
            "missing_fields": missing_fields,
            "unmapped_notes": unmapped_notes,
            "suggested_prompts": suggested_prompts[:3],
            "warnings": [
                f"Đã bỏ qua dữ liệu nhạy cảm: {label}." for label in warnings
            ],
            "used_fallback": used_fallback,
        }
