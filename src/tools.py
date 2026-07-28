"""Deterministic tools used by the Cupid ReAct agent.

The tools own every compatibility score.  The language model may explain
observations, but it is never allowed to create or modify a score.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


WEIGHTS = {
    "core_values": 30,
    "communication": 25,
    "shared_interests": 20,
    "lifestyle": 15,
    "boundaries": 10,
}

REQUIRED_PROFILE_FIELDS = {
    "user_id",
    "display_name",
    "relationship_goal",
    "core_values",
    "interests",
    "communication_style",
    "contact_frequency",
    "social_energy",
    "planning_style",
    "preferred_activities",
    "boundaries",
}

GOAL_LABELS = {
    "friendship": "Kết bạn",
    "explore": "Tìm hiểu tự nhiên",
    "serious": "Kết nối nghiêm túc",
}

STYLE_LABELS = {
    "direct": "Thẳng thắn",
    "thoughtful": "Cần thời gian suy nghĩ",
    "expressive": "Biểu cảm",
    "gentle": "Nhẹ nhàng",
}

ENERGY_LABELS = {
    "introvert": "Hướng nội",
    "ambivert": "Hướng trung",
    "extrovert": "Hướng ngoại",
}

PLANNING_LABELS = {
    "planner": "Thích lên kế hoạch",
    "flexible": "Linh hoạt",
    "spontaneous": "Thích ngẫu hứng",
}

CONTACT_LABELS = {
    "low": "Nhắn khi có chuyện",
    "medium": "Liên lạc vừa phải",
    "high": "Muốn trò chuyện mỗi ngày",
}

GOAL_COMPATIBILITY = {
    frozenset(("serious",)): 12,
    frozenset(("explore",)): 11,
    frozenset(("friendship",)): 12,
    frozenset(("serious", "explore")): 8,
    frozenset(("serious", "friendship")): 3,
    frozenset(("explore", "friendship")): 7,
}

COMMUNICATION_COMPATIBILITY = {
    frozenset(("direct",)): 15,
    frozenset(("thoughtful",)): 15,
    frozenset(("expressive",)): 15,
    frozenset(("gentle",)): 15,
    frozenset(("direct", "thoughtful")): 11,
    frozenset(("direct", "expressive")): 12,
    frozenset(("direct", "gentle")): 9,
    frozenset(("thoughtful", "expressive")): 10,
    frozenset(("thoughtful", "gentle")): 13,
    frozenset(("expressive", "gentle")): 12,
}

ORDERED_CONTACT = {"low": 0, "medium": 1, "high": 2}
ORDERED_ENERGY = {"introvert": 0, "ambivert": 1, "extrovert": 2}
ORDERED_PLANNING = {"planner": 0, "flexible": 1, "spontaneous": 2}


class ToolInputError(ValueError):
    """Raised when a tool receives malformed arguments."""


def _clean_list(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    cleaned: list[str] = []
    for item in values:
        text = str(item).strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return cleaned


def _label(mapping: dict[str, str], value: str) -> str:
    return mapping.get(value, value.replace("_", " ").strip().capitalize())


def _pair_score(mapping: dict[frozenset[str], int], a: str, b: str) -> int:
    return mapping.get(frozenset((a, b)), 0)


def _ordered_score(
    mapping: dict[str, int], a: str, b: str, exact: int, adjacent: int, far: int
) -> int:
    if a not in mapping or b not in mapping:
        return 0
    difference = abs(mapping[a] - mapping[b])
    return exact if difference == 0 else adjacent if difference == 1 else far


def _result(
    score: int,
    maximum: int,
    evidence: list[str],
    strengths: list[str] | None = None,
    clarifications: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "score": max(0, min(maximum, int(round(score)))),
        "max_score": maximum,
        "evidence": evidence,
        "strengths": strengths or [],
        "clarifications": clarifications or [],
    }


def get_user_profile(user_id: str, profile_store: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Read one profile from the request-scoped profile store."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ToolInputError("user_id phải là chuỗi không rỗng.")
    profile = profile_store.get(user_id)
    if profile is None:
        return {
            "ok": False,
            "error": f"Không tìm thấy profile '{user_id}'.",
            "user_id": user_id,
        }
    return {"ok": True, "profile": deepcopy(profile)}


# Keyword aliases for normalizing free-form text → enum values
_SINGLE_FIELD_ALIASES: dict[str, dict[str, tuple[str, ...]]] = {
    "relationship_goal": {
        "friendship": ("kết bạn", "bạn bè", "friendship"),
        "explore": ("tìm hiểu", "tự nhiên", "xem sao", "explore"),
        "serious": ("nghiêm túc", "lâu dài", "serious", "kết nối nghiêm túc"),
    },
    "communication_style": {
        "direct": ("thẳng thắn", "nói thẳng", "trực tiếp", "direct"),
        "thoughtful": (
            "cần thời gian suy nghĩ",
            "suy nghĩ kỹ",
            "chậm trả lời",
            "thoughtful",
        ),
        "expressive": ("biểu cảm", "nhiều cảm xúc", "hay chia sẻ", "expressive"),
        "gentle": ("nhẹ nhàng", "mềm mỏng", "gentle"),
    },
    "contact_frequency": {
        "low": ("nhắn khi có chuyện", "ít nhắn", "không nhắn nhiều", "low"),
        "medium": (
            "vừa phải",
            "thỉnh thoảng",
            "không cần mỗi ngày",
            "liên lạc vừa phải",
            "medium",
        ),
        "high": (
            "mỗi ngày",
            "nhắn nhiều",
            "thường xuyên",
            "trò chuyện mỗi ngày",
            "high",
        ),
    },
    "social_energy": {
        "introvert": ("hướng nội", "ít người", "yên tĩnh", "introvert"),
        "ambivert": ("hướng trung", "cân bằng", "ambivert"),
        "extrovert": ("hướng ngoại", "đông người", "giao lưu", "extrovert"),
    },
    "planning_style": {
        "planner": ("lên kế hoạch", "có lịch", "chuẩn bị trước", "planner"),
        "flexible": ("linh hoạt", "tùy tình hình", "flexible"),
        "spontaneous": ("ngẫu hứng", "tự phát", "tùy mood", "spontaneous"),
    },
}

# All valid enum values per field (for direct exact match)
_SINGLE_FIELD_ENUMS: dict[str, set[str]] = {
    field: set(aliases.keys()) for field, aliases in _SINGLE_FIELD_ALIASES.items()
}


def _normalize_single_fields(profile: dict[str, Any]) -> dict[str, Any]:
    """Map free-form text in single-choice fields to known enum values.

    If the value is already a valid enum, keep it. Otherwise, try to find
    a matching alias in the user's text. Longest alias matches first to
    avoid false positives (e.g., "tìm hiểu" before "tự nhiên").
    """
    for field, aliases in _SINGLE_FIELD_ALIASES.items():
        raw = str(profile.get(field, "")).strip()
        if not raw:
            continue
        # Already a valid enum value — keep as is
        if raw in _SINGLE_FIELD_ENUMS[field]:
            continue
        # Try to match against aliases (case-insensitive)
        lowered = raw.casefold()
        matched = False
        # Sort aliases by length desc — longer aliases are more specific
        for enum_val, keywords in sorted(
            aliases.items(), key=lambda pair: -max(len(k) for k in pair[1])
        ):
            for keyword in keywords:
                if keyword in lowered:
                    profile[field] = enum_val
                    matched = True
                    break
            if matched:
                break
    return profile


def validate_profile(profile: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a voluntarily supplied Cupid profile."""
    if not isinstance(profile, dict):
        raise ToolInputError("profile phải là một object JSON.")

    normalized = deepcopy(profile)
    for key in ("display_name", "relationship_goal", "communication_style"):
        normalized[key] = str(normalized.get(key, "")).strip()
    for key in ("contact_frequency", "social_energy", "planning_style", "user_id"):
        normalized[key] = str(normalized.get(key, "")).strip()
    for key in ("core_values", "interests", "preferred_activities", "boundaries"):
        normalized[key] = _clean_list(normalized.get(key))

    # Normalize free-form text to known enum values via keyword aliases
    normalized = _normalize_single_fields(normalized)

    missing = sorted(
        field
        for field in REQUIRED_PROFILE_FIELDS
        if field not in normalized
        or normalized[field] == ""
        or (isinstance(normalized[field], list) and not normalized[field])
    )
    if len(normalized.get("core_values", [])) < 2:
        missing.append("core_values (chọn ít nhất 2)")
    if len(normalized.get("interests", [])) < 3:
        missing.append("interests (chọn ít nhất 3)")

    return {
        "ok": not missing,
        "missing_fields": sorted(set(missing)),
        "profile": normalized,
        "summary": (
            f"{normalized.get('display_name') or 'Profile'} có đủ dữ liệu phân tích."
            if not missing
            else "Profile còn thiếu: " + ", ".join(sorted(set(missing)))
        ),
    }


def compare_core_values(profile_a: dict[str, Any], profile_b: dict[str, Any]) -> dict[str, Any]:
    """Score shared core values and connection goals on a fixed 30-point rubric."""
    values_a = set(_clean_list(profile_a.get("core_values")))
    values_b = set(_clean_list(profile_b.get("core_values")))
    shared = sorted(values_a & values_b)
    denominator = max(1, min(len(values_a), len(values_b)))
    values_score = round(18 * len(shared) / denominator)

    goal_a = str(profile_a.get("relationship_goal", ""))
    goal_b = str(profile_b.get("relationship_goal", ""))
    goal_score = _pair_score(GOAL_COMPATIBILITY, goal_a, goal_b)
    total = values_score + goal_score

    strengths: list[str] = []
    clarifications: list[str] = []
    if shared:
        strengths.append("Cùng ưu tiên " + ", ".join(shared) + ".")
    else:
        clarifications.append("Chưa có giá trị cốt lõi trùng nhau trong dữ liệu đã chọn.")
    if goal_score >= 10:
        strengths.append(
            f"Mục tiêu kết nối tương đồng: {_label(GOAL_LABELS, goal_a)}."
        )
    elif goal_a != goal_b:
        clarifications.append(
            "Mục tiêu kết nối khác nhau: "
            f"{_label(GOAL_LABELS, goal_a)} và {_label(GOAL_LABELS, goal_b)}."
        )

    return _result(
        total,
        WEIGHTS["core_values"],
        [
            f"Giá trị chung {len(shared)}/{denominator}: {', '.join(shared) or 'chưa có'}.",
            f"Điểm mục tiêu kết nối: {goal_score}/12.",
        ],
        strengths,
        clarifications,
    )


def compare_communication_styles(
    profile_a: dict[str, Any], profile_b: dict[str, Any]
) -> dict[str, Any]:
    """Score communication style and desired contact rhythm on 25 points."""
    style_a = str(profile_a.get("communication_style", ""))
    style_b = str(profile_b.get("communication_style", ""))
    contact_a = str(profile_a.get("contact_frequency", ""))
    contact_b = str(profile_b.get("contact_frequency", ""))

    style_score = _pair_score(COMMUNICATION_COMPATIBILITY, style_a, style_b)
    contact_score = _ordered_score(ORDERED_CONTACT, contact_a, contact_b, 10, 7, 3)
    total = style_score + contact_score

    strengths: list[str] = []
    clarifications: list[str] = []
    if style_a == style_b:
        strengths.append(
            f"Cùng phong cách giao tiếp {_label(STYLE_LABELS, style_a).lower()}."
        )
    else:
        clarifications.append(
            "Phong cách giao tiếp khác nhau: "
            f"{_label(STYLE_LABELS, style_a)} và {_label(STYLE_LABELS, style_b)}."
        )
    if contact_a == contact_b:
        strengths.append(
            f"Cùng kỳ vọng nhịp liên lạc: {_label(CONTACT_LABELS, contact_a)}."
        )
    elif contact_score <= 3:
        clarifications.append(
            "Hai bên nên nói rõ tần suất nhắn tin mong muốn trước khi kết luận."
        )

    return _result(
        total,
        WEIGHTS["communication"],
        [
            f"Phong cách: {_label(STYLE_LABELS, style_a)} / {_label(STYLE_LABELS, style_b)}.",
            f"Nhịp liên lạc: {_label(CONTACT_LABELS, contact_a)} / {_label(CONTACT_LABELS, contact_b)}.",
        ],
        strengths,
        clarifications,
    )


def find_shared_interests(
    profile_a: dict[str, Any], profile_b: dict[str, Any]
) -> dict[str, Any]:
    """Find shared interests and score their overlap on 20 points."""
    interests_a = set(_clean_list(profile_a.get("interests")))
    interests_b = set(_clean_list(profile_b.get("interests")))
    shared = sorted(interests_a & interests_b)
    union = interests_a | interests_b
    score = round(WEIGHTS["shared_interests"] * len(shared) / max(1, len(union)))

    strengths = (
        ["Có điểm bắt chuyện tự nhiên từ " + ", ".join(shared) + "."]
        if shared
        else []
    )
    clarifications = (
        []
        if shared
        else ["Chưa thấy sở thích chung; nên ưu tiên một hoạt động mới, ít áp lực."]
    )
    return {
        **_result(
            score,
            WEIGHTS["shared_interests"],
            [f"Sở thích chung: {', '.join(shared) or 'chưa có'}."],
            strengths,
            clarifications,
        ),
        "shared_interests": shared,
    }


def compare_lifestyle_and_boundaries(
    profile_a: dict[str, Any], profile_b: dict[str, Any]
) -> dict[str, Any]:
    """Score lifestyle alignment and explicit boundaries on 15 + 10 points."""
    energy_a = str(profile_a.get("social_energy", ""))
    energy_b = str(profile_b.get("social_energy", ""))
    planning_a = str(profile_a.get("planning_style", ""))
    planning_b = str(profile_b.get("planning_style", ""))

    energy_score = _ordered_score(ORDERED_ENERGY, energy_a, energy_b, 8, 5, 2)
    planning_score = _ordered_score(
        ORDERED_PLANNING, planning_a, planning_b, 7, 4, 1
    )
    lifestyle_score = energy_score + planning_score

    boundaries_a = set(_clean_list(profile_a.get("boundaries")))
    boundaries_b = set(_clean_list(profile_b.get("boundaries")))
    shared_boundaries = sorted(boundaries_a & boundaries_b)
    boundary_union = boundaries_a | boundaries_b
    boundaries_score = (
        round(10 * len(shared_boundaries) / max(1, len(boundary_union)))
        if boundary_union
        else 5
    )

    strengths: list[str] = []
    clarifications: list[str] = []
    if energy_a == energy_b:
        strengths.append(
            f"Cùng mức năng lượng xã hội: {_label(ENERGY_LABELS, energy_a)}."
        )
    else:
        clarifications.append(
            "Năng lượng xã hội khác nhau; nên chọn không gian để cả hai đều thoải mái."
        )
    if planning_a == planning_b:
        strengths.append(
            f"Cùng kiểu tổ chức: {_label(PLANNING_LABELS, planning_a)}."
        )
    elif abs(ORDERED_PLANNING.get(planning_a, 0) - ORDERED_PLANNING.get(planning_b, 0)) == 2:
        clarifications.append(
            "Một người thích lên kế hoạch, một người thiên về ngẫu hứng."
        )
    if shared_boundaries:
        strengths.append(
            "Cùng coi trọng " + ", ".join(shared_boundaries) + "."
        )
    elif boundary_union:
        clarifications.append(
            "Giới hạn cá nhân chưa trùng nhau; cần hỏi thay vì tự suy đoán."
        )

    return {
        "lifestyle": _result(
            lifestyle_score,
            WEIGHTS["lifestyle"],
            [
                f"Năng lượng: {_label(ENERGY_LABELS, energy_a)} / {_label(ENERGY_LABELS, energy_b)}.",
                f"Lên kế hoạch: {_label(PLANNING_LABELS, planning_a)} / {_label(PLANNING_LABELS, planning_b)}.",
            ],
            strengths[:2],
            clarifications[:2],
        ),
        "boundaries": _result(
            boundaries_score,
            WEIGHTS["boundaries"],
            [
                "Giới hạn cùng ưu tiên: "
                + (", ".join(shared_boundaries) if shared_boundaries else "chưa có dữ liệu trùng")
                + "."
            ],
            strengths[2:],
            clarifications[2:],
        ),
    }


def detect_potential_conflicts(
    profile_a: dict[str, Any],
    profile_b: dict[str, Any],
    dimension_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Collect evidence-backed differences without labelling either person."""
    clarifications: list[str] = []
    for result in dimension_results.values():
        for item in result.get("clarifications", []):
            if item not in clarifications:
                clarifications.append(item)

    if not clarifications:
        clarifications.append(
            "Dữ liệu khá đồng thuận, nhưng hai bên vẫn nên xác nhận kỳ vọng trực tiếp."
        )
    return {
        "clarifications": clarifications[:3],
        "summary": f"Phát hiện {len(clarifications)} điểm nên trao đổi thêm.",
    }


def recommend_connection(
    profile_a: dict[str, Any],
    profile_b: dict[str, Any],
    shared_interests: list[str],
    clarifications: list[str],
) -> dict[str, Any]:
    """Recommend a low-pressure activity, icebreaker and bounded playful roast."""
    activities_a = set(_clean_list(profile_a.get("preferred_activities")))
    activities_b = set(_clean_list(profile_b.get("preferred_activities")))
    shared_activities = sorted(activities_a & activities_b)
    name_a = str(profile_a.get("display_name", "Người A"))
    name_b = str(profile_b.get("display_name", "Người B"))

    if shared_activities:
        activity = shared_activities[0]
        first_activity = (
            f"Thử một buổi {activity} khoảng 60-90 phút, đủ thời gian trò chuyện "
            "nhưng không tạo áp lực phải kéo dài."
        )
    elif (
        profile_a.get("social_energy") == "introvert"
        or profile_b.get("social_energy") == "introvert"
    ):
        first_activity = (
            "Chọn một quán cà phê yên tĩnh có board game. Hoạt động chung giúp giảm "
            "áp lực phải nói liên tục."
        )
    else:
        first_activity = (
            "Thử một workshop ngắn hoặc đi bộ ở không gian mở để câu chuyện có điểm bám."
        )

    if shared_interests:
        interest = shared_interests[0]
        icebreaker = (
            f"Cả hai cùng thích {interest}. Nếu được rủ nhau thử một phiên bản mới "
            "của sở thích đó cuối tuần này, hai bạn sẽ chọn gì?"
        )
    else:
        icebreaker = (
            "Nếu cuối tuần được thử một hoạt động hoàn toàn mới, bạn sẽ chọn điều gì "
            "và vì sao?"
        )

    planning_a = profile_a.get("planning_style")
    planning_b = profile_b.get("planning_style")
    if {planning_a, planning_b} == {"planner", "spontaneous"}:
        roast = (
            f"{name_a} và {name_b}: một người mở lịch trước bảy ngày, người kia mở "
            "niềm tin vào vũ trụ. Chốt giờ trước, còn bất ngờ để sau."
        )
    elif (
        profile_a.get("social_energy") == "introvert"
        and profile_b.get("social_energy") == "introvert"
    ):
        roast = (
            f"{name_a} và {name_b} đều hướng nội. Chemistry có thể rất sâu, ngay sau "
            "khi có người chịu nói câu đầu tiên."
        )
    elif profile_a.get("contact_frequency") != profile_b.get("contact_frequency"):
        roast = (
            f"Một người xem tin nhắn là nhịp tim, người kia xem nó như email công việc. "
            f"{name_a} và {name_b} nên thống nhất nhịp trước."
        )
    else:
        roast = (
            f"{name_a} và {name_b} khá cùng sóng. Cupid xin nhắc nhẹ: giống nhau "
            "không có nghĩa là được quyền đoán ý nhau."
        )

    return {
        "first_activity": first_activity,
        "icebreaker": icebreaker,
        "roast": roast,
        "evidence": [
            "Hoạt động dựa trên sở thích và mức năng lượng đã cung cấp.",
            "Câu mở đầu chỉ dùng sở thích chung, không suy đoán cảm xúc.",
        ],
        "clarification_basis": clarifications[:2],
    }


AVAILABLE_TOOLS = {
    "get_user_profile": get_user_profile,
    "validate_profile": validate_profile,
    "compare_core_values": compare_core_values,
    "compare_communication_styles": compare_communication_styles,
    "find_shared_interests": find_shared_interests,
    "compare_lifestyle_and_boundaries": compare_lifestyle_and_boundaries,
    "detect_potential_conflicts": detect_potential_conflicts,
    "recommend_connection": recommend_connection,
}
