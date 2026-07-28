"""Level 1 demo: fixed-rule Cupid bot, intentionally not an agent."""


def rule_based_bot(user_input: str) -> str:
    """Match a few phrases; no LLM, profile, memory or tool access."""
    text = user_input.lower()
    if text.startswith(("chào", "hello", "hi ")):
        return "Chào bạn! Cupid bản luật cố định chỉ trả lời được vài câu cơ bản."
    if "dữ liệu" in text or "riêng tư" in text:
        return "Cupid chỉ dùng thông tin hai người tự nguyện cung cấp."
    if "điểm" in text or "hợp" in text:
        return "Bản rule-based không có profile hay rubric nên không thể chấm điểm."
    return "Mình chưa có rule cho câu này. Hãy thử Cupid Agent để phân tích có evidence."


if __name__ == "__main__":
    print("=== LEVEL 1: CUPID RULE-BASED BOT ===")
    for query in ("Chào Cupid", "Dữ liệu có riêng tư không?", "Hai bạn hợp bao nhiêu điểm?"):
        print(f"User: {query}\nBot: {rule_based_bot(query)}\n")
