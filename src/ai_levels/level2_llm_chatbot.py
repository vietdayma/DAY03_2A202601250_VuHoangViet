"""Level 2 baseline: Cupid chatbot without profiles, tools or scoring.

This small script is intentionally limited.  It exists for the Day 3
comparison: a single-turn chatbot can offer general advice, but it cannot
claim evidence about a particular pair or create a compatibility score.
"""

def llm_chatbot(user_input: str) -> str:
    """Return a safe, deliberately non-grounded baseline answer."""
    text = user_input.lower()
    if any(term in text for term in ("thích mình", "yêu mình", "cảm xúc")):
        return (
            "Mình không thể biết chắc cảm xúc của người khác. Bạn có thể hỏi "
            "một cách tôn trọng và quan sát sự thoải mái của cả hai."
        )
    if any(term in text for term in ("điểm", "hợp", "sở thích chung", "profile")):
        return (
            "Chatbot baseline không có profile hay tool chấm điểm, nên không thể "
            "kết luận cho một cặp cụ thể."
        )
    return (
        "Một buổi đầu ngắn, ở nơi công khai và ít áp lực thường dễ trò chuyện. "
        "Hãy tôn trọng nhịp độ và giới hạn của cả hai."
    )


if __name__ == "__main__":
    print("=== LEVEL 2: CUPID CHATBOT BASELINE (NO TOOL) ===")
    print(llm_chatbot("Tôi và Linh có sở thích chung nào?"))
