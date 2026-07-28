"""Level 4 contrast: autonomy is deliberately out of scope for Cupid.

Cupid is intentionally a Level 3 ReAct-style assistant: it analyses voluntary
input but never messages people, stores profiles or commits a profile change
without the MC.  This demo makes that product boundary explicit.
"""


class AutonomousGoalAgent:
    """Illustrate a plan while refusing actions that Cupid must not automate."""

    def __init__(self, goal: str) -> None:
        self.goal = goal
        self.memory: list[str] = []

    def execute(self) -> None:
        self.memory = [
            "Đọc profile tự nguyện trong phiên hiện tại.",
            "Đề xuất một hoạt động hoặc thay đổi profile.",
            "Dừng để MC xác nhận; không nhắn tin hay lưu dữ liệu.",
        ]
        print(f"=== LEVEL 4 CONTRAST: {self.goal} ===")
        for step, item in enumerate(self.memory, start=1):
            print(f"Plan {step}: {item}")
        print("Boundary: Cupid không phải autonomous agent và không tự thực thi hành động bên ngoài.")


if __name__ == "__main__":
    AutonomousGoalAgent("Giúp hai người bắt chuyện an toàn").execute()
