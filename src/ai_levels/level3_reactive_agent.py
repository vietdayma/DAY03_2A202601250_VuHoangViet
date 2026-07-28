"""Level 3 demo: run the actual Cupid LangGraph ReAct Agent offline.

Use this script during a Day 3 explanation to show observable Action →
Observation steps without exposing chain-of-thought or requiring an API key.
"""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from app import DEMO_PROFILES  # noqa: E402
from cupid_agent import CupidAgent  # noqa: E402
from providers import MockProvider  # noqa: E402


def reactive_agent_step() -> None:
    """Print the real deterministic fallback trace for the demo profiles."""
    result = CupidAgent(provider=MockProvider()).analyze(
        deepcopy(DEMO_PROFILES["profile_a"]),
        deepcopy(DEMO_PROFILES["profile_b"]),
        "Phân tích mức độ phù hợp và đề xuất một hoạt động gặp đầu.",
    )
    print("=== LEVEL 3: CUPID LANGGRAPH REACT AGENT ===")
    for item in result.get("trace", []):
        print(f"Action: {item['tool']} → Observation: {item['observation']}")
    print(f"Score: {result.get('overall_score')}/100")
    print(f"Runtime: {result.get('agent_runtime', {})}")


if __name__ == "__main__":
    reactive_agent_step()
