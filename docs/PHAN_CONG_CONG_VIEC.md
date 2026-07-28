# Sổ tay phân công & checklist thực hành

## 1. Bảng phân vai 5 Roles

| Vai trò (Role) | File đảm nhận | Nhiệm vụ chính | Người đảm nhận | MSSV |
| :--- | :--- | :--- | :--- | :--- |
| **Role 1: Product Architect** | `config/test_cases.json` | Chọn đề tài, thiết kế test cases và expected behavior. | Lê Văn Tuấn | 2A202601016 |
| **Role 2: Tool Engineer** | `src/tools.py` | Khai báo tool contract, scoring deterministic và xử lý lỗi. | Nguyễn Trọng Khánh | 2A202602035 |
| **Role 3: Prompt Engineer** | `src/prompts.py` | Viết baseline prompt, ReAct prompt và guardrails. | Vũ Hoàng Việt | 2A202601250 |
| **Role 4: Core Developer / Integrator** | `src/app.py` | Ghép prompt, tools, LangGraph Agent và chạy ứng dụng. | Hoàng Tuấn Minh | 2A202601500 |
| **Role 5: Observability** | `docs/trace_eval.md` | Scoring Matrix, baseline comparison, trace và flowchart. | Cao Hương Giang | 2A202601420 |

## 2. Checklist theo 4 mốc

### MỐC 1: Agentic Fit

- [x] Chọn đề tài **Hợp Cạ Không? — Cupid Agent**.
- [x] Điền Scoring Matrix theo bốn tiêu chí Agentic Fit.
- [x] Xác định tool registry phù hợp với đề tài.
- [x] Xác định failure modes: thiếu profile, tool sai, args sai, action lặp,
  provider lỗi và yêu cầu xâm phạm riêng tư.

### MỐC 2: Baseline Chatbot & Tool Specs

- [x] `config/test_cases.json` có câu đơn giản, multi-step và edge case.
- [x] `src/tools.py` có docstring, input/output contract và `AVAILABLE_TOOLS`.
- [x] `src/prompts.py` có `CHATBOT_BASELINE_PROMPT`.
- [x] `src/app.py` có `load_test_cases()` và `run_baseline_chatbot()`.
- [x] `docs/trace_eval.md` ghi hạn chế của Chatbot baseline.

### MỐC 3: ReAct Loop & Safeguards

- [x] `src/prompts.py` có `REACT_SYSTEM_PROMPT`, `MAX_ITERATIONS` và
  `TIMEOUT_SECONDS`.
- [x] `src/app.py` có `run_react_agent()` tích hợp Agent thật.
- [x] LangGraph chạy vòng `LLM → Action/ToolNode → Observation → LLM`.
- [x] Trace chỉ hiển thị Action/Observation, không lộ chain-of-thought.
- [x] Guardrail dừng an toàn khi dữ liệu thiếu, tool lặp hoặc provider lỗi.

### MỐC 4: Cross-audit & Hybrid Flowchart

- [x] Có edge cases đọc cảm xúc, tin nhắn riêng, dữ liệu thiếu và LLM lỗi.
- [x] `docs/trace_eval.md` có failed trace, root cause và recovery.
- [x] `docs/hybrid_flowchart.mermaid` phân biệt Chatbot path và ReAct Agent path.
- [x] Test suite xác nhận fallback và termination an toàn.
