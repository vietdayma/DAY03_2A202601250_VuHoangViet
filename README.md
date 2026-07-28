# Lab 03: Chatbot vs ReAct Agent — Cupid Agent

## 1. Tổng quan

**Hợp Cạ Không?** so sánh mức độ phù hợp từ thông tin hai người tự nguyện
cung cấp. Hệ thống không dự đoán tình yêu và không đọc cảm xúc.

- **Chatbot baseline:** chỉ đưa lời khuyên chung, không có profile, tool hoặc
  bằng chứng để chấm một cặp cụ thể.
- **ReAct Agent:** Gemini chọn tool bằng function calling; LangGraph điều phối
  `Action → Observation` cho đến khi đủ evidence.
- **Scoring:** tool deterministic tính năm chiều 30/25/20/15/10. LLM không
  được tạo hoặc sửa điểm.
- **Guardrails:** chặn dữ liệu thiếu, riêng tư, suy đoán cảm xúc, tool sai,
  action lặp và vượt `MAX_ITERATIONS`.

## 2. Kiến trúc

```text
User query
   ├─ Không cần dữ liệu cụ thể → Chatbot baseline
   └─ Cần profile/evidence
        → LangGraph Agent
        → ToolNode
        → Observation
        → Verifier
        → Deterministic finalizer
```

Nếu Gemini Pro lỗi, hệ thống thử Flash; nếu cả hai không khả dụng, offline
planner vẫn gọi cùng tool deterministic và công khai trạng thái fallback.

## 3. Rubric chấm điểm Lab

| Tiêu chí | Trọng số | Bằng chứng |
| :--- | :---: | :--- |
| Agentic Fit & Test Design | 20% | `docs/trace_eval.md`, `config/test_cases.json` |
| ReAct Implementation & Tools | 30% | `src/tools.py`, `src/app.py` |
| Guardrails & Observability | 20% | `src/prompts.py`, `docs/trace_eval.md` |
| Cross-audit / Safe fallback | 20% | Edge cases, failed trace và recovery |
| Hybrid Decision Flowchart | 10% | `docs/hybrid_flowchart.mermaid` |

Rubric tương thích do ứng dụng sử dụng:

| Chiều | Điểm tối đa |
| :--- | :---: |
| Giá trị và mục tiêu | 30 |
| Phong cách giao tiếp | 25 |
| Sở thích chung | 20 |
| Nhịp sống | 15 |
| Giới hạn | 10 |

## 4. Chạy bài

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/app.py
```

Chạy test:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

## 5. Artifacts

- `README.md` — Tổng quan kiến trúc và rubric.
- `docs/PHAN_CONG_CONG_VIEC.md` — Phân công 5 roles và checklist 4 mốc.
- `docs/DANH_SACH_DE_TAI.md` — Danh sách 10 đề tài gợi ý.
- `docs/trace_eval.md` — Scoring Matrix, baseline comparison và trace.
- `config/test_cases.json` — Bộ test cases.
- `src/tools.py` — Tool registry.
- `src/prompts.py` — Baseline/ReAct prompt và guardrails.
- `src/app.py` — Core app tích hợp Agent.
