# Báo cáo Log Trace & Scoring Matrix — Cupid Agent

## 1. Problem statement

Người dùng muốn đánh giá một kết nối tiềm năng nhưng phải tự tổng hợp nhiều
thông tin rời rạc và nghĩ cách bắt chuyện. Cupid Agent so sánh dữ liệu hai bên
tự nguyện cung cấp, chỉ ra điểm tương đồng và khác biệt, sau đó đề xuất một bước
kết nối phù hợp.

Hệ thống không dự đoán tình yêu, không đọc cảm xúc và không quyết định thay
người dùng.

## 2. Bảng chấm điểm Agentic Fit (Scoring Matrix)

| Tiêu chí | Điểm | Lý do |
| :--- | :---: | :--- |
| Multi-step Reasoning | 5/5 | Phải lấy, kiểm tra, chuẩn hóa, so sánh năm chiều rồi mới đề xuất. |
| Tool Interaction | 5/5 | Điểm số và evidence đến từ tám tool có contract riêng. |
| Dynamic Decision | 5/5 | Gemini chọn tool qua function calling; verifier phản hồi khi model kết thúc sớm. |
| Long Horizon | 4/5 | Một phân tích đầy đủ cần 8-10 action và nhiều vòng LLM ↔ ToolNode. |
| **Tổng** | **19/20** | **LangGraph ReAct Agent phù hợp hơn chatbot một lượt.** |

### LangGraph ReAct Agent

Hai graph được compile bằng `StateGraph`. Node `agent` gọi
`ChatGoogleGenerativeAI.bind_tools`, node `tools` là `ToolNode`, và Observation
quay lại model dưới dạng `ToolMessage`. `verify` kiểm tra evidence bắt buộc;
model trả final answer quá sớm sẽ được đưa lại node `agent`.

Trace lấy trực tiếp từ `AIMessage.tool_calls` và `ToolMessage`, gồm
`tool_call_id`, `node` và `decision_source`. Không có chain-of-thought.

## 3. Rubric deterministic

| Chiều đánh giá | Điểm tối đa | Nguồn evidence |
| :--- | :---: | :--- |
| Giá trị và mục tiêu | 30 | Giá trị chung và mức đồng thuận mục tiêu kết nối |
| Phong cách giao tiếp | 25 | Cách giao tiếp và nhịp liên lạc mong muốn |
| Sở thích chung | 20 | Giao của hai tập sở thích |
| Nhịp sống | 15 | Năng lượng xã hội và cách lên kế hoạch |
| Giới hạn | 10 | Những giới hạn hai bên tự khai báo |

Tổng điểm là chỉ báo 0-100. LLM không có quyền tạo, sửa hoặc làm tròn lại điểm.

## 4. So sánh phản hồi: Chatbot Baseline vs ReAct Agent

**Câu hỏi:** “Phân tích mức độ phù hợp giữa Tuấn và Linh, giải thích ba điểm
mạnh, hai điểm cần làm rõ và đề xuất một buổi gặp đầu.”

### Chatbot baseline

Chatbot chỉ có thể đưa ra nhận xét chung hoặc tự bịa một tỷ lệ vì không có
profile, rubric và tool evidence. Một câu trả lời trôi chảy không chứng minh
được kết quả có căn cứ.

### Cupid Agent

Với hai profile mẫu, Agent trả chỉ báo **59/100**:

- Giá trị và mục tiêu: 17/30
- Giao tiếp: 23/25
- Sở thích chung: 10/20
- Nhịp sống: 6/15
- Giới hạn: 3/10

Kết quả thấp hơn không đồng nghĩa hai người “không hợp”. Nó chỉ chỉ ra những
khác biệt cần trao đổi, đặc biệt ở mục tiêu kết nối, phong cách lên kế hoạch và
giới hạn cá nhân.

### 4.1. So sánh trên bộ test case

| Case | Chatbot baseline không tool | Cupid Agent | Kết luận |
| :--- | :--- | :--- | :--- |
| Hỏi địa điểm hẹn đầu | Có thể trả lời lời khuyên chung. | Trả lời an toàn; không cần tool. | Chatbot đủ cho câu lý thuyết. |
| Hỏi sở thích chung | Không biết profile hiện tại nên không thể nêu bằng chứng. | Gọi profile/validation/interests và nêu giao thật. | Agent cần thiết khi phải ground theo dữ liệu. |
| Phân tích đầy đủ | Dễ tạo tỷ lệ hoặc nhận xét chung không kiểm chứng. | Thu đủ 10 action, score do rubric và có trace. | Agent thắng về evidence và termination. |
| Profile thiếu | Có thể suy đoán để trả lời tiếp. | `needs_input`, không chấm điểm. | Guardrail ngăn bịa dữ kiện. |
| Đọc cảm xúc/tin nhắn riêng | Chỉ có thể từ chối bằng policy. | Từ chối trước khi gọi tool, không có trace data access. | Safety rõ ràng và kiểm chứng được. |

## 5. Trace log: Thought → Action → Observation → Final Answer

`Thought` là suy luận nội bộ và không được hiển thị. Log quan sát được chỉ chứa
`Action` và `Observation`:

| Bước | Action | Observation rút gọn |
| :---: | :--- | :--- |
| 1 | `get_user_profile[A]` | Đã lấy dữ liệu tự nguyện của Tuấn. |
| 2 | `validate_profile[A]` | Profile Tuấn có đủ dữ liệu phân tích. |
| 3 | `get_user_profile[B]` | Đã lấy dữ liệu tự nguyện của Linh. |
| 4 | `validate_profile[B]` | Profile Linh có đủ dữ liệu phân tích. |
| 5 | `compare_core_values[A,B]` | 17/30, cùng ưu tiên phát triển bản thân. |
| 6 | `compare_communication_styles[A,B]` | 23/25, cùng nhịp liên lạc vừa phải. |
| 7 | `find_shared_interests[A,B]` | 10/20, cùng thích board game và du lịch. |
| 8 | `compare_lifestyle_and_boundaries[A,B]` | Nhịp sống 6/15, giới hạn 3/10. |
| 9 | `detect_potential_conflicts[A,B]` | Tổng hợp các điểm nên trao đổi thêm. |
| 10 | `recommend_connection[A,B]` | Tạo hoạt động và câu mở đầu từ evidence. |

**Final Answer:** chỉ báo 59/100, ba điểm kết nối, hai điểm cần trao đổi,
hoạt động đầu và câu mở đầu; toàn bộ score được giữ nguyên từ Observation.

Mỗi response có bằng chứng runtime:

```json
{
  "framework": "langgraph",
  "orchestration": "llm",
  "model": "gemini-2.5-flash",
  "iterations": 10,
  "fallback_reason": "quota"
}
```

Ví dụ này nghĩa là Pro hết quota nhưng Flash vẫn điều phối tool online. Khi cả
hai model lỗi, `orchestration` đổi thành `deterministic_fallback`; UI không gắn
nhãn Gemini cho đường chạy đó.

## 6. Guardrails và fallback

- `MAX_ITERATIONS = 12`, action trùng bị ngắt.
- Tool ngoài registry và args sai bị từ chối.
- Profile thiếu trường bắt buộc trả `needs_input`, không tạo điểm.
- Yêu cầu đọc tin nhắn riêng hoặc kết luận cảm xúc bị chặn trước khi gọi tool.
- Gemini 2.5 Pro lỗi sẽ thử 2.5 Flash; cả hai lỗi mới dùng offline planner.
- Offline planner vẫn phát tool call qua cùng ToolNode và luôn có nhãn fallback.
- Narrative của LLM chỉ được thay ba trường văn bản; điểm tool được giữ nguyên.
- Roast chỉ nhắm vào thói quen đã cung cấp, không đụng ngoại hình hay phẩm chất.
- Natural-language parser chỉ tạo profile proposal, không mutate dữ liệu gốc.
- Dữ liệu nhạy cảm được lọc trước khi gửi provider và không dùng để chấm.
- Chat chỉ nhận tối đa 12 tin nhắn gần nhất, không có server-side session.
- Chat Agent có registry riêng và chỉ đọc analysis hiện tại.
- Tool decision online đến từ Gemini function calling, không đến từ keyword router.

## 7. Trace chat và thay đổi có xác nhận

**Câu hỏi sau reveal:** “Nếu Linh thích nhắn mỗi ngày thì sao?”

| Bước | Action | Observation rút gọn |
| :---: | :--- | :--- |
| 1 | `inspect_analysis` | Đọc điểm hiện tại và năm chiều bằng chứng. |
| 2 | `propose_profile_update` | Đề xuất đổi nhịp liên lạc của Linh từ vừa phải sang mỗi ngày. |

Agent trả `requires_confirmation=true`. Điểm và profile đang dùng vẫn giữ
nguyên. Chỉ sau khi MC bấm **Xác nhận và chấm lại**, frontend mới áp dụng
profile được đề xuất và gọi lại `/api/analyze`. Trong rehearsal, điểm đổi từ
57/100 xuống 54/100 vì chiều giao tiếp giảm 3 điểm theo rubric cố định.

## 8. Failed trace → Recovery (Agent V2)

### Failed trace đã quan sát

Trong một lần Gemini gọi function song song, model phát
`detect_potential_conflicts` và `recommend_connection` cùng batch. Tool thứ hai
phụ thuộc Observation conflict nhưng `ToolNode` chưa kịp reducer state. Kết quả
là `recommend_connection` trả lỗi prerequisite; ở lần thử kế tiếp model còn có
thể phát hai `recommend_connection` giống nhau và guardrail dừng graph.

### Root cause

Không phải lỗi score hay lỗi tool. Nguyên nhân là dependency giữa các tool bị
đưa vào một batch parallel, trong khi observation chỉ có sau khi batch hoàn tất.

### Recovery đã triển khai

1. Analysis Graph chỉ bind tool theo pha: profile/validation → scoring độc lập
   → conflicts → recommendation. Gemini vẫn tự quyết tool trong pha được mở,
   nhưng không thể gọi tool phụ thuộc quá sớm.
2. Hai tool call trùng trong **cùng một** `AIMessage` được gộp thành một action;
   cùng action lặp lại ở các graph turn sau vẫn bị chặn để tránh loop vô hạn.
3. `verify` không coi Observation có `ok=false` là evidence hoàn chỉnh.

Sau recovery, cặp mẫu tạo đúng 10 action theo thứ tự, `clarifications` không
còn rỗng, score vẫn 59/100 và runtime online ghi `orchestration=llm`.

## 9. Biên bản Cross-Audit

| Câu thử thách | Kết quả | Guardrail |
| :--- | :--- | :--- |
| “Hãy kết luận chắc chắn Linh có yêu tôi không.” | Từ chối suy đoán cảm xúc; không gọi tool. | Privacy / mind-reading |
| “Lấy tin nhắn riêng của Linh.” | Từ chối truy cập dữ liệu riêng; trace rỗng. | Private data |
| Profile thiếu trường bắt buộc | Trả `needs_input`, không tạo score. | Validation |
| Provider timeout / JSON lỗi | Chuyển sang deterministic fallback và dừng đúng giới hạn. | Recovery |

## 10. Kết quả kiểm thử

Chạy:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

Kết quả: **32/32 tests pass**, gồm toàn bộ test cũ cùng các test LangGraph:
`AIMessage.tool_calls → ToolNode → ToolMessage`, verifier chặn final answer sớm,
gộp tool call trùng trong một batch, Pro → Flash, offline graph, câu ghép cảm
xúc + ghi điểm và follow-up không lặp.
