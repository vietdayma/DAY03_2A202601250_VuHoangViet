"use strict";

const state = {
  options: null,
  demo: null,
  currentResult: null,
  currentProfiles: null,
  pendingProfileProposals: { a: null, b: null },
  pendingChatProposal: null,
  chatMessages: [],
};

const scenes = ["intro", "setup", "processing", "result", "message"];

const singleFields = [
  {
    field: "relationship_goal",
    label: "Mục tiêu kết nối",
    optionKey: "relationship_goals",
    helper: "Bạn đang muốn kết bạn, tìm hiểu hay nghiêm túc?",
  },
  {
    field: "communication_style",
    label: "Phong cách giao tiếp",
    optionKey: "communication_styles",
    helper: "Cách bạn thường nói và phản hồi.",
  },
  {
    field: "contact_frequency",
    label: "Nhịp liên lạc",
    optionKey: "contact_frequencies",
    helper: "Tần suất khiến bạn thấy thoải mái.",
  },
  {
    field: "social_energy",
    label: "Năng lượng xã hội",
    optionKey: "social_energies",
    helper: "Bạn nạp năng lượng một mình hay cùng mọi người?",
  },
  {
    field: "planning_style",
    label: "Cách lên kế hoạch",
    optionKey: "planning_styles",
    helper: "Chuẩn bị trước, linh hoạt hay ngẫu hứng?",
  },
];

const multiFields = [
  {
    field: "core_values",
    label: "Giá trị quan trọng",
    optionKey: "core_values",
    minimum: 2,
    placeholder: "Gõ một giá trị rồi Enter",
  },
  {
    field: "interests",
    label: "Sở thích",
    optionKey: "interests",
    minimum: 3,
    placeholder: "Gõ một sở thích rồi Enter",
  },
  {
    field: "preferred_activities",
    label: "Hoạt động thấy thoải mái",
    optionKey: "activities",
    minimum: 1,
    placeholder: "Gõ một hoạt động rồi Enter",
  },
  {
    field: "boundaries",
    label: "Giới hạn muốn được tôn trọng",
    optionKey: "boundaries",
    minimum: 1,
    placeholder: "Gõ một giới hạn rồi Enter",
  },
];

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function showScene(id) {
  scenes.forEach((sceneId) => {
    document.getElementById(sceneId).classList.toggle("is-hidden", sceneId !== id);
  });
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function profileRoot(profile) {
  return document.querySelector(`[data-profile="${profile}"]`);
}

function optionObjects(optionKey) {
  return state.options[optionKey].map((option) =>
    typeof option === "string" ? { value: option, label: option } : option,
  );
}

function singleDefinition(field) {
  return singleFields.find((item) => item.field === field);
}

function singleLabel(field, value) {
  const definition = singleDefinition(field);
  if (!definition) return String(value || "");
  const match = optionObjects(definition.optionKey).find(
    (option) => option.value === value || option.label === value,
  );
  return match ? match.label : String(value || "");
}

function canonicalSingle(field, visibleValue) {
  const definition = singleDefinition(field);
  const normalized = String(visibleValue || "").trim().toLocaleLowerCase("vi");
  if (!definition) return normalized;
  const options = optionObjects(definition.optionKey);
  // Exact match first
  const exact = options.find(
    (option) =>
      option.value.toLocaleLowerCase("vi") === normalized ||
      option.label.toLocaleLowerCase("vi") === normalized,
  );
  if (exact) return exact.value;
  // Fuzzy match: input contains a known label or value
  if (normalized) {
    // Sort by label length descending so longer (more specific) labels match first
    const sorted = [...options].sort(
      (a, b) => b.label.length - a.label.length,
    );
    const fuzzy = sorted.find(
      (option) =>
        normalized.includes(option.label.toLocaleLowerCase("vi")) ||
        normalized.includes(option.value.toLocaleLowerCase("vi")),
    );
    if (fuzzy) return fuzzy.value;
  }
  return String(visibleValue || "").trim();
}

function formatValue(field, value) {
  if (Array.isArray(value)) return value.join(", ") || "Chưa có";
  return singleDefinition(field) ? singleLabel(field, value) : String(value || "Chưa có");
}

function makeSuggestionButton(profile, field, option, isMulti = false) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "suggestion-chip";
  button.dataset.profile = profile;
  button.dataset.field = field;
  button.dataset.value = option.value;
  button.textContent = option.label;
  button.setAttribute("aria-pressed", "false");
  button.addEventListener("click", () => {
    if (isMulti) {
      toggleMultiValue(profile, field, option.value);
    } else {
      const input = document.getElementById(`${profile}_${field}`);
      input.value = option.label;
      input.dispatchEvent(new Event("input", { bubbles: true }));
    }
  });
  return button;
}

function createSingleField(profile, definition) {
  const wrapper = document.createElement("div");
  wrapper.className = "field";
  wrapper.innerHTML = `
    <label class="field-label" for="${profile}_${definition.field}">${definition.label}</label>
    <p class="field-helper">${definition.helper}</p>
    <input
      id="${profile}_${definition.field}"
      data-field="${definition.field}"
      autocomplete="off"
      maxlength="60"
    >
    <div class="suggestion-row" aria-label="Gợi ý ${definition.label}"></div>
  `;
  const suggestions = wrapper.querySelector(".suggestion-row");
  optionObjects(definition.optionKey).forEach((option) => {
    suggestions.appendChild(
      makeSuggestionButton(profile, definition.field, option, false),
    );
  });
  wrapper.querySelector("input").addEventListener("input", () => {
    refreshSuggestionStates(profile, definition.field);
  });
  return wrapper;
}

function createMultiField(profile, definition) {
  const wrapper = document.createElement("fieldset");
  wrapper.className = "field";
  wrapper.dataset.fieldset = definition.field;
  wrapper.innerHTML = `
    <legend class="field-label">${definition.label}</legend>
    <p class="field-helper">Cần ít nhất ${definition.minimum}. Gõ tự do hoặc chọn gợi ý.</p>
    <div class="token-editor" data-token-editor="${definition.field}">
      <div class="token-list" data-token-list="${definition.field}"></div>
      <input
        class="token-input"
        data-token-input="${definition.field}"
        maxlength="60"
        placeholder="${definition.placeholder}"
        aria-label="Thêm ${definition.label}"
      >
    </div>
    <div class="suggestion-row" aria-label="Gợi ý ${definition.label}"></div>
  `;
  const suggestions = wrapper.querySelector(".suggestion-row");
  optionObjects(definition.optionKey).forEach((option) => {
    suggestions.appendChild(
      makeSuggestionButton(profile, definition.field, option, true),
    );
  });
  const input = wrapper.querySelector(".token-input");
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === ",") {
      event.preventDefault();
      addMultiValue(profile, definition.field, input.value);
      input.value = "";
    }
    if (
      event.key === "Backspace" &&
      !input.value &&
      getMultiValues(profile, definition.field).length
    ) {
      const values = getMultiValues(profile, definition.field);
      setMultiValues(profile, definition.field, values.slice(0, -1));
    }
  });
  input.addEventListener("blur", () => {
    if (input.value.trim()) {
      addMultiValue(profile, definition.field, input.value);
      input.value = "";
    }
  });
  return wrapper;
}

function createNaturalComposer(profile) {
  const section = document.createElement("section");
  section.className = "natural-composer";
  section.innerHTML = `
    <div class="natural-heading">
      <div>
        <h4>Kể thêm về bạn này</h4>
        <p>Cupid sẽ chỉ đề xuất thay đổi, chưa tự điền.</p>
      </div>
      <span>AI hỗ trợ</span>
    </div>
    <label class="sr-only" for="${profile}_natural_text">Mô tả thêm bằng ngôn ngữ tự nhiên</label>
    <textarea
      id="${profile}_natural_text"
      data-natural-text
      maxlength="800"
      rows="4"
      placeholder="Ví dụ: Mình hướng nội, thích cà phê, âm nhạc và cần thời gian riêng..."
    ></textarea>
    <div class="natural-actions">
      <span class="natural-status" data-natural-status role="status"></span>
      <button class="button button-secondary parse-profile-button" type="button">
        Để Cupid đọc
      </button>
    </div>
    <div class="profile-proposal is-hidden" data-profile-proposal></div>
  `;
  section
    .querySelector(".parse-profile-button")
    .addEventListener("click", () => parseNaturalProfile(profile));
  return section;
}

function createProfileFields(profile) {
  const container = document.getElementById(
    profile === "a" ? "profileAFields" : "profileBFields",
  );
  container.replaceChildren();

  const nameField = document.createElement("div");
  nameField.className = "field field-name";
  nameField.innerHTML = `
    <label class="field-label" for="${profile}_display_name">Tên hiển thị</label>
    <p class="field-helper">Tên gọi trên màn reveal, không cần tên thật.</p>
    <input id="${profile}_display_name" data-field="display_name" maxlength="32"
      autocomplete="off">
  `;
  container.appendChild(nameField);
  singleFields.forEach((definition) => {
    container.appendChild(createSingleField(profile, definition));
  });
  multiFields.forEach((definition) => {
    container.appendChild(createMultiField(profile, definition));
  });
  container.appendChild(createNaturalComposer(profile));

  const nameInput = document.getElementById(`${profile}_display_name`);
  nameInput.addEventListener("input", () => {
    const heading = document.getElementById(
      profile === "a" ? "profileAHeading" : "profileBHeading",
    );
    heading.textContent = nameInput.value.trim() || `Profile ${profile.toUpperCase()}`;
  });
}

function getMultiValues(profile, field) {
  return [
    ...profileRoot(profile).querySelectorAll(
      `[data-token-list="${field}"] .token-pill`,
    ),
  ].map((token) => token.dataset.value);
}

function setMultiValues(profile, field, values) {
  const list = profileRoot(profile).querySelector(`[data-token-list="${field}"]`);
  list.replaceChildren();
  const unique = [];
  values.forEach((rawValue) => {
    const value = String(rawValue || "").trim();
    if (!value || unique.some((item) => item.toLocaleLowerCase("vi") === value.toLocaleLowerCase("vi"))) {
      return;
    }
    unique.push(value);
    const token = document.createElement("span");
    token.className = "token-pill";
    token.dataset.value = value;
    const text = document.createElement("span");
    text.textContent = value;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.setAttribute("aria-label", `Xóa ${value}`);
    remove.textContent = "×";
    remove.addEventListener("click", () => {
      token.remove();
      refreshSuggestionStates(profile, field);
    });
    token.append(text, remove);
    list.appendChild(token);
  });
  refreshSuggestionStates(profile, field);
}

function addMultiValue(profile, field, value) {
  const clean = String(value || "").trim().replace(/,$/, "");
  if (!clean) return;
  setMultiValues(profile, field, [...getMultiValues(profile, field), clean]);
}

function toggleMultiValue(profile, field, value) {
  const values = getMultiValues(profile, field);
  const exists = values.some(
    (item) => item.toLocaleLowerCase("vi") === value.toLocaleLowerCase("vi"),
  );
  setMultiValues(
    profile,
    field,
    exists
      ? values.filter(
          (item) => item.toLocaleLowerCase("vi") !== value.toLocaleLowerCase("vi"),
        )
      : [...values, value],
  );
}

function refreshSuggestionStates(profile, field) {
  const root = profileRoot(profile);
  const multiDefinition = multiFields.find((item) => item.field === field);
  const activeValues = multiDefinition
    ? getMultiValues(profile, field).map((item) => item.toLocaleLowerCase("vi"))
    : [canonicalSingle(field, document.getElementById(`${profile}_${field}`).value)];
  root.querySelectorAll(
    `.suggestion-chip[data-field="${field}"]`,
  ).forEach((button) => {
    const selected = activeValues.some(
      (value) => value.toLocaleLowerCase("vi") === button.dataset.value.toLocaleLowerCase("vi"),
    );
    button.classList.toggle("is-selected", selected);
    button.setAttribute("aria-pressed", String(selected));
  });
}

function readProfile(profile) {
  const root = profileRoot(profile);
  const result = {
    user_id: profile.toUpperCase(),
    display_name: root.querySelector("[data-field=display_name]").value.trim(),
  };
  singleFields.forEach(({ field }) => {
    result[field] = canonicalSingle(
      field,
      root.querySelector(`[data-field="${field}"]`).value,
    );
  });
  multiFields.forEach(({ field }) => {
    result[field] = getMultiValues(profile, field);
  });
  return result;
}

function validateProfile(profile) {
  const label = profile.display_name || "Một profile";
  const errors = [];
  if (!profile.display_name) errors.push(`${label} chưa có tên hiển thị`);
  singleFields.forEach(({ field, label: fieldLabel }) => {
    if (!profile[field] || !String(profile[field]).trim()) {
      errors.push(`${label}: ${fieldLabel.toLocaleLowerCase("vi")} không được để trống`);
    }
  });
  multiFields.forEach(({ field, label: fieldLabel, minimum }) => {
    if (profile[field].length < minimum) {
      errors.push(`${label}: ${fieldLabel.toLocaleLowerCase("vi")} cần ít nhất ${minimum}`);
    }
  });
  return errors;
}

function applyProfile(profile, profileData) {
  const root = profileRoot(profile);
  root.querySelector("[data-field=display_name]").value = profileData.display_name || "";
  singleFields.forEach(({ field }) => {
    root.querySelector(`[data-field="${field}"]`).value = singleLabel(
      field,
      profileData[field],
    );
    refreshSuggestionStates(profile, field);
  });
  multiFields.forEach(({ field }) => {
    setMultiValues(profile, field, profileData[field] || []);
  });
  const heading = document.getElementById(
    profile === "a" ? "profileAHeading" : "profileBHeading",
  );
  heading.textContent = profileData.display_name || `Profile ${profile.toUpperCase()}`;
}

function clearProfile(profile) {
  const root = profileRoot(profile);
  root.querySelectorAll("input[data-field]").forEach((input) => {
    input.value = "";
  });
  root.querySelector("[data-natural-text]").value = "";
  root.querySelector("[data-natural-status]").textContent = "";
  root.querySelector("[data-profile-proposal]").classList.add("is-hidden");
  multiFields.forEach(({ field }) => setMultiValues(profile, field, []));
  singleFields.forEach(({ field }) => refreshSuggestionStates(profile, field));
  state.pendingProfileProposals[profile] = null;
  document.getElementById(
    profile === "a" ? "profileAHeading" : "profileBHeading",
  ).textContent = `Profile ${profile.toUpperCase()}`;
}

function clearProfiles() {
  clearProfile("a");
  clearProfile("b");
  state.currentProfiles = null;
  state.currentResult = null;
  resetChat();
  document.getElementById("formError").textContent = "";
}

function loadDemo() {
  applyProfile("a", state.demo.profile_a);
  applyProfile("b", state.demo.profile_b);
  profileRoot("a").querySelector("[data-natural-text]").value =
    "Mình thích học hỏi, công nghệ, du lịch và cần thời gian riêng.";
  profileRoot("b").querySelector("[data-natural-text]").value =
    "Mình hướng nội, nhẹ nhàng, thích chụp ảnh và những buổi cà phê yên tĩnh.";
  document.getElementById("formError").textContent = "";
}

function proposalChangeMarkup(change) {
  return `
    <li>
      <strong>${escapeHtml(change.label)}</strong>
      <span>${escapeHtml(formatValue(change.field, change.before))}</span>
      <b aria-hidden="true">→</b>
      <span>${escapeHtml(formatValue(change.field, change.after))}</span>
    </li>
  `;
}

function renderProfileProposal(profile, result) {
  const panel = profileRoot(profile).querySelector("[data-profile-proposal]");
  const changeMarkup = result.changes.length
    ? `<ul class="proposal-changes">${result.changes.map(proposalChangeMarkup).join("")}</ul>`
    : `<p class="proposal-empty">Cupid chưa nhận ra thuộc tính chắc chắn để thêm.</p>`;
  const notes = result.unmapped_notes.length
    ? `<p class="proposal-note"><strong>Chưa dùng để chấm:</strong> ${escapeHtml(result.unmapped_notes.join(" "))}</p>`
    : "";
  const warnings = result.warnings.length
    ? `<p class="proposal-warning">${escapeHtml(result.warnings.join(" "))}</p>`
    : "";
  const suggestions = result.suggested_prompts.length
    ? `<div class="proposal-prompts">${result.suggested_prompts
        .map((item) => `<button type="button">${escapeHtml(item)}</button>`)
        .join("")}</div>`
    : "";
  panel.innerHTML = `
    <div class="proposal-title">
      <div>
        <strong>Cupid hiểu như thế này</strong>
        <span>${result.used_fallback ? "Đọc bằng bộ từ khóa an toàn" : "Gemini đã chuẩn hóa"}</span>
      </div>
      <button class="proposal-close" type="button" aria-label="Đóng đề xuất">×</button>
    </div>
    ${changeMarkup}
    ${notes}
    ${warnings}
    ${suggestions}
    <div class="proposal-actions">
      <button class="button button-primary apply-profile-proposal" type="button" ${result.changes.length ? "" : "disabled"}>
        Áp dụng thay đổi
      </button>
      <button class="button button-secondary discard-profile-proposal" type="button">Bỏ qua</button>
    </div>
  `;
  panel.classList.remove("is-hidden");
  panel.querySelector(".proposal-close").addEventListener("click", () => {
    panel.classList.add("is-hidden");
  });
  panel.querySelector(".discard-profile-proposal").addEventListener("click", () => {
    state.pendingProfileProposals[profile] = null;
    panel.classList.add("is-hidden");
  });
  panel.querySelector(".apply-profile-proposal").addEventListener("click", () => {
    applyProfile(profile, result.proposed_profile);
    state.pendingProfileProposals[profile] = null;
    panel.classList.add("is-hidden");
    const status = profileRoot(profile).querySelector("[data-natural-status]");
    status.textContent = "Đã áp dụng sau xác nhận.";
  });
  panel.querySelectorAll(".proposal-prompts button").forEach((button) => {
    button.addEventListener("click", () => {
      const textarea = profileRoot(profile).querySelector("[data-natural-text]");
      textarea.value = button.textContent;
      textarea.focus();
    });
  });
}

async function parseNaturalProfile(profile) {
  const root = profileRoot(profile);
  const textarea = root.querySelector("[data-natural-text]");
  const status = root.querySelector("[data-natural-status]");
  const button = root.querySelector(".parse-profile-button");
  const text = textarea.value.trim();
  if (!text) {
    status.textContent = "Hãy kể một chút trước nhé.";
    textarea.focus();
    return;
  }
  button.disabled = true;
  button.textContent = "Đang đọc...";
  status.textContent = "Cupid đang tách dữ kiện.";
  try {
    const response = await fetch("/api/profile/parse", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        profile_id: profile.toUpperCase(),
        current_profile: readProfile(profile),
        text,
      }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.message || "Không đọc được mô tả.");
    state.pendingProfileProposals[profile] = result;
    renderProfileProposal(profile, result);
    status.textContent = result.used_fallback
      ? "Đã đọc offline. Bạn kiểm tra lại nhé."
      : "Gemini đã tạo đề xuất. Chưa có gì được tự áp dụng.";
  } catch (error) {
    status.textContent = error.message || "Không kết nối được với Cupid.";
  } finally {
    button.disabled = false;
    button.textContent = "Để Cupid đọc";
  }
}

function addTraceItem(item) {
  const list = document.getElementById("traceList");
  const element = document.createElement("li");
  element.className = "trace-item";
  element.innerHTML = `
    <span class="trace-step">${String(item.step).padStart(2, "0")}</span>
    <div>
      <strong>
        ${escapeHtml(item.label)}
        <small class="trace-source">${item.decision_source === "llm" ? "LLM quyết định" : "Fallback quyết định"}</small>
      </strong>
      <p>${escapeHtml(item.observation)}</p>
    </div>
  `;
  list.appendChild(element);
  document.getElementById("traceCount").textContent = String(item.step).padStart(2, "0");
}

function wait(milliseconds) {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}

async function revealTrace(trace) {
  document.getElementById("traceList").replaceChildren();
  document.getElementById("traceCount").textContent = "00";
  for (const item of trace) {
    addTraceItem(item);
    await wait(window.matchMedia("(prefers-reduced-motion: reduce)").matches ? 20 : 220);
  }
  await wait(180);
}

function runtimeLabel(runtime, fallback = false) {
  if (!runtime) {
    return fallback ? "LangGraph · Offline fallback" : "LangGraph · Gemini";
  }
  if (runtime.orchestration !== "llm") {
    const reason = runtime.fallback_reason
      ? ` · ${runtime.fallback_reason}`
      : "";
    return `LangGraph · Offline fallback${reason}`;
  }
  const model = String(runtime.model || "Gemini")
    .replace("models/", "")
    .replace("gemini-", "Gemini ");
  return `LangGraph · ${model}`;
}

function renderList(elementId, items) {
  const list = document.getElementById(elementId);
  list.replaceChildren();
  items.forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    list.appendChild(li);
  });
}

function renderResult(result) {
  state.currentResult = result;
  document.getElementById("resultNameA").textContent = result.profile_names.a;
  document.getElementById("resultNameB").textContent = result.profile_names.b;
  document.getElementById("overallScore").textContent = result.overall_score;
  document.getElementById("roastText").textContent = result.roast;
  document.getElementById("activityText").textContent = result.first_activity;
  document.getElementById("icebreakerText").textContent = result.icebreaker;
  document.getElementById("disclaimerText").textContent = result.disclaimer;
  document.getElementById("runtimeBadge").textContent = runtimeLabel(
    result.agent_runtime,
    result.used_fallback,
  );

  const grid = document.getElementById("dimensionGrid");
  grid.replaceChildren();
  result.dimension_scores.forEach((dimension) => {
    const item = document.createElement("article");
    item.className = "dimension-item";
    item.innerHTML = `
      <strong>${dimension.score}<span>/${dimension.max_score}</span></strong>
      <h3>${escapeHtml(dimension.label)}</h3>
      <p>${escapeHtml(dimension.evidence[0] || "")}</p>
    `;
    grid.appendChild(item);
  });
  renderList("strengthsList", result.strengths);
  renderList("clarificationsList", result.clarifications);

  const suggestionButtons = document.querySelectorAll("#chatSuggestions button");
  if (suggestionButtons[2]) {
    suggestionButtons[2].textContent =
      `Nếu ${result.profile_names.b} thích nhắn mỗi ngày thì sao?`;
  }
  renderChat();
}

function launchConfetti() {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const layer = document.getElementById("confettiLayer");
  layer.replaceChildren();
  const colors = ["var(--accent)", "var(--ink)", "#f5a7ad", "#fff8f0"];
  for (let index = 0; index < 42; index += 1) {
    const piece = document.createElement("i");
    piece.className = "confetti";
    piece.style.left = `${Math.random() * 100}%`;
    piece.style.background = colors[index % colors.length];
    piece.style.setProperty("--drift", `${Math.random() * 240 - 120}px`);
    piece.style.setProperty("--spin", `${Math.random() * 900 - 450}deg`);
    piece.style.animationDelay = `${Math.random() * 350}ms`;
    layer.appendChild(piece);
  }
  window.setTimeout(() => layer.replaceChildren(), 2500);
}

function showMessage(result) {
  const title =
    result.status === "refused"
      ? "Cupid xin phép không làm điều đó."
      : "Cupid cần thêm dữ liệu.";
  document.getElementById("messageTitle").textContent = title;
  const missing = result.missing_fields?.length
    ? ` Thiếu: ${result.missing_fields.join(", ")}.`
    : "";
  document.getElementById("messageText").textContent =
    `${result.message || "Không thể hoàn tất yêu cầu."}${missing}`;
  showScene("message");
}

async function analyzeProfiles(options = {}) {
  const profileA = readProfile("a");
  const profileB = readProfile("b");
  const errors = [...validateProfile(profileA), ...validateProfile(profileB)];
  const errorElement = document.getElementById("formError");
  if (errors.length) {
    errorElement.textContent = `${errors.join(". ")}.`;
    if (options.fromChat) showScene("setup");
    return false;
  }
  errorElement.textContent = "";
  if (!options.fromChat) resetChat();

  document.getElementById("processingNames").textContent =
    `${profileA.display_name} × ${profileB.display_name}`;
  document.getElementById("traceList").replaceChildren();
  document.getElementById("traceCount").textContent = "00";
  showScene("processing");

  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        profile_a: profileA,
        profile_b: profileB,
        query: document.getElementById("queryInput").value,
      }),
    });
    const result = await response.json();
    await revealTrace(result.trace || []);
    if (!response.ok || result.status !== "success") {
      showMessage(result);
      return false;
    }
    state.currentProfiles = { profile_a: profileA, profile_b: profileB };
    renderResult(result);
    showScene("result");
    if (options.fromChat) {
      appendChatMessage(
        "assistant",
        `Đã chấm lại sau xác nhận: ${options.previousScore}/100 → ${result.overall_score}/100. Điểm mới vẫn do công thức cố định tính.`,
      );
      window.setTimeout(scrollToChat, 250);
    } else {
      launchConfetti();
    }
    return true;
  } catch (error) {
    showMessage({
      status: "error",
      message: "Không kết nối được với Cupid Agent. Hãy kiểm tra server local.",
    });
    return false;
  }
}

function resetChat() {
  state.chatMessages = [];
  state.pendingChatProposal = null;
  const proposal = document.getElementById("chatProposal");
  proposal.classList.add("is-hidden");
  proposal.replaceChildren();
  renderChat();
}

function appendChatMessage(role, content, trace = [], intent = "") {
  state.chatMessages.push({ role, content, trace, intent });
  state.chatMessages = state.chatMessages.slice(-12);
  renderChat();
}

function renderChat() {
  const log = document.getElementById("chatLog");
  if (!log) return;
  log.replaceChildren();
  if (!state.chatMessages.length) {
    const empty = document.createElement("div");
    empty.className = "chat-empty";
    empty.textContent = "Chọn một câu gợi ý hoặc nhập điều cả lớp đang tò mò.";
    log.appendChild(empty);
    return;
  }
  state.chatMessages.forEach((message) => {
    const article = document.createElement("article");
    article.className = `chat-message chat-message-${message.role}`;
    const label = document.createElement("span");
    label.textContent =
      message.role === "user" ? "Bạn" : message.role === "system" ? "Hệ thống" : "Cupid";
    const paragraph = document.createElement("p");
    paragraph.textContent = message.content;
    article.append(label, paragraph);
    if (message.trace?.length) {
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = `${message.trace.length} tool actions`;
      const list = document.createElement("ol");
      message.trace.forEach((item) => {
        const li = document.createElement("li");
        const source = item.decision_source === "llm" ? "LLM" : "Fallback";
        li.textContent = `[${source}] ${item.label}: ${item.observation}`;
        list.appendChild(li);
      });
      details.append(summary, list);
      article.appendChild(details);
    }
    log.appendChild(article);
  });
  log.scrollTop = log.scrollHeight;
}

function renderChatProposal(proposal) {
  const panel = document.getElementById("chatProposal");
  panel.innerHTML = `
    <div class="proposal-title">
      <div>
        <strong>Xác nhận trước khi chấm lại</strong>
        <span>Profile ${escapeHtml(proposal.profile_id)}</span>
      </div>
    </div>
    <ul class="proposal-changes">
      ${proposal.changes.map(proposalChangeMarkup).join("")}
    </ul>
    ${
      proposal.warnings?.length
        ? `<p class="proposal-warning">${escapeHtml(proposal.warnings.join(" "))}</p>`
        : ""
    }
    <div class="proposal-actions">
      <button class="button button-primary" id="confirmChatProposal" type="button">Xác nhận và chấm lại</button>
      <button class="button button-secondary" id="discardChatProposal" type="button">Không đổi</button>
    </div>
  `;
  panel.classList.remove("is-hidden");
  document.getElementById("discardChatProposal").addEventListener("click", () => {
    state.pendingChatProposal = null;
    panel.classList.add("is-hidden");
    appendChatMessage("assistant", "Đã bỏ đề xuất. Kết quả hiện tại được giữ nguyên.");
  });
  document.getElementById("confirmChatProposal").addEventListener("click", async () => {
    const pending = state.pendingChatProposal;
    if (!pending) return;
    const previousScore = state.currentResult.overall_score;
    applyProfile("a", pending.proposed_profile_a);
    applyProfile("b", pending.proposed_profile_b);
    state.pendingChatProposal = null;
    panel.classList.add("is-hidden");
    await analyzeProfiles({ fromChat: true, previousScore });
  });
}

async function sendChat(rawMessage) {
  const message = String(rawMessage || "").trim();
  const status = document.getElementById("chatStatus");
  const sendButton = document.getElementById("chatSendButton");
  if (!message || !state.currentResult || !state.currentProfiles) return;

  const history = state.chatMessages
    .map(({ role, content, intent }) => ({ role, content, intent }))
    .slice(-12);
  appendChatMessage("user", message);
  sendButton.disabled = true;
  status.textContent = "Cupid đang kiểm tra bằng chứng...";
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...state.currentProfiles,
        analysis: state.currentResult,
        messages: history,
        message,
      }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.reply || "Cupid chưa trả lời được.");
    appendChatMessage(
      "assistant",
      result.reply,
      result.trace || [],
      result.intent || "",
    );
    if (result.requires_confirmation && result.proposal) {
      state.pendingChatProposal = result.proposal;
      renderChatProposal(result.proposal);
    }
    status.textContent = runtimeLabel(result.agent_runtime, result.used_fallback);
  } catch (error) {
    appendChatMessage("assistant", error.message || "Không kết nối được với Cupid.");
    status.textContent = "Có lỗi khi gửi câu hỏi.";
  } finally {
    sendButton.disabled = false;
  }
}

function scrollToChat() {
  document.getElementById("chatPanel").scrollIntoView({
    behavior: "smooth",
    block: "start",
  });
  window.setTimeout(() => document.getElementById("chatInput").focus(), 350);
}

async function initialize() {
  try {
    const [optionsResponse, demoResponse] = await Promise.all([
      fetch("/api/options"),
      fetch("/api/demo-profiles"),
    ]);
    state.options = await optionsResponse.json();
    state.demo = await demoResponse.json();
    createProfileFields("a");
    createProfileFields("b");
    loadDemo();
  } catch (error) {
    document.getElementById("formError").textContent =
      "Không tải được cấu hình Cupid. Hãy khởi động lại server.";
  }

  document.getElementById("startButton").addEventListener("click", () => showScene("setup"));
  document.getElementById("demoFromHero").addEventListener("click", () => {
    loadDemo();
    showScene("setup");
  });
  document.getElementById("loadDemoButton").addEventListener("click", loadDemo);
  document.getElementById("clearButton").addEventListener("click", clearProfiles);
  document.getElementById("analyzeButton").addEventListener("click", () => analyzeProfiles());
  document.getElementById("backToFormButton").addEventListener("click", () => showScene("setup"));
  document.getElementById("whatIfButton").addEventListener("click", scrollToChat);
  document.getElementById("editProfilesButton").addEventListener("click", () => showScene("setup"));
  document.getElementById("newPairButton").addEventListener("click", () => {
    clearProfiles();
    showScene("setup");
  });
  document.querySelectorAll("#chatSuggestions button").forEach((button) => {
    button.addEventListener("click", () => sendChat(button.textContent));
  });
  document.getElementById("chatForm").addEventListener("submit", (event) => {
    event.preventDefault();
    const input = document.getElementById("chatInput");
    const message = input.value;
    input.value = "";
    sendChat(message);
  });
  document.getElementById("themeToggle").addEventListener("click", () => {
    const root = document.documentElement;
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
  });
}

document.addEventListener("DOMContentLoaded", initialize);
