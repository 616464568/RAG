const STORAGE_KEY = "rag_chat_sessions_v1";

function nowTs() {
  return Date.now();
}

function shortId() {
  return Math.random().toString(16).slice(2, 10);
}

function loadSessions() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const data = JSON.parse(raw);
    return Array.isArray(data) ? data : [];
  } catch {
    return [];
  }
}

function saveSessions(sessions) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
}

function createSession() {
  const id = shortId();
  return {
    id,
    title: "新对话",
    createdAt: nowTs(),
    updatedAt: nowTs(),
    messages: [],
  };
}

function formatTime(ts) {
  const d = new Date(ts);
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  return `${hh}:${mm}`;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function toast(msg) {
  const t = el("div", "toast", msg);
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 1800);
}

const dom = {
  chatList: document.getElementById("chatList"),
  newChatBtn: document.getElementById("newChatBtn"),
  clearBtn: document.getElementById("clearBtn"),
  messages: document.getElementById("messages"),
  input: document.getElementById("input"),
  sendBtn: document.getElementById("sendBtn"),
  activeChatTitle: document.getElementById("activeChatTitle"),
};

let sessions = loadSessions();
let activeId = sessions[0]?.id || null;
if (!activeId) {
  const s = createSession();
  sessions.unshift(s);
  activeId = s.id;
  saveSessions(sessions);
}

function getActiveSession() {
  return sessions.find((s) => s.id === activeId) || sessions[0];
}

function setActiveSession(id) {
  activeId = id;
  renderSidebar();
  renderMessages();
}

function updateTitleFromFirstUserMessage(session) {
  const firstUser = session.messages.find((m) => m.role === "user");
  if (!firstUser) return;
  const t = firstUser.content.trim().slice(0, 18);
  session.title = t || "新对话";
}

function renderSidebar() {
  dom.chatList.innerHTML = "";
  sessions
    .slice()
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .forEach((s) => {
      const item = el("div", "chat-item" + (s.id === activeId ? " active" : ""));
      const left = el("div");
      const title = el("div", "chat-item-title", s.title || "新对话");
      const meta = el("div", "chat-item-meta", formatTime(s.updatedAt));
      left.appendChild(title);
      left.appendChild(meta);
      item.appendChild(left);
      item.addEventListener("click", () => setActiveSession(s.id));
      dom.chatList.appendChild(item);
    });

  const active = getActiveSession();
  dom.activeChatTitle.textContent = active?.title || "新对话";
}

function renderMessages() {
  dom.messages.innerHTML = "";
  const session = getActiveSession();
  dom.activeChatTitle.textContent = session?.title || "新对话";

  if (!session.messages.length) {
    const empty = el("div", "bubble", "有需要我帮你检索并回答的问题吗？");
    const row = el("div", "bubble-row assistant");
    empty.classList.add("assistant");
    row.appendChild(empty);
    dom.messages.appendChild(row);
    return;
  }

  for (const m of session.messages) {
    const row = el("div", "bubble-row " + m.role);
    const bubble = el("div", "bubble " + m.role, m.content);
    row.appendChild(bubble);

    if (m.role === "assistant" && (m.sources?.length || m.retrieved?.length)) {
      const sources = el("div", "sources");
      if (m.sources?.length) {
        sources.appendChild(el("div", null, "Sources: " + m.sources.join(", ")));
      }
      if (m.retrieved?.length) {
        const best = m.retrieved[0];
        sources.appendChild(
          el("div", null, `Top score: ${best.score.toFixed(4)} (${best.source || "unknown"})`)
        );
      }
      bubble.appendChild(sources);
    }

    dom.messages.appendChild(row);
  }

  dom.messages.scrollTop = dom.messages.scrollHeight;
}

function persist() {
  saveSessions(sessions);
}

function newChat() {
  const s = createSession();
  sessions.unshift(s);
  activeId = s.id;
  persist();
  renderSidebar();
  renderMessages();
  dom.input.focus();
}

function clearActive() {
  const session = getActiveSession();
  if (!session) return;
  session.messages = [];
  session.title = "新对话";
  session.updatedAt = nowTs();
  persist();
  renderSidebar();
  renderMessages();
}

async function sendMessage() {
  const session = getActiveSession();
  if (!session) return;

  const content = dom.input.value.trim();
  if (!content) return;

  const memoryMaxMessages = 10;

  dom.input.value = "";
  const userMsg = { role: "user", content, ts: nowTs() };
  session.messages.push(userMsg);
  updateTitleFromFirstUserMessage(session);
  session.updatedAt = nowTs();
  persist();
  renderSidebar();
  renderMessages();

  dom.sendBtn.disabled = true;
  dom.input.disabled = true;

  const thinking = { role: "assistant", content: "思考中…", ts: nowTs(), _pending: true };
  session.messages.push(thinking);
  renderMessages();

  try {
    let history = session.messages
      .filter((m) => !m._pending)
      .filter((m) => m.role === "user" || m.role === "assistant")
      .map((m) => ({ role: m.role, content: String(m.content || "") }));

    if (history.length && history[history.length - 1].role === "user") {
      const last = history[history.length - 1].content.trim();
      if (last === content) history = history.slice(0, -1);
    }

    history = history.slice(-memoryMaxMessages);

    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: content, session_id: session.id, history }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data?.detail || "请求失败");
    }

    session.messages = session.messages.filter((m) => !m._pending);
    session.messages.push({
      role: "assistant",
      content: data.answer || "",
      ts: nowTs(),
      sources: data.sources || [],
      retrieved: data.retrieved || [],
    });
    session.updatedAt = nowTs();
    persist();
    renderSidebar();
    renderMessages();
  } catch (e) {
    session.messages = session.messages.filter((m) => !m._pending);
    session.messages.push({
      role: "assistant",
      content: `出错了：${e?.message || String(e)}`,
      ts: nowTs(),
    });
    session.updatedAt = nowTs();
    persist();
    renderSidebar();
    renderMessages();
    toast("请求失败，请检查后端服务或 .env 配置");
  } finally {
    dom.sendBtn.disabled = false;
    dom.input.disabled = false;
    dom.input.focus();
  }
}

// ========== 文件上传逻辑 ==========
const uploadInput = document.getElementById("uploadInput");
const uploadStatus = document.getElementById("uploadStatus");

uploadInput.addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;

  if (!file.name.endsWith(".md")) {
    toast("目前仅支持上传 .md 文件");
    uploadInput.value = ""; // 重置
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  uploadStatus.textContent = "上传并处理中...";
  uploadStatus.style.color = "#6b7280";

  try {
    const res = await fetch("/api/upload", {
      method: "POST",
      body: formData,
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "上传失败");
    }

    uploadStatus.textContent = "✅ " + data.filename + " 已加入知识库";
    uploadStatus.style.color = "#10b981";
    toast("文档上传成功！");
    
    // 3秒后清除状态
    setTimeout(() => {
      uploadStatus.textContent = "";
    }, 3000);
  } catch (err) {
    console.error(err);
    uploadStatus.textContent = "❌ " + (err.message || "上传出错");
    uploadStatus.style.color = "#ef4444";
    toast("上传出错：" + err.message);
  } finally {
    uploadInput.value = ""; // 允许再次上传同名文件
  }
});

dom.newChatBtn.addEventListener("click", newChat);
dom.clearBtn.addEventListener("click", clearActive);
dom.sendBtn.addEventListener("click", sendMessage);

dom.input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

document.querySelectorAll(".chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    const q = btn.getAttribute("data-suggest");
    dom.input.value = q || "";
    dom.input.focus();
  });
});

renderSidebar();
renderMessages();
