const API_BASE = "http://127.0.0.1:8000";

const videoTitleEl = document.getElementById("video-title");
const statusBarEl = document.getElementById("status-bar");
const chatBoxEl = document.getElementById("chat-box");
const chatFormEl = document.getElementById("chat-form");
const questionInputEl = document.getElementById("question-input");
const sendBtnEl = document.getElementById("send-btn");
const clearBtnEl = document.getElementById("clear-btn");

let currentVideoId = null;
let messages = [];

function setStatus(text, type = "") {
  statusBarEl.textContent = text;
  statusBarEl.className = `status-bar ${type}`.trim();
}

function appendMessage(role, content) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = content;
  chatBoxEl.appendChild(div);
  chatBoxEl.scrollTop = chatBoxEl.scrollHeight;
  return div;
}

function renderMessages() {
  chatBoxEl.innerHTML = "";
  for (const msg of messages) {
    appendMessage(msg.role, msg.content);
  }
}

async function saveMessages() {
  if (!currentVideoId) return;
  await chrome.storage.local.set({ [`chat_${currentVideoId}`]: messages });
}

async function loadSavedMessages(videoId) {
  const key = `chat_${videoId}`;
  const stored = await chrome.storage.local.get(key);
  messages = Array.isArray(stored[key]) ? stored[key] : [];
  renderMessages();
}

function extractYouTubeId(url) {
  if (!url) return null;
  const patterns = [
    /(?:v=|\/v\/|youtu\.be\/|\/embed\/|\/shorts\/)([A-Za-z0-9_-]{11})/,
  ];
  for (const pattern of patterns) {
    const match = url.match(pattern);
    if (match) return match[1];
  }
  return null;
}

async function init() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const videoId = extractYouTubeId(tab?.url);

  if (!videoId) {
    videoTitleEl.textContent = "No YouTube video detected";
    setStatus("Open a YouTube video tab and reopen this extension.", "error");
    return;
  }

  currentVideoId = videoId;
  await loadSavedMessages(videoId);
  setStatus("Loading video transcript & building index...");

  try {
    const res = await fetch(`${API_BASE}/load`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: tab.url }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || `Server error (${res.status})`);
    }

    videoTitleEl.textContent = data.title
      ? `${data.title} — ${data.channel}`
      : videoId;
    setStatus("Ready! Ask anything about this video.", "ready");
    questionInputEl.disabled = false;
    sendBtnEl.disabled = false;
    clearBtnEl.hidden = false;
    questionInputEl.focus();
  } catch (err) {
    const msg =
      err.message.includes("Failed to fetch")
        ? "Cannot reach local server. Run: python api_server.py"
        : err.message;
    setStatus(msg, "error");
  }
}

chatFormEl.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = questionInputEl.value.trim();
  if (!question || !currentVideoId) return;

  questionInputEl.value = "";
  questionInputEl.disabled = true;
  sendBtnEl.disabled = true;

  messages.push({ role: "user", content: question });
  appendMessage("user", question);
  await saveMessages();

  const thinkingEl = appendMessage("assistant", "Thinking...");

  try {
    const res = await fetch(`${API_BASE}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id: currentVideoId, question }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || `Server error (${res.status})`);
    }

    thinkingEl.textContent = data.answer;
    messages.push({ role: "assistant", content: data.answer });
    await saveMessages();
  } catch (err) {
    thinkingEl.textContent = `Error: ${err.message}`;
  } finally {
    questionInputEl.disabled = false;
    sendBtnEl.disabled = false;
    questionInputEl.focus();
  }
});

clearBtnEl.addEventListener("click", async () => {
  messages = [];
  renderMessages();
  await saveMessages();
});

init();
