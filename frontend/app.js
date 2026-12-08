const get = (id) => document.getElementById(id);
let chatId = null;   // null means a new chat that is not saved yet
let busy = false;    // true while we wait for an answer

let words = ["Thinking"];
fetch("/words")
  .then((response) => response.json())
  .then((list) => (words = list));

// Show a new word every second until the answer arrives.
function showThinking(box) {
  let i = Math.floor(Math.random() * words.length);
  const next = () => (box.textContent = words[i++ % words.length] + "...");
  next();
  return setInterval(next, 1000);
}

async function send(url, method, body) {
  const response = await fetch(url, {
    method: method,
    headers: { "Content-Type": "application/json" },
    body: body && JSON.stringify(body),
  });
  return response.json();
}

function showPage(name) {
  get("chat").hidden = get("input-bar").hidden = name !== "chat";
  get("analysis").hidden = name !== "analysis";
}

function addMessage(role, text, savedQuestion) {
  const box = document.createElement("div");
  box.className = role;
  box.textContent = text;
  if (savedQuestion) addWrongButton(box, savedQuestion);
  get("messages").append(box);
  box.scrollIntoView();
  return box;
}

function addWrongButton(box, savedQuestion) {
  const button = document.createElement("button");
  button.textContent = "Wrong answer";
  button.onclick = async () => {
    await send("/wrong", "POST", { question: savedQuestion });
    button.textContent = "Removed from cache";
    button.disabled = true;
  };
  box.append(button);
}

// The "Recents" list in the sidebar.
async function loadRecents() {
  const chats = await send("/chats", "GET");
  get("recents").innerHTML = "";
  for (const chat of chats) {
    const row = document.createElement("div");
    row.className = chat.id === chatId ? "item active" : "item";

    const open = document.createElement("button");
    open.textContent = chat.title;
    open.onclick = () => openChat(chat);

    const remove = document.createElement("button");
    remove.textContent = "×";
    remove.title = "Delete chat";
    remove.onclick = async () => {
      if (busy || !confirm("Delete this chat?")) return;
      await send("/chats/" + chat.id, "DELETE");
      if (chat.id === chatId) newChat();
      else loadRecents();
    };

    row.append(open, remove);
    get("recents").append(row);
  }
}

function newChat() {
  if (busy) return;
  chatId = null;
  get("title").textContent = "New chat";
  get("messages").innerHTML = "";
  get("info").textContent = "";
  showPage("chat");
  loadRecents();
  get("question").focus();
}

async function openChat(chat) {
  if (busy) return;
  const messages = await send("/chats/" + chat.id, "GET");
  chatId = chat.id;
  get("title").textContent = chat.title;
  get("messages").innerHTML = "";
  get("info").textContent = "";
  showPage("chat");
  for (const m of messages) addMessage(m.role, m.content, m.saved_question);
  loadRecents();
}

async function ask() {
  const question = get("question").value.trim();
  if (!question || busy) return;
  busy = true;
  get("question").value = "";
  get("info").textContent = "";
  addMessage("user", question);
  const box = addMessage("assistant", "");
  const timer = showThinking(box);

  try {
    const data = await send("/chat", "POST", { question: question, chat_id: chatId });
    clearInterval(timer);
    box.textContent = data.error || data.answer;
    if (!data.error) {
      if (chatId === null) get("title").textContent = question.slice(0, 40);
      chatId = data.chat_id;
      if (data.saved_question) addWrongButton(box, data.saved_question);
      get("info").textContent =
        (data.hit ? "From cache" : "From model") + " in " + (data.ms / 1000).toFixed(1) + " s";
    }
  } catch (error) {
    box.textContent = "Cannot reach the server. Is it running?";
  } finally {
    clearInterval(timer);
    busy = false;
    loadRecents();
  }
}

const seconds = (ms) => (ms ? (ms / 1000).toFixed(2) + " s" : "-");

async function loadAnalytics() {
  const s = await send("/stats", "GET");
  get("alerts").textContent = s.alerts.join(" ");
  get("total").textContent = s.total;
  get("hits").textContent = s.hits;
  get("errors").textContent = s.errors;
  get("time").textContent = seconds(s.average_ms);
  get("cost").textContent = "$" + Number(s.spend_today.toFixed(4));
}

async function loadExplorer() {
  const entries = await send("/answers", "GET");
  get("entries").innerHTML = entries.length ? "" : "<p>The cache is empty.</p>";
  for (const entry of entries) {
    const box = document.createElement("div");
    box.className = "entry";
    const question = document.createElement("b");
    question.textContent = entry.question;
    const answer = document.createElement("p");
    answer.textContent = entry.answer.slice(0, 200);
    const remove = document.createElement("button");
    remove.textContent = "Delete";
    remove.onclick = async () => {
      await send("/wrong", "POST", { question: entry.question });
      loadExplorer();
    };
    box.append(question, answer, remove);
    get("entries").append(box);
  }
}

async function loadBenchmark() {
  const s = await send("/stats", "GET");
  get("model-time").textContent = seconds(s.model_ms);
  get("cache-time").textContent = seconds(s.cache_ms);
  get("speed").textContent =
    s.model_ms && s.cache_ms
      ? "Cache is " + (s.model_ms / s.cache_ms).toFixed(1) + " times faster."
      : "Ask a question twice to compare.";
}

async function loadSettings() {
  const s = await send("/settings", "GET");
  get("models").textContent = "Chat model: " + s.chat_model + " | Embedding model: " + s.embed_model;
  get("similarity").value = s.similarity;
  get("hours").value = s.hours;
  get("saved").textContent = "";
}

const loaders = {
  analytics: loadAnalytics,
  explorer: loadExplorer,
  benchmark: loadBenchmark,
  settings: loadSettings,
};

function openTab(name) {
  for (const tab of document.querySelectorAll(".tab")) tab.hidden = tab.id !== name;
  for (const button of document.querySelectorAll("[data-tab]")) {
    button.classList.toggle("active", button.dataset.tab === name);
  }
  loaders[name]();
}

function openAnalysis() {
  if (busy) return;
  get("title").textContent = "Analysis";
  showPage("analysis");
  openTab("analytics");
}

for (const button of document.querySelectorAll("[data-tab]")) {
  button.onclick = () => openTab(button.dataset.tab);
}

get("save-settings").onclick = async () => {
  const result = await send("/settings", "POST", {
    similarity: Number(get("similarity").value),
    hours: Number(get("hours").value),
  });
  get("saved").textContent = result.message || "Please enter valid values.";
};

// Day / dark theme, remembered by the browser.
function setTheme(day) {
  document.documentElement.classList.toggle("day", day);
  get("theme").textContent = day ? "Dark mode" : "Day mode";
  localStorage.setItem("theme", day ? "day" : "dark");
}
get("theme").onclick = () => setTheme(!document.documentElement.classList.contains("day"));
setTheme(localStorage.getItem("theme") === "day");

get("new").onclick = newChat;
get("open-analysis").onclick = openAnalysis;
get("ask").onclick = ask;
get("question").onkeydown = (event) => {
  if (event.key === "Enter") ask();
};
get("clear").onclick = async () => {
  if (!confirm("Delete all saved answers?")) return;
  await send("/clear", "POST");
  loadExplorer();
};
newChat();
