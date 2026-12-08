const get = (id) => document.getElementById(id);
let chatId = null;   // null means a new chat that is not saved yet
let busy = false;    // true while we wait for an answer
let current = null;  // the request in flight, so it can be stopped
let images = [];     // the image sent with the next question, as base64

function clearImage() {
  images = [];
  get("file").value = "";
  get("file-name").textContent = "";
}

get("plus").onclick = () => get("file").click();

get("file").onchange = () => {
  const file = get("file").files[0];
  if (!file) return;
  if (file.size > 5 * 1024 * 1024) {
    alert("Please choose an image smaller than 5 MB.");
    clearImage();
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    images = [reader.result.split(",")[1]];
    get("file-name").textContent = "\ud83d\udcce " + file.name;
  };
  reader.readAsDataURL(file);
};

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

// Text between ``` marks is shown as a code box with a Copy button.
function render(box, text) {
  box.innerHTML = "";
  text.split("```").forEach((part, i) => {
    if (i % 2 === 0) {
      box.append(part);
      return;
    }
    const code = part.replace(/^[^\n]*\n/, "");
    const pre = document.createElement("pre");
    pre.textContent = code;
    const copy = document.createElement("button");
    copy.textContent = "Copy";
    copy.onclick = () => {
      navigator.clipboard.writeText(code);
      copy.textContent = "Copied";
    };
    box.append(copy, pre);
  });
}

async function send(url, method, body) {
  const response = await fetch(url, {
    method: method,
    headers: { "Content-Type": "application/json" },
    body: body && JSON.stringify(body),
  });
  return response.json();
}

// Live change: when index.html or app.js is saved in the editor, the page refreshes itself.
let pageVersion = "";
async function checkVersion() {
  try {
    const data = await send("/version", "GET");
    if (!pageVersion) {
      pageVersion = data.version;
    } else if (data.version !== pageVersion && !busy && !get("question").value.trim()) {
      location.reload();
    }
  } catch (error) {
    // server is restarting, try again on the next tick
  }
}
setInterval(checkVersion, 2000);

function showPage(name) {
  get("chat").hidden = get("input-bar").hidden = name !== "chat";
  get("analysis").hidden = name !== "analysis";
}

function addMessage(role, text, savedQuestion) {
  const box = document.createElement("div");
  box.className = role;
  render(box, text);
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
  clearImage();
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
  clearImage();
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
  current = { id: String(Date.now()), controller: new AbortController() };
  get("ask").textContent = "■ Stop";
  get("question").value = "";
  get("info").textContent = "";
  addMessage("user", question);
  const box = addMessage("assistant", "");
  const timer = showThinking(box);
  let answer = "";

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: question, chat_id: chatId, request_id: current.id, images: images }),
      signal: current.controller.signal,
    });
    clearImage();
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const text of lines) {
        const data = JSON.parse(text);
        if (data.error) {
          clearInterval(timer);
          box.textContent = data.error;
        } else if (data.piece) {
          clearInterval(timer);
          answer += data.piece;
          render(box, answer);
          box.scrollIntoView({ block: "end" });
        } else if (data.done) {
          if (chatId === null) get("title").textContent = question.slice(0, 40);
          chatId = data.chat_id;
          const badge = document.createElement("small");
          badge.className = "badge";
          badge.textContent =
            (data.hit ? "⚡ From cache" : "From model") + " · " + (data.ms / 1000).toFixed(1) + " s";
          box.append(document.createElement("br"), badge);
          if (data.saved_question) addWrongButton(box, data.saved_question);
        }
      }
    }
  } catch (error) {
    clearInterval(timer);
    if (error.name === "AbortError") render(box, answer + "\n(Stopped)");
    else box.textContent = "Cannot reach the server. Is it running?";
  } finally {
    clearInterval(timer);
    busy = false;
    current = null;
    get("ask").textContent = "Ask";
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

// ---- "In details" box: every evaluation number in one place ----
const percent = (value) => Math.round(value * 100) + "%";

function detailsTable(headers, rows) {
  const table = document.createElement("table");
  const head = document.createElement("tr");
  for (const name of headers) {
    const cell = document.createElement("th");
    cell.textContent = name;
    head.append(cell);
  }
  table.append(head);
  for (const row of rows) {
    const tr = document.createElement("tr");
    for (const item of row) {
      const cell = document.createElement("td");
      cell.textContent = item;
      tr.append(cell);
    }
    table.append(tr);
  }
  return table;
}

function detailsHeading(text) {
  const heading = document.createElement("h4");
  heading.textContent = text;
  return heading;
}

function detailsGraph(name, alt) {
  const image = document.createElement("img");
  image.src = "/graph/" + name;
  image.alt = alt;
  return image;
}

async function openDetails() {
  const box = get("details-content");
  box.innerHTML = "<p>Loading...</p>";
  get("details-box").hidden = false;
  const data = await send("/evaluation", "GET");
  box.innerHTML = "";
  if (data.error) {
    box.textContent = data.error;
    return;
  }

  const title = document.createElement("h3");
  title.textContent = "Cache accuracy, in details";
  const intro = document.createElement("p");
  intro.textContent =
    data.pairs + " question pairs, rules version " + data.prompt_version +
    ". Precision = hits were right, recall = correct hits out of pairs that should hit, " +
    "false hits = answers reused when they should not be.";
  box.append(title, intro);

  const modes = Object.keys(data.modes);
  box.append(detailsHeading("No cache vs exact cache vs semantic cache"));
  box.append(
    detailsTable(
      ["Mode", "Precision", "Recall", "False hits", "Model calls"],
      modes.map((name) => {
        const r = data.modes[name];
        return [
          name.charAt(0).toUpperCase() + name.slice(1),
          percent(r.precision),
          percent(r.recall),
          percent(r.false_hit_rate),
          r.model_calls,
        ];
      })
    )
  );
  box.append(detailsGraph("cache_modes", "Accuracy of the three cache modes"));

  box.append(detailsHeading("Research: Hinglish questions vs English"));
  const language = data.semantic_by_language;
  box.append(
    detailsTable(
      ["Language", "Pairs", "Recall", "False hits"],
      [
        ["English", "en"],
        ["Hinglish", "hi"],
        ["Mixed", "mix"],
      ].map(([label, key]) => {
        const r = language[key];
        return [label, r.positives + r.negatives, percent(r.recall), percent(r.false_hit_rate)];
      })
    )
  );
  box.append(detailsGraph("language", "Semantic cache by language"));

  box.append(detailsHeading("By pair kind"));
  const kindNames = { repeat: "Same text", paraphrase: "Same meaning", numbers: "Different numbers", opposite: "Opposite words", topic: "Different question" };
  const byKind = data.semantic_by_kind;
  box.append(
    detailsTable(
      ["Pair kind", "Hit rate", "False hits"],
      Object.keys(kindNames).map((key) =>
        [kindNames[key], percent(byKind[key].recall), percent(byKind[key].false_hit_rate)])
    )
  );
  box.append(detailsGraph("kinds", "Semantic cache by pair kind"));

  box.append(detailsHeading("What a different similarity limit would do"));
  const sweep = data.threshold_sweep;
  box.append(
    detailsTable(
      ["Similarity needed", "Overall recall", "False hits", "English recall", "Hinglish recall"],
      Object.keys(sweep).map((limit) => [
        limit,
        percent(sweep[limit].all.recall),
        percent(sweep[limit].all.false_hit_rate),
        percent(sweep[limit].en.recall),
        percent(sweep[limit].hi.recall),
      ])
    )
  );
  box.append(detailsGraph("threshold", "Recall at different similarity limits"));
}

get("details").onclick = openDetails;
get("details-close").onclick = () => (get("details-box").hidden = true);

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
function stopAnswer() {
  fetch("/stop", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ request_id: current.id }),
  });
  current.controller.abort();
}
get("ask").onclick = () => (busy ? stopAnswer() : ask());
get("question").onkeydown = (event) => {
  if (event.key === "Enter") ask();
};
get("clear").onclick = async () => {
  if (!confirm("Delete all saved answers?")) return;
  await send("/clear", "POST");
  loadExplorer();
};
newChat();
