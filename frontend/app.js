const get = (id) => document.getElementById(id);
let savedQuestion = "";
let chatHistory = [];  // remembered until the page is reloaded

async function ask() {
  const question = get("question").value;
  get("answer").textContent = "Thinking...";
  get("info").textContent = "";
  get("wrong").hidden = true;

  const response = await fetch("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: question, history: chatHistory }),
  });
  const data = await response.json();

  get("answer").textContent = data.error || data.answer;
  if (!data.error) {
    get("info").textContent = (data.hit ? "From cache" : "From model") + ", " + data.ms + " ms";
    chatHistory.push({ role: "user", content: question });
    chatHistory.push({ role: "assistant", content: data.answer });
    chatHistory = chatHistory.slice(-6);
    savedQuestion = data.saved_question;
    get("wrong").hidden = false;
  }
  loadStats();
}

async function loadStats() {
  const response = await fetch("/stats");
  const s = await response.json();

  get("alerts").textContent = s.alerts.join(" ");
  get("summary").textContent =
    `Calls: ${s.total} | Hits: ${s.hits} | Misses: ${s.misses} | Errors: ${s.errors} | ` +
    `Average: ${s.average_ms} ms | Estimated API cost today: $${s.spend_today.toFixed(6)} | ` +
    `Estimated saving: $${s.saved_total.toFixed(6)} | Actual bill (local Ollama): $0`;

  get("calls").innerHTML = "";
  for (const call of s.recent) {
    const row = get("calls").insertRow();
    const cache = call.error ? "-" : call.hit ? "hit" : "miss";
    for (const value of [call.question, call.error || call.answer, cache, call.ms]) {
      row.insertCell().textContent = value;
    }
  }
}

get("ask").onclick = ask;
get("wrong").onclick = async () => {
  await fetch("/wrong", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: savedQuestion }),
  });
  get("wrong").hidden = true;
  get("info").textContent = "Removed. Ask again for a new answer.";
};
get("question").onkeydown = (event) => {
  if (event.key === "Enter") ask();
};
get("clear").onclick = async () => {
  await fetch("/clear", { method: "POST" });
  loadStats();
};
loadStats();
