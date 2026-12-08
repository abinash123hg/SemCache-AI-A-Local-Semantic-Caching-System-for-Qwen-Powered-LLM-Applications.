const get = (id) => document.getElementById(id);
let savedQuestion = "";
let chatHistory = [];  // remembered until the page is reloaded

let words = ["Thinking"];
fetch("/words")
  .then((response) => response.json())
  .then((list) => (words = list));

// Show a new word every second until the answer arrives.
function showThinking() {
  let i = Math.floor(Math.random() * words.length);
  const next = () => (get("answer").textContent = words[i++ % words.length] + "...");
  next();
  return setInterval(next, 1000);
}

async function ask() {
  const question = get("question").value;
  const timer = showThinking();
  get("info").textContent = "";
  get("wrong").hidden = true;

  const response = await fetch("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: question, history: chatHistory }),
  });
  const data = await response.json();
  clearInterval(timer);

  get("answer").textContent = data.error || data.answer;
  if (!data.error) {
    get("info").textContent = (data.hit ? "From cache" : "From model") + " in " + (data.ms / 1000).toFixed(1) + " s";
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
  get("total").textContent = s.total;
  get("hits").textContent = s.hits;
  get("errors").textContent = s.errors;
  get("time").textContent = (s.average_ms / 1000).toFixed(1) + " s";
  get("cost").textContent = "$" + Number(s.spend_today.toFixed(4));

  get("calls").innerHTML = "";
  for (const call of s.recent.slice(0, 5)) {
    const row = get("calls").insertRow();
    const result = call.error ? "Error" : call.hit ? "From cache" : "From model";
    row.insertCell().textContent = call.question;
    row.insertCell().textContent = result;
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
