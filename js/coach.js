// The Coach: a conversation on the left, the same living ring on the right.
import { examSuggestion, helpful, memorySuggestion } from "/js/extras.js";
import { supportCard } from "/js/support.js";
import { optionCards, planCard, showDay } from "/js/plan.js";
import { cancelCoachRun, clearCoachThread, getCoachRun, getCoachThread, sendCoachMessage, submitSavedAssessment } from "/js/api.js";

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

// What each tool means to a student
const TOOLS = {
  get_student_history: "Looked at your saved days",
  predict_wellness: "Worked out your estimate",
  explain_prediction: "Checked what shaped your estimate",
  search_guidelines: "Searched the wellness library",
  evaluate_adherence: "Checked how your plan is going",
  compare_progress: "Compared your earlier and latest days",
  simulate_habit_change: "Tested a change to your habits",
  find_goal_options: "Looked for ways to reach your goal",
  read_exams: "Looked at your exam dates",
  suggest_exam: "Noticed your exam dates",
  suggest_memory: "Noticed something worth remembering",
  read_progress: "Looked at how your plan is going",
  log_checkin: "Saved your check-in",
  create_plan_draft: "Drafted a plan for you to check",
};
const HABITS = [
  ["sleep_hours_per_night", "Sleep", "hours a night"],
  ["avg_daily_usage_hours", "Screen time", "hours a day"],
  ["daily_unlocks", "Phone unlocks", "times a day"],
  ["study_hours", "Study", "hours a day"],
  ["physical_activity_hours", "Movement", "hours a day"],
  ["stress_level", "Stress", ["Low", "Medium", "High", "Very High"]],
  ["age", "Age", "years"],
  ["gender", "Gender"],
  ["country", "Country"],
  ["academic_level", "Studying at"],
  ["most_used_platform", "App you use most"],
  ["purpose_of_use", "Mostly for"],
];
const CITE = /[[(]*(?:sources?:\s*)?\b((?:SLEEP|SCREEN|SOCIAL|PHYS|STRESS|STUDY|RESILIENCE|SUPPORT)_\d{2})\b[\])]*/gi;

// Small, safe text formatter: paragraphs, bullets, bold and numbered sources. Never uses innerHTML.
function inline(node, text, refs) {
  for (const part of text.split(/(\*\*[^*]+\*\*)/)) {
    const bold = /^\*\*(.+)\*\*$/.exec(part);
    const target = bold ? node.appendChild(el("strong")) : node;
    let at = 0;
    const s = (bold ? bold[1] : part).replace(/(^|\s)\*(\S[^*]*\S)\*(?=\s|[.,]|$)/g, "$1$2");
    for (const m of s.matchAll(CITE)) {
      target.append(s.slice(at, m.index).replace(/[ ,]+$/, (x) => (x.includes(",") ? "" : x)));
      const i = refs.findIndex((r) => r.source_id === m[1]);
      if (i >= 0) {
        const a = el("a", "cite", String(i + 1));
        a.href = refs[i].url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.setAttribute("aria-label", `Source ${i + 1}: ${refs[i].title}`);
        target.append(a);
      }
      at = m.index + m[0].length;
    }
    target.append(s.slice(at));
  }
}
function prose(text, refs) {
  const box = el("div", "said");
  let list = null;
  // Never show internal field names
  const plain = HABITS.reduce((t, [k, label]) => t.replaceAll(k, label.toLowerCase()), String(text || "").replaceAll(/\b(age|gender|country)=/g, "$1: ")).replaceAll(/([a-z])=(?=\S)/g, "$1: ").replaceAll(/\s*\[{1,2}unverified-source-removed\]{1,2}/g, "");
  for (const raw of plain.split("\n")) {
    const line = raw.trim().replace(/^#{1,4}\s+/, "");
    const item = /^(?:[-*•]|\d+[.)])\s+(.*)/.exec(line);
    if (item) {
      list = list || box.appendChild(el("ul"));
      inline(list.appendChild(el("li")), item[1], refs);
    } else {
      list = null;
      if (line) inline(box.appendChild(el("p")), line, refs);
    }
  }
  return box;
}
const isWebUrl = (u) => /^https?:\/\//.test(u || "");

export function initCoachScreen({ auth, scene, currentView, formOptions, onSaved }) {
  const log = $("coach-log"), input = $("coach-input"), sendBtn = $("coach-send-btn"), stopBtn = $("coach-stop-btn");
  let habits = {}, runId = 0, stopped = false, loadedFor = null, card = null;

  const toEnd = () => { log.scrollTop = log.scrollHeight; };
  // Show a new answer from its first line, not its last
  const startAt = (node) => { log.scrollTop += node.getBoundingClientRect().top - log.getBoundingClientRect().top - 22; };
  const put = (node) => { $("coach-hello").hidden = true; log.append(node); toEnd(); return node; };

  function paintRing() {
    const n = (k) => Number(habits[k]) || 0;
    const known = HABITS.filter(([k]) => habits[k] != null && habits[k] !== "").length;
    scene.setDay({
      sleep: n("sleep_hours_per_night"), move: n("physical_activity_hours"), study: n("study_hours"), screen: n("avg_daily_usage_hours"),
      unlocks: n("daily_unlocks"), stress: { Low: 0, Medium: 0.3, High: 0.65, "Very High": 1 }[habits.stress_level] ?? 0.15,
    });
    for (const [id, k, unit] of [["sleep", "sleep_hours_per_night", "h"], ["move", "physical_activity_hours", "h"], ["study", "study_hours", "h"], ["screen", "avg_daily_usage_hours", "h"], ["unlocks", "daily_unlocks", ""]]) {
      $(`lg-${id}`).textContent = habits[k] == null || habits[k] === "" ? "?" : `${habits[k]}${unit}`;
    }
    $("ring-number").textContent = known || "Hi";
    $("ring-caption").textContent = known ? `of ${HABITS.length} details known` : "tell me about your day";
  }

  function stepList(steps) {
    const ol = el("ol", "did");
    for (const s of steps) {
      const ok = ["success", "cached"].includes(s.status);
      const li = el("li", ok ? "" : "is-off", TOOLS[s.tool] || "Checked something");
      const why = s.reason && !/^Agent tool step$/.test(s.reason) ? s.reason : "";
      const time = s.duration_ms >= 1000 ? `${(s.duration_ms / 1000).toFixed(1)} seconds` : "under a second";
      li.append(el("span", "", ok ? [why, time].filter(Boolean).join(" ").replace(/\.? ((?:\d|under).*)$/, ", $1") : s.status === "not_found" ? "Nothing saved yet" : "This did not work"));
      ol.append(li);
    }
    return ol;
  }

  function answer(reply, refs = [], steps = []) {
    const turn = el("article", "turn");
    const used = refs.filter((r) => isWebUrl(r.url) && String(reply).includes(r.source_id));
    turn.append(prose(reply, used));
    if (used.length) {
      const row = turn.appendChild(el("ol", "refs"));
      row.setAttribute("aria-label", "Sources");
      for (const r of used) {
        const a = el("a", "", r.title);
        a.href = r.url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        const li = row.appendChild(el("li"));
        li.append(a);
        if (r.publisher) li.append(` ${r.publisher}`);
      }
    }
    if (steps.length) {
      const d = turn.appendChild(el("details", "trace"));
      d.append(el("summary", "", steps.length === 1 ? "What I did (1 step)" : `What I did (${steps.length} steps)`), stepList(steps));
    }
    return put(turn);
  }

  // Habit card: shows what was understood, and asks only for the rest
  function field(key, label, unit) {
    const wrap = el("label", "habit");
    wrap.append(el("span", "", label));
    const options = Array.isArray(unit) ? unit : formOptions(key);
    const control = el(options ? "select" : "input");
    if (options) {
      control.append(new Option("Choose", ""), ...options.map((o) => new Option(o, o)));
    } else {
      control.type = "number";
      control.step = ["age", "daily_unlocks"].includes(key) ? "1" : "0.1";
      control.min = "0";
      control.placeholder = unit;
    }
    const has = habits[key] != null && habits[key] !== "";
    control.value = has ? habits[key] : "";
    wrap.classList.toggle("is-missing", !has);
    control.addEventListener("input", () => {
      const v = control.value;
      if (v === "") delete habits[key]; else habits[key] = options ? v : Number(v);
      wrap.classList.toggle("is-missing", v === "");
      paintRing();
      ready();
    });
    wrap.append(control);
    return wrap;
  }
  function ready() {
    const left = HABITS.filter(([k]) => habits[k] == null || habits[k] === "").length;
    const btn = card?.querySelector(".btn-primary");
    if (!btn) return;
    btn.disabled = left > 0;
    btn.textContent = left ? `${left} still needed` : "Yes, estimate my day";
  }
  function habitCard() {
    card?.remove();
    card = el("section", "habit-card");
    const grid = el("div", "habit-grid");
    grid.append(...HABITS.map((h) => field(...h)));
    const go = el("button", "btn-primary");
    go.type = "button";
    go.addEventListener("click", () => send("These details are right. Please estimate my day.", true));
    card.append(el("h3", "", "Is this right?"), el("p", "", "I filled in what you told me. Change anything, and add what is missing."), grid, go);
    put(card);
    ready();
    startAt(card);
  }

  function savePrompt() {
    const box = el("div", "note");
    const text = el("p", "", "Keep this estimate in your account?");
    const btn = el("button", "btn-ghost", "Save it");
    btn.type = "button";
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      btn.textContent = "Saving";
      try {
        await submitSavedAssessment(habits);
        text.textContent = "Saved to your account.";
        btn.remove();
        onSaved?.();
      } catch (err) {
        text.textContent = `Not saved. ${err.message}`;
        btn.disabled = false;
        btn.textContent = "Save it";
      }
    });
    box.append(text, btn);
    put(box);
  }

  function support(reply) {
    const box = put(supportCard(reply));
    startAt(box);
  }

  const problem = (text) => put(el("p", "problem", text));

  function busy(on) {
    sendBtn.hidden = on;
    stopBtn.hidden = !on;
    stopBtn.disabled = false;
    scene.setThinking(on);
    document.querySelectorAll("[data-ask]").forEach((b) => { b.disabled = on; });
  }

  async function send(text, confirm = false, option = null) {
    if (!auth.getState().user) return paintAccess();
    if (!auth.getState().aiConsentActive && !(await auth.promptForAiConsent())) return;
    if (!stopBtn.hidden) return;
    card?.remove();
    card = null;
    const question = put(el("p", "asked", text));
    input.value = "";
    size();
    busy(true);
    stopped = false;
    const live = put(el("div", "live"));
    live.setAttribute("role", "status");
    live.append(el("p", "thinking", "Thinking about your question"));
    try {
      let res;
      for (let tries = 0; !res; tries++) {
        try {
          res = await sendCoachMessage(text, Object.keys(habits).length ? habits : null, confirm, option);
        } catch (err) {
          // A stopped message may still be finishing on the server
          if (err.status !== 409 || tries > 3 || stopped) throw err;
          await wait(3000);
        }
      }
      if (res.status === "safety_stopped") {
        live.remove();
        support(res.reply);
        return;
      }
      runId = res.run_id;
      let run, shown = -1, misses = 0;
      for (;;) {
        if (stopped) await cancelCoachRun(runId).catch(() => null);
        run = await getCoachRun(runId);
        const steps = run.steps || [];
        if (steps.length !== shown) {
          shown = steps.length;
          live.replaceChildren(...(shown ? [stepList(steps)] : []), el("p", "thinking", shown ? "Reading what I found" : "Thinking about your question"));
          toEnd();
        }
        const open = run.status === "running" || run.status === "pending";
        if (!open && (run.final_response || run.status !== "completed" || ++misses > 5)) break;
        await wait(open ? 600 : 300);
      }
      live.remove();
      const out = run.final_response || {};
      if (run.status === "cancelled") return problem("Stopped. Ask again whenever you like.");
      if (out.ai_unavailable && out.prediction?.predicted_score == null) return problem("Gemini is not available right now, so I can't answer. The estimate on the My day page still works.");
      if (run.status === "failed" || !out.reply) return problem("I couldn't finish that. Nothing was changed. Please ask again.");
      habits = { ...habits, ...(out.understood_habits || {}) };
      paintRing();
      const turn = answer(out.reply, out.sources || [], run.steps || []);
      if (!out.plan && out.intent !== "assessment") turn.append(helpful("answer", run.run_id, run.feedback));
      if (out.suggested_exam) put(examSuggestion(out.suggested_exam));
      if (out.suggested_memory) put(memorySuggestion(out.suggested_memory));
      startAt(question);
      if (out.goal?.options?.length) {
        put(optionCards(out.goal, { scene, onPick: (id) => send(`I'll take the ${{ A: "first", B: "second", C: "third" }[id]} one.`, false, id) }));
        startAt(question);
      }
      if (out.plan) {
        const box = put(planCard(out.plan, {
          onDecided: (plan, message) => { box.remove(); answer(message); if (plan.status === "active") put(planCard(plan, {})); },
        }));
        showDay(scene, out.plan.habits, out.plan.estimated_score, "if this became your day");
        startAt(question);
      }
      if (out.prediction?.predicted_score != null) {
        scene.setScore(out.prediction.predicted_score);
        $("ring-number").textContent = Number(out.prediction.predicted_score).toFixed(1);
        $("ring-caption").textContent = "out of 10";
        savePrompt();
        if (out.next_question) put(button("ask", out.next_question));
      } else if (out.intent === "assessment") {
        habitCard();
      }
    } catch (err) {
      live.remove();
      problem(err.status === 429 ? "That is a lot of messages in a short time. Wait a minute, then ask again." : err.message);
    } finally {
      busy(false);
      if (document.body.dataset.view === "coach") input.focus({ preventScroll: true });
    }
  }

  async function load() {
    const { user } = auth.getState();
    if (!user || loadedFor === user.id) return;
    loadedFor = user.id;
    try {
      const { messages = [] } = await getCoachThread();
      for (const m of messages) {
        if (m.role === "user") put(el("p", "asked", m.content)); else answer(m.content);
      }
    } catch { /* an empty conversation is a fine start */ }
  }
  function empty() {
    log.querySelectorAll(":scope > :not(#coach-hello)").forEach((n) => n.remove());
    $("coach-hello").hidden = false;
    habits = {};
    card = null;
  }
  function paintAccess() {
    const signedIn = Boolean(auth.getState().user);
    $("coach-signed-out").hidden = signedIn;
    $("coach-room").hidden = !signedIn;
    $("coach-clear-btn").hidden = !signedIn;
  }

  const size = () => { input.style.height = "auto"; input.style.height = `${Math.min(input.scrollHeight, 140)}px`; };
  input.addEventListener("input", size);
  input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("coach-form").requestSubmit(); } });
  $("coach-form").addEventListener("submit", (e) => { e.preventDefault(); const t = input.value.trim(); if (t) send(t); });
  stopBtn.addEventListener("click", () => { stopped = true; stopBtn.disabled = true; });
  function button(cls, text) {
    const b = el("button", cls, text);
    b.type = "button";
    b.addEventListener("click", () => { b.remove(); send(text); });
    return b;
  }
  document.querySelectorAll("[data-ask]").forEach((b) => b.addEventListener("click", () => send(b.textContent)));
  $("coach-signin-btn").addEventListener("click", () => $("open-auth-btn").click());
  $("coach-clear-btn").addEventListener("click", async () => {
    if (!stopBtn.hidden) return;
    try { await clearCoachThread(); empty(); scene.setScore(null); paintRing(); } catch (err) { problem(`The chat was not cleared. ${err.message}`); }
  });

  return {
    open() {
      scene.setScore(null);
      paintAccess();
      paintRing();
      load().then(toEnd);
    },
    sessionChanged({ user }) {
      if (loadedFor && loadedFor !== user?.id) { loadedFor = null; empty(); }
      paintAccess();
      if (currentView() === "coach") { paintRing(); load(); }
    },
  };
}
