// Small helpers around the plan: feedback, exam dates, what the coach remembers, the estimate chart and a printable page.
import { addExam, forgetAll, forgetMemory, getExams, getMemories, removeExam, saveMemory, sendFeedback } from "/js/api.js";
import { button, el, shortDate } from "/js/plan.js";
import { supportCard } from "/js/support.js";

const WHY = [["not_relevant", "Not for me"], ["hard_to_understand", "Hard to understand"], ["too_much", "Too much"], ["wrong", "It's wrong"]];
const dayMonth = (iso) => new Date(iso.length > 10 ? `${iso}Z` : `${iso}T12:00:00`).toLocaleDateString(undefined, { day: "numeric", month: "short" });

// The support card replaces an error whenever the safety check stopped the text
export const errorOrSupport = (err) => (err.support ? supportCard(err.message) : el("p", "problem", err.message));

export function helpful(type, id, saved) {
  const box = el("div", "helpful");
  const status = el("span", "helpful-status");
  status.setAttribute("role", "status");
  const why = el("div", "keep-row");
  const yes = button("chip small", "Yes", () => vote(true));
  const no = button("chip small", "No", () => vote(false));
  const paint = (f) => {
    yes.setAttribute("aria-pressed", String(f?.helpful === true));
    no.setAttribute("aria-pressed", String(f?.helpful === false));
    why.hidden = f?.helpful !== false;
    why.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.why === f?.reason)));
    status.textContent = f ? (f.helpful || f.reason ? "Thanks, saved." : "Thanks. What was wrong with it?") : "";
  };
  async function vote(good, reason = null) {
    try { paint((await sendFeedback(type, id, good, reason)).feedback); } catch (err) { status.textContent = err.message; }
  }
  why.append(...WHY.map(([value, label]) => {
    const b = button("chip small", label, () => vote(false, value));
    b.dataset.why = value;
    return b;
  }));
  const row = el("div", "helpful-row");
  row.append(el("span", "", "Was this helpful?"), yes, no, status);
  box.append(row, why);
  paint(saved);
  return box;
}

// The coach may suggest saving something. Only these buttons save it.
function suggestion(question, text, yesText, work, doneText) {
  const box = el("section", "note suggestion");
  const words = el("div");
  words.append(el("p", "suggestion-ask", question), el("p", "", text));
  const yes = button("btn-primary", yesText, async () => {
    yes.disabled = no.disabled = true;
    try {
      await work();
      box.replaceChildren(el("p", "", doneText));
    } catch (err) {
      box.replaceChildren(errorOrSupport(err));
    }
  });
  const no = button("btn-ghost", "No thanks", () => box.remove());
  const row = el("div", "plan-actions");
  row.append(yes, no);
  box.append(words, row);
  return box;
}
export const memorySuggestion = (m) => suggestion("Should I remember this?", m.fact, "Remember it", () => saveMemory(m), "I'll remember that. You can delete it any time in Account settings.");
export const examSuggestion = (e) => suggestion("Add these exam dates?", `${e.title}, ${dayMonth(e.start_date)} to ${dayMonth(e.end_date)}`, "Add the dates", () => addExam(e), "Added. I'll suggest a lighter plan when they get close.");

export function examPanel(exam) {
  const box = el("details", "exams");
  const summary = el("summary", "", "Exam dates");
  if (exam) {
    const left = exam.days_left;
    summary.append(el("span", "exams-next", `${exam.title} ${left > 1 ? `in ${left} days` : left === 1 ? "tomorrow" : "now"}`));
  }
  const list = el("ul", "exam-list");
  const status = el("div");
  const form = el("form", "exam-form");
  const input = (type, label) => {
    const wrap = el("label", "", label);
    const i = el("input");
    i.type = type;
    i.required = true;
    if (type === "text") i.maxLength = 80;
    wrap.append(i);
    form.append(wrap);
    return i;
  };
  const title = input("text", "Name"), from = input("date", "First day"), to = input("date", "Last day");
  from.addEventListener("change", () => { to.min = from.value; if (!to.value || to.value < from.value) to.value = from.value; });
  form.append(el("button", "btn-ghost", "Add exam"));
  const paint = async () => {
    const { exams } = await getExams();
    list.replaceChildren(...exams.map((e) => {
      const li = el("li");
      const drop = button("plan-drop", "Remove", async () => { drop.disabled = true; await removeExam(e.id).catch(() => {}); paint(); });
      drop.setAttribute("aria-label", `Remove ${e.title}`);
      li.append(el("b", "", e.title), el("span", "", `${dayMonth(e.start_date)} to ${dayMonth(e.end_date)}`), drop);
      return li;
    }));
  };
  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    status.replaceChildren();
    try {
      await addExam({ title: title.value.trim(), start_date: from.value, end_date: to.value });
      form.reset();
      await paint();
      status.replaceChildren(el("p", "", "Added. From 3 days before, I'll suggest a lighter plan. You decide."));
    } catch (err) { status.replaceChildren(errorOrSupport(err)); }
  });
  box.addEventListener("toggle", () => { if (box.open) paint().catch((err) => status.replaceChildren(errorOrSupport(err))); });
  box.append(summary, el("p", "keep-note", "Close to an exam your plan can shrink to what matters most. It comes back afterwards."), list, form, status);
  return box;
}

// Estimates over time. One line, real dates on the axis, values written at the first and last point.
export function estimateChart(estimates) {
  const points = estimates.filter((e) => e.created_at).map((e) => ({ t: new Date(`${e.created_at}Z`).getTime(), v: e.predicted_score, iso: e.created_at }));
  if (points.length < 2) return null;
  const W = Math.min(520, Math.max(260, window.innerWidth - 90)), H = 170, L = 26, R = 34, T = 18, B = 26;
  const t0 = points[0].t, span = Math.max(1, points.at(-1).t - t0);
  const low = Math.max(1, Math.floor(Math.min(...points.map((p) => p.v)) - 1)), high = Math.min(10, Math.ceil(Math.max(...points.map((p) => p.v)) + 1));
  const x = (p) => L + ((p.t - t0) / span) * (W - L - R), y = (v) => T + (1 - (v - low) / (high - low)) * (H - T - B);
  const ns = "http://www.w3.org/2000/svg";
  const s = (tag, attrs, text) => {
    const n = document.createElementNS(ns, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text != null) n.textContent = text;
    return n;
  };
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "estimate-chart", role: "img", "aria-label": `Your estimate went from ${points[0].v.toFixed(1)} to ${points.at(-1).v.toFixed(1)} over ${points.length} saved days` });
  for (const v of [low, high]) svg.append(s("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "chart-grid" }), s("text", { x: 0, y: y(v) + 5, class: "chart-tick" }, v));
  svg.append(s("polyline", { points: points.map((p) => `${x(p)},${y(p.v)}`).join(" "), class: "chart-line" }));
  points.forEach((p, i) => {
    const dot = s("circle", { cx: x(p), cy: y(p.v), r: i === points.length - 1 ? 6 : 4, class: "chart-dot" });
    dot.append(s("title", {}, `${shortDate(p.iso.slice(0, 10))}: ${p.v.toFixed(1)}`));
    svg.append(dot);
  });
  const last = points.at(-1);
  svg.append(
    s("text", { x: x(last) + 10, y: y(last.v) + 5, class: "chart-value" }, last.v.toFixed(1)),
    s("text", { x: L, y: H - 4, class: "chart-tick" }, dayMonth(points[0].iso)),
    s("text", { x: W - R, y: H - 4, class: "chart-tick", "text-anchor": "end" }, dayMonth(last.iso)),
  );
  return svg;
}

// A plain page for the printer, or "Save as PDF" in the print window
export function printSummary(plan, weeks, estimates) {
  document.getElementById("print-page")?.remove();
  const page = el("article");
  page.id = "print-page";
  const list = (items) => { const u = el("ul"); u.append(...items.map((t) => el("li", "", t))); return u; };
  page.append(el("h1", "", "My wellness plan"), el("p", "", `Saved on ${new Date().toLocaleDateString(undefined, { day: "numeric", month: "long", year: "numeric" })}`));
  page.append(el("h2", "", "My steps"), list(plan.tasks.map((t) => `${t.title}. ${t.amount}. ${t.tip}`)));
  if (weeks.length) page.append(el("h2", "", "Week by week"), list(weeks.map((w) => `From ${dayMonth(w.start_date)}: ${w.done_count} done, ${w.partly_count} partly, ${w.missed_count} missed, ${w.not_answered_count} not answered`)));
  if (estimates.length) page.append(el("h2", "", "My estimates"), list(estimates.slice(-10).map((e) => `${dayMonth(e.created_at)}: ${e.predicted_score.toFixed(1)} out of 10`)));
  page.append(el("p", "", "Estimates show patterns in a student survey. They are not a diagnosis, and a change does not show a cause."));
  document.body.append(page);
  window.print();
}

export function initMemorySettings() {
  const list = document.getElementById("settings-memory"), clear = document.getElementById("settings-memory-clear");
  const paint = async () => {
    const { memories } = await getMemories();
    clear.hidden = memories.length < 2;
    if (!memories.length) return list.replaceChildren(el("li", "muted-copy", "Nothing yet. The coach asks before it remembers anything."));
    list.replaceChildren(...memories.map((m) => {
      const li = el("li");
      const drop = button("plan-drop", "Forget", async () => { drop.disabled = true; await forgetMemory(m.id).catch(() => {}); paint(); });
      drop.setAttribute("aria-label", `Forget: ${m.fact}`);
      li.append(el("span", "", m.fact), drop);
      return li;
    }));
  };
  clear.addEventListener("click", async () => { await forgetAll().catch(() => {}); paint(); });
  document.getElementById("menu-settings-btn").addEventListener("click", () => paint().catch((err) => list.replaceChildren(el("li", "", err.message))));
}
