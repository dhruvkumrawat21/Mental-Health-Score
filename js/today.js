// The running plan, one day at a time: answer today, fill a missed day, and see how the weeks went.
import { answerReview, askReview, getProgress, pausePlan, saveCheckin } from "/js/api.js";
import { estimateChart, examPanel, helpful, printSummary } from "/js/extras.js";
import { HABIT, amount, button, el, planCard, shortDate, showDay } from "/js/plan.js";
import { supportCard } from "/js/support.js";

const ANSWERS = [["done", "Done"], ["partly", "Partly"], ["missed", "Missed"]];
const REASONS = [
  ["no_time", "No time"], ["forgot", "I forgot"], ["too_hard", "Too hard"],
  ["place_or_people", "Place or people"], ["not_motivated", "Not motivated"], ["unwell", "Not feeling well"],
];
const dayName = (iso, style) => new Date(`${iso}T12:00:00`).toLocaleDateString(undefined, { weekday: style });

export function todayView(data, { scene, reload, newGoal, message }) {
  const plan = data.active_plan;
  const paused = plan.status === "paused";
  const days = data.days;
  const total = data.tasks.length;
  let chosen = days.length ? days.length - 1 : 0;
  const root = el("div", "today");
  const notice = el("div", "today-notice");
  notice.setAttribute("role", "status");
  const say = (text) => notice.replaceChildren(...(text ? [el("p", "goal-message", text)] : []));
  if (message && !data.waiting_plan) say(message);

  const doneOn = (d) => data.tasks.reduce((n, t) => n + ({ done: 1, partly: 0.5 }[d.answers[t.id]?.status] || 0), 0);
  function paintSun(celebrate) {
    if (celebrate) showDay(scene, plan.habits, plan.estimated_score, "");
    if (paused || !days.length) return showDay(scene, plan.habits, plan.estimated_score, "if this became your day");
    const d = days[chosen];
    const done = data.tasks.filter((t) => d.answers[t.id]?.status === "done").length;
    document.getElementById("ring-number").textContent = `${done}/${total}`;
    document.getElementById("ring-caption").textContent = chosen === days.length - 1 ? "done today" : `done on ${dayName(d.date, "long")}`;
  }

  // Seven days to choose from. The fill shows how much of that day was done.
  const strip = el("div", "day-strip");
  strip.setAttribute("role", "group");
  strip.setAttribute("aria-label", "Choose a day");
  function paintStrip() {
    strip.replaceChildren(...days.map((d, i) => {
      const b = button("day", "", () => { chosen = i; say(""); paintStrip(); paintTasks(); paintSun(); });
      const answered = Object.keys(d.answers).length;
      b.style.setProperty("--fill", `${(doneOn(d) / total) * 100}%`);
      b.classList.toggle("is-answered", answered > 0);
      b.disabled = d.paused || paused;
      if (i === chosen) b.setAttribute("aria-current", "date");
      const isToday = i === days.length - 1;
      b.append(el("span", "day-name", isToday ? "Today" : dayName(d.date, "short")), el("span", "day-dot"));
      b.setAttribute("aria-label", `${isToday ? "Today" : shortDate(d.date)}, ${d.paused ? "paused" : answered ? `${answered} of ${total} answered` : "not answered"}`);
      return b;
    }));
  }

  const list = el("ol", "plan-tasks");
  function paintTasks() {
    list.replaceChildren(...data.tasks.map(taskRow));
  }
  function taskRow(task) {
    const full = plan.tasks.find((t) => t.id === task.id) || {};
    const h = HABIT[task.habit];
    const li = el("li", "plan-task");
    li.dataset.habit = h.key;
    const head = el("div", "plan-task-head");
    head.append(el("b", "plan-value", amount(task.habit, full.to)), el("span", "plan-was", `${h.name}${task.preferred_time ? `, at ${task.preferred_time}` : ""}`));
    li.append(head, el("p", "plan-tip", full.tip));
    if (paused || !days.length) return li;

    const day = days[chosen];
    const saved = day.answers[task.id];
    const row = el("div", "answers");
    row.setAttribute("role", "group");
    row.setAttribute("aria-label", `How did ${h.name.toLowerCase()} go?`);
    const status = el("p", "plan-status");
    const send = async (patch) => {
      const next = { status: saved?.status, obstacle: saved?.obstacle || null, note: saved?.note || null, ...patch };
      if (next.status === "done") next.obstacle = null;
      li.querySelectorAll("button, input").forEach((b) => { b.disabled = true; });
      try {
        const res = await saveCheckin(task.id, { date: day.date, ...next });
        day.answers[task.id] = res.checkin;
        notice.replaceChildren();
        if (res.support_message) notice.append(supportCard(res.support_message));
        const opened = res.waiting_question && !data.waiting_question;
        data.waiting_question = res.waiting_question;
        paintStrip();
        paintTasks();
        paintSun(next.status === "done");
        loadWeeks();
        if (opened) { paintQuestion(); question.scrollIntoView({ block: "center" }); }
      } catch (err) {
        status.textContent = err.message;
        li.querySelectorAll("button, input").forEach((b) => { b.disabled = false; });
      }
    };
    for (const [value, label] of ANSWERS) {
      const b = button("answer", label, () => send({ status: value }));
      b.dataset.answer = value;
      b.setAttribute("aria-pressed", String(saved?.status === value));
      row.append(b);
    }
    li.append(row);

    if (saved && saved.status !== "done" && data.waiting_question?.task_id !== task.id) {
      const more = el("div", "why");
      more.append(el("p", "why-label", "What got in the way? You can skip this."));
      const chips = el("div", "keep-row");
      for (const [value, label] of REASONS) {
        const b = button("chip", label, () => send({ obstacle: saved.obstacle === value ? null : value }));
        b.setAttribute("aria-pressed", String(saved.obstacle === value));
        chips.append(b);
      }
      more.append(chips);
      li.append(more);
    }
    if (saved) {
      const details = el("details", "note-box");
      details.append(el("summary", "", saved.note ? "Your note" : "Add a note"));
      const form = el("form", "note-form");
      const input = el("input");
      Object.assign(input, { type: "text", maxLength: 300, value: saved.note || "" });
      input.setAttribute("aria-label", `Note about ${h.name.toLowerCase()}`);
      form.append(input, el("button", "btn-ghost", "Save note"));
      form.addEventListener("submit", (e) => { e.preventDefault(); send({ note: input.value.trim() || null }); });
      details.append(form);
      li.append(details);
    }
    li.append(status);
    return li;
  }

  // Three missed days in a row: one question, never a reminder to try harder
  const question = el("section", "ask-card");
  function paintQuestion() {
    const q = data.waiting_question;
    question.hidden = !q;
    if (!q) return question.replaceChildren();
    const h = HABIT[q.habit];
    let picked = null;
    const timed = q.habit === "sleep_hours_per_night" || q.habit === "physical_activity_hours";
    const time = el("label", "plan-time", q.habit === "sleep_hours_per_night" ? "A bedtime that would work better" : "A time that would work better");
    const clock = el("input");
    clock.type = "time";
    time.append(clock);
    time.hidden = true;
    const chips = el("div", "keep-row");
    const go = button("btn-primary", "Send answer", async () => {
      go.disabled = true;
      go.textContent = "Looking at your plan";
      scene.setThinking(true);
      try {
        const { review } = await answerReview(q.review_id, picked, time.hidden ? null : clock.value || null);
        await afterReview(review);
      } catch (err) {
        status.textContent = err.message;
        go.disabled = false;
        go.textContent = "Send answer";
      } finally {
        scene.setThinking(false);
      }
    });
    go.disabled = true;
    const status = el("p", "plan-status");
    for (const [value, label] of REASONS) {
      const b = button("chip", label, () => {
        picked = value;
        chips.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
        time.hidden = !(timed && ["forgot", "place_or_people"].includes(value));
        go.disabled = false;
      });
      b.setAttribute("aria-pressed", "false");
      chips.append(b);
    }
    question.replaceChildren(
      el("h2", "", "What got in the way?"),
      el("p", "", `${h.name} didn't happen three days in a row. That's useful to know. Tell me why and I'll suggest one change.`),
      chips, time, go, status,
    );
  }

  async function afterReview(review) {
    const text = review.explanation || review.reason;
    if (review.proposal_type !== "offer_pause") return reload(text);
    data.waiting_question = null;
    paintQuestion();
    const box = el("div", "note");
    box.append(el("p", "", text), button("btn-ghost", "Pause my plan", pauseNow));
    notice.replaceChildren(box);
    box.scrollIntoView({ block: "center" });
  }
  async function pauseNow() {
    try {
      await pausePlan(plan.id, !paused);
      reload();
    } catch (err) { say(err.message); }
  }

  // A suggested change sits next to the running plan until the student decides
  function changeCard() {
    const next = data.waiting_plan;
    if (!next) return [];
    const box = el("section", "ask-card");
    box.append(el("h2", "", "One change to consider"), el("p", "", message || next.reason || "Here is a new version of your plan."));
    box.append(planCard(next, {
      yes: "Use this plan", no: "Keep my plan",
      onDecided: (p) => reload(p.status === "active" ? "Your plan is updated. It starts today." : "Okay, your plan stays as it was."),
    }));
    return [box];
  }

  let all = { weeks: [], estimates: [] };
  const weeks = el("section", "weeks");
  async function loadWeeks() {
    const progress = await getProgress().catch(() => null);
    all = progress || { weeks: [], estimates: [] };
    const past = (progress?.weeks || []).filter((w) => w.expected_count > 0).sort((a, b) => (a.start_date < b.start_date ? 1 : -1)).slice(0, 6);
    const chart = estimateChart(all.estimates);
    weeks.replaceChildren();
    if (chart) weeks.append(el("h2", "", "Your estimate"), chart, el("p", "week-note", "A change shows a pattern in your answers. It doesn't show what caused it."));
    if (!past.length) return;
    weeks.append(el("h2", "", "Week by week"));
    const last = data.latest_review;
    if (last) weeks.append(el("p", "", `Last review, ${shortDate(last.date)}: ${last.text}`), helpful("review", last.id, last.feedback));
    for (const w of past) {
      const line = el("div", "week");
      const bar = el("div", "week-bar");
      const parts = [["done", w.done_count, "done"], ["partly", w.partly_count, "partly"], ["missed", w.missed_count, "missed"], ["blank", w.not_answered_count, "not answered"]];
      for (const [kind, count] of parts) {
        if (!count) continue;
        const s = el("span");
        s.dataset.kind = kind;
        s.style.flexGrow = count;
        bar.append(s);
      }
      bar.setAttribute("aria-hidden", "true");
      line.append(el("b", "", `From ${new Date(`${w.start_date}T12:00:00`).toLocaleDateString(undefined, { day: "numeric", month: "short" })}`), bar, el("span", "week-text", parts.filter((p) => p[1]).map((p) => `${p[1]} ${p[2]}`).join(", ")));
      weeks.append(line);
    }
  }

  const actions = el("div", "plan-actions");
  if (!paused) {
    const review = button("btn-ghost", "Review my week now", async () => {
      review.disabled = true;
      review.textContent = "Looking at your week";
      scene.setThinking(true);
      try {
        const res = await askReview(plan.id);
        await afterReview(res.review);
      } catch (err) { say(err.message); } finally {
        scene.setThinking(false);
        review.disabled = false;
        review.textContent = "Review my week now";
      }
    });
    actions.append(review);
  }
  actions.append(button("btn-ghost", paused ? "Continue this plan" : "Pause", pauseNow), button("btn-ghost", "Pick a new goal", newGoal));
  if (!paused) {
    actions.append(button("btn-ghost", "Add to calendar", () => {
      const link = el("a");
      link.href = `/api/plans/${plan.id}/calendar.ics`;
      link.download = "my-plan.ics";
      link.click();
      const left = data.tasks.filter((t) => !t.preferred_time).length;
      say(left === data.tasks.length
        ? "Your calendar file has the next review. None of your steps has a time yet, so they are not in it."
        : `Your calendar file is ready. Open it to add it.${left ? ` ${left} without a time ${left > 1 ? "are" : "is"} not in it.` : ""}`);
      notice.scrollIntoView({ block: "center" });
    }));
  }
  actions.append(button("btn-ghost", "Print or save as PDF", () => printSummary(plan, all.weeks.filter((w) => w.expected_count > 0), all.estimates)));

  if (!paused && days.length) { paintStrip(); root.append(strip); }
  paintTasks();
  paintQuestion();
  root.append(notice, question, ...changeCard(), list, examPanel(data.exam), actions, weeks);
  loadWeeks();
  showDay(scene, plan.habits, plan.estimated_score, "if this became your day");
  paintSun();
  return root;
}
