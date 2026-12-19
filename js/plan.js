// Goals and plans. The option cards and the plan card are used here and inside the coach chat.
import { decidePlan, draftPlan, findGoalOptions, getCurrentPlans, getLatestDay, pausePlan } from "/js/api.js";

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};
const button = (cls, text, onClick) => {
  const b = el("button", cls, text);
  b.type = "button";
  b.addEventListener("click", onClick);
  return b;
};

const HABIT = {
  sleep_hours_per_night: { key: "sleep", name: "Sleep", step: 0.25 },
  avg_daily_usage_hours: { key: "screen", name: "Screen time", step: 0.25 },
  daily_unlocks: { key: "unlocks", name: "Phone unlocks", step: 1 },
  physical_activity_hours: { key: "move", name: "Movement", step: 1 / 12 },
};
const STRESS = { Low: 0, Medium: 0.3, High: 0.65, "Very High": 1 };

function amount(habit, value) {
  if (habit === "daily_unlocks") return `${Math.round(value)}`;
  const minutes = Math.round(value * 60);
  if (minutes < 60) return `${minutes}m`;
  return minutes % 60 ? `${Math.floor(minutes / 60)}h ${minutes % 60}m` : `${minutes / 60}h`;
}
const shortDate = (iso) => new Date(`${iso}T12:00:00`).toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" });

// The ring on the right always shows the day being talked about
export function showDay(scene, habits, score, caption) {
  const day = { sleep: habits.sleep_hours_per_night, move: habits.physical_activity_hours, study: habits.study_hours, screen: habits.avg_daily_usage_hours };
  scene.setDay({ ...day, unlocks: habits.daily_unlocks, stress: STRESS[habits.stress_level] ?? 0.2 });
  for (const k in day) $(`lg-${k}`).textContent = k === "study" ? `${+Number(day[k]).toFixed(1)}h` : amount("", day[k]);
  $("lg-unlocks").textContent = Math.round(habits.daily_unlocks);
  scene.setScore(score);
  $("ring-number").textContent = Number(score).toFixed(1);
  $("ring-caption").textContent = caption;
}

function changeRow({ habit, from, to }) {
  const row = el("li", "change");
  row.dataset.habit = HABIT[habit].key;
  const move = el("span", "change-move");
  move.append(el("s", "", amount(habit, from)), el("b", "", amount(habit, to)));
  move.setAttribute("aria-label", `from ${amount(habit, from)} to ${amount(habit, to)}`);
  row.append(el("span", "change-name", HABIT[habit].name), move);
  return row;
}

// Up to three ways to start. Choosing one redraws the ring as that day would look.
export function optionCards(goal, { scene, onPick }) {
  const wrap = el("div", "options");
  if (!goal.options.length) return wrap;
  const name = `option-${Math.random().toString(36).slice(2)}`;
  const go = button("btn-primary", "Make this my first week", async () => {
    const id = wrap.querySelector("input:checked")?.value;
    if (!id) return;
    go.disabled = true;
    go.textContent = "Writing your plan";
    try { await onPick(id); } finally { go.disabled = false; go.textContent = "Make this my first week"; }
  });
  const group = el("fieldset", "option-group");
  group.append(el("legend", "visually-hidden", "Choose a first week"));
  for (const o of goal.options) {
    const label = el("label", "option");
    const input = el("input");
    Object.assign(input, { type: "radio", name, value: o.option_id });
    const score = el("span", "option-score", Number(o.estimated_score).toFixed(1));
    const body = el("span", "option-body");
    const list = el("ul", "changes");
    list.append(...o.changes.map(changeRow));
    const same = o.about_equal_to?.length && o.is_easiest;
    const note = o.estimated_change < 0.1 ? "Good for your health, even if the estimate stays about the same" : same ? "About the same result as the others, with less effort" : o.is_easiest ? "The gentlest start" : "";
    body.append(list);
    if (note) body.append(el("span", "option-note", note));
    label.append(input, score, body);
    input.addEventListener("change", () => {
      const habits = { ...goal.base_habits, ...Object.fromEntries(o.changes.map((c) => [c.habit, c.to])) };
      showDay(scene, habits, o.estimated_score, "if this became your day");
    });
    group.append(label);
  }
  wrap.append(group, go);
  const easy = goal.options.find((o) => o.is_easiest && o.about_equal_to?.length) || goal.options[0];
  const first = group.querySelector(`input[value="${easy.option_id}"]`);
  first.checked = true;
  // Draw it once the cards are on screen
  requestAnimationFrame(() => first.dispatchEvent(new Event("change")));
  return wrap;
}

// One plan. While it waits, every task can be made smaller, given a time, or removed.
export function planCard(plan, { onDecided }) {
  const waiting = plan.status === "pending_approval";
  const card = el("section", "plan");
  const list = el("ol", "plan-tasks");
  const edits = new Map(plan.tasks.map((t) => [t.habit, { target: t.to, preferred_time: t.preferred_time || "" }]));
  const status = el("p", "plan-status");
  status.setAttribute("role", "status");

  for (const t of plan.tasks) {
    const h = HABIT[t.habit];
    const li = el("li", "plan-task");
    li.dataset.habit = h.key;
    const value = el("b", "plan-value", amount(t.habit, t.to));
    const head = el("div", "plan-task-head");
    const was = el("span", "plan-was", `${h.name}, now ${amount(t.habit, t.from)}`);
    head.append(value, was);
    li.append(head, el("p", "plan-tip", t.tip));
    if (waiting) {
      const controls = el("div", "plan-controls");
      const slider = el("input");
      const steps = Math.max(1, Math.round(Math.abs(t.to - t.from) / h.step));
      const at = (n) => (n === steps ? t.to : Number((t.from + ((t.to - t.from) * n) / steps).toFixed(2)));
      Object.assign(slider, { type: "range", min: 1, max: steps, step: 1, value: steps, disabled: steps === 1 });
      slider.setAttribute("aria-label", `${h.name}: size of the step`);
      const paint = () => {
        const v = t.habit === "daily_unlocks" ? Math.round(at(+slider.value)) : at(+slider.value);
        edits.get(t.habit).target = v;
        value.textContent = amount(t.habit, v);
        slider.style.setProperty("--p", `${steps === 1 ? 100 : ((slider.value - 1) / (steps - 1)) * 100}%`);
        slider.setAttribute("aria-valuetext", amount(t.habit, v));
      };
      slider.addEventListener("input", paint);
      paint();
      const time = el("input");
      time.type = "time";
      const when = el("label", "plan-time", t.habit === "sleep_hours_per_night" ? "Bedtime" : "Time");
      when.append(time);
      time.value = edits.get(t.habit).preferred_time;
      time.addEventListener("input", () => { edits.get(t.habit).preferred_time = time.value; });
      const drop = button("plan-drop", "Remove", () => {
        edits.delete(t.habit);
        li.remove();
        card.querySelectorAll(".plan-drop").forEach((b) => { b.hidden = edits.size === 1; });
      });
      drop.hidden = plan.tasks.length === 1;
      drop.setAttribute("aria-label", `Remove ${h.name}`);
      // A clock time only makes sense for sleep and movement
      const timed = t.habit === "sleep_hours_per_night" || t.habit === "physical_activity_hours";
      controls.append(...(steps > 1 ? [slider] : []), ...(timed ? [when] : []), drop);
      li.append(controls);
    } else if (t.preferred_time) {
      was.textContent += `, at ${t.preferred_time}`;
    }
    const src = t.sources.find((s) => /^https?:\/\//.test(s.url || ""));
    if (src) {
      const a = el("a", "plan-source", src.title);
      Object.assign(a, { href: src.url, target: "_blank", rel: "noopener noreferrer" });
      const line = el("p", "plan-source-line", "Based on ");
      line.append(a, `, ${src.publisher}`);
      li.append(line);
    }
    list.append(li);
  }
  card.append(list);

  if (waiting) {
    const decide = async (kind, btn, busyText) => {
      const tasks = [...edits].map(([habit, e]) => ({ habit, target: e.target, preferred_time: e.preferred_time || null }));
      const changed = tasks.length !== plan.tasks.length || plan.tasks.some((t) => {
        const e = edits.get(t.habit);
        return e.target !== t.to || (e.preferred_time || "") !== (t.preferred_time || "");
      });
      const label = btn.textContent;
      card.querySelectorAll("button, input").forEach((b) => { b.disabled = true; });
      btn.textContent = busyText;
      status.textContent = "";
      try {
        const res = await decidePlan(plan, kind === "approve" && changed ? "edit" : kind, tasks);
        onDecided(res.plan, res.message);
      } catch (err) {
        status.textContent = err.message;
        card.querySelectorAll("button, input").forEach((b) => { b.disabled = false; });
        btn.textContent = label;
      }
    };
    const actions = el("div", "plan-actions");
    const yes = button("btn-primary", "Start this plan", () => decide("approve", yes, "Starting"));
    const no = button("btn-ghost", "Not now", () => decide("reject", no, "Closing"));
    actions.append(yes, no);
    card.append(actions, status);
  }
  return card;
}

export function initPlanScreen({ auth, scene, show, currentView }) {
  const body = $("plan-body"), title = $("plan-title");
  let day = null, target = null, locked = new Set(), loading = 0;

  const paint = (heading, ...nodes) => { title.textContent = heading; body.replaceChildren(...nodes); body.scrollTop = 0; };
  const lede = (text) => el("p", "lede", text);
  const onPlan = () => currentView() === "plan";

  function note(text, label, onClick) {
    const box = el("div", "note");
    box.append(el("p", "", text), button("btn-primary", label, onClick));
    return box;
  }

  function goalForm(message) {
    target ??= Math.min(10, Math.ceil(day.predicted_score + 1));
    showDay(scene, day.habits, day.predicted_score, "your last saved day");
    const form = el("form", "goal");
    const dial = el("div", "goal-dial");
    const out = el("output", "goal-number", target.toFixed(1));
    const slider = el("input");
    Object.assign(slider, { type: "range", min: 1, max: 10, step: 0.5, value: target, id: "goal-target" });
    const label = el("label", "goal-label", `I'm at ${day.predicted_score.toFixed(1)}. I'd like to reach`);
    label.htmlFor = "goal-target";
    const track = () => slider.style.setProperty("--p", `${((slider.value - 1) / 9) * 100}%`);
    slider.addEventListener("input", () => { target = +slider.value; out.textContent = target.toFixed(1); track(); });
    track();
    dial.append(label, out, slider);

    const keep = el("fieldset", "keep");
    keep.append(el("legend", "", "Leave these as they are"));
    const row = el("div", "keep-row");
    for (const [habit, h] of Object.entries(HABIT)) {
      const chip = el("label", "keep-chip");
      const box = el("input");
      Object.assign(box, { type: "checkbox", checked: locked.has(habit) });
      box.addEventListener("change", () => (box.checked ? locked.add(habit) : locked.delete(habit)));
      chip.append(box, el("span", "", h.name));
      row.append(chip);
    }
    keep.append(row, el("p", "keep-note", "Study time is never changed."));

    const go = el("button", "btn-primary", "Find my options");
    const results = el("div", "goal-results");
    results.setAttribute("aria-live", "polite");
    form.append(dial, keep, go);
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      go.disabled = true;
      go.textContent = "Trying small changes";
      scene.setThinking(true);
      results.replaceChildren();
      try {
        // A short wait lets the ring show that something is being worked out
        const [goal] = await Promise.all([findGoalOptions(target, [...locked]), new Promise((r) => setTimeout(r, 700))]);
        const tried = goal.combinations_tried ? `Tried ${goal.combinations_tried} safe combinations of small changes.` : "";
        results.append(el("p", "goal-message", goal.message), ...(tried ? [el("p", "goal-tried", tried)] : []));
        results.append(optionCards(goal, {
          scene,
          onPick: async (id) => {
            try { waitingPlan(await draftPlan(target, [...locked], id)); } catch (err) { results.append(el("p", "problem", err.message)); }
          },
        }));
        results.scrollIntoView({ block: "nearest" });
      } catch (err) {
        results.append(el("p", "problem", err.message));
      } finally {
        scene.setThinking(false);
        go.disabled = false;
        go.textContent = "Find my options";
      }
    });
    paint("Pick a goal", ...(message ? [el("p", "goal-message", message)] : []), form, results);
  }

  function planDay(plan) {
    showDay(scene, plan.habits, plan.estimated_score, "if this became your day");
  }

  function waitingPlan(plan) {
    planDay(plan);
    paint(
      "Your first week",
      lede("Nothing starts until you say so. Make a step smaller, set a time, or remove one."),
      planCard(plan, { onDecided: (p, message) => (p.status === "active" ? runningPlan(p, true) : goalForm(message)) }),
    );
  }

  function runningPlan(plan, justStarted) {
    planDay(plan);
    const paused = plan.status === "paused";
    const dates = plan.start_date ? `${shortDate(plan.start_date)} to ${shortDate(plan.end_date)}` : "";
    const text = paused ? "Paused. Your steps are kept for when you come back." : `${justStarted ? "Started. " : ""}${dates}. Small and steady beats perfect.`;
    const actions = el("div", "plan-actions");
    const pause = button("btn-ghost", paused ? "Continue this plan" : "Pause", async () => {
      pause.disabled = true;
      try { runningPlan(await pausePlan(plan.id, !paused)); } catch (err) { pause.disabled = false; actions.after(el("p", "problem", err.message)); }
    });
    actions.append(pause, button("btn-ghost", "Pick a new goal", () => goalForm("Your current plan keeps running until you start a new one.")));
    paint(paused ? "Your plan is paused" : "This week", lede(text), planCard(plan, {}), actions);
  }

  async function load() {
    const { user } = auth.getState();
    const ask = ++loading;
    if (!user) {
      scene.setScore(null);
      return paint("Plan your week", note("Sign in to pick a goal and keep a plan.", "Sign in", () => $("open-auth-btn").click()));
    }
    paint("Plan your week", lede("Opening your plan"));
    try {
      const [latest, plans] = await Promise.all([
        getLatestDay().catch((err) => { if (err.status === 404) return null; throw err; }),
        getCurrentPlans(),
      ]);
      if (ask !== loading || !onPlan()) return;
      day = latest;
      if (plans.waiting) waitingPlan(plans.waiting);
      else if (plans.active) runningPlan(plans.active);
      else if (!day) paint("Plan your week", note("First save an estimate of an ordinary day. Your plan starts from there.", "Go to My day", () => show("build")));
      else goalForm();
    } catch (err) {
      if (ask === loading) paint("Plan your week", note(err.message, "Try again", load));
    }
  }

  return {
    open() { load(); },
    sessionChanged() {
      day = null;
      target = null;
      locked = new Set();
      if (onPlan()) load();
    },
  };
}
