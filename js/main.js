import { submitPublicPreview, submitSavedAssessment } from "/js/api.js";
import { initAuthController } from "/js/auth.js";
import { initCoachScreen } from "/js/coach.js";
import { countTo, renderResult } from "/js/results.js";
import { initPlanScreen } from "/js/plan.js";
import { initMemorySettings } from "/js/extras.js";
import { initReminders } from "/js/reminders.js";
import { createScene } from "/js/scene.js";

const $ = (id) => document.getElementById(id);
const EXAMPLES = {
  balanced: { age: 21, gender: "Male", country: "India", academic_level: "Undergraduate", most_used_platform: "YouTube", purpose_of_use: "Education", avg_daily_usage_hours: 2.5, daily_unlocks: 70, study_hours: 5.5, physical_activity_hours: 1.5, sleep_hours_per_night: 8, stress_level: "Low" },
  burnout: { age: 22, gender: "Female", country: "India", academic_level: "Graduate", most_used_platform: "Instagram", purpose_of_use: "Entertainment", avg_daily_usage_hours: 7.5, daily_unlocks: 215, study_hours: 7.5, physical_activity_hours: 0.2, sleep_hours_per_night: 4.5, stress_level: "Very High" },
  screen: { age: 20, gender: "Male", country: "USA", academic_level: "Undergraduate", most_used_platform: "TikTok", purpose_of_use: "Entertainment", avg_daily_usage_hours: 8.5, daily_unlocks: 240, study_hours: 2.5, physical_activity_hours: 0.5, sleep_hours_per_night: 5.5, stress_level: "High" },
};
const SLIDERS = ["avg_daily_usage_hours", "daily_unlocks", "study_hours", "sleep_hours_per_night", "physical_activity_hours"];
const STRESS = { Low: 0, Medium: 0.3, High: 0.65, "Very High": 1 };
const RULES = [
  ["age", 0, (p) => p.age >= 10 && p.age <= 100, "Enter an age from 10 to 100."],
  ["gender", 0, (p) => p.gender, "Choose one."],
  ["country", 0, (p) => p.country, "Choose a country."],
  ["academic_level", 0, (p) => p.academic_level, "Choose a level."],
  ["most_used_platform", 1, (p) => p.most_used_platform, "Choose an app."],
  ["purpose_of_use", 1, (p) => p.purpose_of_use, "Choose one."],
  ["avg_daily_usage_hours", 1, (p) => p.avg_daily_usage_hours >= 0 && p.avg_daily_usage_hours <= 24, "Enter 0 to 24 hours."],
  ["daily_unlocks", 1, (p) => p.daily_unlocks >= 0 && p.daily_unlocks <= 500, "Enter 0 to 500."],
  ["study_hours", 1, (p) => p.study_hours >= 0 && p.study_hours <= 24, "Enter 0 to 24 hours."],
  ["sleep_hours_per_night", 2, (p) => p.sleep_hours_per_night >= 0 && p.sleep_hours_per_night <= 24, "Enter 0 to 24 hours."],
  ["physical_activity_hours", 2, (p) => p.physical_activity_hours >= 0 && p.physical_activity_hours <= 24, "Enter 0 to 24 hours."],
  ["stress_level", 2, (p) => p.stress_level, "Choose how stressed you have felt."],
];

const form = $("wellness-form");
const slidesEl = $("slides");
const slides = [...document.querySelectorAll(".slide")];
let step = 0;
let scored = false;
let shown = null; // the day behind the result on screen, and whether it is saved

// Theme (storage can be blocked, so never depend on it)
function setTheme(theme, save) {
  document.documentElement.dataset.theme = theme;
  $("theme-toggle").setAttribute("aria-label", theme === "dark" ? "Switch to daylight" : "Switch to night");
  if (save) try { localStorage.setItem("wellness-sky", theme); } catch { /* not saved */ }
}
let savedTheme = null;
try { savedTheme = localStorage.getItem("wellness-sky"); } catch { /* default */ }
setTheme(savedTheme === "light" ? "light" : "dark");

const scene = createScene($("sky"), $("ring"));
let coach, plan;
let dayView = "build"; // the My day screen to come back to
const auth = initAuthController((session) => {
  paintSaveNote(session);
  coach?.sessionChanged(session);
  plan?.sessionChanged(session);
});
plan = initPlanScreen({ auth, scene, show: openView, currentView: () => document.body.dataset.view });
coach = initCoachScreen({
  auth,
  scene,
  currentView: () => document.body.dataset.view,
  formOptions: (id) => ($(id)?.tagName === "SELECT" ? [...$(id).options].map((o) => o.value).filter(Boolean) : null),
});

$("theme-toggle").addEventListener("click", () => {
  setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark", true);
  scene.refresh();
});

function payload() {
  const fd = new FormData(form);
  const num = (k) => Number.parseFloat(fd.get(k));
  const str = (k) => fd.get(k) || "";
  return {
    age: Math.round(num("age")), gender: str("gender"), country: str("country"), academic_level: str("academic_level"),
    most_used_platform: str("most_used_platform"), purpose_of_use: str("purpose_of_use"),
    avg_daily_usage_hours: num("avg_daily_usage_hours"), daily_unlocks: Math.round(num("daily_unlocks")),
    study_hours: num("study_hours"), physical_activity_hours: num("physical_activity_hours"),
    sleep_hours_per_night: num("sleep_hours_per_night"), stress_level: str("stress_level"),
  };
}

function paintDay() {
  const p = payload();
  const n = (v) => (Number.isFinite(v) ? v : 0);
  const day = { sleep: n(p.sleep_hours_per_night), move: n(p.physical_activity_hours), study: n(p.study_hours), screen: n(p.avg_daily_usage_hours) };
  scene.setDay({ ...day, unlocks: n(p.daily_unlocks), stress: STRESS[p.stress_level] ?? 0.2 });
  for (const k in day) $(`lg-${k}`).textContent = `${+day[k].toFixed(1)}h`;
  $("lg-unlocks").textContent = n(p.daily_unlocks);
  if (!scored) {
    const free = 24 - Object.values(day).reduce((a, b) => a + b, 0);
    $("ring-number").textContent = Math.abs(free).toFixed(1);
    $("ring-caption").textContent = free >= 0 ? "hours free" : "hours overlap";
  }
}

function fillTrack(id) {
  const r = $(`${id}_range`);
  r.closest(".dial").style.setProperty("--p", `${((r.value - r.min) / (r.max - r.min)) * 100}%`);
}
for (const id of SLIDERS) {
  const num = $(id), range = $(`${id}_range`);
  range.addEventListener("input", () => { num.value = range.value; fillTrack(id); setError(id, ""); paintDay(); });
  num.addEventListener("input", () => { range.value = num.value || 0; fillTrack(id); paintDay(); });
  fillTrack(id);
}

function setError(name, message) {
  $(`err-${name}`).textContent = message;
  const input = $(name);
  if (input) {
    input.classList.toggle("has-error", Boolean(message));
    input.toggleAttribute("aria-invalid", Boolean(message));
  }
}
form.addEventListener("input", (e) => { if (e.target.name) setError(e.target.name, ""); paintDay(); });

function check(upTo, only) {
  const p = payload();
  let first = null;
  for (const [name, at, ok, message] of RULES) {
    if (at > upTo || (only && at !== upTo)) continue;
    const bad = !ok(p);
    setError(name, bad ? message : "");
    if (bad && !first) first = { name, at };
  }
  return first;
}
function focusField(name) {
  ($(name) || form.querySelector(`[name="${name}"]`)).focus();
}

function go(next, focus = true) {
  const from = slidesEl.offsetHeight;
  slidesEl.dataset.dir = next < step ? "back" : "on";
  step = next;
  slides.forEach((s, i) => s.classList.toggle("is-active", i === step));
  document.querySelectorAll(".step-dot").forEach((d, i) => {
    d.classList.toggle("is-current", i === step);
    if (i === step) d.setAttribute("aria-current", "step"); else d.removeAttribute("aria-current");
  });
  $("progress-bar").style.width = `${((step + 1) / slides.length) * 100}%`;
  $("back-btn").hidden = step === 0;
  $("next-btn").hidden = step === slides.length - 1;
  $("submit-btn").hidden = step !== slides.length - 1;
  slidesEl.style.height = "auto";
  const to = slidesEl.offsetHeight;
  slidesEl.style.height = `${from}px`;
  requestAnimationFrame(() => { slidesEl.style.height = `${to}px`; });
  setTimeout(() => { slidesEl.style.height = "auto"; }, 480);
  if (focus) slides[step].querySelector("input, select")?.focus({ preventScroll: true });
}
$("next-btn").addEventListener("click", () => {
  const bad = check(step, true);
  if (bad) focusField(bad.name); else go(step + 1);
});
$("back-btn").addEventListener("click", () => go(step - 1));
document.querySelectorAll(".step-dot").forEach((b) => b.addEventListener("click", () => {
  const target = Number(b.dataset.go);
  const bad = target > step ? check(target - 1) : null;
  if (bad) { go(bad.at); focusField(bad.name); } else go(target, false);
}));

document.querySelectorAll("[data-example]").forEach((b) => b.addEventListener("click", () => {
  for (const [k, v] of Object.entries(EXAMPLES[b.dataset.example])) {
    if (k === "stress_level") form.querySelector(`input[value="${v}"][name="stress_level"]`).checked = true;
    else $(k).value = v;
    setError(k, "");
  }
  for (const id of SLIDERS) { $(`${id}_range`).value = $(id).value; fillTrack(id); }
  paintDay();
  go(2, false);
}));

function show(view) {
  document.body.dataset.view = view;
  $("build-view").hidden = !(view === "build" || view === "loading");
  $("result-view").hidden = view !== "result";
  $("error-view").hidden = view !== "error";
  $("story").hidden = view !== "result";
  $("coach-view").hidden = view !== "coach";
  $("plan-view").hidden = view !== "plan";
  const tab = view === "coach" || view === "plan" ? view : "day";
  if (tab === "day" && view !== "loading") dayView = view === "result" ? "result" : "build";
  document.querySelectorAll("[data-open]").forEach((b) => {
    if (b.dataset.open === tab) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current");
  });
  scene.refresh();
}

// Coming back from the coach: give the ring its own numbers again
function openView(view) {
  show(view);
  window.scrollTo({ top: 0 });
  if (view === "coach") return coach.open();
  if (view === "plan") return plan.open();
  scored = view === "result";
  paintDay();
  if (view === "result" && shown) {
    scene.setScore(shown.score);
    $("ring-number").textContent = shown.score.toFixed(1);
    $("ring-caption").textContent = "out of 10";
  } else {
    scene.setScore(null);
  }
}

document.querySelectorAll("[data-open]").forEach((b) => b.addEventListener("click", () => {
  if (document.body.dataset.view === "loading" || b.hasAttribute("aria-current")) return;
  openView(b.dataset.open === "day" ? dayView : b.dataset.open);
}));

const seen = new IntersectionObserver((entries) => {
  for (const e of entries) if (e.isIntersecting) { e.target.classList.add("is-seen"); seen.unobserve(e.target); }
}, { threshold: 0.2 });

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const bad = check(2);
  if (bad) { go(bad.at); focusField(bad.name); return; }

  const session = auth.getState();
  if (session.user && !session.aiConsentActive && !(await auth.promptForAiConsent())) return;
  const save = Boolean(session.user);

  const btn = $("submit-btn");
  btn.disabled = true;
  btn.textContent = "Reading your day";
  show("loading");
  scene.setThinking(true);
  try {
    const wait = new Promise((r) => setTimeout(r, 900));
    const day = payload();
    shown = null;
    const [data] = await Promise.all([(save ? submitSavedAssessment : submitPublicPreview)(day), wait]);
    for (const id of ["factors-list", "steps-list"]) $(id).classList.remove("is-seen");
    renderResult(data, { day });
    shown = { day, saved: save, score: data.predicted_mental_health_score };
    paintSaveNote(auth.getState());
    scored = true;
    show("result");
    window.scrollTo({ top: 0 });
    scene.setScore(data.predicted_mental_health_score);
    countTo($("ring-number"), data.predicted_mental_health_score, 1);
    $("ring-caption").textContent = "out of 10";
    $("result-title").focus({ preventScroll: true });
    for (const id of ["factors-list", "steps-list"]) seen.observe($(id));
  } catch (err) {
    $("error-message").textContent = err.status === 429
      ? "That was a lot of tries in a short time. Wait a minute, then try again."
      : err.status ? err.message : "We couldn't reach the server. Check that the app is running, then try again.";
    show("error");
  } finally {
    scene.setThinking(false);
    btn.disabled = false;
    btn.textContent = "See my estimate";
  }
});

function backToBuild() {
  scored = false;
  scene.setScore(null);
  show("build");
  paintDay();
  window.scrollTo({ top: 0 });
}
$("edit-btn").addEventListener("click", backToBuild);
$("error-retry-btn").addEventListener("click", backToBuild);
$("explore-btn").addEventListener("click", () => $("story").scrollIntoView());
$("preview-signin").addEventListener("click", () => $("open-auth-btn").click());

// Runs after every result and every sign-in or sign-out
function paintSaveNote({ user }) {
  if (!shown) return;
  $("saved-note").hidden = !shown.saved;
  $("preview-note").hidden = shown.saved;
  $("preview-text").textContent = user ? "You're signed in. Save this estimate to your account?" : "This is a preview. Sign in to save it to your account.";
  $("preview-signin").hidden = Boolean(user);
  $("preview-save").hidden = !user;
}
$("preview-save").addEventListener("click", async () => {
  if (!shown) return;
  if (!auth.getState().aiConsentActive && !(await auth.promptForAiConsent())) return;
  const btn = $("preview-save");
  btn.disabled = true;
  btn.textContent = "Saving";
  try {
    const data = await submitSavedAssessment(shown.day);
    renderResult(data, { day: shown.day });
    shown.saved = true;
    paintSaveNote(auth.getState());
  } catch (err) {
    $("preview-text").textContent = `Not saved. ${err.message}`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Save it";
  }
});

initReminders();
initMemorySettings();
paintDay();
auth.refreshSession();
