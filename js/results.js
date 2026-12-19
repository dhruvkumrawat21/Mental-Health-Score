// What the model returned, in plain words.
const BANDS = {
  Severe: { title: "A very low estimate", text: "Your habits look like those of students who reported the hardest days. Start with one small step, and talk to someone you trust if things feel heavy." },
  High: { title: "A low estimate", text: "A few habits are pulling your day down. One or two small changes are a good place to start." },
  Moderate: { title: "A fair estimate", text: "Some habits are helping and some are in the way. There is room to move." },
  Thriving: { title: "A good estimate", text: "Your habits look like those of students who reported good days. Protect what works." },
};
const FACTORS = {
  Sleep_Hours_Per_Night: ["Sleep", (d) => `${d.sleep_hours_per_night} hours a night`],
  Daily_Unlocks: ["Phone unlocks", (d) => `${d.daily_unlocks} times a day`],
  Avg_Daily_Usage_Hours: ["Screen time", (d) => `${d.avg_daily_usage_hours} hours a day`],
  Physical_Activity_Hours: ["Movement", (d) => `${d.physical_activity_hours} hours a day`],
  Stress_Level: ["Stress", (d) => d.stress_level],
  Study_Hours: ["Study", (d) => `${d.study_hours} hours a day`],
  Age: ["Age", (d) => `${d.age} years`],
  Social_Media_Profile: ["Background", () => "Apps, purpose, country and course"],
};

// Lowest and highest values in the student survey (same as services/thresholds.py)
const LEARNED = [
  ["age", "Age", 18, 24],
  ["avg_daily_usage_hours", "Screen time", 1, 8.8],
  ["daily_unlocks", "Phone unlocks", 62, 273],
  ["study_hours", "Study", 0.3, 8.3],
  ["physical_activity_hours", "Movement", 0, 4.1],
  ["sleep_hours_per_night", "Sleep", 3.6, 9.9],
];

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};

export function countTo(node, to, decimals = 1, ms = 1400) {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    node.textContent = to.toFixed(decimals);
    return;
  }
  const start = performance.now();
  const step = (now) => {
    const p = Math.min(1, (now - start) / ms);
    node.textContent = (to * (1 - (1 - p) ** 4)).toFixed(decimals);
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

export function renderResult(data, { day }) {
  const band = BANDS[data.risk_level] || BANDS.Moderate;
  $("result-title").textContent = band.title;
  $("result-lede").textContent = `${band.text} The estimate is usually within about 0.4 points of what students reported.`;

  const warnings = Array.isArray(data.range_warnings) ? data.range_warnings : [];
  const outside = LEARNED.filter(([key, , lo, hi]) => day[key] < lo || day[key] > hi);
  $("range-warnings-list").replaceChildren(
    ...(outside.length
      ? outside.map(([key, label, lo, hi]) => el("li", "", `${label}: you entered ${day[key]}. The survey only had students from ${lo} to ${hi}.`))
      : warnings.map((w) => el("li", "", w)))
  );
  $("range-warnings-box").hidden = warnings.length === 0;

  const factors = Array.isArray(data.feature_contributions) ? data.feature_contributions : [];
  const max = Math.max(0.4, ...factors.map((f) => Math.abs(f.impact_points)));
  $("factors-list").replaceChildren(
    ...factors.map((f, i) => {
      const pts = Number(f.impact_points) || 0;
      const sign = pts >= 0 ? "is-pos" : "is-neg";
      const row = el("div", "factor");
      row.style.setProperty("--i", i);
      const track = el("div", "factor-track");
      const bar = el("div", `factor-bar ${sign}`);
      bar.style.setProperty("--w", `${Math.max(1.5, (Math.abs(pts) / max) * 50)}%`);
      track.append(bar);
      const [label, detail] = FACTORS[f.feature] || [f.feature, () => ""];
      const name = el("div", "factor-name", label);
      name.append(el("span", "factor-detail", detail(day)));
      row.append(name, track, el("span", `factor-val ${sign}`, `${pts > 0 ? "+" : "\u2212"}${Math.abs(pts).toFixed(2)}`));
      return row;
    })
  );

  const plan = data.wellness_action_plan || {};
  const items = Array.isArray(plan.action_items) ? plan.action_items : [];
  const sources = Array.isArray(plan.grounded_guidelines) ? plan.grounded_guidelines : [];
  const written = /gemini/i.test(plan.advisor_type || "");
  $("written-by").textContent = written ? "Written for you by Gemini, from our wellness library" : "Taken directly from our wellness library, without Gemini";
  $("written-by").classList.toggle("is-library", !written);
  $("plan-summary").textContent = written ? plan.clinical_summary : "Picked for the habits that pulled your estimate down the most. Start with one.";
  $("steps-list").replaceChildren(
    ...items.map((s, i) => {
      const li = el("li");
      li.style.setProperty("--i", i);
      const body = el("div");
      body.append(el("h3", "", s.title), el("p", "", s.recommendation));
      const src = /\(([^()]*(?:\([^()]*\)[^()]*)*)\)\s*$/.exec(sources[i] || "");
      if (sources[i]) body.append(el("p", "source", `Source: ${src ? src[1] : sources[i]}`));
      li.append(el("span", "trail-mark", String(i + 1)), body);
      return li;
    })
  );
}
