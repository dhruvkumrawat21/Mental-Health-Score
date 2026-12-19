(() => {
  "use strict";

  // API Backend Resolver (FastAPI local or Render remote)
  const isLocal =
    window.location.hostname === "localhost" ||
    window.location.hostname === "127.0.0.1" ||
    window.location.protocol === "file:";
  const API_BASE = isLocal ? "http://127.0.0.1:8000" : window.location.origin;

  // Elements
  const form = document.getElementById("predict-form");
  const submitBtn = document.getElementById("submit-btn");
  const resetBtn = document.getElementById("reset-btn");
  const errorRetryBtn = document.getElementById("error-retry-btn");

  const stateIdle = document.getElementById("state-idle");
  const stateLoading = document.getElementById("state-loading");
  const stateResult = document.getElementById("state-result");
  const stateError = document.getElementById("state-error");

  const scoreNumberEl = document.getElementById("score-number");
  const scoreBandEl = document.getElementById("score-band");
  const riskBadgeEl = document.getElementById("risk-badge");
  const scoreContextEl = document.getElementById("score-context");
  const gaugeFill = document.getElementById("gauge-fill");
  const errorCopyEl = document.getElementById("error-copy");

  const shapItemsEl = document.getElementById("shap-items");
  const advisorTitleEl = document.getElementById("advisor-title");
  const ragSummaryTextEl = document.getElementById("rag-summary-text");
  const actionStepsEl = document.getElementById("action-steps");
  const sourcesPillsEl = document.getElementById("sources-pills");

  const GAUGE_ARC_LENGTH = 283; // approx pi * r(90)

  // ---------------------------------------------------------
  // Dark / Light Theme Controller
  // ---------------------------------------------------------
  const themeToggleBtn = document.getElementById("theme-toggle");
  const themeLabelEl = document.getElementById("theme-label");

  function getStoredTheme() {
    const stored = localStorage.getItem("app_theme");
    if (stored) return stored;
    return "dark"; // Default to Dark mode
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("app_theme", theme);
    if (themeLabelEl) {
      themeLabelEl.textContent = theme === "dark" ? "Light" : "Dark";
    }
  }

  // Initialize theme
  const initialTheme = getStoredTheme();
  applyTheme(initialTheme);

  themeToggleBtn?.addEventListener("click", () => {
    const currentTheme = document.documentElement.getAttribute("data-theme") || "dark";
    const newTheme = currentTheme === "dark" ? "light" : "dark";
    applyTheme(newTheme);
  });

  // ---------------------------------------------------------
  // Draw tick marks on gauge (0..10, every 2 units)
  // ---------------------------------------------------------
  function drawTicks() {
    document.querySelectorAll(".gauge-ticks").forEach((g) => {
      g.replaceChildren();
      const cx = 120, cy = 130, rOuter = 90, rInner = 80;
      for (let i = 0; i <= 10; i += 2) {
        const angle = Math.PI - (i / 10) * Math.PI;
        const x1 = cx + rOuter * Math.cos(angle);
        const y1 = cy - rOuter * Math.sin(angle);
        const x2 = cx + rInner * Math.cos(angle);
        const y2 = cy - rInner * Math.sin(angle);
        const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
        line.setAttribute("x1", x1.toFixed(1));
        line.setAttribute("y1", y1.toFixed(1));
        line.setAttribute("x2", x2.toFixed(1));
        line.setAttribute("y2", y2.toFixed(1));
        g.appendChild(line);
      }
    });
  }
  drawTicks();

  // ---------------------------------------------------------
  // Stress level segmented control
  // ---------------------------------------------------------
  const stressGroup = document.getElementById("stress_level_group");
  const stressHiddenInput = document.getElementById("stress_level");

  function setStressValue(val) {
    stressHiddenInput.value = val;
    stressGroup.querySelectorAll(".stress-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.value === val);
    });
    clearFieldError(stressHiddenInput);
  }

  stressGroup.querySelectorAll(".stress-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      setStressValue(btn.dataset.value);
    });
  });

  // ---------------------------------------------------------
  // Field-level error helpers
  // ---------------------------------------------------------
  function fieldWrapper(input) {
    return input.closest(".field");
  }

  function setFieldError(input, message) {
    const wrap = fieldWrapper(input);
    if (!wrap) return;
    wrap.classList.add("field-error");
    const msgEl = wrap.querySelector(".error-msg");
    if (msgEl) msgEl.textContent = message;
  }

  function clearFieldError(input) {
    const wrap = fieldWrapper(input);
    if (!wrap) return;
    wrap.classList.remove("field-error");
    const msgEl = wrap.querySelector(".error-msg");
    if (msgEl) msgEl.textContent = "";
  }

  function clearAllErrors() {
    form.querySelectorAll(".field").forEach((f) => f.classList.remove("field-error"));
    form.querySelectorAll(".error-msg").forEach((m) => (m.textContent = ""));
  }

  // ---------------------------------------------------------
  // 1-Click Interactive Test Presets
  // ---------------------------------------------------------
  const presets = {
    healthy: {
      age: 21,
      gender: "Male",
      country: "India",
      academic_level: "Undergraduate",
      most_used_platform: "YouTube",
      purpose_of_use: "Education",
      avg_daily_usage_hours: 2.5,
      daily_unlocks: 70,
      study_hours: 5.5,
      physical_activity_hours: 1.5,
      sleep_hours_per_night: 8.0,
      stress_level: "Low",
    },
    strain: {
      age: 22,
      gender: "Female",
      country: "India",
      academic_level: "Graduate",
      most_used_platform: "Instagram",
      purpose_of_use: "Entertainment",
      avg_daily_usage_hours: 7.5,
      daily_unlocks: 95,
      study_hours: 7.5,
      physical_activity_hours: 0.2,
      sleep_hours_per_night: 4.5,
      stress_level: "Very High",
    },
    digital: {
      age: 20,
      gender: "Male",
      country: "USA",
      academic_level: "Undergraduate",
      most_used_platform: "TikTok",
      purpose_of_use: "Entertainment",
      avg_daily_usage_hours: 8.5,
      daily_unlocks: 120,
      study_hours: 2.5,
      physical_activity_hours: 0.5,
      sleep_hours_per_night: 5.5,
      stress_level: "High",
    },
  };

  function applyPreset(data) {
    clearAllErrors();
    Object.keys(data).forEach((key) => {
      if (key === "stress_level") {
        setStressValue(data[key]);
      } else {
        const input = document.getElementById(key);
        if (input) input.value = data[key];
      }
    });
  }

  document.getElementById("preset-healthy")?.addEventListener("click", () => applyPreset(presets.healthy));
  document.getElementById("preset-strain")?.addEventListener("click", () => applyPreset(presets.strain));
  document.getElementById("preset-digital")?.addEventListener("click", () => applyPreset(presets.digital));
  document.getElementById("btn-clear-form")?.addEventListener("click", () => {
    form.reset();
    setStressValue("");
    clearAllErrors();
  });

  // ---------------------------------------------------------
  // Validation
  // ---------------------------------------------------------
  function validate(payload) {
    const errors = [];
    const numericChecks = [
      ["age", 10, 100],
      ["avg_daily_usage_hours", 0, 24],
      ["daily_unlocks", 0, 500],
      ["study_hours", 0, 24],
      ["physical_activity_hours", 0, 24],
      ["sleep_hours_per_night", 0, 24],
    ];

    numericChecks.forEach(([key, min, max]) => {
      const input = document.getElementById(key);
      const val = payload[key];
      if (val === "" || val === null || Number.isNaN(val)) {
        errors.push([input, "Required."]);
      } else if (val < min || val > max) {
        errors.push([input, `${min}–${max}`]);
      }
    });

    ["gender", "country", "academic_level", "most_used_platform", "purpose_of_use"].forEach((key) => {
      const input = document.getElementById(key);
      if (!payload[key] || String(payload[key]).trim() === "") {
        errors.push([input, "Select an option."]);
      }
    });

    if (!payload.stress_level) {
      errors.push([stressHiddenInput, "Select stress level."]);
    }

    return errors;
  }

  function collectPayload() {
    const fd = new FormData(form);
    return {
      age: fd.get("age") === "" ? NaN : parseInt(fd.get("age"), 10),
      gender: fd.get("gender") || "",
      country: (fd.get("country") || "").trim(),
      academic_level: fd.get("academic_level") || "",
      most_used_platform: fd.get("most_used_platform") || "",
      purpose_of_use: fd.get("purpose_of_use") || "",
      avg_daily_usage_hours: fd.get("avg_daily_usage_hours") === "" ? NaN : parseFloat(fd.get("avg_daily_usage_hours")),
      daily_unlocks: fd.get("daily_unlocks") === "" ? NaN : parseInt(fd.get("daily_unlocks"), 10),
      study_hours: fd.get("study_hours") === "" ? NaN : parseFloat(fd.get("study_hours")),
      physical_activity_hours: fd.get("physical_activity_hours") === "" ? NaN : parseFloat(fd.get("physical_activity_hours")),
      sleep_hours_per_night: fd.get("sleep_hours_per_night") === "" ? NaN : parseFloat(fd.get("sleep_hours_per_night")),
      stress_level: fd.get("stress_level") || "",
    };
  }

  function showState(name) {
    [stateIdle, stateLoading, stateResult, stateError].forEach((el) => {
      if (el) el.hidden = true;
    });
    const map = { idle: stateIdle, loading: stateLoading, result: stateResult, error: stateError };
    if (map[name]) {
      map[name].hidden = false;
    }
    const aside = document.getElementById("result-aside");
    if (aside) aside.scrollTop = 0;
  }

  function setSubmitting(isSubmitting) {
    submitBtn.disabled = isSubmitting;
    submitBtn.classList.toggle("loading", isSubmitting);
  }

  function bandFor(score, riskLevel) {
    if (score < 4.5) {
      return {
        label: `Signal: Strained (${riskLevel})`,
        context: "Critical behavioral strain detected. Irregular sleep windows and excessive digital screen unlocks are heavily impacting wellness balance.",
        riskClass: "badge-risk-high",
      };
    }
    if (score < 7.0) {
      return {
        label: `Signal: Moderate (${riskLevel})`,
        context: "Daily rhythm is stable with moderate digital friction. Targeted adjustments to rest cycles can elevate recovery to peak resilience.",
        riskClass: "badge-risk-moderate",
      };
    }
    return {
      label: `Signal: Thriving (${riskLevel})`,
      context: "Habits reflect high resilience and healthy baseline recovery. Structured study and physical activity boundaries are well maintained.",
      riskClass: "badge-risk-low",
    };
  }

  function renderResult(data) {
    const score = data.predicted_mental_health_score;
    const clamped = Math.max(0, Math.min(10, score));
    const bandInfo = bandFor(clamped, data.risk_level || "Moderate");

    scoreNumberEl.textContent = score.toFixed(2);
    scoreBandEl.textContent = bandInfo.label;
    scoreContextEl.textContent = bandInfo.context;

    // Update risk badge classes
    riskBadgeEl.className = `risk-badge ${bandInfo.riskClass}`;

    // Animate Gauge Arc
    gaugeFill.style.transition = "none";
    gaugeFill.style.strokeDashoffset = String(GAUGE_ARC_LENGTH);
    requestAnimationFrame(() => {
      gaugeFill.style.transition = "stroke-dashoffset 0.9s cubic-bezier(0.16, 1, 0.3, 1)";
      const offset = GAUGE_ARC_LENGTH * (1 - clamped / 10);
      gaugeFill.style.strokeDashoffset = String(offset);
    });

    // 1. Render SHAP Explainable AI diagnostics
    shapItemsEl.replaceChildren();
    if (Array.isArray(data.feature_contributions)) {
      data.feature_contributions.forEach((item) => {
        const div = document.createElement("div");
        div.className = "shap-item-box";
        const isNeg = item.direction === "negative";
        const points = item.impact_points || 0;
        const barPct = Math.min(100, Math.max(18, Math.round(Math.abs(points) * 55)));
        const tagClass = isNeg ? "negative" : "positive";

        const topRow = document.createElement("div");
        topRow.className = "shap-top-row";
        const featTitle = document.createElement("span");
        featTitle.className = "shap-feature-title";
        featTitle.textContent = item.feature || "Factor";
        const tag = document.createElement("span");
        tag.className = `shap-tag ${tagClass}`;
        tag.textContent = `${points > 0 ? "+" : ""}${points.toFixed(2)} pts`;
        topRow.append(featTitle, tag);

        const track = document.createElement("div");
        track.className = "shap-progress-track";
        const bar = document.createElement("div");
        bar.className = `shap-progress-bar ${tagClass}`;
        bar.style.width = `${barPct}%`;
        track.appendChild(bar);

        const desc = document.createElement("p");
        desc.className = "shap-desc";
        desc.textContent = item.insight || "";

        div.append(topRow, track, desc);
        shapItemsEl.appendChild(div);
      });
    }

    // 2. Render RAG Personalized Wellness Plan
    const plan = data.wellness_action_plan;
    if (plan) {
      advisorTitleEl.textContent = `Action Plan (${plan.advisor_type || "RAG Advisor"})`;
      const warningPrefix = Array.isArray(data.range_warnings) && data.range_warnings.length > 0
        ? `Note: ${data.range_warnings.join(" ")} `
        : "";
      ragSummaryTextEl.textContent = `${warningPrefix}${plan.clinical_summary || ""}`;

      actionStepsEl.replaceChildren();
      if (Array.isArray(plan.action_items)) {
        plan.action_items.forEach((act) => {
          const s = document.createElement("div");
          s.className = "step-box";

          const stepTitle = document.createElement("div");
          stepTitle.className = "step-box-title";
          stepTitle.textContent = `Step ${act.step_number}: ${act.title || ""}`;

          const stepBody = document.createElement("div");
          stepBody.className = "step-box-body";
          stepBody.textContent = act.recommendation || "";

          s.append(stepTitle, stepBody);
          actionStepsEl.appendChild(s);
        });
      }

      sourcesPillsEl.replaceChildren();
      if (Array.isArray(plan.grounded_guidelines)) {
        plan.grounded_guidelines.forEach((src) => {
          const pill = document.createElement("span");
          pill.className = "source-pill";
          pill.textContent = src;
          sourcesPillsEl.appendChild(pill);
        });
      }
    }

    showState("result");
  }

  function renderError(label, copy) {
    errorCopyEl.textContent = `${label}: ${copy}`;
    showState("error");
  }

  // ---------------------------------------------------------
  // Form Submit Handler
  // ---------------------------------------------------------
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearAllErrors();

    const payload = collectPayload();
    const clientErrors = validate(payload);

    if (clientErrors.length > 0) {
      clientErrors.forEach(([input, msg]) => input && setFieldError(input, msg));
      clientErrors[0][0]?.focus?.();
      return;
    }

    setSubmitting(true);
    showState("loading");

    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        let detailMsg = `Server returned HTTP ${res.status}.`;
        const body = await res.json().catch(() => null);
        if (body && typeof body.detail === "string") detailMsg = body.detail;
        renderError("Prediction failed", detailMsg);
        return;
      }

      const data = await res.json();
      renderResult(data);
    } catch (err) {
      renderError(
        "Connection Error",
        `Could not connect to FastAPI at ${API_BASE}. Ensure server is running.`
      );
    } finally {
      setSubmitting(false);
    }
  });

  form.querySelectorAll("input, select").forEach((el) => {
    el.addEventListener("input", () => clearFieldError(el));
    el.addEventListener("change", () => clearFieldError(el));
  });

  resetBtn?.addEventListener("click", () => showState("idle"));
  errorRetryBtn?.addEventListener("click", () => showState("idle"));
})();
