const API_BASE =
  window.location.protocol.startsWith("http")
    ? window.location.origin
    : "http://127.0.0.1:8000";

async function requestJson(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    signal: AbortSignal.timeout(45000),
    credentials: "include",
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  }).catch(() => {
    throw new Error("The app isn't responding. Check that it is running, then try again.");
  });

  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const detail =
      body && typeof body.detail === "string"
        ? body.detail
        : `Request failed with status ${res.status}.`;
    const err = new Error(detail);
    err.status = res.status;
    err.support = Boolean(body?.support);
    throw err;
  }
  return body;
}

export function fetchMe() {
  return requestJson("/api/me", { method: "GET" });
}

export function loginAccount(email, password) {
  return requestJson("/api/auth/login", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
}

export function registerAccount(email, password, timezone, is18Plus) {
  return requestJson("/api/auth/register", {
    method: "POST",
    body: JSON.stringify({
      email,
      password,
      timezone,
      is_18_plus: is18Plus,
    }),
  });
}

export function logoutAccount() {
  return requestJson("/api/auth/logout", { method: "POST" });
}

export function updateAiConsent(granted) {
  return requestJson("/api/me/consents", {
    method: "PUT",
    body: JSON.stringify({
      type: "ai_processing",
      granted,
      version: "1.0",
    }),
  });
}

export function exportMyData() {
  return requestJson("/api/me/export", { method: "GET" });
}

export function deleteMyAccount(password) {
  return requestJson("/api/me", {
    method: "DELETE",
    body: JSON.stringify({ password }),
  });
}

export function submitSavedAssessment(payload) {
  return requestJson("/api/assessments", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function submitPublicPreview(payload) {
  return requestJson("/predict", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function sendCoachMessage(message, habitOverrides = null, confirmPredict = false, optionId = null) {
  return requestJson("/api/agent/chat", {
    method: "POST",
    body: JSON.stringify({
      message,
      habit_overrides: habitOverrides,
      confirm_predict: confirmPredict,
      option_id: optionId,
    }),
  });
}

export function getLatestDay() {
  return requestJson("/api/assessments/latest", { method: "GET" });
}

export function findGoalOptions(target, locked) {
  return requestJson("/api/goals/options", {
    method: "POST",
    body: JSON.stringify({ target_score: target, locked_habits: locked }),
  });
}

export function draftPlan(target, locked, optionId) {
  return requestJson("/api/plans/draft", {
    method: "POST",
    body: JSON.stringify({ target_score: target, locked_habits: locked, option_id: optionId }),
  });
}

export function getCurrentPlans() {
  return requestJson("/api/plans/active", { method: "GET" });
}

// kind: approve, edit or reject
export function decidePlan(plan, kind, tasks) {
  return requestJson(`/api/plans/${plan.id}/${kind}`, {
    method: "POST",
    body: JSON.stringify({ plan_version: plan.version, ...(kind === "edit" ? { tasks } : {}) }),
  });
}

export function pausePlan(planId, pause) {
  return requestJson(`/api/plans/${planId}/pause`, { method: "POST", body: JSON.stringify({ pause }) });
}

export function getCoachRun(runId) {
  return requestJson(`/api/agent/runs/${runId}`, { method: "GET" });
}

export function cancelCoachRun(runId) {
  return requestJson(`/api/agent/runs/${runId}/cancel`, { method: "POST" });
}

export function getCoachThread() {
  return requestJson("/api/agent/threads/current", { method: "GET" });
}

export function clearCoachThread() {
  return requestJson("/api/agent/threads/current", { method: "DELETE" });
}

export function getToday() {
  return requestJson("/api/today", { method: "GET" });
}

export function saveCheckin(taskId, answer) {
  return requestJson(`/api/tasks/${taskId}/checkins`, { method: "POST", body: JSON.stringify(answer) });
}

export function answerReview(reviewId, obstacle, preferredTime) {
  return requestJson(`/api/reviews/${reviewId}/answer`, {
    method: "POST",
    body: JSON.stringify({ obstacle, preferred_time: preferredTime }),
  });
}

export function askReview(planId) {
  return requestJson(`/api/plans/${planId}/review`, { method: "POST" });
}

export function getProgress() {
  return requestJson("/api/progress/summary", { method: "GET" });
}

export function getReminders() {
  return requestJson("/api/reminders/preferences", { method: "GET" });
}

export function setReminders(changes) {
  return requestJson("/api/reminders/preferences", { method: "PUT", body: JSON.stringify(changes) });
}

export function sendTestEmail() {
  return requestJson("/api/reminders/test-email", { method: "POST" });
}

export function setReminderConsent(granted) {
  return requestJson("/api/me/consents", {
    method: "PUT",
    body: JSON.stringify({ type: "email_reminders", granted, version: "1.0" }),
  });
}

export function getExams() {
  return requestJson("/api/exams", { method: "GET" });
}

export function addExam({ title, start_date, end_date }) {
  return requestJson("/api/exams", { method: "POST", body: JSON.stringify({ title, start_date, end_date }) });
}

export function removeExam(id) {
  return requestJson(`/api/exams/${id}`, { method: "DELETE" });
}

export function getMemories() {
  return requestJson("/api/me/memory", { method: "GET" });
}

export function saveMemory({ kind, fact, source_run_id }) {
  return requestJson("/api/me/memory", { method: "POST", body: JSON.stringify({ kind, fact, source_run_id }) });
}

export function forgetMemory(id) {
  return requestJson(`/api/me/memory/${id}`, { method: "DELETE" });
}

export function forgetAll() {
  return requestJson("/api/me/memory", { method: "DELETE" });
}

export function sendFeedback(type, id, good, reason) {
  return requestJson("/api/feedback", {
    method: "POST",
    body: JSON.stringify({ target_type: type, target_id: id, helpful: good, reason }),
  });
}
