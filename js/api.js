const API_BASE =
  window.location.protocol.startsWith("http")
    ? window.location.origin
    : "http://127.0.0.1:8000";

async function requestJson(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    credentials: "include",
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const detail =
      body && typeof body.detail === "string"
        ? body.detail
        : `Request failed with status ${res.status}.`;
    const err = new Error(detail);
    err.status = res.status;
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
