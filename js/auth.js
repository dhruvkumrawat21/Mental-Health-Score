import {
  deleteMyAccount,
  exportMyData,
  fetchMe,
  loginAccount,
  logoutAccount,
  registerAccount,
  updateAiConsent,
} from "/js/api.js";

function getFocusableElements(container) {
  return Array.from(
    container.querySelectorAll(
      'button:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])'
    )
  ).filter((el) => el.offsetParent !== null);
}

function attachDialogTrap(backdropEl, dialogEl, onClose) {
  let lastFocused = null;

  function handleKeyDown(e) {
    if (e.key === "Escape") {
      e.preventDefault();
      close();
      return;
    }
    if (e.key === "Tab") {
      const focusables = getFocusableElements(dialogEl);
      if (focusables.length === 0) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    }
  }

  function open() {
    lastFocused = document.activeElement;
    backdropEl.hidden = false;
    document.addEventListener("keydown", handleKeyDown);
    const focusables = getFocusableElements(dialogEl);
    if (focusables.length > 0) focusables[0].focus();
  }

  function close() {
    backdropEl.hidden = true;
    document.removeEventListener("keydown", handleKeyDown);
    if (lastFocused && typeof lastFocused.focus === "function") {
      lastFocused.focus();
    }
    if (onClose) onClose();
  }

  backdropEl.addEventListener("click", (e) => {
    if (e.target === backdropEl) close();
  });

  return { open, close };
}

export function initAuthController(onSessionChange) {
  const state = {
    user: null,
    aiConsentActive: false,
  };

  const openAuthBtn = document.getElementById("open-auth-btn");
  const userMenuWrap = document.getElementById("user-menu-wrap");
  const userMenuBtn = document.getElementById("user-menu-btn");
  const userMenuEmail = document.getElementById("user-menu-email");
  const userMenuDropdown = document.getElementById("user-menu-dropdown");

  const menuSettingsBtn = document.getElementById("menu-settings-btn");
  const menuExportBtn = document.getElementById("menu-export-btn");
  const menuSignoutBtn = document.getElementById("menu-signout-btn");

  // Auth dialog elements
  const authBackdrop = document.getElementById("auth-dialog-backdrop");
  const authDialog = document.getElementById("auth-dialog");
  const authCloseBtn = document.getElementById("auth-dialog-close");
  const authTitle = document.getElementById("auth-dialog-title");
  const tabSignin = document.getElementById("tab-signin");
  const tabRegister = document.getElementById("tab-register");
  const signinForm = document.getElementById("signin-form");
  const registerForm = document.getElementById("register-form");

  // Consent dialog elements
  const consentBackdrop = document.getElementById("consent-dialog-backdrop");
  const consentDialog = document.getElementById("consent-dialog");
  const consentCloseBtn = document.getElementById("consent-dialog-close");
  const consentCancelBtn = document.getElementById("consent-cancel-btn");
  const consentAllowBtn = document.getElementById("consent-allow-btn");

  // Settings dialog elements
  const settingsBackdrop = document.getElementById("settings-dialog-backdrop");
  const settingsDialog = document.getElementById("settings-dialog");
  const settingsCloseBtn = document.getElementById("settings-dialog-close");
  const settingsAccountInfo = document.getElementById("settings-account-info");
  const settingsConsentCheckbox = document.getElementById("settings-ai-consent");
  const settingsConsentStatus = document.getElementById("settings-consent-status");
  const deleteAccountForm = document.getElementById("delete-account-form");

  let consentResolver = null;

  const authModal = attachDialogTrap(authBackdrop, authDialog, clearAuthErrors);
  const consentModal = attachDialogTrap(consentBackdrop, consentDialog, () => {
    if (consentResolver) {
      const resolve = consentResolver;
      consentResolver = null;
      resolve(false);
    }
  });
  const settingsModal = attachDialogTrap(settingsBackdrop, settingsDialog);

  function setText(id, text) {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
  }

  function clearAuthErrors() {
    [
      "err-signin-email",
      "err-signin-password",
      "err-signin-general",
      "err-reg-email",
      "err-reg-password",
      "err-reg-18-plus",
      "err-reg-general",
    ].forEach((id) => setText(id, ""));
  }

  function switchAuthTab(mode) {
    clearAuthErrors();
    const isSignin = mode === "signin";
    tabSignin.classList.toggle("is-active", isSignin);
    tabRegister.classList.toggle("is-active", !isSignin);
    tabSignin.setAttribute("aria-selected", String(isSignin));
    tabRegister.setAttribute("aria-selected", String(!isSignin));
    signinForm.hidden = !isSignin;
    registerForm.hidden = isSignin;
    authTitle.textContent = isSignin ? "Sign in" : "Create account";
  }

  function renderTopbar() {
    if (state.user) {
      openAuthBtn.hidden = true;
      userMenuWrap.hidden = false;
      userMenuEmail.textContent = state.user.email;
    } else {
      openAuthBtn.hidden = false;
      userMenuWrap.hidden = true;
      userMenuDropdown.hidden = true;
      userMenuBtn.setAttribute("aria-expanded", "false");
    }
    if (onSessionChange) onSessionChange({ ...state });
  }

  async function refreshSession() {
    try {
      const data = await fetchMe();
      state.user = data.user;
      const aiConsent = Array.isArray(data.consents)
        ? data.consents.find((c) => c.type === "ai_processing")
        : null;
      state.aiConsentActive = Boolean(aiConsent && aiConsent.active);
    } catch {
      state.user = null;
      state.aiConsentActive = false;
    }
    renderTopbar();
  }

  // Password show/hide toggles
  document.querySelectorAll(".toggle-pw-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.dataset.target);
      if (!target) return;
      const showing = target.type === "text";
      target.type = showing ? "password" : "text";
      btn.textContent = showing ? "Show" : "Hide";
    });
  });

  openAuthBtn.addEventListener("click", () => {
    switchAuthTab("signin");
    authModal.open();
  });
  authCloseBtn.addEventListener("click", () => authModal.close());
  tabSignin.addEventListener("click", () => switchAuthTab("signin"));
  tabRegister.addEventListener("click", () => switchAuthTab("register"));

  // One request at a time: repeated clicks while the server is slow must not pile up
  async function whileBusy(form, label, work) {
    const btn = form.querySelector('[type="submit"]');
    if (btn.disabled) return;
    const text = btn.textContent;
    btn.disabled = true;
    btn.textContent = label;
    try {
      await work();
    } finally {
      btn.disabled = false;
      btn.textContent = text;
    }
  }

  signinForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearAuthErrors();
    const email = document.getElementById("signin-email").value.trim();
    const password = document.getElementById("signin-password").value;

    if (!email) {
      setText("err-signin-email", "Enter your email address.");
      return;
    }
    if (!password) {
      setText("err-signin-password", "Enter your password.");
      return;
    }

    await whileBusy(signinForm, "Signing in", async () => {
      try {
        await loginAccount(email, password);
        await refreshSession();
        authModal.close();
        signinForm.reset();
      } catch (err) {
        setText("err-signin-general", err.message || "Could not sign in.");
      }
    });
  });

  registerForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearAuthErrors();
    const email = document.getElementById("reg-email").value.trim();
    const password = document.getElementById("reg-password").value;
    const is18Plus = document.getElementById("reg-18-plus").checked;
    const detectedTz = Intl.DateTimeFormat().resolvedOptions().timeZone || "Asia/Kolkata";

    if (!email) {
      setText("err-reg-email", "Enter your email address.");
      return;
    }
    if (password.length < 8) {
      setText("err-reg-password", "Use at least 8 characters.");
      return;
    }
    if (!is18Plus) {
      setText("err-reg-18-plus", "Please confirm you are 18 or older.");
      return;
    }

    await whileBusy(registerForm, "Creating account", async () => {
      try {
        await registerAccount(email, password, detectedTz, true);
        await refreshSession();
        authModal.close();
        registerForm.reset();
      } catch (err) {
        setText("err-reg-general", err.message || "Could not create account.");
      }
    });
  });

  // User menu dropdown
  userMenuBtn.addEventListener("click", () => {
    const isOpen = !userMenuDropdown.hidden;
    userMenuDropdown.hidden = isOpen;
    userMenuBtn.setAttribute("aria-expanded", String(!isOpen));
  });

  document.addEventListener("click", (e) => {
    if (!userMenuWrap.contains(e.target)) {
      userMenuDropdown.hidden = true;
      userMenuBtn.setAttribute("aria-expanded", "false");
    }
  });

  menuSignoutBtn.addEventListener("click", async () => {
    await logoutAccount().catch(() => null);
    state.user = null;
    state.aiConsentActive = false;
    renderTopbar();
  });

  menuExportBtn.addEventListener("click", async () => {
    userMenuDropdown.hidden = true;
    try {
      const payload = await exportMyData();
      const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "wellness-data-export.json";
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    } catch {
      // ignore
    }
  });

  menuSettingsBtn.addEventListener("click", () => {
    userMenuDropdown.hidden = true;
    if (!state.user) return;
    settingsAccountInfo.textContent = `Signed in as ${state.user.email} (${state.user.timezone})`;
    settingsConsentCheckbox.checked = state.aiConsentActive;
    settingsConsentStatus.textContent = state.aiConsentActive
      ? "Saving assessments and AI-tailored steps is currently enabled."
      : "Saving assessments is paused until you enable consent.";
    setText("err-delete-password", "");
    deleteAccountForm.reset();
    settingsModal.open();
  });

  settingsCloseBtn.addEventListener("click", () => settingsModal.close());

  settingsConsentCheckbox.addEventListener("change", async () => {
    const desired = settingsConsentCheckbox.checked;
    settingsConsentCheckbox.disabled = true;
    settingsConsentStatus.textContent = "Saving your choice...";
    try {
      const updated = await updateAiConsent(desired);
      state.aiConsentActive = Boolean(updated.active);
      settingsConsentStatus.textContent = state.aiConsentActive
        ? "Saving assessments and AI-tailored steps is currently enabled."
        : "Consent withdrawn. Future estimates will not be saved until you allow it again.";
      if (onSessionChange) onSessionChange({ ...state });
    } catch (err) {
      settingsConsentCheckbox.checked = state.aiConsentActive;
      settingsConsentStatus.textContent = `Your choice was not saved. ${err.message || ""}`;
    } finally {
      settingsConsentCheckbox.disabled = false;
    }
  });

  deleteAccountForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    setText("err-delete-password", "");
    const password = document.getElementById("delete-password").value;
    if (!password) {
      setText("err-delete-password", "Enter your password to confirm.");
      return;
    }
    try {
      await deleteMyAccount(password);
      state.user = null;
      state.aiConsentActive = false;
      settingsModal.close();
      renderTopbar();
    } catch (err) {
      setText("err-delete-password", err.message || "Could not delete account.");
    }
  });

  // Consent dialog handlers
  consentCloseBtn.addEventListener("click", () => consentModal.close());
  consentCancelBtn.addEventListener("click", () => consentModal.close());
  consentAllowBtn.addEventListener("click", async () => {
    try {
      const updated = await updateAiConsent(true);
      state.aiConsentActive = Boolean(updated.active);
      if (onSessionChange) onSessionChange({ ...state });
      const resolve = consentResolver;
      consentResolver = null;
      consentBackdrop.hidden = true;
      if (resolve) resolve(true);
    } catch {
      consentModal.close();
    }
  });

  function promptForAiConsent() {
    return new Promise((resolve) => {
      consentResolver = resolve;
      consentModal.open();
    });
  }

  return {
    getState: () => ({ ...state }),
    refreshSession,
    promptForAiConsent,
  };
}
