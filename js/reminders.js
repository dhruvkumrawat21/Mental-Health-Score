// Email reminders live in Account settings and stay off until the student turns them on.
import { getReminders, sendTestEmail, setReminderConsent, setReminders } from "/js/api.js";

export function initReminders() {
  const $ = (id) => document.getElementById(id);
  const box = $("settings-email"), time = $("settings-email-time"), timeRow = $("settings-email-time-row"), status = $("settings-email-status"), test = $("settings-email-test");
  const paint = (p) => {
    box.checked = p.enabled;
    time.value = p.preferred_time;
    timeRow.hidden = test.hidden = !p.enabled;
    status.textContent = p.enabled
      ? "On. At most one email a day. It only says there is an update, never your score or habits."
      : "Off. You will not get any email.";
  };
  const save = async (work) => {
    box.disabled = time.disabled = true;
    status.textContent = "Saving your choice";
    try { paint(await work()); } catch (err) {
      await getReminders().then(paint).catch(() => {});
      status.textContent = `Your choice was not saved. ${err.message}`;
    } finally { box.disabled = time.disabled = false; }
  };
  box.addEventListener("change", () => {
    const on = box.checked;
    save(async () => { await setReminderConsent(on); return on ? setReminders({ enabled: true }) : getReminders(); });
  });
  test.addEventListener("click", async () => {
    test.disabled = true;
    status.textContent = "Sending a test email";
    try {
      await sendTestEmail();
      status.textContent = "Test email sent to your login address. Check spam too.";
    } catch (err) { status.textContent = err.message; }
    test.disabled = false;
  });
  time.addEventListener("change", () => { if (time.value) save(() => setReminders({ preferred_time: time.value })); });
  $("menu-settings-btn").addEventListener("click", () => getReminders().then(paint).catch((err) => { status.textContent = err.message; }));
}
