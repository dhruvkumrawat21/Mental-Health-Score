// Sends the app's reminder emails from your own Gmail. Free, and no domain is needed.
// 1. script.google.com > New project > paste this file.
// 2. Put a long random text in SECRET. Use the same text for GMAIL_SCRIPT_SECRET in Render.
// 3. Deploy > New deployment > Web app. Execute as: Me. Who has access: Anyone.
// 4. Copy the Web app URL (it ends with /exec) to GMAIL_SCRIPT_URL in Render.
const SECRET = "PASTE-YOUR-SECRET-HERE";

function doPost(e) {
  let out = { ok: false };
  try {
    const mail = JSON.parse(e.postData.contents);
    if (SECRET.length >= 20 && mail.secret === SECRET) {
      MailApp.sendEmail({ to: mail.to, subject: mail.subject, body: mail.text, name: "Mental Health AI Signal" });
      out = { ok: true, id: Utilities.getUuid() };
    } else {
      out.error = "wrong secret";
    }
  } catch (err) {
    out.error = "not sent";
  }
  return ContentService.createTextOutput(JSON.stringify(out)).setMimeType(ContentService.MimeType.JSON);
}
