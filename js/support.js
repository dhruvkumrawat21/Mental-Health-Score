// Shown whenever the safety check stops a message or a note.
const CALLS = [["14416", "Tele-MANAS 14416"], ["18008914416", "Tele-MANAS 1-800-891-4416"], ["112", "Emergency 112"]];

export function supportCard(text) {
  const box = document.createElement("section");
  box.className = "support";
  const p = document.createElement("p");
  p.textContent = text;
  const row = document.createElement("div");
  row.className = "support-calls";
  for (const [tel, label] of CALLS) {
    const a = document.createElement("a");
    a.className = "btn-primary";
    a.href = `tel:${tel}`;
    a.textContent = label;
    row.append(a);
  }
  box.append(p, row);
  return box;
}
