// Google Apps Script for the shared enrollment sheet of demo/typing_demo.html.
//
// Setup (once): open the Google Sheet, Extensions > Apps Script, paste this file, save, then
// Deploy > New deployment > Web app, "Execute as: Me", "Who has access: Anyone", and copy the
// web app URL (it ends in /exec) into SCRIPT_URL in typing_demo.html.
//
// The page reads the sheet as CSV (it must be shared as "Anyone with the link: Viewer") and
// sends new typings here. Each row of the "typings" tab is one typing:
//   time (UTC) | name | x = the 21 features H and UD in seconds, comma-separated
// To remove a person or a bad typing, delete the rows in the sheet.

const TAB = "typings";
const PHRASE = ".tie5Roanl";
const P = 21;              // features per typing
const MAX_BATCH = 25;      // typings per request
const MAX_ROWS = 20000;    // stop accepting when the sheet is this full

function doPost(e) {
  const lock = LockService.getScriptLock();
  lock.waitLock(10000);
  try {
    const d = JSON.parse(e.postData.contents);
    // names: plain text, no leading characters that Sheets reads as a formula
    const name = String(d.name || "").replace(/[\u0000-\u001f]/g, "").replace(/^[=+\-@\s]+/, "").trim().slice(0, 30);
    if (!name || d.phrase !== PHRASE || !Array.isArray(d.rows) || !d.rows.length || d.rows.length > MAX_BATCH)
      return reply({ ok: false, error: "bad request" });
    const rows = [];
    for (const x of d.rows) {
      if (!Array.isArray(x) || x.length !== P || !x.every(v => typeof v === "number" && isFinite(v) && Math.abs(v) < 30))
        return reply({ ok: false, error: "bad typing" });
      if (!x.slice(0, 11).every(v => v > 0)) return reply({ ok: false, error: "bad typing" });  // hold times
      rows.push(x.map(v => v.toFixed(4)).join(","));
    }
    const book = SpreadsheetApp.getActiveSpreadsheet();
    const sh = book.getSheetByName(TAB) || book.insertSheet(TAB);
    if (sh.getLastRow() === 0) {
      sh.getRange("A:C").setNumberFormat("@");          // keep everything as text
      sh.appendRow(["time", "name", "x"]);
    }
    if (sh.getLastRow() + rows.length > MAX_ROWS) return reply({ ok: false, error: "sheet full" });
    const now = new Date().toISOString();
    sh.getRange(sh.getLastRow() + 1, 1, rows.length, 3).setValues(rows.map(x => [now, name, x]));
    return reply({ ok: true, added: rows.length });
  } catch (err) {
    return reply({ ok: false, error: "server error" });
  } finally {
    lock.releaseLock();
  }
}

function reply(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}
