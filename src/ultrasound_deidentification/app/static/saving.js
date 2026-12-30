// The two windows of an export: what will be written, and what was written. The server writes the copies and then looks
// for identifiers in them (app/last_search.py); its result comes here when it is ready.
import { askJson, attempt, count, followLastSearch, get, tell, waitFor } from "./common.js";
import { showLabelsToSave } from "./labels.js";

const FOLDERS = {
  renamed: "Folders and files receive new names.",
  original: "Folders and files keep their original names, which may identify patients.",
  "by patient": "Each patient has one folder. Folders and files receive new names.",
  "one folder": "All files go into one folder and receive new names.",
};

const NOT_SEARCHED = " The images were not searched for text, as selected in Setup.";

/**
 * settled(): every decision of the person has reached the server by then. written(): the copies are in the folder.
 */
export class Saving {
  constructor({ settled, written }) {
    Object.assign(this, { settled, written, times: 0, hasSaved: false });
    get("saving-no").onclick = () => get("saving").close();
    get("saving-yes").onclick = () => attempt(() => this.save());
    get("open-folder").onclick = () => attempt(openFolder);
    get("go-back").onclick = () => get("saved-now").close();
  }

  /** Ask whether this is what the person wants. */
  async ask() {
    await this.settled();
    const { approved, skipped, waiting, problems, withdrawn, scanners, dicom, preset, fields, to, labels, ...setup } =
      await askJson("before_saving");
    get("saving-what").textContent = `${count(approved, "approved file")} will be written to:`;
    get("saving-not").textContent =
      `Not written: ${count(skipped, "skipped file")}, ${count(waiting, "file")} not yet reviewed, and ${count(problems, "file")} that cannot be processed.${withdrawn ? ` To be removed from the output folder: ${count(withdrawn, "earlier copy", "earlier copies")} of files that are no longer approved.` : ""}`;
    get("saving-to").textContent = to;
    get("saving-setup").textContent = [
      FOLDERS[setup.folders],
      setup.keeps_text && "Text was not removed from the images.",
      setup.keeps_outside && "The area around the scan was not removed.",
      dicom && setup.lossless && "DICOM images are saved without loss.",
      setup.earlier_labels && "Labels are off: labels.csv keeps those of an earlier export.",
    ]
      .filter(Boolean)
      .join(" ");
    get("saving-fields").hidden = !dicom;
    get("saving-fields").textContent =
      `DICOM metadata, as selected in Setup: ${preset}. Kept: ${fields.length ? fields.join("; ") : "none of the optional fields"}.${scanners.length ? ` Scanner names that will be in the files: ${scanners.join(", ")}.` : ""}`;
    showLabelsToSave(labels, approved);
    // Also without any approved file: a copy in which a name was found must not stay
    get("saving-yes").disabled = !approved && !withdrawn;
    get("saving").showModal();
  }

  async save() {
    get("saving").close();
    const { summary, fields, folder } = await waitFor(["Writing de-identified copies"], askJson("save", { json: {} }));
    this.written();
    get("saved-to").textContent = folder;
    get("saved-text").textContent = summary;
    get("saved-fields").textContent = fields;
    showLastSearch({ over: false, total: 0 });
    get("saved-now").showModal();
    this.hasSaved = true;
    this.follow();
  }

  /** Show how far the check of the copies is, and its result. It can be that of an earlier saving: of another folder, or
   * one that went on when this folder was opened again. */
  follow() {
    const mine = ++this.times;
    followLastSearch(state => {
      if (mine !== this.times) return;
      if (this.hasSaved) showLastSearch(state);
      else if (state.over) tellResult(state);
    });
  }
}

async function openFolder() {
  const { opens } = await askJson("show_folder", { json: {} });
  if (!opens) tell("This computer has no file manager to open. The folder is named in this window.", { problem: true });
}

/** The result of a check whose window was not open on this page. */
function tellResult({ clean, found, text }) {
  if (clean) tell(`Residual-identifier check of the files saved earlier completed.${text ? "" : NOT_SEARCHED}`);
  else tell(`Residual-identifier check of the files saved earlier:\n${found}`, { problem: true });
}

function showLastSearch({ done, total, over, clean, found, text }) {
  get("saved-title").textContent =
    over && !clean ? "Copies saved: findings require review" : "De-identified copies saved";
  get("last-search").textContent = over
    ? `Residual-identifier check of the new files:\n${found}`
    : `Residual-identifier check in progress${total ? `: ${done} of ${total}` : ""}. Do not share the new files before the result is available. Other work can continue.`;
  get("last-search").classList.toggle("quiet", !over);
  const saved = get("saved-now");
  if (over && !saved.open)
    tell(
      clean
        ? `Residual-identifier check of the new files completed.${text ? "" : NOT_SEARCHED}`
        : "The residual-identifier check has findings in the new files.",
      { problem: !clean, action: ["Show", () => saved.showModal()] },
    );
}
