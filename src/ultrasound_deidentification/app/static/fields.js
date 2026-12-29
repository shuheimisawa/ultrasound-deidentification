// The part of the front page about DICOM metadata: which fields stay, and what happens to all others in the folder.
import { askJson, count, get, make } from "./common.js";

const CUSTOM = "Custom",
  SAYS = {
    Standard: "Keeps the type of exam and the pixel size. Nothing about the patient, the scanner or the date.",
    Research: "Keeps the same as Standard, and also age, sex, scanner and shifted dates.",
    [CUSTOM]: "Keeps the fields you select below.",
  },
  LISTS = {
    kept: "Kept",
    replaced: "Replaced with new values",
    removed: "Removed",
    format: "Image format, written anew",
  };

const NO_FOLDER = "Select an input folder to see every field in your files, and what happens to it.";

let presets, ticks, found; // `found`: the fields of the files in the folder, once they are known

/** The fields that stay. */
export const kept = () => ticks.filter(({ checked }) => checked).map(({ value }) => value);

/** Build the choices as the server names them. */
export function showChoices(state) {
  presets = state.presets;
  get("presets").replaceChildren(
    ...[...Object.keys(presets), CUSTOM].map(name =>
      make("button", { type: "button", value: name, onclick: () => choose(name) }, name),
    ),
  );
  const groups = new Set(state.options.map(({ group }) => group));
  ticks = [];
  get("groups").replaceChildren(
    ...[...groups].map(name =>
      make(
        "fieldset",
        {},
        make("legend", {}, name),
        make(
          "div",
          {},
          ...state.options
            .filter(({ group }) => group === name)
            .map(option => tick(option, state.keep.includes(option.name))),
        ),
      ),
    ),
  );
  get("field-count").textContent = NO_FOLDER;
  show();
}

function tick({ name, label }, checked) {
  const box = make("input", { type: "checkbox", value: name, checked, onchange: () => show() });
  ticks.push(box);
  return make("label", { className: "tick" }, box, make("span", {}, label));
}

function choose(name) {
  if (name !== CUSTOM) for (const box of ticks) box.checked = presets[name].includes(box.value);
  show(name);
}

/** The preset that the ticks agree with is pressed. "Custom" can also be chosen before anything differs. */
function show(chosen) {
  const now = String(kept()),
    name = chosen ?? Object.keys(presets).find(each => String(presets[each]) === now) ?? CUSTOM;
  for (const button of get("presets").children) button.setAttribute("aria-pressed", button.value === name);
  get("preset-says").textContent = SAYS[name];
  showFields();
}

/** What happens to every field that the files hold. */
function showFields() {
  get("see").hidden = !found?.fields.length;
  if (!found) return;
  const { fields, dicom, unread } = found,
    stay = kept(),
    lists = { kept: [], replaced: [], removed: [], format: [] };
  for (const field of fields) lists[stay.includes(field.option) ? "kept" : field.what].push(field);
  const total = list => list.reduce((sum, field) => sum + field.count, 0),
    n = Object.fromEntries(Object.entries(lists).map(([what, list]) => [what, total(list).toLocaleString("en")]));
  get("field-count").textContent = dicom
    ? `${count(total(fields), "different field")} in your ${count(dicom, "DICOM file")}: ${n.removed} removed, ${n.replaced} replaced, ${n.kept} kept, ${n.format} about the image format.`
    : "No DICOM files in this folder. Metadata of images and videos is never copied.";
  if (unread) get("field-count").append(` ${count(unread, "file")} could not be read.`);
  get("fates").replaceChildren(
    ...["removed", "replaced", "kept", "format"]
      .filter(what => lists[what].length)
      .flatMap(what => [
        make("h3", {}, `${LISTS[what]} (${n[what]})`),
        make(
          "ul",
          {},
          ...lists[what].map(({ label, count }) => make("li", {}, count > 1 ? `${label} (${count})` : label)),
        ),
      ]),
  );
}

let asked = 0;

/** Look which fields the files of a folder hold. "" for none. */
export async function readFields(folder) {
  const mine = ++asked;
  found = undefined;
  get("field-count").textContent = folder ? "Reading the metadata of your files" : NO_FOLDER;
  showFields();
  if (!folder) return;
  await askJson("read_fields", { json: { folder } });
  for (; mine === asked; await new Promise(done => setTimeout(done, 300))) {
    const state = await askJson("fields");
    if (mine !== asked) return; // another folder was chosen by now
    if (state.over) {
      found = state;
      return showFields();
    }
    if (state.done) get("field-count").textContent = `Reading the metadata of your files: ${state.done} done`;
  }
}
