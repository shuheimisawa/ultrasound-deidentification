// The parts of the front page about the pictures and the folders of the output: what is removed, and what is renamed.
import { count, get, make } from "./common.js";
import { last } from "./picker.js";

let mark,
  classes, // names of folders that were given with the command
  kept, // names of folders that stay
  tree = []; // the folders in the input folder, each followed by its subfolders

const layouts = () => [...document.querySelectorAll("[name=layout]")];
const layout = () => layouts().find(({ checked }) => checked).value;

/** What was chosen, as the server wants it. */
export const output = () => ({
  outside: get("outside").checked,
  text: get("text").checked,
  lossless: get("lossless").checked,
  layout: layout(),
  kept_folders: [...kept],
});

export const removesSomething = () => get("outside").checked || get("text").checked;

/** Show what was chosen last. `changed` is called after every other choice. */
export function showOutput(state, changed) {
  ({ mark, classes } = state);
  kept = new Set(state.kept_folders);
  for (const name of ["outside", "text"]) {
    get(name).checked = state[name];
    get(name).onchange = () => {
      showImage();
      changed();
    };
  }
  get("lossless").checked = state.lossless;
  for (const each of layouts()) {
    each.checked = each.value === state.layout;
    each.onchange = () => {
      showFolders();
      changed();
    };
  }
  showImage();
  showFolders();
}

function showImage() {
  const { outside, text } = output();
  get("image-says").hidden = outside && text;
  get("image-says").textContent = !outside
    ? text
      ? "The area around the scan stays. Text that is not detected can still show a name."
      : "Select at least one. Otherwise nothing is removed from the image."
    : "Text inside the scan area stays, including any names. It is not searched for, and not marked in the review.";
}

/** The folders of another input folder, or their numbers in another output folder. */
export function showTree(rows) {
  if (JSON.stringify(rows) === JSON.stringify(tree)) return; // a click on one of the rows must not miss it
  tree = rows;
  const names = new Set(rows.filter(({ may_stay }) => may_stay).map(({ name }) => name));
  if (rows.length) kept = new Set([...kept].filter(name => names.has(name) || classes.includes(name)));
  showFolders();
}

const isSame = (one, other) => one.toLowerCase() === other.toLowerCase();

function showFolders() {
  get("folders-say").hidden = layout() !== "original";
  get("folders-say").textContent =
    `Names of folders and files are copied as they are. The name of the output folder contains ${mark}, so that everyone who receives it knows.`;
  get("tree").hidden = layout() !== "renamed" || !tree.length;
  const around = [], // the new names of the folders on the way to a row
    used = []; // and all names inside each of them, as in output_folders.new_folders
  get("tree")
    .querySelector("tbody")
    .replaceChildren(
      ...tree.map(({ name, level, number, may_stay, more }) => {
        if (more) return row(level, [`and ${count(more, "more folder")}, renamed in the same way`], "");
        const numbered = n => `${level ? around[level - 1] : "folder"}_${String(n).padStart(2, "0")}`;
        used[level] ??= new Set();
        used.length = level + 1; // what is inside this folder begins anew
        const isKept = may_stay && !used[level].has(name.toLowerCase()) && [...kept].some(each => isSame(each, name));
        if (isKept) used[level].add(name.toLowerCase());
        around[level] = isKept ? name : numbered(number);
        return row(level, [name, around[level]], may_stay ? keepTick(name, isKept) : "Always renamed");
      }),
    );
}

function row(level, names, choice) {
  const cells = names.map(name => make("td", { colSpan: 3 - names.length }, name));
  if (names.length > 1) cells[0].colSpan = cells[1].colSpan = 1;
  for (const cell of cells) cell.style.setProperty("--level", level);
  return make("tr", {}, ...cells, make("td", { className: "quiet" }, choice));
}

/** Folders of the same name stay together, such as healthy in both train and test. */
function keepTick(name, checked) {
  const onchange = ({ target }) => {
    const at = [...get("tree").querySelectorAll("input")].indexOf(target);
    kept = new Set([...kept].filter(each => !isSame(each, name)));
    if (target.checked) kept.add(name);
    showFolders();
    get("tree").querySelectorAll("input")[at].focus(); // the rows are new
  };
  const box = make("input", { type: "checkbox", checked, ariaLabel: `Keep the name ${name}`, onchange });
  return make("label", { className: "tick" }, box, make("span", {}, "Keep"));
}

/** The output folder that suits the choice: one that holds original names says so in its name. */
export function suited(to, { plain, marked, isOwn }) {
  const isMarked = last(to).includes(mark);
  if (!to.trim() || isMarked === (layout() === "original")) return to;
  if (!isOwn && plain) return isMarked ? plain : marked;
  return isMarked ? to.replace(`_${mark}`, "") : `${to.replace(/[\\/]+$/, "")}_${mark}`;
}
