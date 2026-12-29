// The front page: asks for a folder to read and a folder to write to, and then begins.
import { askJson, attempt, count, followLastSearch, get, hush, moveOn, tell, waitFor } from "./common.js";
import { kept, readFields, showChoices } from "./fields.js";
import { showGallery } from "./gallery.js";
import { output, removesSomething, showOutput, showTree, suited } from "./output.js";
import { labelling, listsSaved, showLists, showSuggesting } from "./lists.js";
import { inside, last, parent, pickFolder } from "./picker.js";
import { leadTo } from "./steps.js";

const STEP = "clean";
const TITLES = { from: "Input folder", to: "Output folder" };
const UNCHANGED = "Original files are never modified.";
const NOTHING = "No scans found"; // as the server says it

const state = await askJson("state");
const reviews = [...document.querySelectorAll("[name=review]")];
let looking = Promise.resolve(); // until it is known what is in the chosen folder
let before = {}, // what an earlier review has left behind, by what is removed from the image
  usual = {}, // where the results would go: `plain`, and `marked` if they have their original names
  ownPlace = false, // this folder was chosen by the user, so it stays when the scans change
  wrong = ""; // what was said about the last folder, if it could not be used

/** The folders of the last time. */
function show([from = "", to = ""]) {
  get("found").textContent = "";
  get("view").hidden = true;
  [get("from").value, get("to").value, ownPlace] = [from, to, false];
  check();
  showEnds();
  if (from) attempt(() => (looking = folderChosen()));
}

/** Of a long path, the end says which folder it is. */
function showEnds() {
  for (const id of ["from", "to"]) get(id).scrollLeft = get(id).scrollWidth;
}

/** Without a folder, there is nothing to begin with, and something has to be removed. */
function check() {
  get("begin").disabled = !get("from").value.trim() || !removesSomething();
}

/** This folder was reviewed before, at least in part: go on with that unless the user wants to begin anew. */
function showBefore(found = {}) {
  before = found;
  sayBefore();
  for (const each of reviews) each.checked = each.value === "continue";
  get("anew-says").hidden = true;
}

/** An approval counts only for what was removed from the image when it was given. */
function sayBefore() {
  const {
    approved = 0,
    skipped = 0,
    left = 0,
    elsewhere = 0,
  } = before[["outside", "text"].filter(name => output()[name]).join(" ")] ?? {};
  get("before").hidden = !approved && !skipped && !elsewhere;
  get("before-says").textContent = [
    `${count(approved, "file")} approved, ${skipped ? `${skipped} skipped, ` : ""}${left} not reviewed. New files are included.`,
    elsewhere &&
      `${count(elsewhere, "file")} approved with another choice of what is removed from the image. The approval comes back with that choice.`,
  ]
    .filter(Boolean)
    .join(" ");
}

const isAnew = () => reviews.some(({ value, checked }) => checked && value === "anew");

/** Copies with their original names go into a folder that says so. */
function suit() {
  get("to").value = suited(get("to").value, { ...usual, isOwn: ownPlace });
}

/**
 * What the output folder holds from other input folders: the patients in it keep their new names, and the numbers of new
 * folders come after those that are there. It is only told, so nothing waits for it.
 */
async function showStudy() {
  const [folder, to] = [get("from").value, get("to").value];
  tellStudy("");
  if (!folder.trim() || !to.trim()) return;
  const { says, tree } = await askJson("study", { json: { folder, to } });
  if (get("from").value !== folder || get("to").value !== to) return; // something else was chosen by now
  tellStudy(says);
  showTree(tree);
}

/** In the place of another line: what is below must not move while a person aims at it. */
function tellStudy(says) {
  get("study-says").textContent = says;
  get("study-says").hidden = !says;
  get("to-says").hidden = Boolean(says) && get("to-says").textContent === UNCHANGED;
}

/** A folder was chosen: say what is in it, and where the results will go. */
async function folderChosen() {
  const name = get("from").value; // as it is: the name of a folder can end with a space
  get("found").textContent = "";
  get("view").hidden = true;
  check();
  readFields("");
  showTree([]);
  tellStudy("");
  showBefore();
  if (wrong && get("message").textContent.startsWith(wrong)) hush();
  wrong = "";
  if (!name.trim()) return;
  const answer = askJson("usual", { json: { folder: name } });
  answer.catch(error => (wrong = error.message));
  const { from, to, marked, scans, tree, before: found } = await answer;
  if (get("from").value !== name) return; // something else was chosen by now
  get("from").value = from;
  get("found").textContent = scans;
  get("view").hidden = scans === NOTHING;
  usual = { plain: to, marked };
  if (!ownPlace) get("to").value = (state.folders[0] === from && state.folders[1]) || to; // as the last time
  suit();
  showTree(tree);
  attempt(showStudy);
  showBefore(found);
  showEnds();
  attempt(() => readFields(from)); // goes on while other things are chosen
}

// ---- choosing a folder

async function pick(which) {
  const now = get(which).value,
    // the folder for the results is a new one as a rule, so it is chosen where that will be
    chosen = await pickFolder({ title: TITLES[which], from: which === "to" ? parent(now) : now });
  if (!chosen) return;
  const { folder, takes } = chosen;
  if (which === "from") {
    get("from").value = folder;
    ownPlace = false;
    get("to-says").textContent = UNCHANGED;
    await (looking = folderChosen()); // Start waits for it, as after a folder that was typed
  } else {
    // copies never go between other files, so a folder that holds some gets a new one inside
    const name = last(usual.plain ?? "") || "clean_files";
    get("to").value = takes ? folder : inside(folder, name);
    get("to-says").textContent = takes
      ? UNCHANGED
      : `The selected folder contains other files, so the copies go into ${name} inside it. ${UNCHANGED}`;
    ownPlace = true;
    suit();
    attempt(showStudy);
  }
  showEnds();
}

// ----

const begin = (from, to, more = {}) =>
  moveOn(STEP, { folder: from, to, keep: kept(), ...output(), ...labelling(), anew: isAnew(), ...more });

/** Whoever types a folder and presses Enter does not wait for the output folder that belongs to it. */
const beginWhenKnown = more =>
  Promise.allSettled([looking, listsSaved()]).then(() => begin(get("from").value, get("to").value, more));

/** Back to the review that is still open. If something is different by now, it is opened anew with that. */
async function goBack() {
  hush();
  if (!isTouched) return moveOn("resume");
  const work = beginWhenKnown({ may_resume: true });
  await Promise.race([work, new Promise(done => setTimeout(done, 300))]); // mostly, there is no wait to tell about
  await waitFor(["Opening files"], work);
}

let isTouched = false; // whether something on this page may be different from what it was when it was opened
for (const what of ["input", "change", "click"])
  get("step").addEventListener(what, () => (isTouched = true), { capture: true });
if (state.review) get("to-review").replaceChildren(leadTo("Review", "Back to the review", goBack));

for (const button of document.querySelectorAll("[data-for]"))
  button.onclick = () => attempt(() => pick(button.dataset.for));
get("from").oninput = check;
get("view").onclick = () => attempt(() => showGallery(get("from").value));
get("from").onchange = () => attempt(() => (looking = folderChosen()));
for (const each of reviews) each.onchange = () => (get("anew-says").hidden = !isAnew());
get("to").oninput = () => {
  get("to-says").textContent = UNCHANGED;
  tellStudy("");
  ownPlace = true;
};
get("to").onchange = () => attempt(showStudy);
get("step").onsubmit = event => {
  event.preventDefault();
  if (!get("busy").hidden) return; // it begins already
  hush();
  attempt(() => waitFor(["Opening files"], beginWhenKnown()));
};

followLastSearch(({ over, clean, found }) => {
  if (over) tell(`Residual-identifier check of the de-identified files:\n${found}`, { problem: !clean, stay: true });
});
showChoices(state);
showOutput(state, () => {
  const before = get("to").value;
  suit();
  if (get("to").value !== before) attempt(showStudy);
  showEnds();
  check();
  sayBefore();
  showSuggesting();
});
showLists(state);
show(state.folders);
document.querySelector("main").inert = false; // not before: a choice would be lost when the last ones are shown
if (state.begin) await attempt(() => waitFor(["Opening files"], begin(...state.folders)));
document.body.dataset.ready = "yes";
