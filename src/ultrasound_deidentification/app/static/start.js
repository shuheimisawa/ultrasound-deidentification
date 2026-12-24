// The front page: asks for a folder to read and a folder to write to, and then begins.
import { askJson, attempt, followLastSearch, get, hush, moveOn, tell, waitFor } from "./common.js";
import { showGallery } from "./gallery.js";
import { inside, last, parent, pickFolder } from "./picker.js";

const STEP = "clean";
const TITLES = { from: "Original scans", to: "Output folder" };
const NOTHING = "No scans found"; // as the server says it

const state = await askJson("state");
let usual = "",
  ownPlace = false; // this folder was chosen by the user, so it stays when the scans change

/** The folders of the last time. */
function show([from = "", to = ""]) {
  get("found").textContent = get("to-how").textContent = "";
  get("view").hidden = true;
  [get("from").value, get("to").value, usual, ownPlace] = [from, to, to, false];
  check();
  showEnds();
  if (from) attempt(folderChosen);
}

/** Of a long path, the end says which folder it is. */
function showEnds() {
  for (const id of ["from", "to"]) get(id).scrollLeft = get(id).scrollWidth;
}

/** Without a folder, there is nothing to begin with. */
function check() {
  get("begin").disabled = !get("from").value.trim();
}

/** A folder was chosen: say what is in it, and where the results will go. */
async function folderChosen() {
  const name = get("from").value.trim();
  get("found").textContent = "";
  get("view").hidden = true;
  check();
  if (!name) return;
  const { from, to, scans } = await askJson("usual", { json: { folder: name } });
  if (get("from").value.trim() !== name) return; // something else was chosen by now
  get("from").value = from;
  get("found").textContent = scans;
  get("view").hidden = scans === NOTHING;
  if (!ownPlace && !(state.folders[0] === from && state.folders[1])) get("to").value = usual = to;
  showEnds();
}

// ---- choosing a folder

async function pick(which) {
  const saves = which === "to",
    now = get(which).value.trim();
  const name = last(usual) || "results",
    chosen = await pickFolder({
      title: TITLES[which],
      // the folder for the results is a new one as a rule, so it is chosen where that will be
      from: saves ? parent(now) : now,
      ...(saves && {
        button: "Save here",
        words: (_, empty) => (empty ? "Saves in this folder" : `Creates the folder ${name} here`),
      }),
    });
  if (!chosen) return;
  const { folder, empty } = chosen;
  if (which === "from") {
    get("from").value = folder;
    ownPlace = false;
    await folderChosen();
  } else {
    // a new folder was made for them, or one is made in it
    get("to").value = empty ? folder : inside(folder, name);
    ownPlace = true;
  }
  showEnds();
}

// ----

const begin = (from, to) => waitFor(["Opening files"], moveOn(STEP, { folder: from, to }));

for (const button of document.querySelectorAll("[data-for]"))
  button.onclick = () => attempt(() => pick(button.dataset.for));
get("from").oninput = check;
get("view").onclick = () => attempt(() => showGallery(get("from").value.trim()));
get("from").onchange = () => attempt(folderChosen);
get("to").oninput = () => {
  ownPlace = true;
};
get("step").onsubmit = event => {
  event.preventDefault();
  hush();
  attempt(() => begin(get("from").value, get("to").value));
};

followLastSearch(({ over, clean, found }) => {
  if (over) tell(`Residual-identifier check of the de-identified files:\n${found}`, { problem: !clean, stay: true });
});
show(state.folders);
if (state.begin) await attempt(() => begin(...state.folders));
document.body.dataset.ready = "yes";
