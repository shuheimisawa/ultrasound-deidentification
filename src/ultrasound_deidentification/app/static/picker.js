// Choosing a folder. The browser may not say where a folder is, so the server opens the window of the operating system.
// Where there is none, a dialog of this page lists the folders.
import { ask, askJson, attempt, get, icon, make } from "./common.js";

const separator = path => (path.includes("\\") ? "\\" : "/");
export const parent = path => path.slice(0, path.lastIndexOf(separator(path))) || (path && separator(path));
export const inside = (path, name) => (path.endsWith(separator(path)) ? path + name : path + separator(path) + name);
export const last = path => path.split(separator(path)).findLast(Boolean) ?? "";

let folder = "",
  isEmpty = false,
  say = found => found;

function build() {
  document.body.append(
    make(
      "dialog",
      { id: "picker" },
      make("h2", { id: "picker-name" }),
      make(
        "div",
        { className: "place" },
        make("button", { id: "above", className: "icon", type: "button", title: "Parent folder" }, icon("up")),
        make("input", { id: "folder-name", type: "text", autocomplete: "off", spellcheck: false }),
      ),
      make("div", { id: "inside" }),
      make("p", { id: "scans-here", className: "quiet", role: "status" }),
      make(
        "div",
        { className: "buttons" },
        make("button", { id: "picker-no", type: "button" }, "Cancel"),
        make("button", { id: "picker-yes", type: "button", className: "main" }),
      ),
    ),
  );
  for (const [id, name] of [
    ["above", "Parent folder"],
    ["folder-name", "Folder"],
    ["inside", "Folders"],
  ])
    get(id).setAttribute("aria-label", name);
  get("inside").setAttribute("role", "list");
  get("picker").setAttribute("aria-labelledby", "picker-name");
  get("folder-name").onkeydown = event => {
    if (event.key === "Enter") {
      event.preventDefault();
      attempt(() => look(get("folder-name").value));
    }
  };
}

async function look(name) {
  get("picker-yes").disabled = true; // until it is clear which folder it would be
  try {
    await lookInside(name);
  } finally {
    get("picker-yes").disabled = false;
  }
}

async function lookInside(name) {
  const { folder: found, above, inside: names, more, scans, empty } = await askJson("look", { json: { folder: name } });
  [folder, isEmpty] = [found, empty];
  get("folder-name").value = found;
  get("above").disabled = above === null;
  get("above").onclick = () => attempt(() => look(above));
  get("inside").replaceChildren(
    ...names.map(each =>
      make(
        "button",
        { type: "button", onclick: () => attempt(() => look(inside(found, each))) },
        icon("folder"),
        make("span", {}, each),
      ),
    ),
    more
      ? make("p", { className: "quiet" }, `${more} more not listed. Enter the path above.`)
      : names.length
        ? ""
        : make("p", { className: "quiet" }, "No subfolders"),
  );
  get("inside").scrollTop = 0;
  get("scans-here").textContent = say(scans, empty);
}

/**
 * Let a person choose a folder. Gives { folder: its path, empty: whether nothing is in it }, or nothing if they change
 * their mind. title: what it is for. from: where to begin, "" for where the last one was. button: what choosing it
 * does. words(content, empty): the line below the folders.
 */
export async function pickFolder(wanted) {
  const { opens } = await askJson("open_window", { json: { title: wanted.title, folder: wanted.from ?? "" } });
  const chosen = opens ? await fromWindow(wanted.title) : LIST;
  return chosen === LIST ? fromList(wanted) : chosen;
}

const LIST = Symbol("the list of this page");

/** Wait for the window of the system. The page is covered meanwhile, and both ways out of it are here. */
async function fromWindow(title) {
  const leave = () => {
    navigator.sendBeacon("close_window");
  }; // the window goes with the page
  const box = make(
    "dialog",
    { id: "window-open" },
    make("h2", { id: "window-name" }, title),
    make("p", { className: "quiet" }, "Select the folder in the window that has opened."),
    make(
      "div",
      { className: "buttons" },
      make("button", { id: "window-list", type: "button", title: "If the window is not visible" }, "Use list instead"),
      make("button", { id: "window-no", type: "button" }, "Cancel"),
    ),
  );
  box.setAttribute("aria-labelledby", "window-name");
  document.body.append(box);
  box.showModal();
  addEventListener("pagehide", leave);
  const given = new Promise(done => {
    get("window-list").onclick = () => done(LIST);
    get("window-no").onclick = box.oncancel = () => done(null);
  });
  let over = false;
  try {
    const chosen = await Promise.race([given, answered(() => over)]);
    over = true;
    if (chosen === LIST || chosen === null) await ask("close_window", { json: {} });
    return chosen;
  } finally {
    removeEventListener("pagehide", leave);
    box.remove();
  }
}

/** What came out of the window. The server answers after a while in any case, because browsers do not wait forever.
 * isOver(): nobody waits for this window any more. The next answer would be that of another one. */
async function answered(isOver) {
  for (;;) {
    const { waits, opens, folder: chosen, empty } = await askJson("window");
    if (isOver()) return null;
    if (opens === false) return LIST;
    if (!waits) return chosen ? { folder: chosen, empty } : null;
  }
}

async function fromList({ title, from = "", button = "Use this folder", words = found => found }) {
  if (!get("picker")) build();
  say = words;
  get("picker-name").textContent = title;
  get("picker-yes").textContent = button;
  await look(from).catch(() => look(""));
  return new Promise(done => {
    const end = answer => {
      get("picker").onclose = null;
      get("picker").close();
      done(answer);
    };
    get("picker-yes").onclick = () => end({ folder, empty: isEmpty });
    get("picker-no").onclick = () => end(null);
    get("picker").onclose = () => end(null); // with Escape
    get("picker").showModal();
  });
}
