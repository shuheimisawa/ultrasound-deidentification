// Choosing a folder. The browser may not say where a folder is, so the server opens the window of the operating system.
// Where there is none, a person enters the path.
import { ask, askJson, get, make } from "./common.js";

const separator = path => (path.includes("\\") ? "\\" : "/");
export const parent = path => path.slice(0, path.lastIndexOf(separator(path))) || (path && separator(path));
export const inside = (path, name) => (path.endsWith(separator(path)) ? path + name : path + separator(path) + name);
export const last = path => path.split(separator(path)).findLast(Boolean) ?? "";

const NO_WINDOW = "This computer has no window to select a folder. Enter the path of the folder instead.";

/**
 * Let a person choose a folder. Gives { folder: its path, empty: whether nothing is in it }, or nothing if they change
 * their mind. title: what it is for. from: where to begin, "" for where the last one was.
 */
export async function pickFolder({ title, from = "" }) {
  const { opens } = await askJson("open_window", { json: { title, folder: from } });
  if (!opens) throw new Error(NO_WINDOW);
  return fromWindow(title);
}

/** Wait for the window of the system. The page is covered meanwhile, and the way out of it is here. */
async function fromWindow(title) {
  const leave = () => {
    navigator.sendBeacon("close_window");
  }; // the window goes with the page
  const box = make(
    "dialog",
    { id: "window-open" },
    make("h2", { id: "window-name" }, title),
    make("p", { className: "quiet" }, "Select the folder in the window that has opened."),
    make("div", { className: "buttons" }, make("button", { id: "window-no", type: "button" }, "Cancel")),
  );
  box.setAttribute("aria-labelledby", "window-name");
  document.body.append(box);
  box.showModal();
  addEventListener("pagehide", leave);
  const given = new Promise(done => {
    get("window-no").onclick = box.oncancel = () => done(null);
  });
  let over = false;
  try {
    const chosen = await Promise.race([given, answered(() => over)]);
    over = true;
    if (chosen === null) await ask("close_window", { json: {} });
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
    if (opens === false) throw new Error(NO_WINDOW);
    if (!waits) return chosen ? { folder: chosen, empty } : null;
  }
}
