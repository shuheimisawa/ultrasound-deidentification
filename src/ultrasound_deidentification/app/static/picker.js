// Choosing a folder. The browser may not say where a folder is, so the server opens the window of the operating system.
// Where there is none, a person enters the path.
import { askJson } from "./common.js";

const separator = path => (path.includes("\\") ? "\\" : "/");
export const parent = path => path.slice(0, path.lastIndexOf(separator(path))) || (path && separator(path));
export const inside = (path, name) => (path.endsWith(separator(path)) ? path + name : path + separator(path) + name);
export const last = path => path.split(separator(path)).findLast(Boolean) ?? "";

const NO_WINDOW = "This computer has no window to select a folder. Enter the path of the folder instead.";

let newest = 0;

/**
 * Let a person choose a folder in the window of the system. The page stays as it is meanwhile, and a second click opens
 * a new window in place of the first. Gives { folder: its path, takes: whether results can go right into it }, or
 * nothing if they closed the window. title: what it is for. from: where to begin, "" for where the last one was.
 */
export async function pickFolder({ title, from = "" }) {
  const mine = ++newest,
    leave = () => navigator.sendBeacon("close_window"); // the window goes with the page
  const { opens } = await askJson("open_window", { json: { title, folder: from } });
  if (!opens) throw new Error(NO_WINDOW);
  addEventListener("pagehide", leave);
  try {
    // The server answers after a while in any case, because browsers do not wait forever
    while (mine === newest) {
      const { waits, opens: opened, folder, takes } = await askJson("window");
      if (mine !== newest) return; // the answer of a window that another one has replaced
      if (opened === false) throw new Error(NO_WINDOW);
      if (!waits) return folder ? { folder, takes } : undefined;
    }
  } finally {
    removeEventListener("pagehide", leave);
  }
}
