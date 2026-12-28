// The steps at the top of the pages, and the way from one to the other.
import { askJson, attempt, get, make, moveOn } from "./common.js";

/** Make the step `name` one to click: `go()` leads there. */
export function leadTo(name, title, go) {
  const button = make("button", { type: "button", title }, name);
  button.onclick = async () => {
    button.disabled = true; // a second click would ask for the same again
    await attempt(go);
    button.disabled = false;
  };
  return button;
}

/** Show the steps on the page of a review. `ready()`: called before it is left. Without a front page, there are none. */
export async function showSteps(ready) {
  if (!(await askJson("steps"))) return;
  const setup = leadTo("Setup", "Folders and settings. The review stays open", async () => {
      await ready();
      await moveOn("leave");
    }),
    here = make("li", {}, "Review");
  here.setAttribute("aria-current", "step");
  get("way").replaceChildren(make("li", {}, setup), here);
}
