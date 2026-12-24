// The way from the page of a folder back to the front page.
import { askJson, attempt, get, make, moveOn } from "./common.js";

/**
 * Show the step at the top of a page. `ready()`: called before the page is left, and may throw an Error to stay. A
 * click leads to the folders. Without a front page, nothing is shown.
 */
export async function showSteps(ready = () => {}) {
  if (!(await askJson("steps"))) return;
  const go = () =>
    attempt(async () => {
      await ready();
      await moveOn("leave");
    });
  const step = make("button", { type: "button", onclick: go }, "De-identification");
  step.setAttribute("aria-current", "page");
  get("steps").replaceChildren(
    make(
      "button",
      { type: "button", title: "Choose folder", onclick: go },
      make("img", { src: "icon.svg", alt: "", width: 26, height: 26 }),
    ),
    step,
  );
}
