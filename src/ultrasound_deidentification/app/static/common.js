// What all pages of the app share: talking to the server, messages, and small helpers.

// Every page imports this file, so this line says that the browser understands the scripts: see unsupported.js
document.documentElement.dataset.scripts = "run";

/** Ask the server for something, or send it `json` as named values. */
/** `signal`: when it says so, the answer is no longer wanted, and never comes. */
export async function ask(address, { json, signal } = {}) {
  let answer;
  try {
    answer = await fetch(
      address,
      json === undefined
        ? { signal }
        : {
            method: "POST",
            body: JSON.stringify(json),
            headers: { "Content-Type": "application/json" },
          },
    );
  } catch {
    if (signal?.aborted) return new Promise(() => {});
    throw new Error("The application does not respond. Check that it is still running.");
  }
  if (!answer.ok) {
    const { error = "The operation failed." } = await answer.json().catch(() => ({}));
    // it is no longer needed
    if (answer.status === 409 && movesTo && movesTo !== address) return new Promise(() => {});
    if (answer.status === 409) endHere(error);
    throw new Error(error);
  }
  return answer;
}

let movesTo = "";

/** Ask for something that leads to another page of the app, and show that one. */
export async function moveOn(address, json = {}) {
  movesTo = address;
  try {
    await askJson(address, { json });
    location.reload();
  } finally {
    if (!isOld())
      setTimeout(() => {
        movesTo = "";
      }, 5000);
  } // until the browser has loaded it
}

/** Whether the app goes on in another tab. */
export const isOld = () => get("old-page") !== null;

/**
 * The app goes on in another tab. This one knows nothing of what happens there, so nothing can be done in it any more.
 */
function endHere(why) {
  if (isOld()) return;
  const box = make(
    "dialog",
    // it stays, although a browser closes it when Escape is pressed for the second time
    { id: "old-page", oncancel: event => event.preventDefault(), onclose: () => box.showModal() },
    make("h2", {}, "The application is open in another window"),
    make("p", {}, why),
    make(
      "div",
      { className: "buttons" },
      make("button", { type: "button", className: "main", onclick: () => location.reload() }, "Continue here"),
    ),
  );
  document.body.append(box);
  box.showModal();
}

export const askJson = async (address, sent) => (await ask(address, sent)).json();

/** For steps that take long: shows how far they are in `tell(done, total)` until `work` is over. */
export async function withProgress(work, tell) {
  const timer = setInterval(async () => {
    const [done, total] = await fetch("progress")
      .then(answer => (answer.ok ? answer.json() : [0, 0]))
      .catch(() => [0, 0]);
    if (total) tell(done, total);
  }, 250);
  try {
    return await work;
  } finally {
    clearInterval(timer);
  }
}

/** How long it goes on at this speed, in words. "" if that is less than a minute, or too early to say. */
function timeLeft(milliseconds, done, total) {
  const minutes = Math.round(((milliseconds / done) * (total - done)) / 60_000);
  return milliseconds < 3000 || !(minutes >= 1) ? "" : `, about ${count(minutes, "minute")} remaining`;
}

/** Cover the page until `work` is over, and say how far it is. `steps`: what happens, one after the other. */
export async function waitFor(steps, work) {
  const cover = get("busy"),
    words = cover.querySelector("span"),
    bar = cover.querySelector("progress");
  let step = 0,
    before = 0,
    start = performance.now();
  words.textContent = steps[0];
  bar.removeAttribute("value");
  cover.hidden = false;
  try {
    return await withProgress(work, (done, total) => {
      if (done < before) {
        // the next step counts from the beginning
        step = Math.min(step + 1, steps.length - 1);
        start = performance.now();
      }
      before = done;
      words.textContent = `${steps[step]}: ${done} of ${total}${timeLeft(performance.now() - start, done, total)}`;
      bar.max = total;
      bar.value = done;
    });
  } finally {
    cover.hidden = true;
  }
}

/**
 * The program searches the clean files once more in the background. `show` gets how far that is and, at the end,
 * what was found.
 */
export async function followLastSearch(show) {
  for (; ; await new Promise(done => setTimeout(done, 500))) {
    const answer = await fetch("searched").catch(() => null);
    if (!answer) continue; // the computer has slept, for example
    const state = answer.ok ? await answer.json() : {};
    if (state.over === undefined) return; // there is none, or another page follows it now
    show(state);
    if (state.over) return;
  }
}

/** Another icon in a button. */
export const setIcon = (button, name) => button.querySelector("use").setAttribute("href", `icons.svg#${name}`);

/** The element with an id. */
export const get = id => document.getElementById(id);

/** A window or a cover lies over the picture, or the browser shows another tab: it is not visible. */
export const covered = () => document.querySelector("dialog[open]") || !get("busy").hidden || document.hidden;

/**
 * A new element: make("button", { className: "icon", onclick }, "text or elements", ...). Text is never read as HTML.
 */
export function make(tag, values = {}, ...children) {
  const element = Object.assign(document.createElement(tag), values);
  element.append(...children.filter(child => child !== null && child !== undefined));
  return element;
}

export function icon(name) {
  const space = "http://www.w3.org/2000/svg",
    svg = document.createElementNS(space, "svg"),
    use = document.createElementNS(space, "use");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", `icons.svg#${name}`);
  svg.append(use);
  return svg;
}

let leaving;

/** A window covers everything else, so the message goes into the one on top, and back when that is closed. */
function lift() {
  const top = [...document.querySelectorAll("dialog[open]")].at(-1);
  (top ?? document.body).append(get("message"));
  top?.addEventListener("close", lift, { once: true });
}

/**
 * A short message in the side panel. `action` = [label, function] adds a button. With `stay`, and for problems, it is
 * there until it is closed.
 */
export function tell(text, { problem = false, stay = problem, action } = {}) {
  if (isOld()) return; // the window says it already
  clearTimeout(leaving);
  lift();
  const box = get("message"),
    hide = () => box.classList.remove("visible");
  box.replaceChildren(make("span", {}, text));
  if (action)
    box.append(
      make(
        "button",
        {
          type: "button",
          onclick: () => {
            hide();
            action[1]();
          },
        },
        action[0],
      ),
    );
  if (stay) box.append(make("button", { type: "button", onclick: hide }, "Close"));
  box.classList.toggle("problem", problem);
  box.classList.add("visible");
  if (!stay) leaving = setTimeout(hide, action ? 7000 : 4000);
}

/** Take the message away, for example before the next attempt. */
export const hush = () => get("message").classList.remove("visible");

/** Run something that may fail, and say why if it does and the error was not `told` yet. Returns undefined then. */
export async function attempt(work) {
  try {
    return await work();
  } catch (error) {
    if (!error.told) tell(error.message, { problem: true });
  }
}

export const count = (n, one, many = `${one}s`) => `${n.toLocaleString("en")} ${n === 1 ? one : many}`;

/** True while the user types into a field, where letters are no shortcuts, or moves a slider with the arrow keys. */
export const typing = event =>
  event.target.matches?.("input:not([type=range]):not([type=checkbox]), select, textarea") ||
  (event.target.type === "range" && event.key.startsWith("Arrow"));

/**
 * After a click with the mouse, the keys belong to the picture again: otherwise the space bar would press the same
 * button once more instead of playing. Keyboard users keep their place.
 * `stage()`: what is on the screen now.
 */
export function giveKeysTo(stage) {
  const back = () => document.querySelector("dialog[open]") || stage().focus({ preventScroll: true });
  // Before the button does its work (`true`): when a dialog closes, the browser gives the focus back to the element
  // that had it when it opened. That was the button, so Enter opened the same dialog again
  document.addEventListener(
    "click",
    event => {
      if (event.detail && event.target.closest("button:not(.corner), input[type=range], input[type=checkbox]")) back();
    },
    true,
  );
  document.addEventListener("change", event => {
    if (event.target.matches("select")) back();
  });
}
