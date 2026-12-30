// The page for de-identification. The server says what is kept (app/clean.py); this page shows it, lets a person move
// the corners, and takes their decision. It is made for going through many files with one key: Enter approves the six
// files on the screen and shows the next six, and Backspace takes that back. A file that needs a correction is opened
// alone.
import { askJson, attempt, count, get, giveKeysTo, isOld, make, setIcon, tell, typing } from "./common.js";
import { closeInspection, inspect, isInspecting } from "./inspect.js";
import { asPath, drawKept, drawResult } from "./kept.js";
import { LabelPanel } from "./labels.js";
import { Overview } from "./overview.js";
import { Saving } from "./saving.js";
import { showSteps } from "./steps.js";
import { asShown, isReady, Several, TOGETHER } from "./several.js";
import { Timeline } from "./timeline.js";
import { Viewer } from "./viewer.js";

// milliseconds after which a decision counts: a double click must not decide about the next file as well
const DOUBLE = 200;
const NAMES = {
  upper_left: "Upper left corner",
  upper_right: "Upper right corner",
  lower_left: "Lower left corner",
  lower_right: "Lower right corner",
};

const start = await askJson("state");
const files = [],
  searched = new Set(); // what is known about each file, and the numbers of those in which the search for text is over
let known = 0,
  toCome = 0,
  complete = false,
  problems = [],
  notes = []; // how far the program is with opening the files
let i = 0,
  opening = 0; // the open file, and how often one was opened, or several
let group = null,
  together = false; // the files that belong on the screen at once, or null for one after the other. Are they there now?
let file = null,
  area = null; // what the server says about it, and the border of the kept part as a path. null while it opens
let view = "single",
  // What is on the screen: "original", "result" or "both". A label is typed on the original, and black in the result
  sides = { one: "both", six: start.groups ? "both" : "result" },
  shownAt = 0,
  seen = new Set(); // seen: the frames that were on the screen

const viewer = new Viewer(get("stage"), {
  paint,
  twin: get("result"),
  paintTwin: (context, picture) => area && drawResult(context, picture, file, area),
  shown: showFrame,
  played: playing => setIcon(get("play"), playing ? "pause" : "play"),
  failed: error => tell(error.message, { problem: true }),
});
const several = new Several({
  open: n => attempt(() => open(n)),
  skip: n => attempt(() => skipOne(n)),
  forLabels: start.groups && {
    chose: showLabels,
    hinted,
    remove: (n, each) => giveLabel({ ...each, on: false }, [n]),
    panel: null,
  },
});
several.turnTo(sides.six);
const labels = new LabelPanel({
  choose: giveLabel,
  add: addLabel,
  leave: () => get(together ? "several" : isInspecting() ? "metadata" : "stage").focus({ preventScroll: true }),
});
const overview = new Overview(files, n => attempt(() => open(n)));
const timeline = new Timeline(get("timeline"), get("tip"), {
  go: t => {
    viewer.pause();
    attempt(() => show("single", t));
  },
});

// ---- the picture

const SECOND = "second_image"; // the way from the first one of two images to the second one
let held = ""; // the corner that is being dragged, or BOX for a black box that is being drawn. "" again when another file is opened: the mouse then holds nothing

/** A fan that starts at one point has both upper corners there, and a person sees and moves them as one. */
const isPointed = ({ upper_left: left, upper_right: right }) => left[0] === right[0] && left[1] === right[1];

function called(handle, name) {
  if (handle.getAttribute("aria-label") === name) return;
  handle.setAttribute("aria-label", name);
  handle.title = `${name}: drag, or use the arrow keys`;
}

/**
 * Where a handle belongs. The second one of two images has a single one, at its upper right corner, for the distance.
 */
function placeOf(corner, { upper_right: [right, top], ...corners } = file.corners) {
  if (corner === "upper_right") return [right, top];
  return corner === SECOND ? [right + corners[SECOND][0], top + corners[SECOND][1]] : corners[corner];
}

const handles = [...Object.keys(NAMES), SECOND].map(corner => {
  const handle = make("button", { type: "button", className: "corner" });
  let from; // from the mouse to the middle of the corner, so that it does not jump when it is taken
  handle.onpointerdown = event => {
    if (event.button !== 0 || !file?.corners) return;
    event.stopPropagation();
    handle.setPointerCapture(event.pointerId);
    const [x, y] = viewer.place(event);
    from = [placeOf(corner)[0] - x, placeOf(corner)[1] - y];
    held = corner;
  };
  handle.onpointermove = event => {
    if (held !== corner) return;
    const [x, y] = viewer.place(event);
    look(corner, x + from[0], y + from[1]);
  };
  handle.onpointerup = handle.onpointercancel = event => {
    if (held !== corner) return;
    const [x, y] = viewer.place(event);
    held = "";
    move(corner, x + from[0], y + from[1]);
  };
  handle.onkeydown = event => {
    if (!file) return;
    const step = event.shiftKey ? 10 : 1,
      way = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[event.key];
    if (!way) return;
    event.preventDefault();
    event.stopPropagation();
    nudge(corner, ...way);
  };
  return Object.assign(get("stage").appendChild(handle), { corner });
});

function paint(context, scale) {
  if (!area) return;
  hint(); // another zoom or frame can have brought other text under the mouse
  drawKept(context, scale, file, area, pointedAt, drawn());
  const { x, y } = viewer.view,
    stage = get("stage"),
    edge = 12,
    tip = file.corners && isPointed(file.corners);
  const twin = tip && (held === "upper_right" ? "upper_left" : "upper_right"); // the one in the hand stays there
  for (const handle of handles) {
    const lost = handle.corner === twin && document.activeElement === handle;
    handle.hidden = !file.corners || handle.corner === twin || (handle.corner === SECOND && !file.two);
    if (lost) handles[0].focus({ preventScroll: true });
    if (handle.hidden) continue;
    // Upside down, the corners at the transducer are still called the upper ones, but not for a person
    const seen = file.upside_down
      ? Object.keys(NAMES).reverse()[Object.keys(NAMES).indexOf(handle.corner)]
      : handle.corner;
    called(
      handle,
      handle.corner === SECOND
        ? "Distance of the second image"
        : tip && handle.corner.startsWith("upper")
          ? "Apex of the sector"
          : NAMES[seen],
    );
    // A corner outside the picture, as with fans that are cut off, stays reachable at the edge of the screen
    const [left, top] = placeOf(handle.corner);
    const across = Math.min(stage.clientWidth - edge, Math.max(edge, left * scale + x)),
      down = Math.min(stage.clientHeight - edge, Math.max(edge, top * scale + y));
    handle.style.transform = `translate(${across}px, ${down}px)`;
  }
}

function clearStage() {
  viewer.clear();
  for (const handle of handles) handle.hidden = true;
}

function markView(which) {
  view = which;
  for (const button of get("views").children) button.setAttribute("aria-pressed", button.dataset.view === which);
}

/** One frame, or the brightest or darkest value of all frames. */
async function show(which, t = viewer.wanted) {
  if (!file) return; // it is still being opened
  markView(which);
  await (which === "single" ? viewer.show(t) : viewer.instead(`${which}/${i}`));
}

/** The next way to look at a video: the frames, their brightest value, their darkest one. */
async function showOther() {
  if (file.frames < 2) return;
  const views = ["single", "brightest", "darkest"],
    which = views[(views.indexOf(view) + 1) % views.length];
  await show(which);
  if (which === "single") viewer.play(); // not `view`: by now, the user may have gone on and stopped the video
}

function showFrame(t) {
  if (!file) return;
  if (view !== "single") show("single", t);
  seen.add(t);
  get("frame-now").firstElementChild.textContent = t + 1;
  get("frame-now").lastElementChild.textContent = `of ${file.frames}`;
  if (!viewer.playing)
    for (const next of [t + 1, t - 1]) if (next >= 0 && next < file.frames) viewer.load(next).catch(() => {});
  showTimeline();
}

// ---- changing the kept part

let asking = false,
  wanted = null;

/** While a corner is dragged: what would be kept. One question at a time, always about the newest place. */
async function look(corner, x, y) {
  wanted = [corner, x, y];
  if (asking) return;
  asking = true;
  while (wanted) {
    const [corner, x, y] = wanted,
      mine = opening,
      before = changes;
    wanted = null;
    if (!file?.corners) break;
    const answer = await askJson(`look/${i}`, { json: { corner, x, y } }).catch(() => null);
    // the corner was let go meanwhile: what is saved counts
    if (!answer || mine !== opening || before !== changes) continue;
    file.corners = answer.corners;
    area = asPath(answer.area);
    viewer.redraw();
  }
  asking = false;
}

let changing = Promise.resolve(),
  steps = null; // the last change or decision under way, and arrow keys that wait for the one before
let changes = 0; // how many there were

/**
 * Change something when all that was asked for before is done. Saving and leaving wait for `changing`: on a slow
 * computer, the question of what to save would otherwise overtake the last approval.
 */
const inTurn = work => (changing = changing.catch(() => {}).then(work));

/**
 * Change something about the open file. This withdraws its approval. One change after the other, and `sent` is asked
 * for only when it is its turn: it depends on what the change before has left.
 */
function change(what, sent) {
  if (!file) return;
  const here = i;
  steps = null; // later presses belong after this change
  changes++;
  return attempt(() =>
    inTurn(async () => {
      const before = files[here];
      if (what === "move" && !before.corners) return; // meanwhile the whole picture was chosen
      const answer = await askJson(`${what}/${here}`, { json: typeof sent === "function" ? sent(before) : sent });
      heed(answer);
      files[here] = answer;
      showFar();
      // Where another shape or layout puts the line is not known before it is drawn, so it has to be seen first
      if (what === "shape" || what === "layout") shownAt = Math.max(shownAt, performance.now());
      if (file && here === i) return take(answer);
      await several.update(here, answer);
      showDecision();
    }),
  );
}

const keepText = (places, keep) => change("text", { boxes: places.map(({ box }) => box), keep });

/**
 * The smallest place with text under the mouse, with a small margin, of those in the kept part. What the frame on the
 * screen shows goes first: another text at the same place, from another frame, is not the one that a person means.
 */
function textAt(event) {
  if (!file || event.target.closest(".corner")) return;
  const [x, y] = viewer.place(event),
    margin = 4 / viewer.view.scale;
  const size = ({ box: [left, top, right, bottom] }) => (right - left) * (bottom - top);
  const isElsewhere = ({ frames }) => view === "single" && !frames.includes(viewer.t);
  return file.text
    .filter(
      ({ box: [left, top, right, bottom], inside }) =>
        inside && x > left - margin && x < right + margin && y > top - margin && y < bottom + margin,
    )
    .sort((one, other) => isElsewhere(one) - isElsewhere(other) || size(one) - size(other))[0];
}

/** The black box under the mouse, the smallest one if they overlap. */
function boxAt(event) {
  if (!file || event.target.closest(".corner")) return;
  const [x, y] = viewer.place(event);
  const size = ([left, top, right, bottom]) => (right - left) * (bottom - top);
  return file.boxes
    .filter(([left, top, right, bottom]) => x >= left && x <= right && y >= top && y <= bottom)
    .sort((one, other) => size(one) - size(other))[0];
}

let pressed = null,
  // where the button went down (a click that moves the picture does not mean the text below it), and where the mouse is
  mouse = null,
  pointedAt; // the text or the black box under the mouse. Its brackets show how much a click would keep: two lines can be one place

/** Says what a click would do here. */
function hint() {
  const isFree = mouse && !mouse.buttons && !isDrawing,
    box = isFree ? boxAt(mouse) : undefined,
    place = box ?? (isFree ? textAt(mouse) : undefined);
  if (place !== pointedAt) {
    pointedAt = place;
    viewer.redraw();
  }
  get("stage").classList.toggle("on-text", Boolean(place));
  get("stage").title = box
    ? "Black box. Click to remove"
    : place
      ? place.stays
        ? "Retained text. Click to redact"
        : "Redacted text. Click to retain"
      : "";
}

// ---- a black box, drawn by hand over what the search for text has missed

const BOX = "box";
let isDrawing = false,
  ends = null; // where the box begins and where the mouse is now, [x, y] each

/** The box that is being drawn: left, top, right, bottom. It ends where the picture ends. */
function drawn() {
  if (held !== BOX || !ends) return;
  const [[x, y], [across, down]] = ends.map(([x, y]) => [
    Math.min(file.width, Math.max(0, x)),
    Math.min(file.height, Math.max(0, y)),
  ]);
  return [Math.min(x, across), Math.min(y, down), Math.max(x, across), Math.max(y, down)];
}

/** The next drag over the original draws a box, instead of moving the picture. */
function letDraw(on = !isDrawing) {
  if (on ? !file : !isDrawing) return;
  isDrawing = on;
  if (held === BOX) held = "";
  ends = null;
  if (on) {
    viewer.pause(); // what is to be covered must stand still
    closeInspection();
    if (sides.one === "result") turnTo("both");
  }
  get("stage").classList.toggle("drawing", on);
  get("box-draw").setAttribute("aria-pressed", on);
  get("box-draw").textContent = on ? "Cancel" : "Draw";
  if (file) showBoxes();
  hint();
  viewer.redraw();
}

function showBoxes() {
  const n = file.boxes.length;
  get("box-how").textContent = isDrawing
    ? "Drag over the original."
    : n
      ? `${count(n, "black box", "black boxes")}${file.frames > 1 ? " in all frames" : ""}. To remove ${n === 1 ? "it" : "one"}, click it in the original.`
      : `Covers text that was missed${file.frames > 1 ? ", in all frames" : ""}.`;
}

// Before all others, so that neither the picture nor a corner moves
for (const [kind, work] of Object.entries({
  pointerdown: event => {
    if (event.button !== 0) return;
    get("stage").setPointerCapture(event.pointerId);
    held = BOX;
    ends = [viewer.place(event), viewer.place(event)];
    pressed = null; // the click at the end means no text
  },
  pointermove: event => {
    if (held !== BOX) return;
    ends[1] = viewer.place(event);
    viewer.redraw();
  },
  pointerup: event => {
    if (held !== BOX) return;
    ends[1] = viewer.place(event);
    const box = drawn(),
      least = 4 / viewer.view.scale; // a click is no box. It stays possible to draw one
    held = "";
    ends = null;
    viewer.redraw();
    if (box[2] - box[0] < least || box[3] - box[1] < least) return;
    letDraw(false);
    change("box", { box, black: true });
  },
  pointercancel: () => letDraw(false),
}))
  get("stage").addEventListener(
    kind,
    event => {
      if (!isDrawing) return;
      event.stopImmediatePropagation();
      work(event);
    },
    true,
  );

get("stage").addEventListener(
  "pointerdown",
  event => {
    pressed = [event.clientX, event.clientY];
  },
  true,
);
get("stage").addEventListener("click", event => {
  const box = boxAt(event),
    place = textAt(event);
  // The second click of a double click on a small picture lands here, and nobody has seen what is below it
  if (performance.now() - shownAt < DOUBLE) return;
  if (!pressed || Math.hypot(event.clientX - pressed[0], event.clientY - pressed[1]) >= 4) return;
  if (box) change("box", { box, black: false });
  else if (place) keepText([place], !place.stays);
});
get("stage").addEventListener("pointermove", event => {
  mouse = event;
  hint();
});
get("stage").addEventListener("pointerleave", () => {
  mouse = null;
  hint();
});

const move = (corner, x, y) => {
  wanted = null;
  return change("move", { corner, x, y });
};

/** Move a corner with the arrow keys. A key that is held down can be faster than a slow computer: what is pressed while
 * the last step is under way becomes one step. */
function nudge(corner, across, down) {
  if (steps?.corner !== corner) {
    const mine = { corner, across: 0, down: 0 };
    change("move", ({ corners }) => {
      const [x, y] = placeOf(corner, corners);
      if (steps === mine) steps = null;
      return { corner, x: x + mine.across, y: y + mine.down };
    });
    steps = mine;
  }
  steps.across += across;
  steps.down += down;
}

function showLayout() {
  get("upside-down").setAttribute("aria-pressed", file.upside_down);
  get("two").setAttribute("aria-pressed", file.two);
}

function take(answer) {
  file = files[i] = answer;
  area = asPath(answer.area);
  several.update(i, answer);
  for (const button of get("shapes").children) button.setAttribute("aria-pressed", button.dataset.shape === file.shape);
  showLayout();
  const inside = file.text.filter(({ inside }) => inside),
    black = inside.filter(({ stays }) => !stays).length;
  get("text-how").textContent = black
    ? `${count(black, "text region")} inside the retained region ${black === 1 ? "is" : "are"} redacted. To retain one, click it in the original.`
    : inside.length
      ? "All detected text is retained. To redact a text region, click it in the original."
      : file.search === "searching"
        ? "Text detection in progress. Detected text is redacted."
        : file.search === "searched"
          ? "No text detected inside the retained region."
          : file.search === "off"
            ? "Text detection is off, as selected in Setup."
            : "";
  if (black < inside.length && file.frames > 1)
    get("text-how").textContent +=
      " Retained text is visible in all frames, also where another text takes its place: review the complete loop.";
  get("all-text").hidden = !inside.length;
  get("all-text").textContent = black ? "Retain all" : "Redact all";
  get("notes").replaceChildren(...file.notes.map(text => make("p", {}, text)));
  showBoxes();
  if (!file.shape) unfold("region", true);
  get("how").textContent = file.corners
    ? `${SHAPES[file.shape]}. Drag the ${isPointed(file.corners) ? `apex or ${file.upside_down ? "an upper" : "a lower"} corner` : "corners"} to adjust${file.shape === "Rectangle" ? "" : "; both sides move together"}.${file.two ? " Both images have the same shape; the corner of the second image sets the distance." : ""}${file.corners.window_upper_left ? " The scanner display truncates this sector: to retain the full sector, select its shape again." : ""}`
    : file.shape
      ? "The full image is retained."
      : "Choose the shape of the retained region.";
  showLabels();
  hint();
  showDecision();
  showTimeline();
  viewer.redraw();
}

// ---- what stands beside the picture

const SHAPES = { Fan: "Curvilinear", "Pointed fan": "Sector", Rectangle: "Rectangle" };

/** Open or close a part of the panel at the side. */
function unfold(what, open = get(what).hidden) {
  get(what).hidden = !open;
  get(`${what}-edit`).setAttribute("aria-expanded", open);
  get(`${what}-edit`).textContent = open ? "Close" : { region: "Edit", light: "Adjust" }[what];
}

/** The original, the result, or both. */
function showSide() {
  const side = sides[together ? "six" : "one"];
  get("pair").dataset.side = side;
  for (const button of get("sides").children) button.setAttribute("aria-pressed", button.dataset.side === side);
}

function turnTo(side) {
  sides[together ? "six" : "one"] = side;
  showSide();
  if (together) several.turnTo(side);
}

const NEXT_SIDE = { both: "original", original: "result", result: "both" };
const otherSide = () => turnTo(NEXT_SIDE[sides[together ? "six" : "one"]]);

// ---- labels

const hasLabels = Boolean(start.groups);

if (start.groups) several.forLabels.panel = labels;

/** The numbers of the files that the labels are for: the open one, or those that are chosen of several. */
const labelled = () => (together ? several.chosenFiles().map(([n]) => n) : file ? [i] : []);

function showLabels() {
  if (!hasLabels) return;
  const shown = together ? several.chosenFiles() : file ? [[i, file]] : [],
    all = together ? several.files() : [file];
  labels.show(
    shown.map(([, each]) => ({ ...each, hinted: hinted(each) })),
    {
      keys: together ? shown.map(([n]) => group.indexOf(n) + 1) : [],
      isHelping: all.some(each => each && hinted(each).length > 0),
    },
  );
}

/** The suggested labels that an approval of this file accepts. If there are two zones, nobody knows which is right. */
function hinted({ suggested, status }) {
  if (!hasLabels || status !== "to review") return [];
  const alone = ({ group }) => suggested.filter(each => each.group === group).length === 1;
  return suggested.filter(each => !labels.takesOne(each.group) || alone(each));
}

/**
 * Send something about the labels of these files. It changes nothing about their pictures, so an approval stays. The
 * answer can be a question instead, see `LabelPanel.ask`.
 */
function sendLabel(what, sent, numbers) {
  return attempt(() =>
    inTurn(async () => {
      for (const n of numbers) {
        const { groups, ask, ...answer } = await askJson(`${what}/${n}`, { json: sent });
        if (ask) return labels.ask(sent.group, sent.label, ask);
        heed(answer);
        Object.assign(files[n], answer);
        if (groups) labels.use(groups);
        await several.update(n, answer);
      }
      showLabels();
    }),
  );
}

function giveLabel({ group, label, on, also = false }, numbers = labelled()) {
  return sendLabel("label", { group, label, on, also }, numbers);
}

function addLabel(group, label, sure = false) {
  return sendLabel("new_label", { group, label, sure }, labelled());
}

/** Show the header of the new file in place of the pictures, or the pictures again. */
async function turnInspection() {
  if (isInspecting()) {
    closeInspection();
    return get("stage").focus({ preventScroll: true });
  }
  if (!file) return;
  letDraw(false);
  viewer.pause(); // or frames would count as viewed that are behind the table
  await inspect(i);
}

const MARKS = {
  text: { word: "retained text", shape: "bar", color: "--bad" },
  seen: { word: "viewed", shape: "full", color: "--quiet" },
  "": { word: "not yet viewed", shape: "dot", color: "--quiet" },
};

function showTimeline() {
  if (!file || file.frames < 2) return;
  const withText = new Set(file.text.filter(({ stays }) => stays).flatMap(({ frames }) => frames));
  timeline.show({
    frames: file.frames,
    now: viewer.t,
    marks: MARKS,
    states: Array.from({ length: file.frames }, (_, t) => (withText.has(t) ? "text" : seen.has(t) ? "seen" : "")),
  });
}

const isWaiting = ({ status }) => status === "to review";
const isSearching = () => files.some(({ search }) => search === "searching"); // never if text stays

/** The files that wait for a decision: first those after file `n`, then those before it. */
function waitingAfter(n) {
  const waiting = files.map((_, k) => k).filter(k => isWaiting(files[k]));
  return [...waiting.filter(k => k > n), ...waiting.filter(k => k <= n)];
}

/** The number of the file that comes next. undefined if all are decided. */
const next = () => waitingAfter(i)[0];

/** What there is to decide, and what the large button does: approve, go on, or save at the end. */
function showDecision() {
  if (!file && !together) return;
  const able = together ? Object.keys(several.approvable()).length : 0,
    more = waitingAfter(i).length > 0;
  const open = together ? group.some(n => isWaiting(files[n])) : isWaiting(file);
  const ended = more
    ? ""
    : complete
      ? "All files are reviewed."
      : toCome
        ? "The next file opens automatically."
        : `All files are reviewed.${isSearching() ? " Text detection in the last files is in progress." : ""}`;
  get("state").textContent = together
    ? open
      ? ""
      : ended
    : !open
      ? `${file.status === "approved" ? "Approved." : "Skipped: excluded from the output."} ${ended}`.trim()
      : file.search === "failed"
        ? "This file can only be skipped."
        : file.shape
          ? ""
          : "Choose the shape of the retained region, or skip the file.";
  // "Excluded from the output" is not true before the next saving, and the folder could be shared until then
  if ((together ? group : [i]).some(n => files[n].copied && files[n].status !== "approved"))
    get("state").textContent +=
      " A copy saved earlier remains in the output folder until the de-identified copies are saved again.";
  get("approve").textContent = open
    ? able > 1
      ? `Approve all ${able}`
      : "Approve"
    : more || toCome
      ? together
        ? "Next files"
        : "Next file"
      : "Save copies";
  get("approve").disabled = open ? (together ? !able : !isReady(file)) : !more && !complete;
  get("skip").disabled = together || file.status === "skipped";
}

/** Next to the title: how many files are still to come. Behind a button: which cannot be used, and what else there is to
 * know. */
function showRest() {
  const isBusy = !complete && (toCome || isSearching());
  get("coming").hidden = !isBusy;
  get("coming").replaceChildren(
    ...(isBusy
      ? [
          make("span", {}, toCome ? `${count(toCome, "file")} pending` : "Text detection in the last files"),
          make("progress", { max: files.length + toCome, value: files.length }),
        ]
      : []),
  );
  get("about-button").hidden = !problems.length && !notes.length;
  get("about-button").textContent = problems.length
    ? `${count(problems.length, "file")} cannot be processed`
    : `Notes (${notes.length})`;
  get("rest").replaceChildren(
    ...(problems.length
      ? [
          make(
            "div",
            { className: "about" },
            make("b", {}, `${count(problems.length, "file")} cannot be processed and will not be exported:`),
            ...problems.map(text => make("span", {}, text)),
          ),
        ]
      : []),
    ...(notes.length ? [make("div", { className: "about" }, ...notes.map(text => make("span", {}, text)))] : []),
  );
}

/** Which files are on the screen, and whether there are some before and after them. */
function showPlace() {
  const shown = together ? group : [i],
    first = Math.min(...shown),
    last = Math.max(...shown),
    total = files.length + toCome;
  const isRow = last - first === shown.length - 1;
  get("scan-name").textContent = together
    ? `${isRow && last > first ? `${first + 1} to ${last + 1}` : shown.map(n => n + 1).join(", ")} of ${total}`
    : `${files[i].old}, ${i + 1} of ${total}`;
  get("scan-before").disabled = first === 0;
  get("scan-after").disabled = last >= files.length - 1;
  showSide();
  get("one").setAttribute("aria-pressed", !together);
  get("six").setAttribute("aria-pressed", together);
}

function showFar() {
  const open = files.filter(isWaiting).length;
  get("far").textContent =
    open || !complete ? `${open + toCome} of ${files.length + toCome} to review` : "all reviewed";
  get("save").disabled = !complete;
  get("back").disabled = open === files.length;
}

// ---- files that arrive during the review of the first ones

let eager = false; // everything that is here is decided, so the next file is opened as soon as it arrives

function receive(news) {
  ({ known, to_come: toCome, complete, problems, notes } = news);
  for (const [key, each] of Object.entries(news.files)) {
    const n = Number(key),
      isNew = !(n in files);
    if (!isNew && several.ready.has(n))
      attempt(async () => {
        await several.update(n, await askJson(`facts/${n}`));
        showDecision();
      }); // its text is known now
    files[n] = Object.assign(files[n] ?? {}, each);
    if (each.search !== "searching") searched.add(n);
  }
  showRest();
  showFar();
  overview.update(Object.keys(news.files).map(Number), toCome);
  if (file || together) {
    showPlace();
    showDecision();
  }
  if (together && group.length < TOGETHER) {
    const wider = group.some(n => isWaiting(files[n])) ? filled(group) : withReviewed(group);
    if (wider.length > group.length) attempt(() => showGroup(wider, eager));
  }
}

/** Ask for news until all files are there and searched. */
async function follow() {
  saving.follow();
  while (!complete) {
    await new Promise(done =>
      setTimeout(done, eager || (together ? group.length < TOGETHER && toCome : file && !searched.has(i)) ? 200 : 600),
    );
    const news = await askJson(`news/${known}`).catch(() => null);
    if (isOld()) return;
    if (!news) continue; // the computer has slept, for example. If the app has ended, the next click says so
    const late = !searched.has(i);
    receive(news);
    if (file && late && searched.has(i)) await attempt(catchUp);
    if (eager && next() !== undefined) attempt(goOn);
    if (complete) saving.follow(); // now, a check that was cut off the last time goes on
  }
}

/** The search for text in the open file is over. What it has found becomes black. */
function catchUp() {
  const mine = opening,
    here = i;
  return inTurn(async () => {
    const answer = await askJson(`facts/${here}`);
    if (mine !== opening) return;
    // its marks have to be seen first
    if (answer.text.some(({ stays }) => stays) || hinted(answer).length) shownAt = Math.max(shownAt, performance.now());
    take(answer);
  });
}

// ---- several files at once

/** These files, and as many of those that wait after them as fit on the screen. */
const filled = numbers => [...new Set([...numbers, ...waitingAfter(Math.max(-1, ...numbers))])].slice(0, TOGETHER);

/**
 * The same for files that are all decided. Only decided ones join them, so that these are not approved a second time.
 */
function withReviewed(numbers) {
  const all = [...numbers];
  for (let n = Math.max(...numbers) + 1; all.length < TOGETHER && n < files.length && !isWaiting(files[n]); n++)
    all.push(n);
  return all;
}

/** Show these files at once. `untilNext`: they are decided, so go on as soon as a file arrives that is not. */
async function showGroup(numbers, untilNext = false) {
  if (!numbers.length) return;
  eager = untilNext;
  clearStage(); // or this picture would be there again for a moment when another file is opened
  letDraw(false);
  held = "";
  const mine = ++opening,
    last = Math.max(...numbers);
  [file, area] = [null, null];
  [group, together, i] = [numbers, true, last]; // the next ones come after the last of these
  document.body.classList.add("several");
  showPlace();
  const isFull = numbers.length + toCome >= TOGETHER;
  await several.show(
    numbers,
    isFull ? TOGETHER : numbers.length + toCome,
    waitingAfter(last)
      .filter(n => !numbers.includes(n))
      .slice(0, TOGETHER),
  );
  if (mine !== opening) return;
  showDecision();
  showMoving();
  document.body.dataset.group = numbers.join(" ");
}

/** Of several files at once, the videos play, or all frames of each are in one picture. */
function showMoving(moves = several.moves) {
  if (moves !== several.moves) several.let(moves);
  get("how-moving").hidden = !several.hasVideo();
  get("moving").setAttribute("aria-pressed", moves);
  get("still").setAttribute("aria-pressed", !moves);
}

/** What comes after a decision: the six files again if one of them still waits, or the next ones, or the next one. */
async function goOn() {
  if (!group) return open(next());
  const isOver = !group.some(n => isWaiting(files[n]));
  await showGroup(isOver ? waitingAfter(Math.max(...group)).slice(0, TOGETHER) : group);
}

/**
 * Approve what is on the screen. What cannot be approved yet, because no scan was recognized, comes again at the end.
 */
async function approveAll() {
  const waits = () => group.some(n => isWaiting(files[n])),
    waited = waits();
  await changing.catch(() => {}); // what was skipped a moment ago is not approved
  if (!together) return;
  const sent = several.approvable(DOUBLE),
    last = Math.max(...group);
  // a second press asks for nothing
  if (!waits()) return waited ? undefined : next() === undefined ? askWhatToSave() : goOn();
  if (!Object.keys(sent).length) return;
  await inTurn(async () => took(await askJson("approve_all", { json: { files: sent } })));
  if (!together) return; // one of them was opened meanwhile
  const waiting = waitingAfter(last);
  if (waiting.length) return showGroup(waiting.slice(0, TOGETHER));
  eager = !complete;
  showDecision();
}

let unsaved = false;

/** Says once if the server could not save a decision, and again if that happens after it could. */
function heed({ unsaved: now }) {
  if (now && !unsaved)
    tell(
      "The review decisions could not be saved in the private folder. Unless a later one can be saved, they are lost when the application ends. Check that the disk is not full and that the folder of the originals is writable.",
      { problem: true },
    );
  unsaved = now;
}

/** The server has decided about these files: number -> what is known about it now. */
function took(answers) {
  for (const [n, answer] of Object.entries(answers)) {
    heed(answer);
    Object.assign(files[n], answer);
    several.update(Number(n), answer);
  }
  showFar();
}

async function skipOne(n) {
  if (!several.wasSeen(n, DOUBLE)) return;
  await inTurn(async () => took({ [n]: await askJson(`skip/${n}`, { json: {} }) }));
  if (!together) return;
  if (!group.some(k => isWaiting(files[k])) && next() !== undefined) return goOn();
  eager = !complete && next() === undefined;
  showDecision();
}

/** The files before or after those on the screen, decided or not. */
function turn(way) {
  if (!together) return open(i + way);
  const start = way > 0 ? Math.max(...group) + 1 : Math.max(0, Math.min(...group) - TOGETHER);
  const end = way > 0 ? Math.min(files.length, start + TOGETHER) : Math.min(...group);
  return showGroup(Array.from({ length: Math.max(0, end - start) }, (_, k) => start + k));
}

/** All files at once, to find what looks wrong. */
function showAll() {
  viewer.pause();
  overview.show(together ? group[0] : i, toCome);
}

/** One file after the other, or six at once. */
function otherView() {
  if (!together) return showGroup(group ?? filled([i]).sort((one, other) => one - other));
  const waiting = group.filter(n => isWaiting(files[n])),
    first = waiting.find(n => several.chosen.has(n)) ?? waiting[0] ?? group[0];
  group = null;
  return open(first);
}

async function open(n) {
  if (n < 0 || n >= files.length) return;
  eager = together = false;
  several.pause();
  document.body.classList.remove("several");
  viewer.leave();
  letDraw(false);
  const mine = ++opening;
  i = n;
  closeInspection(); // the picture of every file has to be seen, not only its header
  [file, area, steps, held] = [null, null, null, ""];
  shownAt = Infinity; // nothing is decided about a file before its picture is there
  seen = new Set();
  get("busy").querySelector("span").textContent = "Opening file";
  const slow = setTimeout(() => {
    if (mine === opening) get("busy").hidden = false;
  }, 250);
  try {
    const answer = await askJson(`open/${n}`);
    if (mine !== opening) return;
    file = files[n] = answer;
    get("film").hidden = file.frames < 2;
    get("pair").style.setProperty("--shape", `${file.width} / ${file.height}`);
    showPlace();
    viewer.speed = Number(get("speed").value);
    markView("single");
    // Room for corners outside the picture, as with fans that are cut off by its edge
    const places = file.corners
        ? handles.filter(({ corner }) => corner !== SECOND || file.two).map(({ corner }) => placeOf(corner))
        : [],
      limit = (value, size) => Math.min(1.12 * size, Math.max(-0.12 * size, value));
    const xs = places.map(([x]) => limit(x, file.width)),
      ys = places.map(([, y]) => limit(y, file.height));
    await viewer.open({
      ...file,
      address: t => `frame/${n}/${t}`,
      box: [Math.min(0, ...xs), Math.min(0, ...ys), Math.max(file.width, ...xs), Math.max(file.height, ...ys)],
    });
    if (mine !== opening) return;
    take(file); // not `answer`: a change from before can have ended meanwhile
    shownAt = performance.now();
    viewer.play();
    document.body.dataset.scan = n;
  } catch (error) {
    if (mine !== opening) return; // another file is wanted by now
    showNothing();
    throw error;
  } finally {
    clearTimeout(slow);
    if (mine === opening) get("busy").hidden = true;
  }
}

/** The file cannot be displayed. The picture of the last one must not stay, and this one can still be skipped. */
function showNothing() {
  [file, area, shownAt] = [null, null, 0];
  clearStage();
  get("film").hidden = true;
  showPlace();
  get("state").textContent = isWaiting(files[i]) ? "This file can only be skipped." : "";
  get("approve").disabled = true;
  get("skip").disabled = files[i].status === "skipped";
}

// ---- decisions

/** What the large button does. */
async function approve() {
  if (together) return get("approve").disabled ? undefined : approveAll();
  if (!file || held || performance.now() - shownAt < DOUBLE) return;
  const mine = opening,
    waited = isWaiting(file);
  await changing.catch(() => {}); // the decision is about what the last change has left
  // the last one: pressed twice
  if (mine !== opening || get("approve").disabled || (waited && !isWaiting(file))) return;
  if (performance.now() - shownAt < DOUBLE) return; // that change has drawn a line that nobody has seen yet
  if (isWaiting(file))
    await decide("approve", { ...asShown(file), labels: hinted(file).map(({ group, label }) => [group, label]) });
  else if (next() !== undefined) await goOn();
  else await askWhatToSave();
}

async function skip() {
  if (!files.length || performance.now() - shownAt < DOUBLE) return;
  const mine = opening;
  await changing.catch(() => {});
  if (mine === opening && files[i].status !== "skipped") await decide("skip", {});
}

async function decide(what, sent) {
  const mine = opening,
    here = i;
  await inTurn(async () => took({ [here]: await askJson(`${what}/${here}`, { json: sent }) }));
  if (mine !== opening) return; // another file is open by now
  if (next() !== undefined) return goOn();
  eager = !complete;
  file ? showDecision() : showNothing();
}

/** Take back the newest decision and show its files again. */
async function back() {
  let numbers;
  await inTurn(async () => {
    const answers = await askJson("back", { json: {} });
    numbers = Object.keys(answers).map(Number);
    took(answers);
  });
  if (!numbers.length) return;
  await (group ? showGroup(numbers.every(n => group.includes(n)) ? group : filled(numbers)) : open(numbers[0]));
}

const play = () => file?.frames > 1 && (view === "single" ? viewer.toggle() : showOther());

const saving = new Saving({
  settled: () => changing.catch(() => {}),
  written: () => {
    for (const each of files) each.copied = each.status === "approved";
    showDecision();
  },
});

function askWhatToSave() {
  viewer.pause();
  return saving.ask();
}

// ---- mouse and keys

function help() {
  viewer.pause();
  get("help").showModal();
}

for (const button of get("sides").children) button.onclick = () => turnTo(button.dataset.side);
for (const what of ["region", "light"]) get(`${what}-edit`).onclick = () => unfold(what);
get("inspect").onclick = () => attempt(turnInspection);
get("about-button").onclick = () => get("about-files").showModal();
for (const button of get("views").children) button.onclick = () => attempt(() => show(button.dataset.view));
for (const button of get("shapes").children) button.onclick = () => change("shape", { shape: button.dataset.shape });
/** The button answers at once. The new area comes a moment later, because the network looks at the picture again. */
function changeLayout(button, other) {
  if (!file) return;
  get(button).setAttribute("aria-pressed", get(button).getAttribute("aria-pressed") !== "true");
  const done = change("layout", ({ upside_down, two }) => ({ upside_down, two, ...other({ upside_down, two }) }));
  return done.finally(() => file && showLayout()); // as it is, also after an error
}
const turnOver = () => changeLayout("upside-down", ({ upside_down }) => ({ upside_down: !upside_down })),
  double = () => changeLayout("two", ({ two }) => ({ two: !two }));
get("upside-down").onclick = turnOver;
get("two").onclick = double;
for (const name of ["brightness", "contrast"])
  get(name).oninput = () => {
    viewer.light(get("brightness").value, get("contrast").value);
    get("several").style.setProperty(
      "--light",
      `brightness(${get("brightness").value}) contrast(${get("contrast").value})`,
    );
  };
get("faint").onchange = () => document.body.classList.toggle("faint", get("faint").checked);
get("all-text").onclick = () => {
  if (!file) return;
  const inside = file.text.filter(({ inside }) => inside);
  keepText(
    inside,
    inside.some(({ stays }) => !stays),
  );
};
get("approve").onclick = () => attempt(approve);
get("skip").onclick = () => attempt(skip);
get("play").onclick = () => attempt(play);
get("back").onclick = () => attempt(back);
get("speed").onchange = () => {
  viewer.speed = Number(get("speed").value);
};
get("box-draw").onclick = () => letDraw();
get("fit-alone").onclick = () => viewer.fit();
get("scan-before").onclick = () => attempt(() => turn(-1));
get("scan-after").onclick = () => attempt(() => turn(1));
get("one").onclick = () => attempt(() => (together ? otherView() : (group = null)));
get("six").onclick = () => attempt(() => together || otherView());
get("all").onclick = showAll;
get("moving").onclick = () => showMoving(true);
get("still").onclick = () => showMoving(false);
get("help-button").onclick = help;
get("save").onclick = () => attempt(askWhatToSave);
giveKeysTo(() => get(together ? "several" : isInspecting() ? "metadata" : "stage"));

document.addEventListener("keydown", event => {
  // A browser presses the button that has the focus again and again while Enter is held down
  if (event.repeat && event.key === "Enter") event.preventDefault();
  if (
    typing(event) ||
    document.querySelector("dialog[open]") ||
    !get("busy").hidden ||
    !files.length ||
    event.ctrlKey ||
    event.metaKey ||
    event.altKey
  )
    return;
  const goTo = t => {
      viewer.pause();
      return show("single", Math.min(file.frames - 1, Math.max(0, t)));
    },
    step = by => goTo(viewer.wanted + by);
  const both = {
    enter: approve,
    backspace: back,
    b: otherSide,
    g: otherView,
    a: showAll,
    t: () => get("faint").click(),
    pageup: () => turn(-1),
    pagedown: () => turn(1),
    "?": help,
  };
  const other = () => several.hasVideo() && showMoving(!several.moves);
  // Without a picture, because it is on its way or cannot be displayed, only what needs none
  const leave = () => (isDrawing ? letDraw(false) : isInspecting() ? turnInspection() : group && showGroup(group));
  const always = { ...both, escape: leave, s: skip };
  const byTyping = hasLabels ? { l: () => labels.type() } : {};
  const besides = { ...always, i: turnInspection, ...byTyping };
  const forPictures = {
    " ": play,
    f: () => change("shape", { shape: "Fan" }),
    p: () => change("shape", { shape: "Pointed fan" }),
    r: () => change("shape", { shape: "Rectangle" }),
    w: () => change("shape", { shape: "Whole image" }),
    u: turnOver,
    d: double,
    v: showOther,
    x: () => letDraw(),
    arrowleft: () => step(-1),
    arrowright: () => step(1),
    home: () => goTo(0),
    end: () => goTo(file.frames - 1),
    "+": () => viewer.zoom(1.25),
    "=": () => viewer.zoom(1.25),
    "-": () => viewer.zoom(0.8),
    0: () => viewer.fit(),
  };
  const numbered = what => Object.fromEntries((group ?? []).map((n, at) => [at + 1, () => what(n)]));
  const ofSeveral = !hasLabels
    ? numbered(open)
    : {
        ...numbered(n => several.choose([n])),
        ...byTyping,
        arrowleft: () => several.move(-1),
        arrowright: () => several.move(1),
        arrowup: () => several.move(-several.columns),
        arrowdown: () => several.move(several.columns),
      };
  const keys = together
    ? { ...both, " ": other, v: other, ...ofSeveral }
    : !file
      ? always
      : isInspecting()
        ? besides // the other keys scroll the table
        : { ...besides, ...forPictures };
  const letter = event.key.toLowerCase();
  // Enter and Space also press the button that has the focus
  if (!keys[letter] || (["enter", " "].includes(letter) && event.target.closest("button:not(.corner), input, select")))
    return;
  event.preventDefault();
  if (!event.repeat || letter.startsWith("arrow")) attempt(keys[letter]);
});

labels.use(start.groups);
document.body.classList.toggle("with-labels", hasLabels);
receive(start);
showSteps(() => changing.catch(() => {}));
if (files.length) {
  const waiting = waitingAfter(-1),
    first = waiting[0] ?? 0;
  await attempt(() =>
    files.length + toCome > 1
      ? waiting.length
        ? showGroup(waiting.slice(0, TOGETHER))
        : showGroup(withReviewed([0]), !complete)
      : open(first),
  );
} else {
  tell("This folder contains no image or video file that can be processed.", { problem: true });
}
follow();
document.body.dataset.ready = "yes";
