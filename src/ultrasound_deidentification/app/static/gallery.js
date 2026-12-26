// All images of a folder on one screen, and each of them large after a click.
import { askJson, attempt, count, get, icon, make, setIcon, typing } from "./common.js";
import { Film } from "./film.js";
import { showGrid, tileOf } from "./grid.js";

const moves = !matchMedia("(prefers-reduced-motion: reduce)").matches;

let shown = null,
  tiles = [],
  alone = null;

function button(id, name, picture, title, does) {
  const it = make("button", { id, className: "icon", type: "button", title, onclick: does }, icon(picture));
  it.setAttribute("aria-label", name);
  return it;
}

function build() {
  document.body.append(
    make(
      "dialog",
      {
        id: "one-of-them",
        onclose: () => {
          tiles[alone?.i]?.focus();
          alone = null;
        },
      },
      make(
        "div",
        { className: "title" },
        make("h2", { id: "one-name" }),
        make(
          "div",
          { className: "buttons" },
          button("one-before", "Previous image", "before", "Previous image (Left)", () => openOne(alone.i - 1)),
          make("span", { id: "one-number", className: "quiet" }),
          button("one-after", "Next image", "after", "Next image (Right)", () => openOne(alone.i + 1)),
          make("button", { type: "button", onclick: () => get("one-of-them").close() }, "Close"),
        ),
      ),
      make("img", { id: "one-image", alt: "" }),
      make(
        "div",
        { id: "one-playing" },
        button("one-play", "Play or pause", "pause", "Play or pause (Space)", () => play(!alone.film.plays)),
        make("input", {
          id: "one-frame",
          type: "range",
          min: 0,
          value: 0,
          oninput: () => {
            play(false);
            alone.film.show(Number(get("one-frame").value));
            tellFrame();
          },
        }),
        make("span", { id: "one-frame-number", className: "quiet" }),
      ),
    ),
  );
  get("one-of-them").setAttribute("aria-labelledby", "one-name");
  get("one-frame").setAttribute("aria-label", "Frame");
  document.addEventListener("keydown", pressed);
}

function pressed(event) {
  if (!shown || typing(event) || event.ctrlKey || event.metaKey || event.altKey) return;
  const isVideo = alone?.film && alone.about.frames > 1;
  const before = () => openOne(alone.i - 1),
    after = () => openOne(alone.i + 1);
  const does = {
    ...(alone && { ArrowLeft: before, ArrowRight: after, PageUp: before, PageDown: after }),
    ...(isVideo && { " ": () => play(!alone.film.plays) }),
  }[event.key];
  // The space bar plays a video, also after a click on the arrow to the next one. Only these take it for themselves
  if (!does || (event.key === " " && event.target.matches("#one-play, input, button:not(.icon)"))) return;
  event.preventDefault();
  does();
}

const addressOf = i => `small/${shown.number}/${i}`;

/** Show every image in a folder of original scans. Their names, and those of the folders, stay hidden. */
export async function showGallery(folder) {
  const found = await askJson("gallery", { json: { folder } }),
    all = found.groups.flatMap(group => group.images);
  shown = Object.assign(found, { count: all.length });
  tiles = all.map(([i, name]) => tileOf(addressOf(i), name, () => openOne(i)));
  showGrid({
    name: found.folder || "All images", // a drive has no name
    about:
      found.total > all.length
        ? `First ${all.length.toLocaleString("en")} of ${count(found.total, "image")}`
        : count(all.length, "image"),
    groups: found.groups.map(({ name, images }) => ({
      heading: name
        ? [make("span", {}, name), make("span", { className: "quiet" }, images.length.toLocaleString("en"))]
        : [],
      tiles: images.map(([i]) => tiles[i]),
    })),
    closed: () => {
      shown = null;
      tiles = [];
    },
  });
  if (!get("one-of-them")) build(); // after the other window, as it opens on top of it: see `lift` in common.js
}

// ---- one image alone

async function openOne(i) {
  if (i < 0 || i >= shown.count) return;
  const is = (alone = { i, film: null }),
    number = shown.number;
  if (!get("one-of-them").open) get("one-of-them").showModal();
  get("one-name").textContent = tiles[i].title;
  get("one-number").textContent = `${(i + 1).toLocaleString("en")} of ${shown.count.toLocaleString("en")}`;
  get("one-before").disabled = i === 0;
  get("one-after").disabled = i === shown.count - 1;
  get("one-playing").hidden = true;
  get("one-image").removeAttribute("src"); // the last one must not stay below the name of this one
  const about = await attempt(() => askJson(`about/${number}/${i}`));
  if (alone !== is) return; // another one is open by now
  if (!about) return;
  is.about = about;
  is.film = new Film(get("one-image"), k => `large/${number}/${i}/${k}`, about.numbers.length, about.fps);
  const isVideo = about.frames > 1;
  get("one-playing").hidden = !isVideo;
  if (!isVideo) return;
  get("one-frame").max = about.numbers.length - 1;
  tellFrame();
  play(moves);
  is.film.load();
  const turn = now => {
    if (alone !== is) return; // another one is open by now, with a loop of its own
    if (is.film.turn(now)) tellFrame();
    requestAnimationFrame(turn);
  };
  requestAnimationFrame(turn);
}

function tellFrame() {
  const { film, about } = alone;
  get("one-frame").value = film.at;
  get("one-frame-number").textContent = `Frame ${about.numbers[film.at]} of ${about.frames}`;
}

function play(on) {
  alone.film.plays = on;
  setIcon(get("one-play"), on ? "pause" : "play");
}
