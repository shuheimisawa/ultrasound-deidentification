// Several files at once, each as a small picture: what is fine is approved with one key, and what is not is opened
// alone.
import { askJson, count, get, icon, make } from "./common.js";
import { asPath, drawKept, drawResult } from "./kept.js";
import { fetchPicture, fetchVideo } from "./viewer.js";

export const TOGETHER = 6;
const GAP = 4; // screen pixels between the original and the result
// a video waits at least this many times as long as its last picture took: a slow computer has other things to do
const REST = 3;

/** What a person has seen of a file, for the approval: the area, and which text is marked as retained. */
export const asShown = ({ corners, text }) => ({
  corners,
  stays: text.filter(({ stays }) => stays).map(({ box }) => box),
});

/** Whether there is everything that an approval needs. */
export const isReady = ({ shape, search }) => Boolean(shape) && search !== "failed";

export class Several {
  /** `open(n)` shows file n alone, and `skip(n)` leaves it out. */
  constructor({ open, skip }) {
    Object.assign(this, {
      place: get("several"),
      open,
      skip,
      numbers: [],
      ready: new Map(),
      tiles: new Map(),
      round: 0,
    });
    this.side = "result"; // or "original", or "both" beside each other
    this.moves = !matchMedia("(prefers-reduced-motion: reduce)").matches; // whether videos play here
    new ResizeObserver(() => {
      for (const n of this.numbers) this.draw(n);
    }).observe(this.place);
  }

  /** What is needed to show a file: what the server knows about it, and its small picture. */
  load(n) {
    if (!this.ready.has(n)) {
      const loading = Promise.all([askJson(`facts/${n}`), fetchPicture(`glance/${n}`)]).then(([file, picture]) => ({
        file,
        picture,
      }));
      loading.catch(() => this.ready.delete(n)); // the next time, it is asked for again
      this.ready.set(n, loading);
    }
    return this.ready.get(n);
  }

  /**
   * Put these files on the screen. `room`: for how many, so that the pictures stay where they are while more arrive.
   * `coming`: the files that are probably wanted next.
   */
  async show(numbers, room, coming = []) {
    [this.numbers, this.room] = [numbers, room];
    this.arrange();
    this.pause();
    for (const [n, { moving }] of this.tiles)
      if (!numbers.includes(n)) {
        moving?.close();
        this.tiles.delete(n);
      }
    this.place.replaceChildren(...numbers.map((n, at) => this.tile(n, at)));
    for (const [n, loading] of this.ready)
      if (!numbers.includes(n) && !coming.includes(n)) {
        this.ready.delete(n);
        loading.then(
          ({ picture }) => picture.close(),
          () => {},
        );
      }
    await Promise.all(
      numbers.map(async n => {
        const loading = this.load(n),
          { file, picture } = await loading,
          tile = this.tiles.get(n);
        // Others are on the screen by now, or were meanwhile: then this picture is closed, and there is a newer one
        if (!tile || this.ready.get(n) !== loading) return;
        if (!tile.picture) Object.assign(tile, { file, picture, area: asPath(file.area), since: performance.now() });
        this.tell(n); // first, because a note leaves less room for the picture
        this.draw(n);
      }),
    );
    // Only once these are there. The videos come last, because they are not needed for the review to begin
    Promise.allSettled(coming.map(n => this.load(n))).then(() => {
      if (this.numbers === numbers) this.play();
    });
  }

  /** As many columns as suit the pictures: a pair is twice as wide. */
  arrange() {
    const { room, side } = this,
      columns = room <= 2 ? (side === "both" ? 1 : room) : room <= 4 || side === "both" ? 2 : 3;
    this.place.style.setProperty("--columns", columns);
    this.place.style.setProperty("--rows", Math.ceil(room / columns));
  }

  /** Show the original, the result, or both. */
  turnTo(side) {
    this.side = side;
    if (!this.numbers.length) return;
    this.arrange();
    for (const n of this.numbers) {
      const tile = this.tiles.get(n);
      if (tile?.picture) tile.since = performance.now(); // it has to be seen first
      this.draw(n);
    }
  }

  hasVideo() {
    return this.numbers.some(n => this.tiles.get(n)?.file?.frames > 1);
  }

  /** Videos play, or each of them stands still, with the brightest values of all its frames in one picture. */
  let(moves) {
    this.moves = moves;
    if (moves) return this.play();
    this.pause();
    for (const n of this.numbers) {
      const tile = this.tiles.get(n);
      tile?.moving?.close();
      if (tile?.moving) tile.moving = null;
      this.draw(n);
    }
  }

  /** The videos on the screen play from now on, each as soon as it is there. */
  async play() {
    if (!this.moves) return;
    const round = ++this.round,
      step = () => {
        if (this.round !== round) return;
        for (const n of this.numbers) this.turn(n);
        requestAnimationFrame(step);
      };
    step();
    for (const n of this.numbers) {
      const tile = this.tiles.get(n);
      if (this.round !== round) return;
      if (tile?.file?.frames > 1)
        await (tile.asked ??= fetchVideo(`moving/${n}`).then(
          video => {
            tile.video = { ...video, at: 0, due: 0 };
          },
          () => {},
        ));
    }
  }

  /** The videos stop where they are, for instance because a file is opened alone. */
  pause() {
    this.round++;
  }

  /** Show the next picture of a video, if it is time for it. */
  async turn(n) {
    const tile = this.tiles.get(n),
      video = tile?.video,
      began = performance.now(),
      { round } = this;
    if (!video || video.busy || began < video.due) return;
    video.busy = true;
    try {
      const picture = await createImageBitmap(video.pictures[video.at]);
      if (this.round !== round || this.tiles.get(n) !== tile) return picture.close();
      tile.moving?.close();
      tile.moving = picture;
      this.draw(n);
      video.at = (video.at + 1) % video.pictures.length;
    } catch {
      tile.video = null; // the picture of all frames is still there
    } finally {
      const now = performance.now();
      video.due = Math.max(video.due + 1000 / video.pace, now + REST * (now - began));
      video.busy = false;
    }
  }

  /** The box of a file. One that is on the screen already stays the same, so that nothing flickers. */
  tile(n, at) {
    if (!this.tiles.has(n)) {
      const key = make("kbd"),
        canvas = make("canvas"),
        name = make("span", { className: "name" }),
        label = make("span", { className: "label" }),
        state = make("span", { className: "far" });
      const picture = make("button", { type: "button", className: "picture", onclick: () => this.open(n) }, canvas);
      const link = (text, title, onclick) => make("button", { type: "button", className: "link", title, onclick }, text),
        larger = link("Open", "Open individually for correction", () => this.open(n)),
        skip = link("Skip", "Exclude this file", () => this.skip(n));
      const note = make("p", { className: "note", hidden: true });
      this.tiles.set(n, {
        element: make(
          "div",
          { className: "tile" },
          picture,
          note,
          make("div", { className: "about" }, key, name, label, state, skip, larger),
        ),
        key,
        canvas,
        note,
        name,
        label,
        state,
        skip,
        button: picture,
      });
    }
    const tile = this.tiles.get(n);
    tile.key.textContent = at + 1;
    tile.button.title = `Open individually for correction (${at + 1})`;
    return tile.element;
  }

  /** Something has changed about a file, such as its area or its status: `values` as from the server. */
  async update(n, values) {
    if (!this.ready.has(n)) return;
    const { file } = await this.ready.get(n),
      tile = this.tiles.get(n),
      before = JSON.stringify(asShown(file));
    Object.assign(file, values);
    if (!tile?.picture) return;
    if (JSON.stringify(asShown(file)) !== before) tile.since = performance.now(); // it has to be seen first
    tile.area = asPath(file.area);
    this.tell(n);
    this.draw(n);
  }

  draw(n) {
    const { canvas, picture, moving, file, area } = this.tiles.get(n) ?? {};
    if (!picture) return;
    const { width, height } = canvas.getBoundingClientRect(),
      sides = this.side === "both" ? ["original", "result"] : [this.side],
      gaps = GAP * (sides.length - 1),
      scale = Math.min((width - gaps) / sides.length / file.width, height / file.height);
    if (scale <= 0) return; // it is not on the screen now
    const across = Math.round(width * devicePixelRatio),
      down = Math.round(height * devicePixelRatio);
    if (canvas.width !== across || canvas.height !== down) [canvas.width, canvas.height] = [across, down];
    const context = canvas.getContext("2d"),
      real = scale * devicePixelRatio;
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, across, down);
    const wide = real * file.width,
      gap = GAP * devicePixelRatio,
      left = (canvas.width - sides.length * wide - (sides.length - 1) * gap) / 2;
    sides.forEach((side, at) => {
      context.setTransform(real, 0, 0, real, left + at * (wide + gap), (canvas.height - real * file.height) / 2);
      context.imageSmoothingQuality = "high";
      if (side === "result") return drawResult(context, moving ?? picture, file, area);
      context.drawImage(moving ?? picture, 0, 0, file.width, file.height);
      drawKept(context, scale, file, area);
    });
  }

  tell(n) {
    const { element, note, name, label, state, skip, button, file } = this.tiles.get(n),
      { status, shape, search, frames, old, warnings, in_words: labels } = file;
    element.dataset.status = status;
    note.textContent = warnings.join(" "); // what is invisible in the picture must be known before it is approved here
    note.hidden = !shape || !warnings.length;
    name.textContent = name.title = old;
    label.textContent = label.title = labels;
    button.setAttribute("aria-label", `Open ${old} individually`);
    skip.hidden = status !== "to review";
    state.replaceChildren(
      ...(status === "approved"
        ? [icon("done"), "approved"]
        : status === "skipped"
          ? ["skipped"]
          : search === "failed"
            ? ["cannot be approved"]
            : !shape
              ? ["region required"]
              : [frames > 1 ? count(frames, "frame") : "image"]),
    );
  }

  /** Whether a file was on the screen for so many milliseconds. */
  wasSeen(n, after) {
    return performance.now() - this.tiles.get(n)?.since >= after;
  }

  /** The files on the screen that can be approved, each `asShown`. `after`: milliseconds that they were to be seen. */
  approvable(after = 0) {
    return Object.fromEntries(
      this.numbers
        .map(n => [n, this.tiles.get(n)])
        .filter(([n, { file }]) => file && file.status === "to review" && isReady(file) && this.wasSeen(n, after))
        .map(([n, { file }]) => [n, asShown(file)]),
    );
  }
}
