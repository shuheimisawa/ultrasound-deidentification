// One recording on the screen: its frames, zoom, moving the picture around, playing. It knows nothing about retained
// regions or text: the page that uses it draws on top of the picture in `paint`.
import { ask } from "./common.js";

const MEMORY = 300e6; // bytes for opened frames: all of a long video would fill the memory
const AHEAD = 6; // frames that are opened in advance while the video plays
const CLOSEST = 60,
  SHARP = 6; // screen pixels for one pixel of the picture: at most, and from when on they show as squares

export const fetchPicture = async (address, signal) => createImageBitmap(await (await ask(address, { signal })).blob());

/** A video in small pictures that are still packed, and how many of them to show per second. */
export async function fetchVideo(address) {
  const all = await (await ask(address)).arrayBuffer(),
    start = new Uint8Array(all).indexOf(10) + 1; // 10 ends the first line
  const { pace, sizes } = JSON.parse(new TextDecoder().decode(all.slice(0, start)));
  let at = start;
  return { pace, pictures: sizes.map(size => new Blob([all.slice(at, (at += size))], { type: "image/jpeg" })) };
}

export class Viewer {
  /**
   * paint(context, scale): draw on top of the picture, in its pixels; `scale` is the zoom.
   * shown(t): frame t was painted, not only asked for. played(playing): it started or stopped. failed(error): a frame
   * that nobody waits for, as while it plays, could not be opened. `twin`: a second stage with the same frame and zoom,
   * where paintTwin(context, picture) draws it. Either stage can be hidden.
   */
  constructor(stage, { paint, shown, played, failed, twin, paintTwin }) {
    Object.assign(this, { stage, twin, paint, paintTwin, onShown: shown, onPlayed: played, onFailed: failed });
    this.copy = twin?.appendChild(document.createElement("canvas"));
    this.picture = stage.appendChild(document.createElement("canvas"));
    this.overlay = stage.appendChild(document.createElement("canvas"));
    this.view = { scale: 1, x: 0, y: 0 }; // place on the screen = place in the picture * scale + (x, y)
    this.t = -1; // the open frame
    this.onScreen = -1; // the frame that was painted last, or -1 for another picture
    this.count = 0;
    this.speed = 1;
    this.playing = false;
    this.fitted = true;
    this.touches = new Map();
    const sizes = new ResizeObserver(() => this.resize());
    for (const each of [stage, twin].filter(Boolean)) {
      sizes.observe(each);
      this.listen(each);
    }
  }

  /**
   * Show another recording. address(t) is where frame t can be fetched, `box` the part to show: left, top, right,
   * bottom.
   */
  async open({ frames, width, height, fps, address, box = [0, 0, width, height] }) {
    this.pause();
    this.leave();
    this.leaving = new AbortController();
    for (const bitmap of this.store?.values() ?? []) bitmap.close();
    Object.assign(this, {
      count: frames,
      width,
      height,
      fps,
      address,
      box,
      t: -1,
      onScreen: -1,
      bitmap: null,
      wanted: 0,
    });
    this.store = new Map(); // frame -> bitmap, the least used first
    this.loading = new Map();
    this.fit();
    await this.show(0);
  }

  /** Ask for no more frames of this recording: another one is about to be opened. */
  leave() {
    this.pause();
    this.leaving?.abort();
  }

  /** Show nothing, and free the memory. */
  clear() {
    this.leave();
    for (const bitmap of this.store?.values() ?? []) bitmap.close();
    Object.assign(this, { count: 0, t: -1, onScreen: -1, bitmap: null, store: new Map() });
    this.drawNow();
  }

  /** Go to a frame. */
  async show(t) {
    if (!this.count) return;
    this.wanted = t = Math.min(this.count - 1, Math.max(0, Math.round(t)));
    this.asked = "";
    const store = this.store;
    const bitmap = await this.load(t);
    if (this.wanted !== t || this.store !== store) return; // another one is wanted by now
    this.put(t, bitmap);
  }

  put(t, bitmap) {
    this.t = this.wanted = t;
    this.bitmap = bitmap;
    this.fresh = true;
    this.other = false;
    this.redraw();
  }

  async load(t) {
    if (this.store.has(t)) {
      const bitmap = this.store.get(t);
      this.store.delete(t);
      this.store.set(t, bitmap); // now the most recently used
      return bitmap;
    }
    if (!this.loading.has(t)) this.loading.set(t, this.fetchFrame(t, this.store, this.loading));
    return this.loading.get(t);
  }

  /** Show another picture of the same size in place of the frame, until the next `show`. */
  async instead(address) {
    this.pause();
    this.asked = address;
    const store = this.store,
      bitmap = await fetchPicture(address);
    if (this.store !== store || this.asked !== address) return bitmap.close(); // something else is wanted by now
    this.bitmap = bitmap;
    this.other = true;
    this.redraw();
  }

  async fetchFrame(t, store, loading) {
    try {
      const bitmap = await fetchPicture(this.address(t), this.leaving.signal);
      if (this.store !== store) {
        bitmap.close(); // another recording is open by now, and nobody else would free the memory
        return bitmap;
      }
      store.set(t, bitmap);
      while (store.size * this.width * this.height * 4 > MEMORY && store.size > 2 * AHEAD) {
        const oldest = [...store.keys()].find(key => key !== this.t);
        store.get(oldest).close();
        store.delete(oldest);
      }
      return bitmap;
    } finally {
      loading.delete(t);
    }
  }

  play() {
    if (this.playing || this.count < 2) return;
    this.playing = true;
    this.onPlayed(true);
    let last = performance.now();
    const step = now => {
      if (!this.playing) return;
      const pause = 1000 / (this.fps * this.speed),
        next = (this.t + 1) % this.count;
      for (let k = 0; k < Math.min(AHEAD, this.count); k++) {
        const t = (next + k) % this.count;
        if (!this.store.has(t)) this.load(t).catch(error => this.stop(error));
      }
      // Never leaves a frame out, even if it then plays more slowly: a name may be on one single frame
      if (now - last >= pause - 4 && this.store.has(next)) {
        last = Math.max(last + pause, now - pause);
        this.put(next, this.store.get(next));
      }
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  pause() {
    if (!this.playing) return;
    this.playing = false;
    this.onPlayed(false);
  }

  /** The next frame cannot be opened: say so, or the video would only seem to stand still. */
  stop(error) {
    if (!this.playing) return; // it was said already
    this.pause();
    this.onFailed(error);
  }

  toggle() {
    this.playing ? this.pause() : this.play();
  }

  /** Brightness and contrast of the screen, 1 = as in the file. The picture itself is not changed. */
  light(brightness, contrast) {
    for (const canvas of [this.picture, this.copy])
      if (canvas) canvas.style.filter = `brightness(${brightness}) contrast(${contrast})`;
  }

  /** The stage that is on the screen. If both are, they have the same size. */
  get face() {
    return this.stage.clientWidth || !this.twin ? this.stage : this.twin;
  }

  resize() {
    const { width, height } = this.face.getBoundingClientRect();
    for (const canvas of [this.picture, this.overlay, this.copy].filter(Boolean)) {
      canvas.width = Math.max(1, Math.round(width * devicePixelRatio));
      canvas.height = Math.max(1, Math.round(height * devicePixelRatio));
    }
    this.fitted ? this.fit() : this.drawNow();
  }

  /** The zoom at which so many pixels of the picture fill the stage. */
  filling(wide, high) {
    const { width, height } = this.face.getBoundingClientRect(),
      edge = 16;
    return Math.max(0.01, Math.min((width - 2 * edge) / wide, (height - 2 * edge) / high));
  }

  /** The zoom at which all of the picture is on the screen. */
  get whole() {
    const [left, top, right, bottom] = this.box;
    return this.filling(right - left, bottom - top);
  }

  /** Show the picture as large as possible. */
  fit() {
    if (!this.count) return;
    const { width, height } = this.face.getBoundingClientRect(),
      [left, top, right, bottom] = this.box,
      scale = this.whole;
    this.view = { scale, x: (width - scale * (left + right)) / 2, y: (height - scale * (top + bottom)) / 2 };
    this.smallest = Math.min(this.filling(this.width, this.height), 1);
    this.fitted = true;
    this.drawNow();
  }

  /** Zoom by a factor. The point of the picture under (x, y), in screen pixels of the stage, stays where it is. */
  zoom(factor, x = this.face.clientWidth / 2, y = this.face.clientHeight / 2) {
    if (!this.count) return;
    const scale = Math.min(CLOSEST, Math.max(this.smallest, this.view.scale * factor)),
      change = scale / this.view.scale;
    this.view = { scale, x: x - (x - this.view.x) * change, y: y - (y - this.view.y) * change };
    this.fitted = false;
    this.redraw();
  }

  move(dx, dy) {
    const { width, height } = this.face.getBoundingClientRect(),
      keep = 60; // so much always stays on the screen
    this.view.x = Math.min(width - keep, Math.max(keep - this.view.scale * this.width, this.view.x + dx));
    this.view.y = Math.min(height - keep, Math.max(keep - this.view.scale * this.height, this.view.y + dy));
    this.fitted = false;
    this.redraw();
  }

  /** Where in the picture the mouse is, [x, y]. */
  place(event) {
    const box = this.face.getBoundingClientRect();
    return [
      (event.clientX - box.left - this.view.x) / this.view.scale,
      (event.clientY - box.top - this.view.y) / this.view.scale,
    ];
  }

  redraw() {
    this.due ??= requestAnimationFrame(() => this.drawNow());
  }

  drawNow() {
    if (this.due) cancelAnimationFrame(this.due);
    this.due = null;
    const { scale, x, y } = this.view,
      [below, above, beside] = [this.picture, this.overlay, this.copy].filter(Boolean).map(canvas => {
        const context = canvas.getContext("2d");
        context.setTransform(1, 0, 0, 1, 0, 0);
        context.clearRect(0, 0, canvas.width, canvas.height);
        context.setTransform(
          scale * devicePixelRatio,
          0,
          0,
          scale * devicePixelRatio,
          x * devicePixelRatio,
          y * devicePixelRatio,
        );
        return context;
      });
    if (this.t < 0 || !this.bitmap) return;
    for (const context of [below, beside].filter(Boolean)) {
      context.imageSmoothingEnabled = scale * devicePixelRatio < SHARP;
      context.imageSmoothingQuality = "high";
    }
    below.drawImage(this.bitmap, 0, 0);
    if (beside) this.paintTwin(beside, this.bitmap);
    this.onScreen = this.other ? -1 : this.t;
    this.paint(above, scale);
    if (!this.fresh) return;
    this.fresh = false;
    this.onShown(this.t); // not in `put`: with a fast wheel, frames come and go between two pictures of the screen
  }

  listen(stage) {
    stage.addEventListener(
      "wheel",
      event => {
        event.preventDefault();
        const box = stage.getBoundingClientRect();
        // Like in viewers for medical pictures the wheel goes through the frames; with Ctrl, or by pinching, it zooms
        if (event.ctrlKey || event.metaKey || this.count === 1) {
          const strength = event.ctrlKey && Math.abs(event.deltaY) < 40 ? 0.01 : 0.0015; // a touchpad sends small steps
          this.zoom(
            Math.exp(-event.deltaY * (event.deltaMode ? 30 : 1) * strength),
            event.clientX - box.left,
            event.clientY - box.top,
          );
        } else {
          this.turned = (this.turned ?? 0) + event.deltaY * (event.deltaMode ? 30 : 1);
          const steps = Math.trunc(this.turned / 40);
          if (steps) {
            this.turned -= 40 * steps;
            this.pause();
            this.show(this.wanted + Math.sign(steps)).catch(this.onFailed);
          }
        }
      },
      { passive: false },
    );
    // The left and the middle button and two fingers move the picture
    stage.addEventListener("pointerdown", event => {
      if (event.target.closest("button, label")) return; // it lies on the picture, and would get no click any more
      if (event.pointerType === "touch") {
        this.touches.set(event.pointerId, [event.clientX, event.clientY]);
      }
      if (this.touches.size < 2 && event.button !== 0 && event.button !== 1) return;
      event.preventDefault();
      event.stopImmediatePropagation();
      stage.setPointerCapture(event.pointerId);
      this.moving = [event.clientX, event.clientY];
      stage.classList.add("moving");
    });
    stage.addEventListener("pointermove", event => {
      if (this.touches.size === 2 && this.touches.has(event.pointerId)) this.pinch(event);
      else if (this.moving) {
        this.move(event.clientX - this.moving[0], event.clientY - this.moving[1]);
        this.moving = [event.clientX, event.clientY];
      } else return;
      event.stopImmediatePropagation();
    });
    for (const kind of ["pointerup", "pointercancel"])
      stage.addEventListener(kind, event => {
        this.touches.delete(event.pointerId);
        if (!this.moving) return;
        event.stopImmediatePropagation();
        if (!this.touches.size) {
          this.moving = null;
          stage.classList.remove("moving");
        }
      });
  }

  pinch(event) {
    const middle = ([a, b]) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2],
      apart = ([a, b]) => Math.hypot(a[0] - b[0], a[1] - b[1]);
    const before = [...this.touches.values()];
    this.touches.set(event.pointerId, [event.clientX, event.clientY]);
    const now = [...this.touches.values()],
      box = event.currentTarget.getBoundingClientRect(),
      [x, y] = middle(now),
      [x0, y0] = middle(before);
    this.zoom(apart(now) / Math.max(1, apart(before)), x - box.left, y - box.top);
    this.move(x - x0, y - y0);
  }
}
