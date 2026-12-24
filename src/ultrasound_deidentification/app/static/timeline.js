// The frames of a video in one line, with a mark for the state of each.

const LEFT = 14,
  RIGHT = 10; // pixels beside the line

export class Timeline {
  constructor(canvas, tip, { go }) {
    Object.assign(this, { canvas, tip, go, data: null });
    new ResizeObserver(() => this.draw()).observe(canvas);
    const at = event => {
      const x = event.clientX - canvas.getBoundingClientRect().left;
      return Math.min(this.data.frames - 1, Math.max(0, Math.round(((x - LEFT) / this.wide) * (this.data.frames - 1))));
    };
    canvas.addEventListener("pointerdown", event => {
      canvas.setPointerCapture(event.pointerId);
      this.go(at(event));
    });
    canvas.addEventListener("pointermove", event => {
      if (event.buttons) this.go(at(event));
      this.explain(at(event));
    });
    canvas.addEventListener("pointerleave", () => {
      tip.hidden = true;
      this.over = null;
      this.draw();
    });
  }

  /**
   * frames, now: how many there are, and the one on the screen. states: one per frame.
   * marks: state -> { word, shape, colour }, where shape is full, dot or bar, and colour a CSS variable.
   */
  show(data) {
    this.data = data;
    this.draw();
  }

  /** Another frame is on the screen. */
  move(t) {
    if (this.data) {
      this.data.now = t;
      this.draw();
    }
  }

  get wide() {
    return this.canvas.clientWidth - LEFT - RIGHT;
  }

  x(t) {
    return LEFT + (t / Math.max(1, this.data.frames - 1)) * this.wide;
  }

  draw() {
    const { canvas, data } = this;
    if (!data || !canvas.clientWidth) return;
    const { frames, now, states, marks } = data,
      style = getComputedStyle(canvas),
      context = canvas.getContext("2d");
    this.colour = name => style.getPropertyValue(name).trim();
    canvas.width = canvas.clientWidth * devicePixelRatio;
    canvas.height = canvas.clientHeight * devicePixelRatio;
    context.scale(devicePixelRatio, devicePixelRatio);
    canvas.setAttribute("aria-valuemin", 1);
    canvas.setAttribute("aria-valuemax", frames);
    canvas.setAttribute("aria-valuenow", now + 1);
    canvas.setAttribute("aria-valuetext", `Frame ${now + 1} of ${frames}, ${marks[states[now]]?.word}`);

    const room = this.wide / Math.max(1, frames - 1),
      middle = canvas.clientHeight / 2;
    states.forEach((state, t) => this.drawMark(context, this.x(t), middle, marks[state], room));
    for (const [t, colour] of [
      [this.over, "--quiet"],
      [now, "--ink"],
    ]) {
      if (t === null || t === undefined) continue;
      context.fillStyle = this.colour(colour);
      context.fillRect(Math.round(this.x(t)) - 0.75, middle - 15, 1.5, 30);
    }
  }

  drawMark(context, x, y, { shape, colour }, room) {
    // Shapes differ as well as colours. Where the frames lie close together, bars of different height take their place.
    context.fillStyle = context.strokeStyle = this.colour(colour);
    if (room < 9 || shape === "bar") {
      const height = { full: 10, bar: 16, dot: 2 }[shape],
        wide = Math.max(1, Math.min(5, room - (room > 3 ? 1 : 0)));
      context.fillRect(x - wide / 2, y + 5 - height, wide, height);
      return;
    }
    context.beginPath();
    context.arc(x, y, shape === "dot" ? 1.5 : 3.5, 0, 7);
    context.fill();
  }

  explain(t) {
    const { states, marks } = this.data,
      row = document.createElement("p");
    row.appendChild(document.createElement("span")).textContent = `Frame ${t + 1}, ${marks[states[t]].word}`;
    this.tip.replaceChildren(row);
    this.tip.hidden = false;
    const edge = this.tip.offsetWidth / 2 + 6,
      x = this.canvas.offsetLeft + this.x(t);
    this.tip.style.left = `${Math.min(this.tip.offsetParent.clientWidth - edge, Math.max(edge, x))}px`;
    if (this.over !== t) {
      this.over = t;
      this.draw();
    }
  }
}
