// All files of the de-identification at once, each with its yellow line and the decision about it. It is for finding
// what looks wrong: letters are too small to be read here, so nothing is approved here, and a click opens a file for
// that.
import { count, icon, make } from "./common.js";
import { close, isOpen, showGrid, tileOf, watch } from "./grid.js";

export class Overview {
  /** `files`: what the page knows about each file. `open(n)` shows file n alone. */
  constructor(files, open) {
    Object.assign(this, { files, open, tiles: [] });
  }

  /** Show all files. File `n` is where the person was. */
  show(n, toCome) {
    this.tiles = this.files.map((_, k) => this.tile(k));
    showGrid({ name: "All files", about: this.inWords(toCome), groups: [{ heading: [], tiles: this.tiles }] });
    this.tiles[n]?.scrollIntoView({ block: "nearest" });
    this.tiles[n]?.focus({ preventScroll: true });
  }

  tile(n) {
    const { old, status, shape } = this.files[n];
    const tile = tileOf(
      `small/${n}/${this.files[n].drawn}`,
      old,
      () => {
        close();
        this.open(n);
      },
      () =>
        status === "approved"
          ? [make("span", { className: "mark" }, icon("done"))]
          : status === "skipped"
            ? [make("span", { className: "mark" }, "Skipped")]
            : shape
              ? []
              : [make("span", { className: "mark" }, "Region required")],
    );
    tile.dataset.status = status;
    return tile;
  }

  /** Files have arrived, or something has changed about them. */
  update(numbers, toCome) {
    if (!isOpen()) return;
    for (const n of numbers) {
      const before = this.tiles[n],
        tile = (this.tiles[n] = this.tile(n));
      if (before) before.replaceWith(tile);
      else document.querySelector("#images-there .images").append(tile);
      watch(tile);
    }
    document.getElementById("grid-count").textContent = this.inWords(toCome);
  }

  inWords(toCome) {
    const number = status => this.files.filter(file => file.status === status).length,
      approved = number("approved"),
      skipped = number("skipped");
    return [
      toCome
        ? `${this.files.length.toLocaleString("en")} of ${count(this.files.length + toCome, "file")} opened`
        : count(this.files.length, "file"),
      approved ? `${approved.toLocaleString("en")} approved` : "",
      skipped ? `${skipped.toLocaleString("en")} skipped` : "",
    ]
      .filter(Boolean)
      .join(", ");
  }
}
