/**
 * A video as a list of pictures, which are loaded once it is visible. `address(k)`: where picture `k` of `count`
 * is.
 */
export class Film {
  constructor(image, address, count, fps) {
    Object.assign(this, { image, address, count, fps, frames: [], at: 0, turned: 0, plays: false });
    image.src = address(0);
  }

  async load() {
    this.loading ??= Promise.all(
      Array.from({ length: this.count }, async (_, k) => {
        const frame = new Image();
        frame.src = this.address(k);
        await frame.decode();
        return frame.src;
      }),
    ).then(
      found => {
        this.frames = found;
      },
      () => {
        this.loading = null;
      },
    );
    await this.loading;
  }

  show(k) {
    this.at = k;
    this.image.src = this.frames[k] ?? this.address(k);
  }

  /** Called with every picture that the screen draws. */
  turn(now) {
    if (!this.plays || this.frames.length < 2 || now - this.turned < 1000 / this.fps) return false;
    this.turned = now;
    this.show((this.at + 1) % this.frames.length);
    return true;
  }
}
