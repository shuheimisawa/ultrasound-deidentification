"""How often does the text search miss a name? Draws synthetic names on real ultrasound and counts the ones that
remain visible.

    uv run python scripts/measure_text_search.py ~/data/datasets/some-ultrasound-without-names

Use pictures or videos that hold no text. In a video the name stands still while the tissue moves, as on a scanner.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageColor, ImageDraw, ImageFont

from ultrasound_deidentification.files import as_shown, file_type, read_pixels
from ultrasound_deidentification.text_search import text_in_frames

NAMES = (
    "DOE^JANE",
    "Smith, John",
    "Mueller",
    "Li Wei",
    "GARCIA^ANA",
    "MRN 7731942",
    "14.07.1958",
    "1961-03-22",
)
SIZES = (10, 14, 20, 28, 40)  # height of the font in pixels
FRAMES = 16  # of every video
FOUND = 0.9  # a name counts as found if at least this share of its letters would become black


def tissue(path: Path, rng: np.random.Generator) -> np.ndarray:
    """Up to FRAMES grey frames from a random place of the file, enlarged to the size of a scanner's screen."""
    frames = as_shown(read_pixels(path, colour=False))
    start = rng.integers(max(1, len(frames) - FRAMES + 1))
    frames = frames[start : start + FRAMES]
    scale = max(1.0, 768 / frames.shape[1])
    return np.stack([cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) for frame in frames])


def with_name(
    frames: np.ndarray, size: int, rng: np.random.Generator, colour: str = "white"
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """The frames in RGB with a synthetic name, its letters (H, W) bool, and how much brighter they are than the tissue
    there, in the strongest of the three colours."""
    fonts = [font_manager.findfont(name) for name in ("DejaVu Sans", "DejaVu Sans Mono", "DejaVu Sans:bold")]
    font = ImageFont.truetype(str(rng.choice(fonts)), size)
    h, w = frames.shape[1:]
    layer = Image.new("L", (w, h))
    draw = ImageDraw.Draw(layer)
    name = str(rng.choice(NAMES))
    length = int(draw.textlength(name, font=font))
    brightest = cv2.blur(frames.max(axis=0), (31, 31))
    for _ in range(200):  # a place in the tissue, not on the empty screen
        x, y = rng.integers(max(1, w - length)), rng.integers(max(1, h - 2 * size))
        spot = slice(y, y + round(1.3 * size)), slice(x, x + length)
        if length < w and brightest[spot].min() > 20:
            break
    else:
        return None
    draw.text((x, y), name, fill=255, font=font)
    share = np.asarray(layer, np.float32) / 255
    level = rng.integers(120, 256)
    ink = level / 255 * np.array(ImageColor.getrgb(colour), np.float32)
    drawn = (frames[..., None] * (1 - share[..., None]) + ink * share[..., None]).astype(np.uint8)
    if rng.random() < 0.5:  # half of the files were saved as JPEG once
        drawn = np.stack(
            [cv2.imdecode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])[1], 1) for frame in drawn]
        )
    return drawn, share > 0.4, float(level - frames[(slice(None), *spot)].mean())


def trial(path: Path, seed: int, colour: str = "white") -> tuple[bool, tuple[int, float, float] | None]:
    """Whether something is marked without a name; then the size of a name, its brightness and the share that is
    found."""
    rng = np.random.default_rng(seed)
    frames, size = tissue(path, rng), int(rng.choice(SIZES))
    marked = any(text_in_frames(frames))
    if (made := with_name(frames, size, rng, colour)) is None:
        return marked, None
    drawn, letters, brighter = made
    text_in_frames(drawn, marked=(black := np.zeros(letters.shape, bool)))
    return marked, (size, brighter, float(black[letters].mean()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--names", type=int, default=400, help="how many names are drawn (default 400)")
    parser.add_argument("--colour", default="white", help="of the letters, such as yellow or lime (default white)")
    parser.add_argument("--seconds", type=float, default=50, help="stop after this time (default 50)")
    args = parser.parse_args()
    paths = sorted(
        path
        for path in args.folder.expanduser().rglob("*")
        if file_type(path) in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm", ".avi", ".mp4", ".mov")
    )
    if not paths:
        raise SystemExit(f"There is no picture or video in {args.folder}")
    chosen, end = np.random.default_rng(0).integers(len(paths), size=args.names), time.monotonic() + args.seconds

    def in_time(seed: int, k: int) -> tuple | None:
        return trial(paths[k], seed, args.colour) if time.monotonic() < end else None

    with ThreadPoolExecutor(6) as pool:
        done = [result for result in pool.map(in_time, range(args.names), chosen) if result]
    table = np.array([row for _, row in done if row])
    print(f"{len(table)} names on {len(paths)} files\n\n{'':36}{'names':>7}{'missed':>8}{'in %':>7}")

    def line(title: str, pick: np.ndarray) -> None:
        if pick.any():
            missed = table[pick, 2] < FOUND
            print(f"{title:36}{pick.sum():7}{missed.sum():8}{100 * missed.mean():7.1f}")

    line("all", np.ones(len(table), bool))
    for low, high in ((-255, 40), (40, 80), (80, 140), (140, 256)):
        title = (
            f"less than {high} grey levels brighter" if low < 0 else f"{low} to {min(high, 255)} grey levels brighter"
        )
        line(title, (table[:, 1] >= low) & (table[:, 1] < high))
    for size in SIZES:
        line(f"letters of {size} pixels", table[:, 0] == size)
    whole = table[table[:, 2] >= FOUND, 2] >= 0.99
    print(f"\nOf the names that were found, {100 * whole.mean():.0f} % become black with all their letters.")
    print(f"Files without a name in which something was marked: {sum(marked for marked, _ in done)} of {len(done)}.")


if __name__ == "__main__":
    main()
