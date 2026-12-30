"""Names have to be found on the empty screen, over tissue and in videos, and plain tissue must not look like text."""

import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from ultrasound_deidentification import processor, text_search
from ultrasound_deidentification.text_search import (
    NETWORKS,
    _joined,
    beside,
    networks,
    places,
    text_boxes,
    text_in_frames,
)

SIZE = 480, 640


def tissue(seed: int, level: float = 60, frames: int = 1) -> np.ndarray:
    """Speckle that is new in every frame, uint8 (T, H, W)."""
    rng = np.random.default_rng(seed)
    made = []
    for _ in range(frames):
        grain = cv2.GaussianBlur(rng.rayleigh(1.0, SIZE).astype(np.float32), (0, 0), 1.2)
        made.append(np.clip(grain / grain.mean() * level, 0, 255).astype(np.uint8))
    return np.stack(made)


def write(frames: np.ndarray, text: str, at: tuple[int, int], level: int, scale: float = 0.6) -> np.ndarray:
    """Write into the frames in place, and return the letters (H, W) bool."""
    layer = np.zeros(SIZE, np.uint8)
    cv2.putText(layer, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, 255, 1, cv2.LINE_AA)
    share = layer[None] / 255
    frames[:] = frames * (1 - share) + level * share
    return layer > 100


def covered(letters: np.ndarray, boxes: list) -> float:
    inside = np.zeros(SIZE, bool)
    for x0, y0, x1, y1 in boxes:
        inside[y0:y1, x0:x1] = True
    return inside[letters].mean()


def black_after(frames: np.ndarray) -> np.ndarray:
    """What the search marks in all frames together, (H, W) bool. This becomes black, and not the boxes."""
    text_in_frames(frames, marked=(marked := np.zeros(frames.shape[1:3], bool)))
    return marked


@pytest.mark.parametrize("ground", ["empty screen", "dark bar", "light bar", "tissue"])
@pytest.mark.parametrize("scale", [0.4, 0.6, 1.0])
def test_a_name_in_a_still_is_found_with_all_its_letters(ground, scale):
    level, ink = {"empty screen": (0, 25), "dark bar": (90, 115), "light bar": (215, 180), "tissue": (60, 190)}[ground]
    frames = tissue(1, level) if ground == "tissue" else np.full((1, *SIZE), level, np.uint8)
    letters = write(frames, "Mustermann Erika", (90, 200), ink, scale)
    assert covered(letters, text_in_frames(frames)[0]) > 0.99
    assert covered(letters, text_in_frames(np.repeat(frames[..., None], 3, axis=3))[0]) > 0.99  # the same in color
    assert black_after(frames)[letters].mean() > 0.99


COLOURS = {
    "yellow": (60, (255, 230, 0)),
    "green": (60, (0, 220, 0)),
    "cyan": (60, (0, 220, 220)),
    "red": (60, (230, 0, 0)),
    "blue": (60, (40, 40, 255)),
    "as bright as the tissue": (110, (60, 150, 60)),
}


@pytest.mark.parametrize("ground, colour", COLOURS.values(), ids=COLOURS)
def test_a_coloured_name_over_tissue(ground, colour):
    frames = np.repeat(tissue(1, ground)[..., None], 3, axis=3)
    for channel, level in enumerate(colour):
        letters = write(frames[..., channel], "Mustermann Erika", (90, 200), level)
    assert covered(letters, text_in_frames(frames)[0]) > 0.99


def test_a_name_that_stands_still_over_moving_tissue():
    frames = tissue(6, 90, frames=12)
    letters = write(frames, "Smithson 14.07.1958", (150, 300), 120, 0.4)
    assert all(covered(letters, boxes) > 0.95 for boxes in text_in_frames(frames))
    assert black_after(frames)[letters].mean() > 0.95


def test_a_name_that_moves_with_the_picture():
    frames = tissue(6, 90, frames=12)
    letters = [
        write(frames[k : k + 1], "Mustermann Erika", (60 + 14 * k, 120 + 9 * k), 200) for k in range(len(frames))
    ]
    black = black_after(frames)
    assert all(black[each].mean() > 0.95 for each in letters)


def test_a_name_that_shows_over_tissue_for_two_frames():
    frames = tissue(6, 90, frames=12)
    letters = write(frames[5:7], "Mustermann Erika", (90, 200), 220)
    assert covered(letters, text_in_frames(frames)[5]) > 0.95


@pytest.mark.parametrize("shown_in, n", [(0, 11), (7, 11), (10, 11), (24, 41), (40, 41)])
def test_a_dim_name_that_shows_for_one_frame(shown_in, n):
    """In whichever group of frames that the network gets together, also the last one, which is not full."""
    frames = np.zeros((n, *SIZE), np.uint8)
    letters = write(frames[shown_in : shown_in + 1], "Mustermann Erika", (90, 200), 30)
    assert covered(letters, text_in_frames(frames)[shown_in]) > 0.99
    assert black_after(frames)[letters].mean() > 0.99


@pytest.mark.parametrize("ground, ink", [(0, 3), (1, 5), (6, 10)])
def test_a_name_that_only_a_brighter_copy_would_show(ground, ink):
    frames = np.full((3, *SIZE), ground, np.uint8)
    frames[:, 300:] = tissue(2, 90, 3)[:, 300:]
    letters = write(frames, "Mustermann 14.07.1958", (90, 120), ink)
    assert all(covered(letters, boxes) > 0.95 for boxes in text_in_frames(frames))
    assert covered(letters, text_boxes(np.repeat(frames[0, ..., None], 3, axis=2))) > 0.95


def test_the_network_sees_how_much_each_pixel_changes(monkeypatch):
    """The fourth plane: the largest minus the smallest value within eight frames, in the color that changes most."""
    frames = np.full((9, 256, 1024, 3), 50, np.uint8)
    frames[3, 100:120, 200:260, 1] = 170  # changes once by 120, and in another color by less
    frames[5, 100:120, 200:260, 0] = 80
    seen = []

    def answer(blob: np.ndarray) -> np.ndarray:
        seen.append(blob[0].copy())
        return np.zeros((1, 1, blob.shape[2] // text_search.CELL, blob.shape[3] // text_search.CELL), np.float32)[0, 0]

    monkeypatch.setattr(text_search, "_answer", answer)
    monkeypatch.setattr(text_search, "NETWORKS", 1)
    monkeypatch.setattr(text_search, "WITH_CARD", 1)
    text_in_frames(frames)
    expected = np.zeros((256, 1024), np.float32)
    expected[100:120, 200:260] = 120
    *of_the_first_eight, of_the_last = seen
    assert len(of_the_first_eight) == 4 and all(np.array_equal(each[3], expected) for each in of_the_first_eight)
    assert not of_the_last[3].any()  # a frame alone, as every single picture, changes nowhere
    seen.clear()
    text_boxes(frames[3])
    assert not seen[0][3].any()  # also where the memory of the last picture is used again


def test_a_frozen_part_of_a_video_is_searched_once(monkeypatch):
    still = np.repeat(tissue(3), 8, axis=0)
    write(still, "Mustermann Erika", (90, 200), 220)
    asked, search = [], text_search.text_boxes
    monkeypatch.setattr(text_search, "text_boxes", lambda *given: asked.append(given) or search(*given))
    frozen, marked = text_in_frames(still), black_after(still)
    assert len(asked) == 2  # once for each of the two calls
    alone = text_in_frames(still[:1])
    assert frozen == alone * 8 and alone[0]
    assert np.array_equal(marked, black_after(still[:1]))
    asked.clear()
    still[4, 10, 10] ^= 1  # hardly frozen any more
    text_in_frames(still)
    assert len(asked) == 4


def test_the_change_is_enlarged_with_the_picture():
    change = np.zeros((100, 200), np.uint8)
    change[50:, :] = 200
    seen = text_search._as_seen(np.zeros((400, 800), np.uint8), change)
    assert seen.shape == (1, 4, 400, 800) and not seen[0, 3, :190].any() and (seen[0, 3, 210:] == 200).all()


def test_dark_blocks_that_jpeg_leaves_around_tissue_are_no_text():
    rng = np.random.default_rng(0)
    frame = np.zeros(SIZE, np.uint8)
    frame[300:] = tissue(2, 90)[0, 300:]
    for x, y in ((60, 150), (150, 170), (240, 190), (330, 150), (420, 170), (510, 190)):
        frame[y : y + 8, x : x + 8] = rng.integers(0, 4, (8, 8))
    assert text_boxes(frame) == []


@pytest.mark.parametrize("turns", [1, 2, 3])
def test_turned_text(turns):
    frames = tissue(1)
    letters = write(frames, "Mustermann", (90, 200), 200)
    turned = np.ascontiguousarray(np.rot90(frames, turns, axes=(1, 2)))
    boxes = text_in_frames(turned)[0]
    assert len(boxes) == 1
    x0, y0, x1, y1 = boxes[0]
    outside = np.rot90(letters, turns).copy()
    outside[y0:y1, x0:x1] = False
    assert outside.sum() < 0.01 * letters.sum()


@pytest.mark.parametrize("mark", ["cross", "dots", "ruler", "black box", "curve"])
def test_what_scanners_draw_is_not_taken_for_text(mark):
    frame = tissue(4, 60)[0]
    if mark == "cross":
        cv2.drawMarker(frame, (200, 200), 255, cv2.MARKER_CROSS, 13, 1)
    elif mark == "dots":
        for k in range(40):
            cv2.circle(frame, (100 + 9 * k, 200 + 3 * k), 1, 255, -1)
    elif mark == "ruler":
        for k in range(24):
            cv2.line(frame, (620, 20 * k), (630 if k % 5 else 638, 20 * k), 255, 1)
    elif mark == "black box":  # where text was, in a de-identified file
        frame[200:226, 100:340] = 0
    else:
        x = np.arange(SIZE[1])
        cv2.polylines(frame, [np.stack([x, 440 - 60 * (x % 110 < 5)], 1).astype(np.int32)], False, 230, 1)
    assert text_boxes(frame) == []


def test_the_networks_are_shared_and_end_with_the_search():
    def running() -> int:
        return sum(thread.name.startswith("text") for thread in threading.enumerate())

    with ThreadPoolExecutor(6) as people:  # each with a folder of their own
        found = list(people.map(text_in_frames, [tissue(seed, 60) for seed in range(6)]))
    assert found == [[[]]] * 6 and running() == 0
    with networks:
        for _ in range(4):
            text_in_frames(tissue(1, 60, frames=30))
            assert 0 < running() <= NETWORKS
    assert running() == 0


def test_large_pictures_are_searched_one_at_a_time_and_leave_no_memory_behind(monkeypatch):
    """For a photo of 12 million pixels, a network takes 1.5 GB and kept them. Three threads with one each took the
    memory of a small computer."""
    monkeypatch.setattr(processor, "_is_off", True)
    photo, screen = np.zeros((1200, 2200), np.uint8), np.zeros((300, 400), np.uint8)
    assert text_boxes(photo) == [] and not hasattr(text_search._own, "network")
    assert text_boxes(screen) == [] and hasattr(text_search._own, "network")

    together, most, counting = threading.Barrier(3), [0], threading.Lock()

    class Network:
        def setInput(self, blob: np.ndarray) -> None:  # noqa: N802 - the name that OpenCV gave it
            self.cells = blob.shape[2] // text_search.CELL, blob.shape[3] // text_search.CELL

        def forward(self) -> np.ndarray:
            if self.cells[0] * self.cells[1] * text_search.CELL**2 <= text_search.LARGE:
                together.wait(60)  # goes on only if three small pictures are searched at the same time
            with counting:
                active.append(self)
                most[0] = max(most[0], len(active))
            time.sleep(0.02)
            active.remove(self)
            return np.zeros((1, 1, *self.cells), np.float32)

    def network() -> Network:
        text_search._own.network = Network()
        return text_search._own.network

    monkeypatch.setattr(text_search, "_network", network)
    for picture, at_once in ((photo, 1), (screen, 3)):
        active, most[0] = [], 0
        with ThreadPoolExecutor(3) as threads:
            assert list(threads.map(text_boxes, [picture] * 3)) == [[]] * 3
        assert most[0] == at_once


def test_a_large_picture_that_fails_leaves_no_memory_behind(monkeypatch):
    """After the memory ran out in the middle of a photo, the thread kept what its network had taken until then: 430 MB
    more, for every file that followed."""

    monkeypatch.setattr(processor, "_is_off", True)

    def fails(seen: np.ndarray) -> np.ndarray:
        text_search._network()
        raise cv2.error("Insufficient memory")

    assert text_boxes(np.zeros((300, 400), np.uint8)) == [] and hasattr(text_search._own, "network")
    monkeypatch.setattr(text_search, "_answer", fails)
    with pytest.raises(cv2.error):
        text_boxes(np.zeros((1200, 2200), np.uint8))
    assert not hasattr(text_search._own, "network") and text_search._large.acquire(blocking=False)
    text_search._large.release()


def test_what_is_due_first_goes_first(monkeypatch):
    monkeypatch.setattr("ultrasound_deidentification.text_search.NETWORKS", 1)
    done, has_begun, go_on = [], threading.Event(), threading.Event()

    def work(part: str) -> None:
        has_begun.set()
        assert go_on.wait(60)
        done.append(part)

    due = {"5": 5, "1": 1, "3": 3}
    with networks, ThreadPoolExecutor(3) as files:
        asked = [files.submit(networks.map, lambda: (due["5"],), work, ["5a", "5b", "5c"])]
        assert has_begun.wait(60)
        asked.append(files.submit(networks.map, lambda: (due["1"],), work, ["1a", "1b"]))
        asked.append(files.submit(networks.do, lambda: (due["3"],), lambda: work("3")))
        while len(networks._waiting) < 5:
            time.sleep(0.01)
        due["1"] = 9  # somebody has gone on meanwhile, and needs this less than before
        go_on.set()
        for each in asked:
            each.result(60)
    assert done == ["5a", "3", "5b", "5c", "1a", "1b"]


def test_a_failure_drops_what_still_waits_and_a_new_user_can_begin():
    """The last user closed the threads while it held the lock that they need for their next part: the program hung."""
    code = """
import time
from ultrasound_deidentification import text_search
from ultrasound_deidentification.text_search import Stopped, networks

text_search.NETWORKS = text_search.WITH_CARD = 1
done = []

def work(part):
    done.append(part)
    time.sleep(0.05)
    raise Stopped

for again in range(2):
    try:
        with networks:
            networks.map(lambda: (), work, list(range(50)))
    except Stopped:
        pass
    assert not networks._waiting and len(done) < 10
with networks:
    assert networks.map(lambda: (), str, [1, 2, 3]) == ["1", "2", "3"]
"""
    # In a program of its own, which can be ended if it hangs
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


@pytest.mark.parametrize("size", [12, 32, 40])
def test_small_and_large_letters_in_a_small_picture(size):
    ground = Image.fromarray(tissue(6)[0, :310, :310])
    layer = Image.new("L", ground.size)
    font = ImageFont.load_default(size)
    ImageDraw.Draw(layer).text((155, 155), "14.07.1958", 255, font, anchor="mm")
    layer = layer.rotate(30, Image.Resampling.BICUBIC)
    picture = np.array(Image.composite(Image.new("L", ground.size, 235), ground, layer))
    assert black_after(picture[None])[np.array(layer) > 100].mean() > 0.95


def test_tissue_is_not_taken_for_text():
    assert not any(text_boxes(tissue(seed, level)[0]) for seed, level in ((3, 30), (4, 60), (5, 110)))
    assert not any(text_in_frames(tissue(6, 60, frames=9)))


def search_with(scores: np.ndarray, monkeypatch) -> tuple[list, np.ndarray]:
    """What is found in a bright picture if the network gives these scores, (192, 256) for cells of 2.5 x 2.5 pixels."""
    monkeypatch.setattr(text_search, "_score", lambda *_: scores)
    marked = np.zeros(SIZE, bool)
    return text_boxes(np.full(SIZE, 200, np.uint8), marked), marked


def in_pixels(cells: np.ndarray) -> np.ndarray:
    return cv2.resize(cells.astype(np.uint8), SIZE[::-1], interpolation=cv2.INTER_NEAREST) > 0


def test_marks_around_the_scan_leave_the_scan_visible(monkeypatch):
    scores = np.zeros((192, 256), np.float32)
    scores[10:180, 10:240] = 0.9
    scores[20:170, 20:230] = 0
    boxes, marked = search_with(scores, monkeypatch)
    assert len(boxes) == 1 and marked[in_pixels(scores > 0)].all() and not marked[65:410, 65:560].any()


def test_a_certain_line_counts_also_in_an_area_that_is_uncertain(monkeypatch):
    scores = np.zeros((192, 256), np.float32)
    scores[60:140, 40:220] = 0.5  # alone, this is no text: speckle can look like that
    assert not search_with(scores, monkeypatch)[0]
    line = np.zeros(scores.shape, bool)
    line[100:106, 80:160] = True
    scores[line] = 0.99
    assert search_with(scores, monkeypatch)[1][in_pixels(line)].all()


def test_the_faint_end_of_a_line_belongs_to_it(monkeypatch):
    scores = np.zeros((192, 256), np.float32)
    scores[50:56, 40:80], scores[50:56, 80:110] = 0.9, 0.1
    scores[100:106, 40:110] = 0.1  # faint marks alone are no text
    boxes, marked = search_with(scores, monkeypatch)
    assert len(boxes) == 1 and marked[in_pixels(scores > 0)][: 15 * 175].all() and not marked[240:].any()


def test_lines_that_faint_marks_connect_are_separate_places(monkeypatch):
    """A click on one of them must not keep the other one."""
    scores = np.zeros((192, 256), np.float32)
    scores[50:70, 70:76] = 0.1
    scores[50:56, 40:110] = scores[64:70, 40:110] = 0.9
    boxes, marked = search_with(scores, monkeypatch)
    upper, lower = sorted(boxes, key=lambda box: box[1])
    assert marked[in_pixels(scores > 0)].all()  # nothing between them is forgotten
    assert upper[1] < 125 and 140 < upper[3] <= 160 and 140 <= lower[1] < 160 and 175 < lower[3]


def test_lines_that_touch_are_separate_places(monkeypatch):
    """Lines are often set so close that a letter that reaches down touches the next one."""
    scores = np.zeros((192, 256), np.float32)
    scores[50:55, 40:110] = scores[57:62, 40:100] = 0.98
    scores[55:57, 40:100] = 0.7
    boxes, marked = search_with(scores, monkeypatch)
    upper, lower = sorted(boxes, key=lambda box: box[1])
    assert marked[in_pixels(scores > 0)].all() and upper[3] < 150 and lower[1] > 130
    assert len(_joined(boxes + boxes)) == 2  # the same lines in the next picture


def test_every_mark_becomes_black_whatever_its_shape_and_hardly_more(monkeypatch):
    rng = np.random.default_rng(3)
    for _ in range(40):
        cells, wide = np.zeros((192, 256), np.uint8), int(rng.integers(1, 12))
        points = (rng.random((rng.integers(3, 9), 2)) * (256, 192)).astype(np.int32)
        cv2.polylines(cells, [points], bool(rng.integers(2)), 1, wide)
        boxes, marked = search_with(cells * np.float32(0.9), monkeypatch)
        inside, close = np.zeros(SIZE, bool), cv2.dilate(in_pixels(cells).astype(np.uint8), np.ones((31, 31))) > 0
        for x0, y0, x1, y1 in boxes:
            inside[y0:y1, x0:x1] = True
        assert marked[in_pixels(cells)].all() and not marked[~inside].any() and not marked[~close].any()


@pytest.mark.parametrize("is_upright", (False, True))
def test_letters_that_the_network_misses_inside_a_line_become_black(is_upright, monkeypatch):
    """It once left "Maxi" in the middle of a long name. What lies between two lines of text stays."""
    scores = np.zeros((256, 256), np.float32)
    scores[100:105, 60:90] = scores[100:105, 105:140] = scores[115:120, 60:140] = 0.98
    monkeypatch.setattr(text_search, "_score", lambda *_: scores.T if is_upright else scores)
    marked = np.zeros((640, 640), bool)
    text_boxes(np.full(marked.shape, 200, np.uint8), marked)
    marked = marked.T if is_upright else marked
    assert marked[251:261, 160:340].all() and not marked[272:278].any()


@pytest.mark.parametrize("turns", range(4))
def test_a_gap_next_to_the_border_of_the_picture_becomes_black(turns, monkeypatch):
    """A name often begins at the border. Here, the network missed the second letter."""
    scores, line = np.zeros((2, 256, 256), np.float32)
    line[100:103, :60] = 0.98
    scores[:] = line
    scores[100:103, 4:11] = 0
    monkeypatch.setattr(text_search, "_score", lambda *_: np.rot90(scores, turns))
    marked = np.zeros((1024, 1024), bool)
    text_boxes(np.full(marked.shape, 200, np.uint8), marked)
    assert marked[cv2.resize(np.rot90(line, turns), marked.shape) > 0.9].all()


@pytest.mark.parametrize("shape", ((1, 1), (6, 8), (900, 1), (40, 5000)))
def test_every_box_has_pixels_whatever_the_size_of_the_picture(shape, monkeypatch):
    """In a tiny picture, a mark can be smaller than a pixel. A box without any made the whole file fail."""
    rng = np.random.default_rng(0)
    monkeypatch.setattr(text_search, "_score", lambda _, w, h, change: rng.random((h // 4, w // 4), np.float32) ** 0.2)
    marked = np.zeros(shape, bool)
    for x0, y0, x1, y1 in text_boxes(np.full(shape, 200, np.uint8), marked):
        assert marked[y0:y1, x0:x1].any()


@pytest.mark.parametrize("width, height", ((1600, 1200), (2000, 1500), (4000, 3000)))
def test_a_name_in_letters_of_a_tenth_of_the_height_is_found(width, height):
    """The network itself finds letters of up to about 120 pixels."""
    photo = Image.new("L", (width, height), 90)
    font = ImageFont.load_default(height // 10)
    ImageDraw.Draw(photo).text((width // 6, height // 3), "SMITH", 235, font)
    photo = np.array(photo)
    marked = np.zeros(photo.shape, bool)
    text_boxes(photo, marked)
    assert marked[photo > 200].mean() > 0.99


@pytest.mark.parametrize("quality", (60, 90))
def test_no_trace_of_a_name_stays_beside_it_on_a_black_screen(quality):
    """JPEG leaves them around letters. Someone could compare them with those of other names."""
    screen = Image.new("L", SIZE[::-1])
    font = ImageFont.load_default(14)
    for row in range(8):
        ImageDraw.Draw(screen).text((101 + row, 51 + 53 * row), "SMITH, JOHN", 230, font)
    screen = cv2.imdecode(cv2.imencode(".jpg", np.array(screen), [cv2.IMWRITE_JPEG_QUALITY, quality])[1], 0)
    marked = np.zeros(SIZE, bool)
    boxes = text_boxes(screen, marked)
    assert len(boxes) >= 8 and not screen[~marked].any()  # traces may get a box of their own


@pytest.mark.parametrize("rows, edge", [(3, 3), (20, 10)])
def test_the_edge_grows_with_the_height_of_the_line(monkeypatch, rows, edge):
    """18 % of the height and 2 pixels, because large letters end farther outside of what the network marks."""
    scores = np.zeros((192, 256), np.float32)
    scores[60 : 60 + rows, 40:120] = 0.9
    _, marked = search_with(scores, monkeypatch)
    assert 150 - np.flatnonzero(marked.any(axis=1))[0] == edge


@pytest.mark.parametrize(
    "width, first, black",
    [(24, 16, 4), (24, 13, 7), (24, 11, 13), (24, 0, 24), (60, 50, 10), (6, 4, 2), (6, 0, 6)],
    ids=["beside", "reaches in", "inside", "whole image", "line", "thin, beside", "thin, whole image"],
)
def test_only_a_lone_letter_beside_the_scan_loses_half_of_its_edge(width, first, black):
    marked, area = np.ones((24, width), bool), np.zeros((24, width), bool)
    area[:, first:] = True
    left = beside(marked, area)
    assert left[:, :first].all() and left[12, first:].sum() == black and not (left & ~marked).any()


def test_a_slanted_name_does_not_take_its_whole_box():
    layer = Image.new("L", SIZE[::-1])
    font = ImageFont.load_default(26)
    ImageDraw.Draw(layer).text((320, 240), "Testcase, Anna", 255, font, anchor="mm")
    layer = np.array(layer.rotate(30, Image.Resampling.BICUBIC)) / 255
    marked = np.zeros(SIZE, bool)
    boxes = text_boxes((tissue(7, 40)[0] * (1 - layer) + 230 * layer).astype(np.uint8), marked)
    assert covered(layer > 0.4, boxes) > 0.99 and marked[layer > 0.4].mean() > 0.99
    assert marked.sum() < 0.6 * sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in boxes)


def test_one_line_of_text_is_one_place():
    frames = tissue(7, 40, frames=20)
    write(frames, "Mustermann Erika", (90, 200), 230)
    write(frames[4:], "Schmidt", (400, 420), 230)
    found = places(text_in_frames(frames))
    assert len(found) == 2
    assert sorted(len(numbers) for numbers in found.values())[1] == 20
    assert all(numbers == sorted(set(numbers)) for numbers in found.values())


@pytest.mark.parametrize("shape", [(40, 60), (31, 900), (900, 31), (480, 640, 3)])
def test_pictures_of_any_size(shape):
    assert text_in_frames(np.zeros((1, *shape), np.uint8)) == [[]]
    assert text_in_frames(np.zeros((9, *shape), np.uint8)) == [[]] * 9


def test_a_huge_picture_gets_the_same_scores_in_tiles(monkeypatch):
    rng = np.random.default_rng(0)
    picture = cv2.resize(rng.integers(0, 120, (50, 60), np.uint8), (1900, 1650), interpolation=cv2.INTER_CUBIC)
    for x, y in ((40, 100), (380, 600), (900, 610), (1400, 1180), (1500, 1640)):
        cv2.putText(picture, "Mustermann Erika", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1, 230, 2)
    whole = text_search._score(picture, 1920, 1664)
    sizes, answer = [], text_search._answer
    monkeypatch.setattr(text_search, "_answer", lambda seen: sizes.append(seen.shape[2:]) or answer(seen))
    monkeypatch.setattr(text_search, "TILE", 1280)
    tiles = text_search._score(picture, 1920, 1664)
    assert len(sizes) == 20 and max(map(max, sizes)) <= 1280
    assert (whole > text_search.CERTAIN).sum() > 500 and np.abs(tiles - whole).max() < 1e-4
