"""A file on the screen: its first frames are shown early, but never other ones than those of the whole file."""

import io
import threading
from itertools import islice

import numpy as np
import pydicom
import pytest
from PIL import Image
from pydicom.encaps import encapsulate, generate_frames
from pydicom.uid import JPEG2000Lossless, JPEGBaseline8Bit

import synthetic
from ultrasound_deidentification import decoder, files, originals
from ultrasound_deidentification import reel as reels
from ultrasound_deidentification.app.clean import CleanPage
from ultrasound_deidentification.deidentify import APPROVED, load_files
from ultrasound_deidentification.files import DataError, read_dicom
from ultrasound_deidentification.reel import Reel

REALLY = files._dicom_frames


def scan(path, frames):
    path.parent.mkdir(exist_ok=True)
    synthetic.write_dicom(path, frames, "A", "1", "19500201", "F")
    return path


@pytest.fixture
def item(tmp_path):
    scan(tmp_path / "scans/a.dcm", synthetic.heart(24).frames)
    return load_files(tmp_path / "scans").items[0]


def test_the_first_frame_does_not_wait_for_the_last(item, monkeypatch):
    go_on, really = threading.Event(), files._dicom_frames

    def slowly(*asked):
        for number, frame in enumerate(really(*asked)):
            assert number < 2 or go_on.wait(60)
            yield frame

    monkeypatch.setattr(files, "_dicom_frames", slowly)
    reel = Reel(item)
    first = reel.frame(0).copy()
    assert not reel._is_whole
    go_on.set()
    frames = reel.frames()
    assert len(frames) == 24 and np.array_equal(first, frames[0]) and np.array_equal(reel.frame(23), frames[23])
    assert np.array_equal(frames, read_dicom(item.source, colour=True).frames)


def test_whoever_waits_is_told_that_another_file_was_opened(item, monkeypatch):
    go_on, really, ended = threading.Event(), files._dicom_frames, threading.Event()

    def slowly(*asked):
        try:
            for frame in really(*asked):
                yield frame
                assert go_on.wait(60)
        finally:
            ended.set()

    monkeypatch.setattr(files, "_dicom_frames", slowly)
    reel, said = Reel(item), []

    def ask():
        with pytest.raises(DataError) as error:
            reel.frame(20)
        said.append(str(error.value))

    waiting = threading.Thread(target=ask)
    waiting.start()
    reel.close()
    waiting.join(60)
    go_on.set()
    assert "another file was opened" in said[0] and ended.wait(60)  # and nothing more is decoded


def test_the_page_may_approve_only_once_there_is_something_to_see(item, monkeypatch):
    go_on, really, answers = threading.Event(), files._dicom_frames, []

    def slowly(*asked):
        assert go_on.wait(60)
        yield from really(*asked)

    monkeypatch.setattr(files, "_dicom_frames", slowly)
    page = CleanPage(load_files_again(item, monkeypatch))
    asking = threading.Thread(target=lambda: answers.append(page.open(0)))
    asking.start()
    asking.join(0.5)
    assert not answers  # with the answer, the page allows the approval
    go_on.set()
    asking.join(60)
    assert answers[0]["frames"] == 24


@pytest.mark.parametrize("good", [0, 5])
def test_a_file_that_cannot_be_seen_as_a_whole_is_not_approved(good, item, monkeypatch):
    page, really = CleanPage(load_files_again(item, monkeypatch)), files._dicom_frames

    def breaks_off(*asked):
        yield from islice(really(*asked), good)
        raise MemoryError

    monkeypatch.setattr(files, "_dicom_frames", breaks_off)
    with pytest.raises(DataError, match="cannot be displayed"):
        page.open(0)
        page.frame(0, 20)
    seen = {"corners": page.facts(0)["corners"], "stays": []}
    with pytest.raises(DataError, match="could not be displayed"):
        page.approve(0, **seen)
    monkeypatch.setattr(files, "_dicom_frames", really)  # there is memory again
    page.open(0)
    page.frame(0, 20)
    assert page.approve(0, **seen)["status"] == APPROVED


def test_a_failure_is_still_known_after_another_file_was_opened(tmp_path, monkeypatch):
    for name in "ab":
        scan(tmp_path / f"scans/{name}.dcm", synthetic.heart(24).frames)
    page, really = CleanPage(load_files(tmp_path / "scans")), files._dicom_frames

    def breaks_off(path, *asked):
        yield from islice(really(path, *asked), 5 if path.name == "a.dcm" else None)
        if path.name == "a.dcm":
            raise MemoryError

    monkeypatch.setattr(files, "_dicom_frames", breaks_off)
    with pytest.raises(DataError, match="cannot be displayed"):
        page.open(0)
        page.frame(0, 20)
    page.frame(1, 0)
    with pytest.raises(DataError, match="could not be displayed"):
        page.approve(0, page.facts(0)["corners"], [])


def test_a_file_that_is_gone_is_not_approved(item):
    page = CleanPage(load_files(item.source.parent))
    item.source.rename(item.source.with_name("away"))
    with pytest.raises(DataError, match="no longer exists"):
        page.open(0)
    with pytest.raises(DataError, match="could not be displayed"):
        page.approve(0, page.facts(0)["corners"], [])
    item.source.with_name("away").rename(item.source)
    page.open(0)
    assert page.approve(0, page.facts(0)["corners"], [])["status"] == APPROVED


def test_nothing_more_is_opened_after_the_end(item, monkeypatch):
    page, go_on, really, ended = CleanPage(load_files_again(item, monkeypatch)), threading.Event(), REALLY, []

    def slowly(*asked):
        try:
            for frame in really(*asked):
                yield frame
                assert go_on.wait(60)
        finally:
            ended.append(1)

    monkeypatch.setattr(files, "_dicom_frames", slowly)
    page.open(0)
    waiting = threading.Thread(target=lambda: pytest.raises(DataError, page.frame, 0, 20))
    waiting.start()
    waiting.join(0.2)
    reel = page.session._shown[1]
    page.close()
    go_on.set()
    waiting.join(60)
    assert not waiting.is_alive() and reel._is_closed and page.session._shown is None  # nor opened again
    assert len(ended) <= 1


def test_a_late_request_for_the_file_before_does_no_harm(tmp_path, monkeypatch):
    for name in "ab":
        scan(tmp_path / f"scans/{name}.dcm", synthetic.heart(24).frames)
    page, go_on, really, answers = CleanPage(load_files(tmp_path / "scans")), threading.Event(), files._dicom_frames, []

    def slowly(path, *asked):
        assert path.name == "a.dcm" or go_on.wait(60)
        yield from really(path, *asked)

    monkeypatch.setattr(files, "_dicom_frames", slowly)
    asking = [
        threading.Thread(target=lambda: answers.append(page.open(1)["frames"])),
        threading.Thread(target=lambda: answers.append(page.frame(0, 0).kind)),
    ]
    asking[0].start()
    while not page.session._shown or page.session._shown[0] != 1:
        asking[0].join(0.01)
    asking[1].start()
    asking[1].join(0.5)
    go_on.set()
    for each in asking:
        each.join(60)
    assert sorted(map(str, answers)) == ["24", "image/png"]


def test_a_changed_file_is_refused_also_if_it_looks_unchanged(item, monkeypatch):
    content = bytearray(item.source.read_bytes())
    content[-1] ^= 1
    item.source.write_bytes(content)
    with pytest.raises(DataError, match="changed after loading"):
        Reel(item)
    monkeypatch.setattr(reels, "stamp", lambda path: item._stamp)  # as on a drive that keeps no exact times
    with pytest.raises(DataError, match="changed after loading"):
        Reel(item).frames()


def test_a_file_that_was_only_touched_is_shown(item):
    item.source.touch()
    assert originals.stamp(item.source) != item._stamp and len(Reel(item).frames()) == 24


def test_frames_wait_while_their_brightness_is_open(tmp_path):
    # Dark at first: how a gray picture is shown then depends on the brightest value of all frames
    frames = np.zeros((6, 40, 60), np.uint8)
    frames[:, 5:9, 5:9], frames[4:, 20:30, 20:30] = 9, 200
    seen = []
    whole = read_dicom(scan(tmp_path / "a.dcm", frames), colour=True, came=lambda ready: seen.append(ready.copy()))
    assert [len(each) for each in seen] == [0, 0, 0, 0, 5, 6]
    assert all(np.array_equal(each, whole.frames[: len(each)]) for each in seen if len(each))


def load_files_again(item, monkeypatch):
    """A session with this file, for which nothing is open any more."""
    with monkeypatch.context() as as_usual:
        as_usual.setattr(files, "_dicom_frames", REALLY)
        return load_files(item.source.parent)


def packed(path, frames, syntax, colours, **how):
    pictures = []
    for frame in frames:
        file = io.BytesIO()
        Image.fromarray(frame).save(file, "JPEG" if syntax == JPEGBaseline8Bit else "JPEG2000", **how)
        pictures.append(file.getvalue())
    ds = pydicom.dcmread(scan(path, frames[..., 0]))
    ds.SamplesPerPixel, ds.PlanarConfiguration = 3, 0
    ds.file_meta.TransferSyntaxUID, ds.PhotometricInterpretation = syntax, colours
    ds.PixelData = encapsulate(pictures)
    ds["PixelData"].VR, ds["PixelData"].is_undefined_length = "OB", True
    ds.save_as(path)
    return path


def colourful(n):
    frames = np.random.default_rng(0).integers(0, 60, (n, 48, 64, 3), np.uint8)
    frames[:, 10:30, 10:30, 0] += 150
    for t in range(n):
        frames[t, :8, t : t + 8] = 200  # no two are alike
    return frames


def test_several_programs_give_the_same_frames_in_the_same_order(tmp_path, monkeypatch):
    frames = colourful(21)
    path = packed(tmp_path / "a.dcm", frames, JPEG2000Lossless, "RGB", no_jp2=True, mct=0)
    asked, really = [], decoder.decoded_apart
    monkeypatch.setattr(decoder, "decoded_apart", lambda *order: asked.append(order) or really(*order))
    monkeypatch.setattr(files, "PROGRAMS", 3)
    assert np.array_equal(read_dicom(path, colour=True).frames, frames) and len(asked) == 3


def test_a_program_that_breaks_off_is_replaced(tmp_path, monkeypatch):
    frames, really = colourful(12), decoder.decoded_apart
    path = packed(tmp_path / "a.dcm", frames, JPEG2000Lossless, "RGB", no_jp2=True, mct=0)

    def breaks_off(path, first, last, raw=False, step=1):
        for number, frame in enumerate(really(path, first, last, raw, step)):
            if step > 1 and first == 1 and number == 2:
                raise ValueError("the program broke off")
            yield frame

    monkeypatch.setattr(decoder, "decoded_apart", breaks_off)
    assert np.array_equal(np.stack(list(decoder.decoded_together(path, 0, 12, False, 4))), frames)


def test_jpeg_colours_are_opened_fast_only_if_all_marks_agree(tmp_path, monkeypatch):
    frames, asked, really = colourful(3), [], files.decoded_together
    monkeypatch.setattr(files, "decoded_together", lambda *order: asked.append(order) or really(*order))
    as_rgb = packed(tmp_path / "a.dcm", frames, JPEGBaseline8Bit, "RGB", quality=95, keep_rgb=True, subsampling=0)
    assert np.abs(read_dicom(as_rgb, colour=True).frames.astype(int) - frames).max() < 40 and not asked
    # Pillow would take this one for YBR because of its JFIF part, although its marks say RGB
    ds = pydicom.dcmread(as_rgb)
    jfif = b"\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    ds.PixelData = encapsulate([d[:2] + jfif + d[2:] for d in generate_frames(ds.PixelData, number_of_frames=3)])
    ds.save_as(tmp_path / "c.dcm")
    read_dicom(tmp_path / "c.dcm", colour=True)
    assert asked
    asked.clear()
    # The header says RGB, but the names of the parts are those of YBR: that is for the other library to decide
    unclear = packed(tmp_path / "b.dcm", frames, JPEGBaseline8Bit, "RGB", quality=95, subsampling=0)
    read_dicom(unclear, colour=True)
    assert asked


def test_big_pictures_share_the_room(monkeypatch):
    monkeypatch.setattr(originals, "BIG_ONES", 5 * originals.BIG_PICTURE)
    big, order = 2 * originals.BIG_PICTURE, []

    def third():
        with originals.room_if_big(big):
            order.append("third")

    with originals.room_if_big(big), originals.room_if_big(0):
        with originals.room_if_big(big):
            waiting = threading.Thread(target=third)
            waiting.start()
            waiting.join(0.2)
            order.append("second leaves")
        waiting.join(60)
    with originals.room_if_big(100 * big):  # one always has room
        order.append("huge")
    assert order == ["second leaves", "third", "huge"]
