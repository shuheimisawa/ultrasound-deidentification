"""All images of a folder at a glance."""

from __future__ import annotations

import gc
import weakref
from pathlib import Path

import cv2
import numpy as np
import pytest

from ultrasound_deidentification.app.gallery import GROUPS, Gallery
from ultrasound_deidentification.app.start import StartPage
from ultrasound_deidentification.files import DataError


def image(path: Path, level: int = 90, shape: tuple[int, int] = (96, 128)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full(shape, level, np.uint8))
    return path


def seen(file) -> np.ndarray:
    assert file.kind == "image/jpeg"
    return cv2.imdecode(np.frombuffer(file.content, np.uint8), cv2.IMREAD_COLOR)


@pytest.fixture
def datasets(tmp_path):
    """Two folders with scans, mask files of somebody else, and files that are nobody's images."""
    for name in ("liver", "nerve"):
        for i in range(3):
            image(tmp_path / name / "images" / f"patient{i}.png")
        image(tmp_path / name / "masks" / "patient0.png")
    image(tmp_path / "PRIVATE_do_not_share" / "somebody.png")
    image(tmp_path / "liver" / "._patient0.png")
    return tmp_path


def test_every_image_is_listed_under_its_folder(datasets):
    found = Gallery(datasets).in_words()
    assert found["total"] == 6 and [group["name"] for group in found["groups"]] == ["liver", "nerve"]
    assert found["groups"][0]["images"] == [[i, f"liver/images/patient{i}.png"] for i in range(3)]


def test_a_folder_alone_needs_no_heading(datasets):
    (group,) = Gallery(datasets / "liver" / "images").in_words()["groups"]
    assert group["name"] == "" and len(group["images"]) == 3


def test_a_folder_for_each_patient_is_no_dataset(tmp_path):
    for i in range(GROUPS + 1):
        image(tmp_path / f"case{i:02d}" / "scan.png")
    (group,) = Gallery(tmp_path).in_words()["groups"]
    assert group["name"] == "" and len(group["images"]) == GROUPS + 1


def test_large_images_are_sent_small(tmp_path):
    image(tmp_path / "a.png", shape=(1500, 2000))
    gallery = Gallery(tmp_path)
    assert max(seen(gallery.small(0)).shape) == 420 and max(seen(gallery.large(0, 0)).shape) == 1400


def test_names_of_original_scans_stay_hidden(raw_scans):
    open_names = [name for group in Gallery(raw_scans).in_words()["groups"] for _, name in group["images"]]
    assert "echo_a4c.dcm" in " ".join(open_names)
    page = StartPage(raw_scans)
    found = page.gallery(str(raw_scans))
    names = [name for group in found["groups"] for _, name in group["images"]]
    assert len(names) == 4 and not set(names) & set(open_names)
    assert not any(Path(name).stem in " ".join(names) for name in open_names)


def test_names_of_folders_with_original_scans_stay_hidden(tmp_path):
    scans = tmp_path / "Smith_scans"
    for name in ("Miller_Anna", "Miller_Bert", "healthy"):
        image(scans / name / "1.png")
    found = StartPage(tmp_path).gallery(str(scans))
    assert found["folder"] == "***_scans"
    # Two people stay two groups, although nothing readable tells them apart
    assert [(group["name"], len(group["images"])) for group in found["groups"]] == [
        ("folder 1 (***_***)", 1),
        ("folder 2 (***_***)", 1),
        ("healthy", 1),
    ]


def test_a_video_can_be_played(raw_scans):
    gallery = Gallery(raw_scans)
    videos = [i for i in range(4) if gallery.about(i)["frames"] > 1]
    assert videos
    for i in videos:
        about = gallery.about(i)
        assert about["numbers"][0] == 1 and about["numbers"][-1] == about["frames"] and about["fps"] > 0
        first, later = (seen(gallery.large(i, k)).astype(int) for k in (0, len(about["numbers"]) // 2))
        assert np.abs(first - later).max() > 20
        with pytest.raises(LookupError):
            gallery.large(i, len(about["numbers"]))


def test_a_damaged_file_does_not_hide_the_others(tmp_path):
    image(tmp_path / "b.png")
    (tmp_path / "Anna_Testcase.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"nothing" * 9)
    gallery = Gallery(tmp_path)
    assert gallery.in_words()["total"] == 2
    for attempt in (gallery.about, gallery.small):
        with pytest.raises(DataError, match="^The file cannot be read.$"):  # without its name
            attempt(0)
    assert seen(gallery.small(1)).size


def test_images_of_another_folder_are_never_sent_for_this_one(datasets):
    page = StartPage(datasets)
    before = page.gallery(str(datasets / "liver"))["number"]
    assert page.gallery(str(datasets / "nerve"))["number"] != before
    with pytest.raises(LookupError):
        page.small(before, 0)


def test_no_picture_stays_in_memory_when_another_page_takes_over(raw_scans):
    """The frames of a long video can take some hundred megabytes, which the review needs."""
    page = StartPage(raw_scans)
    page.large(page.gallery(str(raw_scans))["number"], 0, 0)
    gallery = weakref.ref(page._gallery)
    page.close()
    gc.collect()
    assert gallery() is None


def test_an_empty_folder_shows_nothing(tmp_path):
    assert Gallery(tmp_path).in_words() == {"number": Gallery(tmp_path).number - 1, "folder": tmp_path.name} | {
        "total": 0,
        "groups": [],
    }
