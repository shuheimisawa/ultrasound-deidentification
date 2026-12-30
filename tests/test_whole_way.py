"""The whole way of a person through the program: the command in a process of its own, the requests of its pages, and
the files on the disk. Every other test begins further inside."""

from __future__ import annotations

import csv
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pydicom

SOURCE = Path(__file__).parents[1] / "src"
PRIVATE = "PRIVATE_do_not_share"
# None so short that it could be in the bytes of a picture by chance
IDENTIFIERS = [b"testcase", b"sample", b"robert", b"example", b"4711-0815", b"20011987", b"19500201", b"19310820"]


class Browser:
    """Asks the program what its pages ask, over the network."""

    def __init__(self, address: str):
        self.port, self.start = re.fullmatch(r"http://127\.0\.0\.1:([0-9]+)(/.+/)", address).groups()
        self.load()

    def ask(self, verb: str, path: str, sent: dict | None = None) -> bytes:
        connection = http.client.HTTPConnection("127.0.0.1", int(self.port), timeout=120)
        body = None if sent is None else json.dumps(sent)
        connection.request(verb, path, body, {"Content-Type": "application/json"})
        answer = connection.getresponse()
        content = answer.read()
        connection.close()
        assert answer.status == 200, content
        return content

    def load(self) -> None:
        """The page that the program shows now."""
        self.page = self.start + re.search(rb'<base href="([0-9]+/)">', self.ask("GET", self.start))[1].decode()

    def get(self, *what: object) -> dict:
        return json.loads(self.ask("GET", self.page + "/".join(map(str, what))))

    def post(self, what: str, **sent: object) -> dict:
        return json.loads(self.ask("POST", self.page + what, sent))


def until(happened, seconds: float = 120):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if result := happened():
            return result
        time.sleep(0.05)
    raise AssertionError("This did not happen")


def inside(lines: list, shape: tuple[int, int]) -> np.ndarray:
    """The pixels inside the lines that the page draws, and up to 1 pixel around them."""
    area = np.zeros(shape, np.uint8)
    cv2.fillPoly(area, [np.floor(line).astype(np.int32) for line in map(np.array, lines)], 1)
    return cv2.dilate(area, np.ones((3, 3), np.uint8)) > 0


def test_from_the_command_to_the_copies(raw_scans, tmp_path):
    scans, out = shutil.copytree(raw_scans, tmp_path / "scans"), tmp_path / "copies"
    originals = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in scans.rglob("*") if path.is_file()}
    # In a process of its own, because only the command does everything that happens at the start and at the end
    settings = os.environ | {"PYTHONPATH": str(SOURCE), "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUNBUFFERED": "1"}
    settings["HOME"] = str(tmp_path)  # where macOS keeps the settings
    command = [sys.executable, "-m", "ultrasound_deidentification", "clean", str(scans), "--no-browser"]
    program = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=settings)
    try:
        browser = Browser(next(line.strip() for line in program.stdout if line.startswith("http")))
        assert browser.get("state")["folders"][0] == str(scans)
        browser.post("clean", folder=str(scans), to=str(out))
        browser.load()

        def all_there() -> dict:
            news = browser.get("news", 0)
            return news["complete"] and all(file["search"] == "searched" for file in news["files"].values()) and news

        news = until(all_there)
        assert len(news["files"]) == len(originals) == 4 and not news["problems"]
        seen = {}
        for i in map(int, news["files"]):
            file = browser.get("open", i)
            seen[browser.post("approve", i=i, corners=file["corners"], stays=[])["old"]] = file
        saved = browser.post("save")
        assert saved["written"] == 4
        found = until(lambda: (state := browser.get("searched")).get("over") and state)
        assert found["clean"], found["found"]
    finally:
        program.terminate()
        _, said = program.communicate(timeout=60)
    assert not said

    # The originals are as they were, and what is private lies beside them and not beside the copies
    assert {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in scans.rglob("*")
        if path.is_file() and PRIVATE not in path.parts
    } == originals
    copies = {path.relative_to(out).as_posix(): path for path in out.rglob("*") if path.is_file()}
    assert not any("PRIVATE" in name or name.startswith(".") for name in copies)
    with (scans / PRIVATE / "PRIVATE_who_is_who.csv").open(encoding="utf-8-sig", newline="") as file:
        table = {row["new_file"]: row for row in csv.DictReader(file)}
    assert copies.keys() == table.keys() | {"patients.csv", "fans.csv", "regions.csv", "fields_report.csv"}

    numbers = {path: n for n, path in enumerate(sorted(originals), 1)}
    for name, row in table.items():
        content, original = copies[name].read_bytes(), scans / row["original_file"]
        assert row["sha256"] == originals[original]
        assert not [each for each in IDENTIFIERS if each in content.lower() or each in name.lower().encode()]
        shown = next(file for old, file in seen.items() if old.startswith(f"file {numbers[original]} "))
        if name.endswith(".dcm"):
            header = pydicom.dcmread(copies[name])
            assert header.PatientID == row["patient"]
            assert header.StudyInstanceUID != pydicom.dcmread(original).StudyInstanceUID
            frames = header.pixel_array
        elif name.endswith(".png"):
            frames = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_GRAYSCALE)
        else:
            video, frames = cv2.VideoCapture(str(copies[name])), []
            while (frame := video.read())[0]:
                frames.append(frame[1].max(axis=2))
        brightest = np.reshape(frames, (shown["frames"], shown["height"], shown["width"])).max(axis=0)
        stays = inside(shown["area"], brightest.shape)
        assert brightest[stays].max() > 100
        # JPEG spreads what stays within blocks of up to 16 pixels
        around = stays if name.endswith(".png") else cv2.dilate(stays.astype(np.uint8), np.ones((37, 37))) > 0
        assert not around.all() and brightest[~around].max() <= (0 if name.endswith(".png") else 8)
