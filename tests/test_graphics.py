"""The graphics card may only make the search faster. With whatever goes wrong there, the processor does the work."""

import hashlib
import sys
import types

import cv2
import numpy as np
import pytest

from ultrasound_deidentification import find_area, graphics, processor, text_search
from ultrasound_deidentification.files import read_pixels

CARD = "CUDAExecutionProvider"


@pytest.fixture(autouse=True)
def anew(monkeypatch):
    monkeypatch.setattr(graphics, "_ready", {})
    monkeypatch.setattr(graphics, "_begun", {})
    monkeypatch.setattr(graphics, "_is_off", False)
    monkeypatch.setattr(graphics, "_said", "")
    monkeypatch.setattr(graphics, "_listener", None)


class Network:
    """In place of a network on the card: OpenCV, whose answer `changed` can change."""

    asked, options = 0, None
    changed = staticmethod(lambda found: found)

    def __init__(self, content, providers, enable_fallback=1):
        assert not enable_fallback  # the package would print the error and go on, on the processor
        self.network, self.providers = cv2.dnn.readNetFromONNX(np.frombuffer(content, np.uint8)), [CARD]

    def get_providers(self):
        return self.providers

    def get_inputs(self):
        return [types.SimpleNamespace(name="picture")]

    def run(self, _, pictures, options=None):
        Network.options = options
        Network.asked += 1
        self.network.setInput(pictures["picture"])
        return [Network.changed(self.network.forward().copy())]


@pytest.fixture
def card(monkeypatch):
    package = types.ModuleType("onnxruntime")
    package.__spec__ = types.SimpleNamespace(name="onnxruntime")
    package.get_available_providers = lambda: [CARD]
    package.InferenceSession = Network
    package.preload_dlls = package.disable_telemetry_events = lambda: None
    package.RunOptions = lambda: types.SimpleNamespace(add_run_config_entry=lambda key, value: None)
    package.set_default_logger_severity = lambda level: None
    monkeypatch.setitem(sys.modules, "onnxruntime", package)
    monkeypatch.setattr(Network, "asked", 0)
    monkeypatch.setattr(Network, "changed", staticmethod(lambda found: found))
    return package


def picture():
    drawn = np.zeros((200, 300), np.uint8)
    return cv2.putText(drawn, "TESTCASE", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, 200, 2)


def loaded(model):
    graphics._begun[model].join(60)
    return graphics.is_ready(model)


def test_the_card_finds_the_same_text(card):
    by_processor = text_search.text_boxes(picture())  # and loads the network
    assert by_processor and loaded(text_search.MODEL)
    before = Network.asked
    assert text_search.text_boxes(picture()) == by_processor and Network.asked > before


def test_the_card_gives_the_memory_for_a_large_picture_back(card):
    text_search.text_boxes(picture())
    assert loaded(text_search.MODEL) and text_search.text_boxes(picture()) and Network.options is None
    assert text_search.text_boxes(np.pad(picture(), ((0, 950), (0, 2100)))) and Network.options


def test_the_example_of_a_large_first_picture_is_a_part_of_it(card, monkeypatch):
    # With all of it, the card kept 2.3 GB after a photo of 12 million pixels, and the processor ran a second network
    # on it beside the search
    sizes = []
    monkeypatch.setattr(Network, "changed", staticmethod(lambda found: sizes.append(found.size * 48) or found))
    large = np.pad(picture(), ((0, 1500), (0, 1400)))
    assert text_search.text_boxes(large) and loaded(text_search.MODEL)
    assert sizes[0] <= graphics.LARGE


def test_the_networks_are_those_that_their_description_names():
    folder = text_search.MODEL.parent
    there = {hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.glob("*.onnx")}
    assert there == graphics.NETWORKS
    described = (folder / "README.md").read_text(encoding="utf-8")
    assert all(digest in described for digest in there)


@pytest.mark.parametrize("module", [find_area, text_search])
def test_a_network_is_loaded_from_any_folder(module, tmp_path, monkeypatch):
    # OpenCV must never get the path: on Windows, it cannot open this one
    monkeypatch.setattr(cv2.dnn, "readNet", None)
    copy = tmp_path / "\u7530\u4e2d J\u00f6rg \u0416" / module.MODEL.name
    copy.parent.mkdir()
    copy.write_bytes(module.MODEL.read_bytes())
    black = np.zeros((1, text_search.PLANES, 320, 640), np.float32)
    example = find_area._example() if module is find_area else text_search._with_text(black)
    answers = []
    for path in (module.MODEL, copy):
        network = graphics.for_processor(path)
        network.setInput(example)
        answers.append(network.forward().copy())
    assert np.array_equal(*answers) and answers[0].max() > 0.9


@pytest.mark.parametrize("content", [None, b"", b"no network", "half"])
def test_a_network_that_cannot_be_read_is_an_error_of_opencv(content, tmp_path):
    path = tmp_path / "network.onnx"
    if content is not None:
        whole = text_search.MODEL.read_bytes()
        path.write_bytes(whole[: len(whole) // 2] if content == "half" else content)
    with pytest.raises(cv2.error):
        graphics.for_processor(path)


def test_no_package_loads_a_damaged_network(tmp_path, monkeypatch):
    path, loaded = tmp_path / "network.onnx", []
    content = bytearray(text_search.MODEL.read_bytes())
    content[len(content) // 2] ^= 1
    path.write_bytes(content)
    for name, package in {
        "onnxruntime": types.SimpleNamespace(
            get_available_providers=lambda: ["CUDAExecutionProvider"],
            set_default_logger_severity=lambda level: None,
            disable_telemetry_events=lambda: None,
            preload_dlls=lambda: None,
            InferenceSession=lambda *given, **options: loaded.append(given),
        ),
        "openvino": types.SimpleNamespace(
            Core=lambda: types.SimpleNamespace(read_model=loaded.append, compile_model=None),
            __spec__=types.SimpleNamespace(),
        ),
    }.items():
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, "openvino_telemetry", None)
    for load in (lambda: graphics._on_card(path), lambda: processor._load(path, np.zeros((1, 4, 32, 32), np.float32))):
        with pytest.raises(cv2.error, match="damaged"):
            load()
    assert not loaded


def test_both_networks_use_the_card(card):
    find_area.warm_up()
    assert loaded(find_area.MODEL) and not graphics.is_ready(text_search.MODEL)  # nobody has asked for text yet


def test_the_networks_find_something_in_their_examples():
    black = [np.zeros((1, text_search.PLANES, *size), np.float32) for size in ((672, 1024), (1024, 32))]
    for module, example in (
        (find_area, find_area._example()),
        *((text_search, text_search._with_text(seen)) for seen in black),
    ):
        network = module._network()
        network.setInput(example)
        assert network.forward().max() > 0.9


@pytest.mark.parametrize("wrong", [lambda found: found + 0.01, lambda found: found * np.nan])
def test_a_card_with_other_results_is_not_used(wrong, card, monkeypatch):
    monkeypatch.setattr(Network, "changed", staticmethod(wrong))
    text_search.text_boxes(picture())
    assert not loaded(text_search.MODEL) and not graphics.may_be_used()


def test_a_card_is_not_trusted_after_a_picture_without_text(card, monkeypatch):
    # The scores of a black picture are nearly 0, and so are those of a card that is broken
    monkeypatch.setattr(Network, "changed", staticmethod(lambda found: found * 0))
    assert text_search.text_boxes(np.zeros((200, 300), np.uint8)) == []
    assert not loaded(text_search.MODEL)
    assert text_search.text_boxes(picture())


def _full(_):
    raise RuntimeError("Failed to allocate memory")


@pytest.mark.parametrize("fails", [_full, lambda found: found * np.nan])
def test_the_processor_goes_on_if_the_card_fails_later(fails, card, monkeypatch):
    expected = text_search.text_boxes(picture())
    assert loaded(text_search.MODEL)
    monkeypatch.setattr(Network, "changed", staticmethod(fails))
    assert text_search.text_boxes(picture()) == expected and not graphics.may_be_used()


def test_without_its_packages_the_card_is_not_tried(card, monkeypatch):
    """The advice to install them is enough. A second message would say that they are not complete."""
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    monkeypatch.setattr(graphics, "find_spec", lambda name: None)
    heard = []
    graphics.tell(heard.append)
    assert text_search.text_boxes(picture()) and not graphics.may_be_used()
    assert not graphics._begun and not heard


@pytest.mark.parametrize("how", ["no card", "falls back", "breaks"])
def test_without_a_card_the_processor_does_it(how, card, monkeypatch):
    if how == "no card":
        card.get_available_providers = lambda: ["CPUExecutionProvider"]
    elif how == "falls back":  # the package does so without an error
        monkeypatch.setattr(Network, "get_providers", lambda self: ["CPUExecutionProvider"])
    else:
        card.preload_dlls = lambda: _full(None)
    assert text_search.text_boxes(picture())
    assert not loaded(text_search.MODEL) and not graphics.may_be_used()


def test_a_real_card_finds_the_same_text(raw_scans):
    pytest.importorskip("onnxruntime")
    scans = [read_pixels(path, colour=True).frames[0] for path in sorted(raw_scans.rglob("*.dcm"))]
    by_processor = [text_search.text_boxes(scan) for scan in scans]
    if not loaded(text_search.MODEL):
        pytest.skip("no card")
    assert any(by_processor) and [text_search.text_boxes(scan) for scan in scans] == by_processor


@pytest.mark.parametrize("has_package, has_card", [(True, True), (False, True), (False, False)])
def test_the_advice_comes_only_if_it_helps(has_package, has_card, monkeypatch):
    monkeypatch.setattr(graphics, "find_spec", lambda name: has_package or None)
    monkeypatch.setattr(graphics.shutil, "which", lambda name: has_card or None)
    assert bool(graphics.advice()) == (has_card and not has_package)


def test_the_advice_names_a_python_for_which_there_are_no_packages(monkeypatch):
    monkeypatch.setattr(graphics, "find_spec", lambda name: None)
    monkeypatch.setattr(graphics.shutil, "which", lambda name: name)
    monkeypatch.setattr(graphics.sys, "version_info", (3, 10, 4))
    assert "need Python 3.11 or later, and the app runs with Python 3.10." in graphics.advice()
    monkeypatch.setattr(graphics.sys, "version_info", (3, 11, 0))
    assert "install the optional packages" in graphics.advice()


def driver(monkeypatch, *cards, knows_abilities=True):
    """nvidia-smi says this about the cards of the computer."""

    def run(command, **_):
        asks_too_much = "compute_cap" in command[1] and not knows_abilities
        return types.SimpleNamespace(
            returncode=2 if asks_too_much else 0, stdout="".join(f"{card}\n" for card in cards)
        )

    monkeypatch.setattr(graphics.subprocess, "run", run)


def test_it_says_once_that_the_card_is_used(card):
    heard = []
    graphics.tell(heard.append)
    find_area.warm_up()
    text_search.text_boxes(picture())
    assert loaded(find_area.MODEL) and loaded(text_search.MODEL)
    assert heard == ["The graphics card is used for text detection."]


def test_who_asks_late_hears_it_as_well(card):
    find_area.warm_up()
    assert loaded(find_area.MODEL)
    heard = []
    graphics.tell(heard.append)
    assert heard == ["The graphics card is used for text detection."]


@pytest.mark.parametrize(
    "cards, knows_abilities, why",
    [
        (["NVIDIA GeForce GTX 1060, 581.10, 6.1"], True, "the NVIDIA GeForce GTX 1060 is too old"),
        (["NVIDIA GeForce RTX 3060, 566.36, 8.6"], True, "has version 566.36, and 580 or later is needed"),
        (["NVIDIA GeForce RTX 3060, 471.11"], False, "has version 471.11, and 580 or later is needed"),
        (
            ["NVIDIA GeForce GTX 1060, 566.36, 6.1", "NVIDIA GeForce RTX 3060, 566.36, 8.6"],
            True,
            "of the NVIDIA GeForce R",
        ),
        (["NVIDIA GeForce RTX 3060, 620.73, 8.6"], True, "it did not start: Failed to allocate memory."),
        (["NVIDIA GeForce RTX 3060, [N/A], [N/A]"], True, "it did not start: Failed to allocate memory."),
        ([], True, "no driver for an NVIDIA card answers"),
    ],
)
def test_it_says_why_the_card_does_not_start(cards, knows_abilities, why, card, monkeypatch):
    driver(monkeypatch, *cards, knows_abilities=knows_abilities)
    card.preload_dlls = lambda: _full(None)
    heard = []
    graphics.tell(heard.append)
    text_search.text_boxes(picture())
    assert not loaded(text_search.MODEL)
    assert len(heard) == 1 and heard[0].startswith("The graphics card is not used, because ") and why in heard[0]


def test_it_says_that_the_package_does_not_use_the_card(card, monkeypatch):
    driver(monkeypatch, "NVIDIA GeForce RTX 3060, 620.73, 8.6")
    card.get_available_providers = lambda: ["CPUExecutionProvider"]
    find_area.warm_up()
    assert not loaded(find_area.MODEL) and "onnxruntime-gpu, is not complete" in graphics._said


@pytest.mark.parametrize("breaks", [OSError, graphics.subprocess.TimeoutExpired("nvidia-smi", 10)])
def test_a_driver_that_does_not_answer(breaks, monkeypatch):
    def run(*_, **__):
        raise breaks

    monkeypatch.setattr(graphics.subprocess, "run", run)
    assert graphics._why_not("") == "no driver for an NVIDIA card answers"


CUDA = "CUDA failure 100: no device is detected"


@pytest.mark.parametrize(
    "said, short",
    [
        ("/src/cuda_call.cc:154 CudaCall(int) " + CUDA + " ; GPU=-1 ; file=a.cc", CUDA),
        ("Failed to allocate memory.\nmore", "Failed to allocate memory"),
        ("", "ValueError"),
    ],
)
def test_an_error_of_the_package_in_short(said, short):
    assert graphics._in_short(ValueError(said)) == short


def test_it_says_once_that_the_card_stopped_working(card, monkeypatch):
    text_search.text_boxes(picture())
    assert loaded(text_search.MODEL)
    heard = []
    graphics.tell(heard.append)
    monkeypatch.setattr(Network, "changed", staticmethod(_full))
    text_search.text_boxes(picture())
    graphics.turn_off("of something else")
    assert len(heard) == 2 and "it stopped working: Failed to allocate memory. Text detection" in heard[1]
