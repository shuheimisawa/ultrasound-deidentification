"""The graphics card may only make the search faster. With whatever goes wrong there, the processor does the work."""

import sys
import types

import cv2
import numpy as np
import pytest

from ultrasound_deidentification import find_area, graphics, text_search
from ultrasound_deidentification.files import read_pixels

CARD = "CUDAExecutionProvider"


@pytest.fixture(autouse=True)
def anew(monkeypatch):
    monkeypatch.setattr(graphics, "_ready", {})
    monkeypatch.setattr(graphics, "_begun", {})
    monkeypatch.setattr(graphics, "_is_off", False)


class Network:
    """In place of a network on the card: OpenCV, whose answer `changed` can change."""

    asked, options = 0, None
    changed = staticmethod(lambda found: found)

    def __init__(self, path, providers, enable_fallback=1):
        assert not enable_fallback  # the package would print the error and go on, on the processor
        self.network, self.providers = cv2.dnn.readNet(path), [CARD]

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


@pytest.mark.parametrize("how", ["no package", "no card", "falls back", "breaks"])
def test_without_a_card_the_processor_does_it(how, card, monkeypatch):
    if how == "no package":
        monkeypatch.setitem(sys.modules, "onnxruntime", None)
        monkeypatch.setattr(graphics, "find_spec", lambda name: None)
    elif how == "no card":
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
