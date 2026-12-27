"""Runs the two networks on an NVIDIA graphics card, where that is possible. Everywhere else, OpenCV runs them.

It needs the optional packages of `ultrasound-deidentification[gpu]` and a card with a current driver. Nobody has to
switch it on: the first picture for a network loads it in the background, and until it is ready, or if anything about
the card fails, `run` answers None and the caller uses the processor as before.

The card must not find less text than the processor. Before it is used for a network, it therefore has to give the same
scores, see SAME, for an example in which there is something to find: in a black picture, a broken card finds as little
as the processor.
"""

from __future__ import annotations

import shutil
import sys
import threading
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path

import cv2
import numpy as np

SAME = 0.001  # the largest difference between a score of the card and one of the processor, from 0 to 1
SETTINGS = {
    "use_tf32": "0",  # calculates with all digits. Without them it is hardly faster, and the scores differ
    "cudnn_conv_algo_search": "HEURISTIC",  # does not try out every way first, for every new size of a picture
    "arena_extend_strategy": "kSameAsRequested",  # takes no more memory than it needs: the screen uses the card, too
}
LARGE = 10_000_000  # numbers in a picture. For more, the card would keep up to several GB until the app ends

_lock = threading.Lock()
_ready: dict[Path, object] = {}  # the networks that are on the card
_begun: dict[Path, threading.Thread] = {}
_is_off = False


def run(model: Path, picture: np.ndarray, example: Callable[[], np.ndarray]) -> np.ndarray | None:
    """What the network says about a picture, float32 (1, C, H, W). None if the card cannot be used, or not yet.

    `example`: see `prepare`. Several threads can call it at once.
    """
    if _is_off:
        return None
    if (network := _ready.get(model)) is None:
        prepare(model, example)
        return None
    try:
        found = network.run(None, {network.get_inputs()[0].name: picture}, _options(picture.size > LARGE))[0]
        if np.isfinite(found).all():
            return found
    except Exception:  # noqa: BLE001 - its memory is full, or the driver was updated
        pass
    turn_off()  # the processor does this picture and all others
    return None


def prepare(model: Path, example: Callable[[], np.ndarray]) -> None:
    """Load a network onto the card, in the background, and compare its answer for the picture that `example()` gives,
    in which the network finds something. It is called only once."""
    with _lock:
        if _is_off or model in _begun:
            return
        # Not as a daemon: a program that ends while the libraries of the card are loading would crash
        _begun[model] = threading.Thread(
            target=_load, args=(model, example()), name="ultrasound_deidentification graphics card"
        )
        _begun[model].start()


def is_ready(model: Path) -> bool:
    """Whether the card runs this network."""
    return not _is_off and model in _ready


def may_be_used() -> bool:
    """Whether the packages for the card are there, and nothing has failed so far."""
    return not _is_off and find_spec("onnxruntime") is not None


def advice() -> str:
    """What to install if there is a card that nothing uses, or ""."""
    if find_spec("onnxruntime") is not None or not shutil.which("nvidia-smi"):  # comes with the driver
        return ""
    return (
        "This computer has an NVIDIA graphics card, which finds text several times as fast as the processor. To use "
        "it, install the optional packages: see the README, under Quick start."
    )


def for_processor(model: Path) -> cv2.dnn.Net:
    """The network, for OpenCV on the processor. Raises cv2.error if its file is damaged or cannot be read."""
    # OpenCV gets the content and not the path: on Windows, it cannot open a path with letters of another language
    try:
        content = np.fromfile(model, np.uint8)
    except OSError:
        content = np.zeros(1, np.uint8)  # OpenCV says no to it, as to any other damaged file
    return cv2.dnn.readNetFromONNX(content)


def turn_off() -> None:
    """Use only the processor from now on."""
    global _is_off
    _is_off = True
    _ready.clear()


def _load(model: Path, picture: np.ndarray) -> None:
    try:
        if (network := _on_card(model)) is None:
            return turn_off()
        found = network.run(None, {network.get_inputs()[0].name: picture})[0]
        by_processor = for_processor(model)
        by_processor.setInput(picture)
        if not np.abs(found - by_processor.forward().reshape(found.shape)).max() <= SAME:  # `not`: also for NaN
            return turn_off()
    except Exception:  # noqa: BLE001 - whatever is wrong with the card, the processor can do it
        return turn_off()
    if not _is_off:
        _ready[model] = network


def _options(gives_memory_back: bool) -> object | None:
    if not gives_memory_back:
        return None
    options = sys.modules["onnxruntime"].RunOptions()
    options.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
    return options


def _on_card(model: Path) -> object | None:
    try:
        import onnxruntime
    except ImportError:
        return None
    if sys.platform == "win32":
        onnxruntime.disable_telemetry_events()  # the package for Windows reports its use to Microsoft otherwise
    if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
        return None
    onnxruntime.set_default_logger_severity(4)  # a missing driver is no error here
    onnxruntime.preload_dlls()
    # Without `enable_fallback=0`, an error of the card would be printed, and the package would load the network anew
    # for the processor, while other threads use it
    network = onnxruntime.InferenceSession(
        str(model), providers=[("CUDAExecutionProvider", SETTINGS)], enable_fallback=0
    )
    # Without a card, the package can still use the processor, without an error. OpenCV needs less memory there
    return network if "CUDAExecutionProvider" in network.get_providers() else None
