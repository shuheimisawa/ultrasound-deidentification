"""Runs the text network on the processor with OpenVINO, which needs about half the time of OpenCV.

Text detection is most of the work with cine loops. Where the package is missing (it is installed on Linux and Windows
with Python 3.11 or later), or anything about it fails, `run` answers None and the caller uses OpenCV.

As the graphics card, it must not find less text than OpenCV: before it is used, it has to give the same scores, see
`graphics.SAME`, for an example in which there is something to find.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from ultrasound_deidentification import graphics
from ultrasound_deidentification.config import CORES

LARGE = 10_000_000  # numbers in a picture. It would keep the memory for larger ones, and OpenCV gives it back
SETTINGS = {
    "NUM_STREAMS": 1,  # one picture at a time, by all threads together: several at a time are no faster
    "INFERENCE_NUM_THREADS": max(1, int(CORES)),
    "INFERENCE_PRECISION_HINT": "f32",  # calculates with all digits, also on processors that offer fewer
    # It prepares itself for every new size of a picture, and would keep all of that: 1.9 GB after some hundred sizes
    "CPU_RUNTIME_CACHE_CAPACITY": 200,
    "ENABLE_CPU_PINNING": False,  # or its threads would hold on to cores that the browser needs
}

_loading, _one = threading.Lock(), threading.Lock()
_ready: dict[Path, Callable[[np.ndarray], np.ndarray]] = {}
_is_off = False


def run(model: Path, picture: np.ndarray, example: Callable[[], np.ndarray]) -> np.ndarray | None:
    """What the network says about a picture, float32 (1, C, H, W). None if OpenCV has to do it.

    `example`: a picture in which the network finds something. The first call loads the network, which takes less than
    a second, and several threads can call it at once.
    """
    if _is_off or picture.size > LARGE:
        return None
    try:
        with _loading:
            if model not in _ready and not _is_off:
                _load(model, example())
        if _is_off:
            return None
        with _one:
            found = _ready[model](picture)
        if np.isfinite(found).all():
            return found
    except Exception:  # whatever is wrong with it, OpenCV can do it
        pass
    turn_off()
    return None


def turn_off() -> None:
    """Use only OpenCV from now on."""
    global _is_off
    _is_off = True
    _ready.clear()


def _load(model: Path, picture: np.ndarray) -> None:
    if find_spec("openvino") is None:
        return turn_off()
    # The package can report its use to Google Analytics, with another package that it brings along. Without that one,
    # it has an empty one in its place. Nothing here may send anything
    sys.modules.setdefault("openvino_telemetry", None)
    import openvino

    core = openvino.Core()
    # Its content and not its path, as in `graphics.for_processor`
    network = core.compile_model(core.read_model(graphics.content_of(model).tobytes()), "CPU", SETTINGS)
    request, answer = network.create_infer_request(), network.output(0)

    def answers(picture: np.ndarray) -> np.ndarray:
        return request.infer([picture])[answer].copy()

    by_opencv = graphics.for_processor(model)
    by_opencv.setInput(picture)
    found = answers(picture)
    if np.abs(found - by_opencv.forward().reshape(found.shape)).max() <= graphics.SAME:  # False for NaN, too
        _ready[model] = answers
    else:
        turn_off()
