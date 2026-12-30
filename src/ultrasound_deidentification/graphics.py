"""Runs the networks for the region and the text on an NVIDIA graphics card, where that is possible.

It needs the optional packages of `ultrasound-deidentification[gpu]` and a card with a current driver. Nobody has to
switch it on: the first picture for a network loads it in the background, and until it is ready, or if anything about
the card fails, `run` answers None and the caller uses the processor as before.

The card must not find less text than the processor. Before it is used for a network, it therefore has to give the same
scores, see SAME, for an example in which there is something to find: in a black picture, a broken card finds as little
as the processor.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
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
# What the libraries of CUDA 13 need, which the optional packages bring: a driver of this version, and a card of the
# series GeForce GTX 16 or RTX 20, or a later one. NVIDIA numbers the abilities of its cards, and those have 7.5
DRIVER, ABILITIES = 580, 7.5
# SHA-256 of each network, as in `_models/README.md`. One with damaged numbers inside still answers, and finds no text
NETWORKS = {
    "3e8cb566ba0f2a83321e460407c638ff1fe8cd12e3380f03c603745b15e20dfa",
    "8165f250e10bc698751d9d97f348314c3a45743e65126e984b0d0e951bad4d81",
    "62aec018abad2b126c7c42dee6fde65c90e8ac3a7a52f9f06e174b14e9670b29",
}
LARGE = 10_000_000  # numbers in a picture. For more, the card would keep up to several GB until the app ends

_lock = threading.Lock()
_ready: dict[Path, object] = {}  # the networks that are on the card
_begun: dict[Path, threading.Thread] = {}
_is_off = False
_said = ""  # whether the card is used, and if it is not, why
_listener: Callable[[str], None] | None = None


def tell(listener: Callable[[str], None]) -> None:
    """Call `listener` with a sentence as soon as it is known whether the card is used, and if it is not, why."""
    global _listener
    with _lock:
        _listener, known = listener, _said
    if known:
        listener(known)


def _say(sentence: str) -> None:
    global _said
    with _lock:
        _said, listener = sentence, _listener
    if listener:
        listener(sentence)


def run(model: Path, picture: np.ndarray, example: Callable[[], np.ndarray]) -> np.ndarray | None:
    """What the network says about a picture, float32 (1, C, H, W). None if the card cannot be used, or not yet.

    `example`: see `prepare`. Several threads can call it at once.
    """
    if not may_be_used():  # whoever has not installed its packages needs no message that they are not complete
        return None
    if (network := _ready.get(model)) is None:
        prepare(model, example)
        return None
    try:
        found = network.run(None, {network.get_inputs()[0].name: picture}, _options(picture.size > LARGE))[0]
        if np.isfinite(found).all():
            return found
        why = "it gave a result that is not a number"
    except Exception as error:  # its memory is full, or the driver was updated
        why = f"it stopped working: {_in_short(error)}"
    turn_off(why)  # the processor does this picture and all others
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
    if sys.version_info < (3, 11):  # the installation passes over the packages then, without a word
        return (
            "This computer has an NVIDIA graphics card, which finds text several times as fast as the processor. The "
            f"optional packages for it need Python 3.11 or later, and the app runs with Python {sys.version_info[0]}."
            f"{sys.version_info[1]}."
        )
    return (
        "This computer has an NVIDIA graphics card, which finds text several times as fast as the processor. To use "
        "it, install the optional packages: see the README, under Quick start."
    )


def content_of(model: Path) -> np.ndarray:
    """The bytes of the file of a network, uint8. Raises cv2.error if it is damaged or cannot be read, so that no
    package ever loads such a file."""
    try:
        content = np.fromfile(model, np.uint8)
    except OSError:
        content = np.zeros(1, np.uint8)
    if hashlib.sha256(content).hexdigest() not in NETWORKS:
        raise cv2.error(f"{model.name} is damaged")
    return content


def for_processor(model: Path) -> cv2.dnn.Net:
    """The network, for OpenCV on the processor. Raises cv2.error if its file is damaged or cannot be read."""
    # OpenCV gets the content and not the path: on Windows, it cannot open a path with letters of another language
    return cv2.dnn.readNetFromONNX(content_of(model))


def turn_off(why: str) -> None:
    """Use only the processor from now on, and say why."""
    global _is_off
    with _lock:
        was_off, _is_off = _is_off, True
    _ready.clear()
    if not was_off:  # several threads can notice it at once
        _say(f"The graphics card is not used, because {why}. Text detection on the processor takes longer.")


def _cards() -> list[tuple[str, str, str]]:
    """Name, version of the driver and abilities of each NVIDIA card, as the driver says it."""
    for fields in ("name,driver_version,compute_cap", "name,driver_version"):  # old drivers do not know the third one
        try:
            said = subprocess.run(
                ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=10,
                stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            return []
        if not said.returncode:
            lines = ([word.strip() for word in line.split(",")] for line in said.stdout.splitlines() if line.strip())
            return [(*words, "", "")[:3] for words in lines]
    return []


def _number(text: str) -> float:
    """The first two parts of a version. Infinite if it is none: then it is not the reason."""
    try:
        return float(".".join(text.split(".")[:2]))
    except ValueError:
        return float("inf")


def _why_not(otherwise: str) -> str:
    """Why the card did not start: what a person can do something about, or `otherwise`."""
    if not (cards := _cards()):
        return "no driver for an NVIDIA card answers"
    name, driver, _ = max(cards, key=lambda card: _number(card[2]))
    if all(_number(abilities) < ABILITIES for *_, abilities in cards):
        return f"the {name} is too old: the optional packages need a GeForce GTX 16, RTX 20 or a later card"
    if _number(driver) < DRIVER:
        return f"the driver of the {name} is too old: it has version {driver}, and {DRIVER} or later is needed"
    return otherwise


def _in_short(error: Exception) -> str:
    """What an error says. Those of the package begin with a place in its own code, and the reason stands behind it."""
    said = str(error).strip()
    if reason := re.search(r"CUDA failure \d+: [^;\n]+", said):
        said = reason[0]
    return (said.splitlines() or [type(error).__name__])[0][:200].rstrip(" .")


def _load(model: Path, picture: np.ndarray) -> None:
    try:
        if (network := _on_card(model)) is None:
            return turn_off(_why_not("its package, onnxruntime-gpu, is not complete or cannot find it"))
        found = network.run(None, {network.get_inputs()[0].name: picture})[0]
        by_processor = for_processor(model)
        by_processor.setInput(picture)
        if not np.abs(found - by_processor.forward().reshape(found.shape)).max() <= SAME:  # `not`: also for NaN
            return turn_off("its results differ from those of the processor")
    except Exception as error:  # whatever is wrong with the card, the processor can do it
        return turn_off(_why_not(f"it did not start: {_in_short(error)}"))
    if not _is_off:
        with _lock:  # both networks can be ready at the same moment
            is_first = not _ready
            _ready[model] = network
        if is_first:
            _say("The graphics card is used for text detection.")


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
        content_of(model).tobytes(), providers=[("CUDAExecutionProvider", SETTINGS)], enable_fallback=0
    )
    # Without a card, the package can still use the processor, without an error. OpenCV needs less memory there
    return network if "CUDAExecutionProvider" in network.get_providers() else None
