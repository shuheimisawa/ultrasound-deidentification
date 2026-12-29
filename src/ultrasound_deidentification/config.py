"""Shared types, what the computer allows, and where settings are kept. This module imports no other module of the
package."""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


def _limits(root: Path, name: str) -> Iterator[list[str]]:
    """What a file of the control groups (version 2) says on Linux. Every level above this program can set a limit."""
    for line in (root / "proc/self/cgroup").read_text(encoding="ascii").splitlines():
        if not line.startswith("0::"):  # the other lines are of version 1, which some computers use as well
            continue
        group = line.removeprefix("0::").strip()
        level = root / "sys/fs/cgroup" / group.lstrip("/")
        for folder in (level, *level.parents[: len(Path(group).parts) - 1]):
            if (limit := folder / name).is_file():
                yield limit.read_text(encoding="ascii").split()


def usable_cores(root: Path = Path("/")) -> float:
    """The processor cores that this program may use. A container often allows fewer than the computer has, or a share
    of their time: on Linux, both are read where the system keeps them, below `root`."""
    cores = float(os.cpu_count() or 1)
    with contextlib.suppress(AttributeError, OSError):  # only Linux has it
        cores = min(cores, len(os.sched_getaffinity(0)))
    with contextlib.suppress(OSError, ValueError, IndexError):
        for time, period in _limits(root, "cpu.max"):
            cores = cores if time == "max" else min(cores, int(time) / int(period))
    with contextlib.suppress(OSError, ValueError):  # version 1, as seen from inside a container
        time, period = (
            int((root / "sys/fs/cgroup/cpu" / name).read_text(encoding="ascii"))
            for name in ("cpu.cfs_quota_us", "cpu.cfs_period_us")
        )
        cores = min(cores, time / period) if time > 0 else cores
    return cores


def usable_memory(root: Path = Path("/")) -> int:
    """The bytes of memory that this program may use: those of the computer, or fewer in a container."""
    memory = 8 << 30  # if the system does not say it
    with contextlib.suppress(AttributeError, OSError, ValueError):  # Linux and macOS
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    with contextlib.suppress(AttributeError, OSError):  # Windows, in KB. 0 on some virtual computers
        ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(size := ctypes.c_ulonglong()))
        memory = size.value << 10 or memory
    with contextlib.suppress(OSError, ValueError, IndexError):
        for (limit,) in _limits(root, "memory.max"):
            memory = memory if limit == "max" else min(memory, int(limit))
    with contextlib.suppress(OSError, ValueError):  # version 1, which writes a huge number for "no limit"
        memory = min(memory, int((root / "sys/fs/cgroup/memory/memory.limit_in_bytes").read_text(encoding="ascii")))
    return memory


# Every limit on what runs at the same time goes by the first number, and every limit on what is open at the same time
# by the second. So a container with one core's worth of time and 2 GB is treated like a computer that has no more. What
# runs at the same time needs memory, too: with 24 cores and 2 GB, the system ended the program at the first files
MEMORY = usable_memory()
CORES = min(usable_cores(), MEMORY / (512 << 20))


def settings_folder(is_private: bool = False) -> Path:
    """Where programs keep their settings on this system: a folder of the user, for this program. `is_private`: one
    that stays on this computer, also where a hospital has Windows copy the settings of its users to a server."""
    home = Path.home()
    if sys.platform == "win32":
        name, usual = ("LOCALAPPDATA", "Local") if is_private else ("APPDATA", "Roaming")
        folder = Path(os.environ.get(name) or home / "AppData" / usual)
    elif sys.platform == "darwin":
        folder = home / "Library" / "Application Support"
    else:
        folder = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config")
    return folder / "ultrasound-deidentification"


@dataclass(frozen=True)
class Fan:
    """Fan shape in image pixels. The apex may lie above the image."""

    apex_x: float
    apex_y: float
    angle_min: float
    angle_max: float
    r_min: float
    r_max: float

    @property
    def opening(self) -> float:
        """Angle between the two sides, radians."""
        return self.angle_max - self.angle_min
