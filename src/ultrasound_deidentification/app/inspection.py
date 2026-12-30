"""The header of one file and of its copy beside each other, for a person who wants to check what will be in it."""

from __future__ import annotations

from pydicom.dataelem import DataElement
from pydicom.dataset import Dataset

from ultrasound_deidentification._slicer.dicom_header import OPTION_OF
from ultrasound_deidentification.privacy_check import DRAWINGS, FORMAT, PRIVATE, ROW_OF, _name, plain_name

KEPT, REPLACED, ADDED, REMOVED = "kept", "replaced", "added", "removed"
SAME_FOR_ALL = "format"  # the size and the coding of the picture, and what this program says about the copy
LONGEST = 160  # characters of a value on the screen


def compared(source: Dataset, copy: Dataset) -> list[dict]:
    """One row for each field that one of them holds: its `name`, `field`, the name in plain words, `what` happened to
    it, and `new`, its value in the copy.

    What happened comes from the values themselves and not from the rules that made the copy, so that a mistake in a
    rule shows here. The original values are not in these rows, see `originals`.
    """
    old, new = _values(source), _values(copy)
    rows = []
    for name in sorted(old.keys() | new.keys(), key=plain_name):
        if name not in new:
            what = REMOVED
        elif ROW_OF.get(name, ("",))[0] == FORMAT:
            what = SAME_FOR_ALL
        elif name not in old:
            what = ADDED
        else:  # a shifted date and an age of 90 for 93 are what the person has chosen to keep
            what = KEPT if old[name] == new[name] or name in OPTION_OF else REPLACED
        rows.append({"name": name, "field": plain_name(name), "what": what, "new": new.get(name, "")})
    return rows


def originals(source: Dataset) -> dict[str, str]:
    """The original values, by the `name` of their row."""
    return _values(source)


def _values(ds: Dataset) -> dict[str, str]:
    values: dict[str, str] = {}
    several: dict[str, int] = {}
    for tag in sorted(ds.keys()):
        try:
            element = ds[tag]
            keyword, value = element.keyword, "" if element.is_empty else _in_words(element)
        except Exception:  # a value that cannot be read is still there
            keyword, value = "", "not readable"
        name = _name(tag, keyword)
        if name in (PRIVATE, DRAWINGS):
            several[name] = several.get(name, 0) + 1
        elif value:
            values[name] = value
    return values | {name: f"{n} field{'s' * (n > 1)}" for name, n in several.items()}


def _in_words(element: DataElement) -> str:
    if element.VR == "SQ":
        # Everything inside, because a name can stand in there as well
        inside = [f"{each.name}: {_in_words(each)}" for item in element.value for each in item if not each.is_empty]
        text = "; ".join(inside)
    elif isinstance(element.value, bytes):
        text = f"{len(element.value)} bytes"
    elif element.VM > 1:
        text = " \\ ".join(map(str, element.value))
    else:
        text = str(element.value)
    text = " ".join(text.split())
    return text if len(text) <= LONGEST else f"{text[:LONGEST]} …"
