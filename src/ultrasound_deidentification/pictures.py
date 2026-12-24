"""Colors and contours for the display of the retained region."""

from __future__ import annotations

import cv2
import numpy as np


def rgb_of(colour: str) -> tuple[int, int, int]:
    return tuple(int(colour[i : i + 2], 16) for i in (1, 3, 5))


def draw_outlines(picture: np.ndarray, mask: np.ndarray, colour: str, thickness: int = 2) -> np.ndarray:
    """Copy of an RGB picture with the outline of every area of the mask. The mask may have another resolution."""
    picture = picture.copy()
    size = (picture.shape[1], picture.shape[0])
    values = np.unique(mask[mask > 0])
    # Where a wall surrounds a cavity they share a border, and the inner structure must stay visible, so it is drawn
    # last. The box around a structure tells which is outside; the pixel count does not, because a wall can be thin.
    boxes = [np.prod(np.ptp(np.argwhere(mask == value), axis=0) + 1) for value in values]
    for value in values[np.argsort(boxes)[::-1]]:
        # Resizing the mask as a smooth surface and cutting it at one half avoids staircase outlines
        surface = cv2.resize((mask == value).astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
        surface = cv2.GaussianBlur(surface, (0, 0), max(size) / 260)
        contours, _ = cv2.findContours((surface > 0.5).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        cv2.polylines(picture, contours, True, rgb_of(colour), thickness, cv2.LINE_AA)
    return picture
