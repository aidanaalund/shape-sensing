"""Helpers shared by the demo tools; the camera / MCU code comes from the grid capture app."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import grid_capture as cam  # noqa: E402,F401  (re-exported)
import mcu as esp  # noqa: E402,F401

FONT = cv2.FONT_HERSHEY_SIMPLEX
SURFACE = (25, 25, 25)        # BGR #191919, background of panels without video
TEXT = (239, 239, 239)        # #efefef
TEXT_DIM = (156, 156, 156)    # #9c9c9c


def fit(img, w, h, fill=SURFACE):
    """`img` scaled to fit inside w x h (aspect kept), centered on a `fill` background."""
    out = np.full((h, w, 3), fill, np.uint8)
    if img is None:
        return out
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    k = min(w / img.shape[1], h / img.shape[0])
    nw, nh = max(1, round(img.shape[1] * k)), max(1, round(img.shape[0] * k))
    x, y = (w - nw) // 2, (h - nh) // 2
    out[y:y + nh, x:x + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def message(w, h, text):
    """Empty panel with a centered note (e.g. a camera with no frame)."""
    img = np.full((h, w, 3), SURFACE, np.uint8)
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.7, 1)
    cv2.putText(img, text, ((w - tw) // 2, (h + th) // 2), FONT, 0.7, TEXT_DIM, 1, cv2.LINE_AA)
    return img


def label(img, text, x, y, scale=0.6, color=TEXT, pad=6, anchor="tl"):
    """Text on a dark rounded-ish box. `anchor`: which corner (t/b + l/r, or 'c' for center) sits at x, y."""
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1 if scale < 0.8 else 2)
    w, h = tw + 2 * pad, th + base + 2 * pad
    if "r" in anchor:
        x -= w
    elif anchor == "c" or anchor == "tc" or anchor == "bc":
        x -= w // 2
    if "b" in anchor:
        y -= h
    elif anchor == "c":
        y -= h // 2
    x, y = max(0, x), max(0, y)
    roi = img[y:y + h, x:x + w]
    roi[:] = (roi * 0.25 + np.array(SURFACE) * 0.75).astype(np.uint8)
    cv2.putText(img, text, (x + pad, y + pad + th), FONT, scale, color, 1 if scale < 0.8 else 2, cv2.LINE_AA)
    return img
