"""Helpers shared by the demo tools; the camera / MCU code comes from the grid capture app."""

import json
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


# ----------------------------------------------------------------------------- cameras + MCU, shared by record.py / live.py
SETTINGS_FILE = Path.cwd() / ".demo.json"
DEFAULTS = {"cam0": 0, "cam1": 1, "cam0_name": "", "cam1_name": "", "width": 1920, "height": 1080, "fps": 30,
            "fourcc": "MJPG", "mcu": "COM3" if sys.platform == "win32" else "/dev/ttyACM0",
            "out": "../data/demo", "steps": "+x,-x,+y,-y,circle"}


def add_device_args(ap):
    ap.add_argument("--device", dest="mcu", help="MCU serial port (default: last used)")
    ap.add_argument("--cam0", type=int, help="OpenCV index of the left camera (default: last used)")
    ap.add_argument("--cam1", type=int, help="OpenCV index of the right camera (default: last used)")
    ap.add_argument("--width", type=int, help="Camera width [px] (default: 1920)")
    ap.add_argument("--height", type=int, help="Camera height [px] (default: 1080)")
    ap.add_argument("--fps", type=int, help="Camera FPS (default: 30)")
    ap.add_argument("--fourcc", help="Camera format (default: MJPG)")
    ap.add_argument("--out", help="Folder for takes (default: ../data/demo)")
    ap.add_argument("--steps", help="Comma-separated movement steps (default: +x,-x,+y,-y,circle)")
    ap.add_argument("--baseline", metavar="CSV",
                    help="Use the mean of a straight-fiber sensor csv as baseline (e.g. a grid experiment's center)")
    ap.add_argument("--list", action="store_true", help="List cameras and serial ports, then exit")


def open_devices(a):
    """Settings (defaults < last used < command line, saved for next time), then the MCU and both cameras.
    Returns (cfg, {"l": cam, "r": cam}, mcu or None), or None after --list."""
    import serial.serialutil

    cams_found = cam.list_cams(probe=True)
    if a.list:
        print("Cameras:", *[f"  {i}: {n}" for i, n in cams_found] or ["  none"], sep="\n")
        print("Serial ports:", *[f"  {d}: {n}" for d, n in cam.list_ports()] or ["  none"], sep="\n")
        return None

    cfg = dict(DEFAULTS)
    try:
        cfg.update(json.loads(SETTINGS_FILE.read_text()))
    except (OSError, ValueError):
        pass
    cfg.update({k: v for k, v in vars(a).items() if v is not None and k in cfg})
    names = dict(cams_found)
    for k in ("cam0", "cam1"):
        if getattr(a, k) is not None:  # given explicitly: use that index, whatever was there before
            cfg[k + "_name"] = names.get(cfg[k], "")
    for k, other in (("cam0", "cam1"), ("cam1", "cam0")):
        if getattr(a, k) is None:  # last used camera if it's still connected (by name), not the other's device
            taken = {cfg[other]} if other == "cam0" or getattr(a, other) is not None else set()
            cfg[k], cfg[k + "_name"] = cam.pick_cam(cams_found, cfg[k], cfg[k + "_name"], exclude=taken)
    SETTINGS_FILE.write_text(json.dumps(cfg, indent=1))

    mcu = None
    try:
        mcu = esp.Mcu(cfg["mcu"])
        print(f"Connected to {cfg['mcu']}")
    except serial.serialutil.SerialException:
        print(f"ERROR: couldn't open {cfg['mcu']}; continuing without sensor data (see --list)")

    mode = (cfg["width"], cfg["height"], cfg["fps"], cfg["fourcc"])
    cap0 = cam.Camera(cfg["cam0"], cfg["cam0_name"], *mode, label="left cam")
    if cfg["cam1"] == cfg["cam0"]:
        print("Both cameras use the same device: mirroring it for the right camera")
        cap1 = cam.MirrorCamera(cap0, label="right cam")
    else:
        cap1 = cam.Camera(cfg["cam1"], cfg["cam1_name"], *mode, label="right cam")
    return cfg, {"l": cap0, "r": cap1}, mcu
