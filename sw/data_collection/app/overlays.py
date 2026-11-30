"""
    Overlays: processing (ML inference, CV ground truth, ...) drawn on top of the camera view,
    both live in the app and when rendering a recording with replay.py.

    An overlay is any class in any .py file, loaded with `path/to/file.py:ClassName`. The app
    doesn't import its dependencies (scikit-learn, scikit-image, ...), so they only need to be
    installed when the overlay is used. Interface (only `process` and `draw` are required):

        class MyOverlay:
            name = "ml"               # shown in the status lines
            color = (255, 0, 255)     # BGR, for the status line
            needs_frames = False      # True (default) if process() uses the camera images
            sensor_window = 1.0       # seconds of sensor readings passed in (default 1.0)

            def __init__(self, meta): ...           # meta: config, baseline, cameras (dict)
            def process(self, sample): ...          # slow work, off the GUI thread -> result
            def draw(self, view, result): ...       # fast, draws `result` onto view.img
            def close(self): ...                    # optional

    Modes (how overlays are scheduled against each other):
      fast  every overlay runs on its own as often as it can, on the newest data. A sensor-only
            overlay (ML) reruns on every new MCU reading; a frame overlay (CV) whenever it's free.
            Each one is shown as soon as it's done, so ML stays live while CV lags behind.
      sync  all overlays run one after another on the same sample (same frames and the same
            sensor window), and their results are shown together. ML then updates at the CV
            rate, but prediction and ground truth always describe the same instant.
"""

import importlib.util
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

MODES = ("fast", "sync")
CAMS = ("l", "r")  # left / right camera, the same suffixes as the image files


@dataclass
class Sample:
    """Everything an overlay gets for one run. Times are seconds on one clock (time.monotonic()
    live, seconds since the start of the recording in a replay)."""
    t: float                                      # time the sample was taken
    frames: dict = field(default_factory=dict)    # {"l": BGR image or None, "r": ...}; empty if not needed
    frame_t: dict = field(default_factory=dict)   # {"l": capture time of that frame, ...}
    readings: dict = field(default_factory=dict)  # {"t": array, "i1_pa": array, ...} over the last sensor_window s
    baseline: list | None = None                  # mean photodiode currents [pA] of the straight fiber, i1..i7
    meta: dict = field(default_factory=dict)

    @property
    def reading_t(self):
        """Time of the newest reading in the window, or None."""
        t = self.readings.get("t")
        return float(t[-1]) if t is not None and len(t) else None


class View:
    """The composited side-by-side image, plus the mapping from each camera's pixel coordinates
    to it (cameras are scaled, and the right one is shifted, in the preview)."""

    def __init__(self, img, panels, rects):
        self.img = img
        self.panels = panels  # {cam: (sx, sy, ox, oy)}: view = cam_px * (sx, sy) + (ox, oy)
        self.rects = rects    # {cam: (x0, y0, x1, y1)} of each camera's panel in the view

    def to_view(self, cam, xy):
        """(..., 2) camera pixel coordinates -> view coordinates (float)."""
        sx, sy, ox, oy = self.panels[cam]
        return np.asarray(xy, float) * (sx, sy) + (ox, oy)

    def polyline(self, cam, xy, color, thickness=2):
        pts = np.round(self.to_view(cam, xy)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(self.img, [pts], False, color, thickness, cv2.LINE_AA)

    def point(self, cam, xy, color, radius=6, thickness=2):
        x, y = np.round(self.to_view(cam, xy)).astype(int)
        cv2.circle(self.img, (int(x), int(y)), radius, color, thickness, cv2.LINE_AA)


def compose(frame_l, frame_r, scale):
    """Side-by-side image of both cameras and its View. The right frame is resized to the left's
    height (hconcat needs equal heights). `scale(w, h) -> (fx, fy)` picks the scale from the
    size of the joined image."""
    h = frame_l.shape[0]
    k = h / frame_r.shape[0]
    if frame_r.shape[0] != h:
        frame_r = cv2.resize(frame_r, (round(frame_r.shape[1] * k), h))
    both = cv2.hconcat([frame_l, frame_r])
    fx, fy = scale(both.shape[1], both.shape[0])
    img = cv2.resize(both, None, fx=fx, fy=fy)
    split = round(frame_l.shape[1] * fx)
    return View(img, {"l": (fx, fy, 0.0, 0.0), "r": (k * fx, k * fy, frame_l.shape[1] * fx, 0.0)},
                {"l": (0, 0, split, img.shape[0]), "r": (split, 0, img.shape[1], img.shape[0])})


def load_overlay(spec, meta):
    """Instance of the overlay class named by `path/to/file.py:ClassName`."""
    path, _, cls_name = spec.rpartition(":")
    if not path or not cls_name.isidentifier():  # also catches a bare Windows path like C:\x\ml.py
        raise ValueError(f"overlay '{spec}': expected path/to/file.py:ClassName")
    path = Path(path).resolve()
    mod_name = f"overlay_{path.stem}"
    mod = sys.modules.get(mod_name)
    if mod is None:
        spec_ = importlib.util.spec_from_file_location(mod_name, path)
        if spec_ is None:
            raise ValueError(f"overlay '{spec}': can't load {path}")
        mod = importlib.util.module_from_spec(spec_)
        sys.modules[mod_name] = mod  # before exec, so pickling / dataclasses in the module work
        spec_.loader.exec_module(mod)
    ov = getattr(mod, cls_name)(meta)
    if not hasattr(ov, "name"):
        ov.name = cls_name
    return ov


def readings_columns(rows, fields):
    """[(t, {field: value})] -> {"t": array, field: array}."""
    out = {"t": np.array([t for t, _ in rows], float)}
    for f in fields:
        out[f] = np.array([r.get(f, np.nan) for _, r in rows], float)
    return out


class Group:
    """Overlays that run together on one sample (one per overlay in fast mode, all in sync mode)."""

    def __init__(self, overlays):
        self.overlays = overlays
        self.needs_frames = any(getattr(o, "needs_frames", True) for o in overlays)
        self.window = max(getattr(o, "sensor_window", 1.0) for o in overlays)
        self.result = None   # (sample_t, [result per overlay], seconds the run took)
        self.last_key = ()   # identifies the input of the last run; unchanged input isn't rerun
        self.errors = {}     # overlay name -> message of its current error
        self._printed = {}

    def key(self, s):
        """Same key = same input. Frame overlays rerun on new frames, sensor-only ones on new readings."""
        return tuple(sorted(s.frame_t.items())) if self.needs_frames else s.reading_t

    def run(self, s):
        """Process `s` with every overlay. Returns (results, seconds)."""
        t0 = time.perf_counter()
        out = []
        for o in self.overlays:
            try:
                out.append(o.process(s))
                self.errors.pop(o.name, None)
            except Exception as e:
                out.append(None)
                self._error(o, "process", e)
        return out, time.perf_counter() - t0

    def _error(self, o, where, e):
        msg = f"{type(e).__name__}: {e}"
        self.errors[o.name] = msg
        if self._printed.get(o.name) != msg:  # print each new error once, not every frame
            self._printed[o.name] = msg
            print(f"overlay '{o.name}' {where}() failed:")
            traceback.print_exc()

    def draw(self, view, now, mode):
        """Draw the latest results; returns status lines [(text, BGR)]."""
        lines = []
        res = self.result
        for i, o in enumerate(self.overlays):
            color = getattr(o, "color", (255, 255, 255))
            tag = f"{o.name}{' [sync]' if mode == 'sync' else ''}"
            if res is not None and res[1][i] is not None:
                try:
                    o.draw(view, res[1][i])
                except Exception as e:
                    self._error(o, "draw", e)
            if o.name in self.errors:
                lines.append((f"{tag}: {self.errors[o.name][:70]}", (0, 0, 255)))
            elif res is None:
                lines.append((f"{tag}: waiting", color))
            elif res[1][i] is None:
                lines.append((f"{tag}: no data", color))
            else:
                lines.append((f"{tag}: {1000 * (now - res[0]):.0f} ms behind, {1000 * res[2]:.0f} ms/run", color))
        return lines


def make_groups(overlays, mode):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if not overlays:
        return []
    return [Group([o]) for o in overlays] if mode == "fast" else [Group(list(overlays))]


class LiveRunner:
    """Runs overlay groups in background threads, on samples from `get_sample(needs_frames, window)`,
    so slow processing never blocks the GUI. Each group always takes the newest sample."""

    IDLE = 0.005  # [s] wait when there's no new input

    def __init__(self, overlays, mode, get_sample):
        self.overlays, self.mode = overlays, mode
        self.groups = make_groups(overlays, mode)
        self._get = get_sample
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads = [threading.Thread(target=self._run, args=(g,), name=f"overlay {i}", daemon=True)
                         for i, g in enumerate(self.groups)]
        for th in self._threads:
            th.start()

    def _run(self, g):
        while not self._stop.is_set():
            s = self._get(g.needs_frames, g.window)
            k = g.key(s)
            if k == g.last_key:
                self._stop.wait(self.IDLE)
                continue
            g.last_key = k
            res, dt = g.run(s)
            with self._lock:
                g.result = (s.t, res, dt)

    def draw(self, view, now):
        lines = []
        with self._lock:
            for g in self.groups:
                lines += g.draw(view, now, self.mode)
        return lines

    def close(self):
        self._stop.set()
        for th in self._threads:
            th.join(timeout=5)
        for o in self.overlays:
            if hasattr(o, "close"):
                o.close()


class ReplayRunner:
    """Same scheduling as LiveRunner, for rendering a recording one output frame at a time.

    timing="live"     emulates the app: a run takes as much recording time as it took to compute,
                      the result appears only once it's done, and the group can't start another
                      run until then. The video shows the latency you'd see live.
    timing="offline"  every group runs on every output frame and is shown at once (no latency;
                      fast and sync then look the same). Slow, but CV is on every frame.
    """

    def __init__(self, overlays, mode, timing="live"):
        self.overlays, self.mode, self.timing = overlays, mode, timing
        self.groups = make_groups(overlays, mode)
        self._pending = {}  # group index -> (ready_at, result)

    def step(self, t, get_sample):
        """Advance to recording time `t`. `get_sample(needs_frames, window)` gives the sample at t."""
        for i, g in enumerate(self.groups):
            p = self._pending.get(i)
            if p is not None:
                if p[0] > t:
                    continue  # still "computing"
                g.result = p[1]
                del self._pending[i]
            s = get_sample(g.needs_frames, g.window)
            k = g.key(s)
            if k == g.last_key:
                continue
            g.last_key = k
            res, dt = g.run(s)
            if self.timing == "offline":
                g.result = (s.t, res, dt)
            else:
                self._pending[i] = (t + dt, (s.t, res, dt))

    def draw(self, view, now):
        lines = []
        for g in self.groups:
            lines += g.draw(view, now, self.mode)
        return lines

    def close(self):
        for o in self.overlays:
            if hasattr(o, "close"):
                o.close()


def draw_corner_lines(img, lines, bottom=40):
    """Right-aligned text lines stacked upwards from the bottom right corner (above the status bar)."""
    font, fs = cv2.FONT_HERSHEY_SIMPLEX, 0.55
    y = img.shape[0] - bottom - 10
    for text, color in reversed(lines):
        (tw, th), _ = cv2.getTextSize(text, font, fs, 1)
        x = img.shape[1] - tw - 12
        cv2.rectangle(img, (x - 6, y - th - 6), (x + tw + 6, y + 6), (0, 0, 0), -1)
        cv2.putText(img, text, (x, y), font, fs, color, 1, cv2.LINE_AA)
        y -= th + 14
    return img
