"""
    A demo "take": one recording made with record.py, and the files added to it afterwards.

    <out>/<YYYY-mm-dd_HH-MM-SS>/
        cam_l.avi, cam_r.avi   every frame each camera delivered (MJPG)
        frames.csv             cam, idx, t           idx = frame number in that camera's video
        sensor.csv             t, t_ms, vref_uv, ..., i7_pa, led, led_ms   every MCU reading (led: newer takes)
        events.csv             t, kind, label        kind: step (movement caption), sync (clap), baseline_start/_end
        meta.json              config, cameras, photodiode baseline (straight fiber), steps, counts
        sync.json              phone video alignment, written by sync.py
        shapes.npz             ML reconstruction / CV ground truth, written by your post-processing (see save_shapes)
        render/                output of render.py

    All times `t` are seconds since the take started, on one clock for cameras and sensor.

    Use from a notebook (post-processing):
        import sys; sys.path.append("../../data_collection/demo")
        from take import Take, save_shapes
        tk = Take("../../data/demo/<take>")
        tk.sensor["t"], tk.sensor["i1_pa"]            # numpy arrays
        for t, frames in tk.frames_at(tk.sensor["t"]):  # frames["l"], frames["r"] nearest at or before t
            ...
        save_shapes(tk.folder, t=times, pred=pred_xyz, truth=truth_xyz, units="mm")
"""

import csv
import json
from pathlib import Path

import cv2
import numpy as np

CAMS = ("l", "r")
VOLT_FIELDS = ["vref_uv"] + [f"vo{k}_uv" for k in range(1, 8)]  # always > 0 unless the ADC read failed
MAX_GAP = 0.5  # [s] no frame for longer than this: the camera was disconnected


class Take:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "meta.json").read_text())
        times = {k: [] for k in CAMS}
        with open(self.folder / "frames.csv", newline="", encoding="utf8") as f:
            for r in csv.DictReader(f):
                times.setdefault(r["cam"], []).append((int(r["idx"]), float(r["t"])))
        self.frame_times = {k: np.array([t for _, t in sorted(v)]) for k, v in times.items()}
        self.sensor = _read_numeric_csv(self.folder / "sensor.csv")
        bad = np.zeros(len(self.sensor.get("t", ())), bool)
        for c in VOLT_FIELDS:  # corrupted ADC readings (see mcu.is_corrupt): older takes recorded them too
            if c in self.sensor:
                bad |= self.sensor[c] <= 0
        self.corrupt_readings = int(bad.sum())
        self.sensor = {c: v[~bad] for c, v in self.sensor.items()}
        self.events = []
        p = self.folder / "events.csv"
        if p.exists():
            with open(p, newline="", encoding="utf8") as f:
                self.events = [(float(r["t"]), r["kind"], r["label"]) for r in csv.DictReader(f)]

    @property
    def fps(self):
        return self.meta.get("fps") or 30

    @property
    def baseline(self):
        """Mean photodiode currents [pA] of the straight fiber (i1..i7), or None."""
        return self.meta.get("baseline_i_pa")

    def span(self):
        """(start, end) in s where every camera that recorded anything has frames."""
        have = [k for k in CAMS if len(self.frame_times.get(k, ()))]
        if not have:
            raise ValueError(f"no frames in {self.folder}")
        return max(self.frame_times[k][0] for k in have), min(self.frame_times[k][-1] for k in have)

    def steps(self):
        """[(t, label)] of the movement steps, in order."""
        return [(t, label) for t, kind, label in self.events if kind == "step"]

    def step_at(self, t):
        """Label of the movement step running at time t, or ''."""
        label = ""
        for ts, lab in self.steps():
            if ts > t:
                break
            label = lab
        return label

    def event_times(self, kind):
        return [t for t, k, _ in self.events if k == kind]

    def reading_at(self, t):
        """(newest reading at or before t as {column: value}, its age in s), or (None, None)."""
        st = self.sensor.get("t", np.array([]))
        j = np.searchsorted(st, t, "right") - 1
        if j < 0:
            return None, None
        return {c: v[j] for c, v in self.sensor.items()}, t - st[j]

    def track(self, cam):
        return FrameTrack(self.folder / f"cam_{cam}.avi", self.frame_times.get(cam, np.array([])))

    def video(self, cam):
        return Video(self.folder / f"cam_{cam}.avi")

    def frames_at(self, times, cams=CAMS):
        """Yields (t, {cam: frame or None}) for increasing `times`: the newest frame at or before each t."""
        tracks = {k: self.track(k) for k in cams}
        try:
            for t in times:
                yield t, {k: tr.at(t)[0] for k, tr in tracks.items()}
        finally:
            for tr in tracks.values():
                tr.release()


class FrameTrack:
    """One camera's video, read forwards along a timeline."""

    def __init__(self, path, times):
        self.times = times
        self.cap = cv2.VideoCapture(str(path)) if len(times) else None
        self.i = -1
        self.frame = None

    def at(self, t):
        """(frame, its time) of the newest frame at or before t, or (None, None)."""
        while self.cap is not None and self.i + 1 < len(self.times) and self.times[self.i + 1] <= t:
            ok, f = self.cap.read()
            if not ok:  # video shorter than frames.csv (e.g. the app was killed)
                self.times = self.times[:self.i + 1]
                break
            self.i, self.frame = self.i + 1, f
        if self.i < 0 or t - self.times[self.i] > MAX_GAP:
            return None, None
        return self.frame, float(self.times[self.i])

    def release(self):
        if self.cap is not None:
            self.cap.release()


class Video:
    """Random access to the frames of a video file, cheap when reading forwards."""

    def __init__(self, path):
        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise OSError(f"can't open {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.i, self.frame, self.t = -1, None, None

    def get(self, i):
        """(frame, its timestamp in s) of frame i, or (None, None) past the end."""
        if i == self.i:
            return self.frame, self.t
        if self.i < i - 1 <= self.i + 60:  # a little ahead: decoding forwards beats seeking
            while self.i < i - 1 and self.cap.grab():
                self.i += 1
        elif i != self.i + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, i))
        ok, f = self.cap.read()
        if not ok:
            return None, None
        self.i, self.frame, self.t = i, f, self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        return self.frame, self.t

    def release(self):
        self.cap.release()


class PhoneTrack:
    """The phone video along the take's timeline: phone time = take time + offset."""

    def __init__(self, path, offset):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise OSError(f"can't open {path}")
        self.offset = offset
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        n = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        self.duration = n / self.fps if n > 0 else float("inf")
        self.cur = self.nxt = None  # (frame, phone time)
        self.started = False

    def _read(self):
        ok, f = self.cap.read()
        return (f, self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000) if ok else None

    def at(self, t):
        """Phone frame showing take time t (newest at or before it), or None outside the video."""
        p = t + self.offset
        if p < 0 or p > self.duration:
            return None
        if not self.started:
            self.started = True
            if p > 2:  # skip most of the lead-in without decoding it
                self.cap.set(cv2.CAP_PROP_POS_MSEC, (p - 1) * 1000)
            self.nxt = self._read()
        while self.nxt is not None and self.nxt[1] <= p + 1e-6:
            self.cur, self.nxt = self.nxt, self._read()
        return None if self.cur is None else self.cur[0]

    def release(self):
        self.cap.release()


def realtime(times, fn, latency=None, policy="latest"):
    """Emulate running `fn` live, one run at a time, on samples arriving at `times` (increasing, s).

    A run can only start once the previous one is done, so samples that arrive while it's busy are
    skipped, and each result is ready `latency` after its run started.
      policy "latest"  when it's free again, start on the newest sample that has arrived (a live loop
                       that always grabs the newest data). Samples at 5 Hz with 0.25 s per run: 4 of
                       every 5 samples run, the 5th is dropped.
      policy "drop"    skip everything that arrived while busy and wait for the next new sample
                       (5 Hz samples, 0.25 s per run: every other sample runs).
    `latency`: seconds per run, a number or fn(i) -> s. Default: fn's measured time on this computer,
    which is only realistic if fn does everything the live system would (features, model, ...).

    Calls fn(i) only for the samples that run, and returns [(i, t_start, t_done, result)];
    show each result at t_done.
    """
    import time

    times = np.asarray(times, float)
    out, free, i = [], -np.inf, 0
    while i < len(times):
        if times[i] >= free:  # idle when the sample arrives: start right away
            start = times[i]
        elif policy == "latest":  # busy: once free, take the newest sample that has arrived by then
            i = int(np.searchsorted(times, free, "right")) - 1
            start = free
        elif policy == "drop":  # busy: skip what arrived meanwhile, wait for the next sample
            i = int(np.searchsorted(times, free, "left"))
            continue
        else:
            raise ValueError(f"unknown policy {policy!r}")
        t0 = time.perf_counter()
        res = fn(i)
        took = time.perf_counter() - t0
        d = took if latency is None else (latency(i) if callable(latency) else float(latency))
        free = start + d
        out.append((i, start, free, res))
        i += 1
    return out


def save_shapes(folder, t, pred=None, truth=None, units="px", t_truth=None):
    """Save the 3D shapes for render.py as <folder>/shapes.npz.

    t       (N,) take times [s] of the ML outputs
    pred    (N, P, 3) ML reconstruction, points along the fiber clamp -> tip, z up (NaN where missing)
    truth   (N, Q, 3) CV ground truth at the same times (the synced comparison), or at `t_truth`
    units   axis unit for the plot labels
    """
    out = {"t": np.asarray(t, float), "units": np.array(units)}
    if pred is not None:
        out["pred"] = np.asarray(pred, float)
    if truth is not None:
        out["truth"] = np.asarray(truth, float)
        if t_truth is not None:
            out["t_truth"] = np.asarray(t_truth, float)
    np.savez_compressed(Path(folder) / "shapes.npz", **out)


def load_shapes(path):
    """{"pred": (t, xyz) or None, "truth": (t, xyz) or None, "units": str} from a shapes.npz."""
    d = np.load(path)
    t = d["t"]
    return {"pred": (t, d["pred"]) if "pred" in d else None,
            "truth": (d["t_truth"] if "t_truth" in d else t, d["truth"]) if "truth" in d else None,
            "units": str(d["units"]) if "units" in d else ""}


def _read_numeric_csv(path):
    """{column: float array} of a csv with a header; empty cells are nan (e.g. led with older firmware), rows that
    don't parse (a partial last line) are skipped."""
    with open(path, newline="", encoding="utf8") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = []
        for r in rd:
            try:
                if len(r) == len(header):
                    rows.append([float(x) if x != "" else np.nan for x in r])
            except ValueError:
                continue
    arr = np.array(rows, float).reshape(-1, len(header))
    return {h: arr[:, i] for i, h in enumerate(header)}
