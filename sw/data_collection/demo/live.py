"""
    Live demo: the ML reconstruction in real time, from every MCU reading, as a 3D plot and drawn
    onto both camera images. Optionally the CV ground truth too, computed live from the cameras.

        +-------------------------------+-----------------+
        |  3D: ML reconstruction        |  Camera L       |
        |  (+ CV ground truth)          |  + shapes drawn |
        |  photodiodes vs baseline      +-----------------+
        |                               |  Camera R       |
        +-------------------------------+-----------------+

    The ML (bundle CNN of demo.ipynb, run in numpy) takes well under a millisecond per reading, so
    it keeps up with the MCU. The CV takes ~0.5 s per camera frame, so it runs in worker processes
    (one per camera of a frame pair) on the newest frames: it never slows the ML or the display,
    it lags the live view by about its run time, and it is off until you turn it on (--cv or c).
    Turning it on first matches the cameras to the calibration (~5 s, fiber hanging straight).

    Needs final_pipeline_out/demo_calibration/ (bspline_export.ipynb + one run of demo.ipynb). The
    ML needs nothing beyond requirements.txt; the CV also needs scipy and scikit-image.

    Keys:
      b        baseline: hold the fiber straight, then press b (averages BASELINE_S s); the ML needs it
      c        CV ground truth on / off
      a        match the cameras to the calibration again (if a camera moved; needs scipy + scikit-image)
      v        shapes on the camera images on / off
      r        start / stop a take (as record.py; the live shapes are saved to shapes_live.npz)
      n / k    next movement step / sync marker, during a take (as record.py)
      f        full screen on / off
      p / o    MCU commands, as in the grid capture app
      q / ESC  quit

    Run from sw/data_collection:
      python demo/live.py                         last used cameras / port (see record.py)
      python demo/live.py --cv                    with the CV ground truth from the start
      python demo/live.py --replay ../data/demo/<take> --cv    a recorded take instead of the rig
"""

import argparse
import multiprocessing
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from common import FONT, add_device_args, cam, esp, fit, label, message, open_devices
from led_warmup import load_warmup, warmup_left
from models import CAL_DIR, BundleCnn, Projector, led_scale, load_calibration
from recorder import Recorder
from render import HEX_PRED, HEX_TRUTH, Plot3D

BASELINE_S = 3.0
HOLD = 2.0          # [s] a shape older than this isn't shown (stalled MCU / CV)
ALIGN_FRAMES = 15   # frames per camera, over ALIGN_S, for matching the cameras to the calibration
ALIGN_S = 3.0
W, H = 1600, 720    # window without the status bar: 3D panel PW x H, cameras (W - PW) x H / 2 each
PW = 960
CH = H // 2
SPIN_FPS = 8        # --spin: 3D redraws per second (matplotlib takes ~50 ms each, which the cameras wait for)


def bgr(hex_color):
    return tuple(int(hex_color[i:i + 2], 16) for i in (5, 3, 1))


C_PRED, C_TRUTH = bgr(HEX_PRED), bgr(HEX_TRUTH)


# ----------------------------------------------------------------------------- live CV in worker processes
class LiveCV:
    """CV ground truth from the newest frames, in worker processes. States: off, aligning, ready, error.

    Each frame pair is two jobs (left, right) run side by side; with `workers` processes, workers // 2 pairs are
    in flight at once. When a worker is free, it gets the newest frames ("latest" policy, as take.realtime)."""

    def __init__(self, cams, cal_dir, workers=2):
        self.cams, self.cal_dir, self.workers = cams, cal_dir, max(2, workers)
        self.state, self.note = "off", ""
        self.align = None       # fiber_cv.align_cameras() result
        self.pool = None
        self.jobs = []          # [(t capture (monotonic), {cam: future})]
        self.latest = None      # dict(t, done, xyz, length, frac, problem)
        self.rate = deque(maxlen=10)  # completion times, for shapes/s
        self.fails = 0          # frame pairs since the last valid shape
        self.align_note = ""    # alignment warning, kept on screen
        self.fc = None

    def _import(self):
        if self.fc is None:
            try:
                import fiber_cv
            except ImportError as e:
                raise RuntimeError(f"CV needs scipy and scikit-image ({e.name} missing): "
                                   "pip install scipy scikit-image") from e
            self.fc = fiber_cv
            fiber_cv.load(self.cal_dir)
        return self.fc

    def start(self, realign=False):
        if any(isinstance(c, cam.MirrorCamera) for c in self.cams.values()):
            self.state, self.note = "error", ("CV needs two cameras, but both views are the same device: "
                                              "check --list and pass --cam0 / --cam1")
            return
        try:
            self._import()
        except RuntimeError as e:
            self.state, self.note = "error", str(e)
            return
        if self.pool is None:
            self.pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"),
                                            initializer=self.fc.load, initargs=(self.cal_dir,))
        if self.align is None or realign:
            self.state, self.note = "aligning", "matching the cameras to the calibration..."
            threading.Thread(target=self._align, daemon=True).start()
        else:
            self.state, self.note = "ready", ""

    def _align(self):
        frames = {k: [] for k in self.cams}
        for _ in range(ALIGN_FRAMES):
            for k, c in self.cams.items():
                f = c.latest()
                if f is not None:
                    frames[k].append(f)
            time.sleep(ALIGN_S / ALIGN_FRAMES)
        if any(len(v) < 3 for v in frames.values()):
            self.state, self.note = "error", "camera alignment: no frames from a camera"
            return
        try:
            al = self.fc.align_cameras(frames)
        except Exception as e:  # noqa: BLE001  (SIFT / least squares on a bad image)
            self.state, self.note = "error", f"camera alignment failed: {e}"
            return
        self.align = al
        bad = [k for k, ok in al["trusted"].items() if not ok]
        swapped = " (cameras swapped)" if al["cam_map"]["l"] == "r" else ""
        print(f"cameras aligned{swapped}, which is which from {al['how']}: " + ", ".join(
            f"{k} residual {al['residual'][k]:.1f} px, turn {al['turn_deg'][k]:.1f} deg, {al['inliers'][k]} matches"
            + ("" if al["trusted"][k] else " -> not trusted, taken as unmoved") for k in al["residual"]))
        self.align_note = (f"camera {', '.join(bad).upper()}: rig not matched to the calibration (scene changed?), "
                           "assumed unmoved" if bad else "")
        self.note = self.align_note or f"cameras matched to the calibration{swapped}"
        if self.state == "aligning":
            self.state = "ready"

    def stop(self):
        self.state, self.jobs = "off", []
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
            self.pool = None

    def poll(self):
        """Collect finished shapes and start new ones. Returns True when a new shape arrived."""
        new = False
        for job in [j for j in self.jobs if all(f.done() for f in j[1].values())]:
            self.jobs.remove(job)
            t, futs = job
            try:
                cls = dict(f.result() for f in futs.values())
                xyz, length, frac, problem = self.fc.shape(cls["l"], cls["r"])
            except RuntimeError as e:  # segmentation failed (fiber / cap not found, ...)
                xyz, length, frac, problem = None, np.nan, np.nan, str(e)
            except Exception as e:  # noqa: BLE001  (a worker died, the pool was shut down)
                xyz, length, frac, problem = None, np.nan, np.nan, f"{type(e).__name__}: {e}"
            done = time.monotonic()
            self.rate.append(done)
            self.fails = 0 if xyz is not None and not problem else self.fails + 1
            if xyz is not None and not problem:
                if self.latest is None or t > self.latest["t"]:
                    self.latest = dict(t=t, done=done, xyz=xyz, length=length, frac=frac)
                    new = True
            self.note = problem or self.align_note
        if self.state == "ready" and len(self.jobs) < self.workers // 2:
            frames = {k: c.latest() for k, c in self.cams.items()}
            if all(f is not None for f in frames.values()):
                t = time.monotonic()
                try:
                    self.jobs.append((t, {k: self.pool.submit(self.fc.segment_view, f, k, self.align, self.cal_dir)
                                          for k, f in frames.items()}))
                except BrokenProcessPool:
                    self.stop()
                    self.state, self.note = "error", "CV worker processes died: press c twice to restart them"
        return new

    def per_s(self):
        r = [x for x in self.rate if time.monotonic() - x < 5]
        return (len(r) - 1) / (r[-1] - r[0]) if len(r) > 1 and r[-1] > r[0] else 0.0


# ----------------------------------------------------------------------------- a recorded take instead of the rig
class ReplayClock:
    def __init__(self, take, speed=1.0):
        self.start, self.end = take.span()
        self.speed, self.t0 = speed, time.monotonic()

    def take_time(self):
        """Time in the take, looping at the end."""
        return self.start + ((time.monotonic() - self.t0) * self.speed) % (self.end - self.start)


class ReplayCamera:
    """One camera of a recorded take, played along `clock`, with the Camera interface live.py uses."""

    def __init__(self, take, key, clock):
        self.take, self.key, self.clock = take, key, clock
        self.label, self.idx, self.name = f"replay {key}", -1, str(take.folder.name)
        self._frame, self._t = None, 0.0
        self._lock, self._stop = threading.Lock(), threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        track, last = None, np.inf
        while not self._stop.is_set():
            t = self.clock.take_time()
            if t < last:  # start, or looped
                if track is not None:
                    track.release()
                track, shown = self.take.track(self.key), None
            last = t
            frame, ft = track.at(t)
            if frame is not None and ft != shown:
                shown = ft
                with self._lock:
                    self._frame, self._t = frame, time.monotonic()
            self._stop.wait(0.005)
        track.release()

    def latest(self, max_age=0.5):
        with self._lock:
            if self._frame is None or time.monotonic() - self._t > max_age:
                return None
            return self._frame.copy()

    def add_listener(self, fn):
        pass

    def remove_listener(self, fn):
        pass

    def release(self):
        self._stop.set()


class ReplayMcu:
    """The MCU readings of a recorded take, played along `clock`, with the Mcu interface live.py uses."""

    def __init__(self, take, clock):
        self.take, self.clock = take, clock
        self.latest, self.latest_t = None, 0.0
        self.history = deque(maxlen=esp.HISTORY)
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        st = self.take.sensor["t"]
        j, last = 0, np.inf
        while not self._stop.is_set():
            t = self.clock.take_time()
            if t < last:
                j = int(np.searchsorted(st, t, "right"))
            last = t
            while j < len(st) and st[j] <= t:
                self.latest = {c: (int(v[j]) if c in ("led", "led_ms") else v[j])   # as the MCU's readings;
                               for c, v in self.take.sensor.items() if not np.isnan(v[j])}  # nan: not recorded
                self.latest_t = time.monotonic()
                self.history.append((self.latest_t, self.latest))
                j += 1
            self._stop.wait(0.005)

    def recent(self, since):
        return [item for item in list(self.history) if item[0] > since]

    def send_cmd(self, cmd):
        pass

    def health(self):
        return ""

    def add_listener(self, fn):
        pass

    def remove_listener(self, fn):
        pass

    def close(self):
        self._stop.set()


# ----------------------------------------------------------------------------- drawing
def draw_shape(panel, px, frame_shape, color, thickness):
    """Raw-image pixels `px` of a shape as a line on `panel` (the frame scaled by common.fit)."""
    if len(px) < 2:
        return
    fh, fw = frame_shape[:2]
    ph, pw = panel.shape[:2]
    k = min(pw / fw, ph / fh)
    off = np.array([(pw - fw * k) / 2, (ph - fh * k) / 2])
    pts = np.round((px * k + off) * 4).astype(np.int32)  # 2 bits of sub-pixel precision
    cv2.polylines(panel, [pts.reshape(-1, 1, 2)], False, (0, 0, 0), thickness + 2, cv2.LINE_AA, shift=2)
    cv2.polylines(panel, [pts.reshape(-1, 1, 2)], False, color, thickness, cv2.LINE_AA, shift=2)
    cv2.circle(panel, tuple(pts[-1]), 4 * (thickness + 2), color, -1, cv2.LINE_AA, shift=2)


def fmt_s(s):
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min"


def take_start_baseline(take, margin=0.5):
    """demo.ipynb's default reference: mean currents before the first movement step, else the recorded one."""
    st, steps = take.sensor["t"], take.steps()
    straight = st < steps[0][0] - margin if steps else np.zeros(len(st), bool)
    if straight.sum() >= 4:
        return [float(take.sensor[f][straight].mean()) for f in cam.PD_FIELDS], "take start (replay)"
    return take.baseline, "recorded with 'b' (replay)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_device_args(ap)
    ap.add_argument("--cv", action="store_true", help="Start with the CV ground truth on (else: c)")
    ap.add_argument("--cv-workers", type=int, default=2,
                    help="CV processes (default 2: both cameras of a frame pair side by side; 4 runs two pairs "
                         "at once, for more shapes per second on a computer with the cores)")
    ap.add_argument("--cal", type=Path, default=CAL_DIR, help="Calibration + model folder (default: %(default)s)")
    ap.add_argument("--smooth", type=int, default=1, help="ML input = mean of the newest N readings (default 1)")
    ap.add_argument("--range", type=float, help="3D view: half-width [mm] (default: 0.6 x fiber length)")
    ap.add_argument("--spin", type=float, default=0.0, help="Rotate the 3D view by this many deg/s")
    ap.add_argument("--replay", metavar="TAKE", help="Play a recorded take instead of the cameras and MCU")
    ap.add_argument("--speed", type=float, default=1.0, help="Replay speed (default 1)")
    ap.add_argument("--led", type=int, help="LED setting of the readings, for firmware that doesn't report it (1064: "
                                            "training light, 1255: same colour at full); readings at full are "
                                            "converted with led_correction.json (demo/led_calibration.py)")
    a = ap.parse_args()

    cal = load_calibration(a.cal)
    model = BundleCnn(a.cal)
    warmup = load_warmup(a.cal)
    print(f"ML: bundle CNN {model.path.name}, trained on {model.info.get('trained_on')} at LED {model.train_led}")

    baseline, baseline_src, baseline_led = None, None, None
    if a.replay:
        from take import Take
        tk = Take(a.replay)
        clock = ReplayClock(tk, a.speed)
        cams = {k: ReplayCamera(tk, k, clock) for k in ("l", "r")}
        mcu = ReplayMcu(tk, clock) if len(tk.sensor.get("t", ())) else None
        cfg = {"fps": tk.fps, "steps": ",".join(tk.meta.get("steps", []))}
        baseline, baseline_src = take_start_baseline(tk)
        print(f"Replaying {tk.folder} ({clock.end - clock.start:.0f} s, looping); baseline: {baseline_src}")
    else:
        opened = open_devices(a)
        if opened is None:  # --list
            return
        cfg, cams, mcu = opened
    if a.baseline:
        baseline, baseline_src = cam.load_baseline(a.baseline), str(Path(a.baseline).resolve())
        print(f"Baseline from {a.baseline}" if baseline else f"ERROR: no readings in {a.baseline}")
    steps = [s.strip() for s in cfg["steps"].split(",") if s.strip()]

    fiber_len = cal["FIBER_LEN_MM"]
    plot = Plot3D(PW, H, None, limits=((0, 0, -fiber_len / 2), a.range or 0.6 * fiber_len), units="mm",
                  legend={"truth": "CV ground truth (live)", "pred": "ML reconstruction (live)"})
    projector = Projector(cal)
    cv_live = LiveCV(cams, a.cal, a.cv_workers)
    if a.cv:
        cv_live.start()

    ml = None                         # dict(t reading (monotonic), done, xyz, took)
    led_note = ""
    ml_hist = deque(maxlen=200)       # (t reading, xyz): the ML at the moment of a CV frame, for the tip error
    ml_rate = deque(maxlen=10)
    last_reading = 0.0
    overlay, fullscreen = True, False
    capturing = None                  # time.monotonic() the running baseline capture started
    recorder, step, live_log = None, 0, None
    msg, msg_t = "", 0.0
    plot_key, plot_img = None, None
    t_start = time.monotonic()
    win = "Live demo"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(win, W, H + 40)

    def say(text):
        nonlocal msg, msg_t
        msg, msg_t = text, time.monotonic()
        print(text)

    def meta():
        return {"config": cfg, "steps": steps, "sensor_fields": [*esp.FIELDNAMES, "led", "led_ms"],
                "baseline_i_pa": baseline,
                "baseline_source": baseline_src, "baseline_led": baseline_led, "live": True,
                "led": (mcu.latest or {}).get("led", a.led) if mcu else None,
                "cams": {k: {"label": c.label, "idx": c.idx, "name": c.name} for k, c in cams.items()}}

    def save_live(rec, log):
        """The shapes shown live, as <take>/shapes_live.npz for render.py --shapes (t: when each was shown)."""
        out = {"units": np.array("mm")}
        if log["pred"]:
            out.update(t=[x[0] for x in log["pred"]], pred=[x[2] for x in log["pred"]],
                       t_reading=[x[1] for x in log["pred"]])
        if log["truth"]:
            out.update(t_truth=[x[0] for x in log["truth"]], truth=[x[2] for x in log["truth"]],
                       t_capture_truth=[x[1] for x in log["truth"]])
            if not log["pred"]:  # render.py takes the truth's times from t_truth, but needs a t
                out["t"] = out["t_truth"]
        if len(out) > 1:
            np.savez_compressed(rec.folder / "shapes_live.npz", **{k: np.asarray(v) for k, v in out.items()})
            say(f"live shapes saved: {len(log['pred'])} ML, {len(log['truth'])} CV")

    try:
        while True:
            now = time.monotonic()

            # ML on every new reading
            if mcu and mcu.latest is not None and mcu.latest_t != last_reading:
                last_reading = mcu.latest_t
                led = mcu.latest.get("led", a.led)
                led_note = led_scale(led, model.led_correction, train=model.train_led)[1]
                if baseline and baseline_led is not None and led != baseline_led:
                    led_note = f"LED is {led}, the baseline was taken at {baseline_led}: press b"
                elif baseline:
                    t0 = time.perf_counter()
                    rows = [r for _, r in list(mcu.history)[-max(1, a.smooth):] if r.get("led", a.led) == led]
                    cur = np.mean([[r[f] for f in model.current_cols] for r in rows or [mcu.latest]], axis=0)
                    xyz = model.shape(model.features(cur, baseline, led))
                    took = time.perf_counter() - t0
                    ml = dict(t=last_reading, done=time.monotonic(), xyz=xyz, took=took)
                    ml_hist.append((last_reading, xyz))
                    ml_rate.append(last_reading)
                    if recorder:
                        live_log["pred"].append((ml["done"] - recorder.t0, last_reading - recorder.t0, xyz))

            # CV
            if cv_live.state != "off" and cv_live.poll():
                cvr = cv_live.latest
                if recorder:
                    live_log["truth"].append((cvr["done"] - recorder.t0, cvr["t"] - recorder.t0, cvr["xyz"]))
            if cv_live.align is not None and projector.rot is not cv_live.align["rot"]:
                projector = Projector(cal, cv_live.align["cam_map"], cv_live.align["rot"])

            # shapes to show: none if stale
            shown = {"pred": ml["xyz"] if ml and now - ml["t"] < HOLD else None,
                     "truth": None}
            cvr = cv_live.latest if cv_live.state != "off" else None
            if cvr is not None and now - cvr["done"] < HOLD:
                shown["truth"] = cvr["xyz"]

            # 3D panel, redrawn only when something changed
            azim = -60 + a.spin * round((now - t_start) * SPIN_FPS) / SPIN_FPS
            key = (id(shown["pred"]), id(shown["truth"]), round(azim, 1))
            if key != plot_key:
                info = []
                if shown["truth"] is not None:
                    # tip error against the ML of the reading closest to the CV frames' moment
                    near = min(ml_hist, key=lambda h: abs(h[0] - cvr["t"]), default=None)
                    if near is not None and abs(near[0] - cvr["t"]) < 0.5:
                        info.append(f"tip error {np.linalg.norm(near[1][-1] - cvr['xyz'][-1]):.1f} mm "
                                    "(ML vs CV, same moment)")
                    info.append(f"CV {cvr['done'] - cvr['t']:.1f} s behind")
                plot_key, plot_img = key, plot.draw(shown, azim, "   ".join(info))
            left = plot_img.copy()
            if mcu:
                cam.draw_photodiodes(left, mcu.latest, now - mcu.latest_t, baseline, x0=10, y0=10,
                                     warn=mcu.health())

            # cameras, with the shapes drawn on them
            panels = []
            for k, c in cams.items():
                f = c.latest()
                if f is None:
                    panels.append(message(W - PW, CH, f"{c.label}: no frame"))
                    continue
                p = fit(f, W - PW, CH)
                if overlay:
                    for sk, color, th in (("truth", C_TRUTH, 3), ("pred", C_PRED, 2)):
                        if shown[sk] is not None:
                            draw_shape(p, projector(shown[sk], k), f.shape, color, th)
                name = {"l": "Camera L", "r": "Camera R"}[k]
                if cv_live.align and cv_live.align["cam_map"][k] != k:
                    name += f" (calibrated {cv_live.align['cam_map'][k].upper()})"
                label(p, name, 8, CH - 8, 0.5, anchor="bl")
                panels.append(p)
            img = cv2.hconcat([left, cv2.vconcat(panels)])

            # finish a baseline capture
            if capturing is not None and now - capturing >= BASELINE_S:
                rows = mcu.recent(capturing)
                levels = [r.get("led", a.led) for _, r in rows]
                baseline_led = max(set(levels), key=levels.count) if rows else None
                rows = [(t, r) for (t, r), lv in zip(rows, levels) if lv == baseline_led]
                if len(rows) >= 2:
                    baseline = cam.baseline_of([r for _, r in rows])
                    baseline_src = f"captured {datetime.now().isoformat(timespec='seconds')} ({len(rows)} readings)"
                    if recorder:
                        recorder.mark("baseline_end", t=now)
                        recorder.set_baseline(baseline, baseline_src)
                    left, _ = warmup_left(rows[-1][1], warmup)
                    say(f"baseline set from {len(rows)} readings" + (
                        f", but the LED is still warming up: it will drift, take it again in {fmt_s(left)}"
                        if left else ""))
                else:
                    say("baseline failed: no MCU readings")
                capturing = None

            # status bar
            bar = []
            if recorder:
                cur = f"step {step}/{len(steps)} {steps[step - 1]}" if step else "ready"
                nxt = f"n: {steps[step]}" if step < len(steps) else "r to stop"
                bar.append(f"REC {recorder.elapsed:4.0f}s | {cur} | {nxt}")
            if capturing is not None:
                bar.append(f"hold straight... {BASELINE_S - (now - capturing):.1f}s")
            elif not mcu:
                bar.append("no MCU")
            elif baseline is None:
                bar.append("no baseline: hold the fiber straight, press b")
            elif ml:
                r = [x for x in ml_rate if now - x < 5]
                hz = (len(r) - 1) / (r[-1] - r[0]) if len(r) > 1 and r[-1] > r[0] else 0
                bar.append(f"ML {ml['took'] * 1e3:.1f} ms, {hz:.1f}/s")
            if led_note and led_note != "LED level unknown":
                bar.append(led_note)
            left, measured = warmup_left(mcu.latest if mcu else None, warmup)
            if left:
                bar.append(f"LED warming up: ~{fmt_s(left)} left" + ("" if measured else " (not measured: "
                                                                            "demo/led_warmup.py)"))
            if cv_live.state == "off":
                bar.append("CV off (c)")
            elif cv_live.state == "aligning":
                bar.append("CV: matching cameras...")
            elif cv_live.state == "error":
                bar.append("CV error")
            elif shown["truth"] is None and cv_live.fails:
                bar.append(f"CV: last {cv_live.fails} frame pairs failed")
            else:
                lag = f", {cvr['done'] - cvr['t']:.1f} s behind" if cvr else ""
                bar.append(f"CV {cv_live.per_s():.1f}/s{lag}")
            if cv_live.state != "off" and cv_live.note:
                bar.append(cv_live.note)
            if now - msg_t < 3:
                bar.append(msg)
            bar_img = np.zeros((40, W, 3), np.uint8)
            cv2.putText(bar_img, "  |  ".join(bar), (10, 27), FONT, 0.55,
                        (80, 80, 255) if recorder else (255, 255, 255), 1, cv2.LINE_AA)
            keys = "b baseline  c CV  v overlay  r take  f full screen  q quit"
            label(img, keys, PW - 8, H - 8, 0.45, anchor="br")
            img = cv2.vconcat([img, bar_img])
            if recorder:
                cv2.circle(img, (PW - 25, 25), 10, (0, 0, 255), -1)
                if step:
                    label(img, steps[step - 1], PW // 2, H - 50, 1.2, anchor="bc")

            cv2.imshow(win, img)
            k = cv2.waitKeyEx(1)
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == -1:
                continue
            ch = chr(k & 0xFF).lower() if k < 256 else ""
            if ch == "q" or k == 27:
                break
            elif ch == "c":
                if cv_live.state == "off":
                    cv_live.start()
                    say("CV on" + (f": {cv_live.note}" if cv_live.state == "error" else ""))
                else:
                    cv_live.stop()
                    say("CV off")
            elif ch == "a":
                cv_live.start(realign=True)
                if cv_live.state == "error":
                    say(cv_live.note)
            elif ch == "v":
                overlay = not overlay
            elif ch == "f":
                fullscreen = not fullscreen
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            elif ch == "b":
                if not mcu:
                    say("no MCU connected")
                elif capturing is None:
                    capturing = now
                    if recorder:
                        recorder.mark("baseline_start", t=now)
            elif ch == "r":
                if a.replay:
                    say("no recording while replaying a take")
                elif recorder:
                    recorder.stop()
                    save_live(recorder, live_log)
                    say(f"take saved: {recorder.folder}")
                    recorder = None
                else:
                    folder = Path(cfg["out"]) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                    recorder = Recorder(folder, cams, mcu, meta(), cfg["fps"])
                    step, live_log = 0, {"pred": [], "truth": []}
                    if capturing is not None:
                        recorder.mark("baseline_start", t=capturing)
                    say(f"recording {folder}")
            elif ch == "n" and recorder and step < len(steps):
                recorder.mark("step", steps[step])
                step += 1
            elif ch == "k":
                if recorder:
                    say(f"sync marker at {recorder.mark('sync'):.2f}s")
                else:
                    say("sync markers are only saved during a take")
            elif ch in ("p", "o") and mcu:
                mcu.send_cmd(ch)
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        if recorder:
            recorder.stop()
            save_live(recorder, live_log)
        cv_live.stop()
        for c in cams.values():
            c.release()
        if mcu:
            mcu.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
