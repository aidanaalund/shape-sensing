"""
    Render a recording (made with `r` in the capture app) to a video, with overlays such as ML
    inference and CV ground truth drawn on top. The overlays rerun on the raw recording, so the
    footage can be rendered again whenever the pipeline changes.

    Modes (see overlays.py):
      --mode fast    each overlay updates as often as it can (ML stays live, CV lags behind)
      --mode sync    all overlays run on the same sample and update together
    Timing:
      --timing live     results appear after the time they took to compute, as they would live
      --timing offline  every overlay runs on every output frame with no latency (slow with CV,
                        but ground truth on every frame; fast and sync then look the same)

    Examples (from sw/data_collection):
      python app/replay.py ../data/experimental/<exp>/recordings/<ts>
      python app/replay.py <recording> --overlay ../data_processing/live/ml_overlay.py:MlOverlay \\
          --overlay ../data_processing/live/cv_overlay.py:CvOverlay --mode sync --out demo.mp4
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

try:
    from . import grid_capture as cam  # python -m app.replay
    from . import overlays as ovl
except ImportError:
    import grid_capture as cam  # python app/replay.py
    import overlays as ovl

MAX_GAP = 0.5  # [s] a camera with no frame for longer than this was disconnected: show a placeholder


class FrameTrack:
    """One camera's video, read forwards in step with the output timeline."""

    def __init__(self, path, times):
        self.times = times
        self.cap = cv2.VideoCapture(str(path)) if len(times) else None
        self.i = -1  # index of the frame in self.frame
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


def load_recording(folder):
    """(meta, {cam: frame times}, sensor columns {"t": array, field: array})."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    times = {k: [] for k in ovl.CAMS}
    with open(folder / "frames.csv", newline="", encoding="utf8") as f:
        for r in csv.DictReader(f):
            times.setdefault(r["cam"], []).append((int(r["idx"]), float(r["t"])))
    times = {k: np.array([t for _, t in sorted(v)]) for k, v in times.items()}
    with open(folder / "sensor.csv", newline="", encoding="utf8") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = []
        for r in rd:
            try:
                rows.append([float(x) for x in r])
            except ValueError:
                continue  # partial last line
    arr = np.array(rows, float).reshape(-1, len(header))
    sensor = {h: arr[:, i] for i, h in enumerate(header)}
    return meta, times, sensor


def placeholder(shape, text):
    img = np.zeros(shape, np.uint8)
    s = shape[1] / 1000
    cv2.putText(img, text, (int(40 * s), shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2 * s, (0, 0, 255),
                max(1, int(3 * s)))
    return img


def open_writer(path, fps, size):
    fourcc = "MJPG" if path.suffix.lower() == ".avi" else "mp4v"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
    if not w.isOpened():
        raise SystemExit(f"ERROR: can't write {path} (try --out with .avi)")
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", help="Recording folder (<experiment>/recordings/<timestamp>)")
    ap.add_argument("--overlay", action="append", default=[], metavar="FILE.py:CLASS", help="Overlay (repeatable)")
    ap.add_argument("--mode", choices=ovl.MODES, default="fast", help="Overlay scheduling (default: fast)")
    ap.add_argument("--timing", choices=("live", "offline"), default="live", help="Latency emulation (default: live)")
    ap.add_argument("--out", help="Output video, .mp4 or .avi (default: <recording>/replay_<mode>_<timing>.mp4)")
    ap.add_argument("--width", type=int, default=1920, help="Output width in px (default: 1920)")
    ap.add_argument("--fps", type=float, help="Output frame rate (default: the recording's)")
    ap.add_argument("--start", type=float, default=0.0, help="Start at this many seconds into the recording")
    ap.add_argument("--end", type=float, help="Stop at this many seconds into the recording")
    ap.add_argument("--no-hud", dest="hud", action="store_false", help="Only the cameras and overlay drawings")
    ap.add_argument("--show", action="store_true", help="Show the frames while rendering (q to stop)")
    a = ap.parse_args()

    folder = Path(a.recording)
    meta, times, sensor = load_recording(folder)
    meta = {**meta, "source": "replay", "recording": str(folder)}
    fps = a.fps or meta.get("fps") or 30
    baseline = meta.get("baseline_i_pa")
    cfg = meta.get("config", {})
    shape = (cfg.get("height", 1080), cfg.get("width", 1920), 3)

    have = [k for k in ovl.CAMS if len(times.get(k, []))]
    if not have:
        raise SystemExit(f"ERROR: no frames in {folder}")
    t0 = max(a.start, max(times[k][0] for k in have))
    t1 = min(times[k][-1] for k in have)
    if a.end is not None:
        t1 = min(t1, a.end)
    if t1 <= t0:
        raise SystemExit(f"ERROR: nothing to render between {t0:.2f}s and {t1:.2f}s")
    n = int((t1 - t0) * fps) + 1

    overlays = [ovl.load_overlay(spec, meta) for spec in a.overlay]
    runner = ovl.ReplayRunner(overlays, a.mode, a.timing)
    tracks = {k: FrameTrack(folder / f"cam_{k}.avi", times.get(k, np.array([]))) for k in ovl.CAMS}
    out = Path(a.out) if a.out else folder / (f"replay_{a.mode}_{a.timing}.mp4" if overlays else "replay.mp4")
    st = sensor.get("t", np.array([]))

    def scale(w, h):  # fixed output width, even dimensions for the video codec
        fx = a.width / w
        return fx, 2 * round(h * fx / 2) / h

    print(f"Rendering {t1 - t0:.1f}s ({n} frames at {fps:g} fps) of {folder}"
          + (f" with {', '.join(o.name for o in overlays)} ({a.mode}, {a.timing} timing)" if overlays else ""))
    writer, size = None, None
    wall0 = last_print = time.perf_counter()
    try:
        for i in range(n):
            t = t0 + i / fps
            got = {k: tracks[k].at(t) for k in ovl.CAMS}

            def sample(needs_frames, window, t=t, got=got):
                frames, frame_t = {}, {}
                if needs_frames:
                    for k, (f, ft) in got.items():
                        frames[k], frame_t[k] = (None if f is None else f.copy()), ft
                j0, j1 = np.searchsorted(st, t - window, "right"), np.searchsorted(st, t, "right")
                return ovl.Sample(t=t, frames=frames, frame_t=frame_t,
                                  readings={c: v[j0:j1] for c, v in sensor.items()}, baseline=baseline, meta=meta)

            runner.step(t, sample)
            fl, fr = got["l"][0], got["r"][0]
            ref = fl if fl is not None else fr
            fl = fl if fl is not None else placeholder(ref.shape if ref is not None else shape, "LEFT cam: no frame")
            fr = fr if fr is not None else placeholder(ref.shape if ref is not None else shape, "RIGHT cam: no frame")
            view = ovl.compose(fl, fr, scale)
            lines = runner.draw(view, t)
            img = view.img
            if a.hud:
                if len(st):  # recorded with the MCU connected
                    j = np.searchsorted(st, t, "right") - 1
                    reading = {c: v[j] for c, v in sensor.items()} if j >= 0 else None
                    cam.draw_photodiodes(img, reading, t - st[j] if j >= 0 else 0.0, baseline)
                cv2.rectangle(img, (0, img.shape[0] - 40), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
                hud = f"t {t:6.2f}s   {meta.get('started', '')}"
                if overlays:
                    hud += f"   overlays: {a.mode}, {a.timing} timing"
                cv2.putText(img, hud, (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                ovl.draw_corner_lines(img, lines)
            if writer is None:
                size = (img.shape[1], img.shape[0])
                writer = open_writer(out, fps, size)
            if (img.shape[1], img.shape[0]) != size:
                img = cv2.resize(img, size)
            writer.write(img)
            if a.show:
                cv2.imshow("replay", img)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    print("Stopped")
                    break
            now = time.perf_counter()
            if now - last_print > 2:
                last_print = now
                print(f"  {t - t0:6.1f}/{t1 - t0:.1f}s  ({(i + 1) / (now - wall0):.1f} frames/s)")
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        runner.close()
        for tr in tracks.values():
            tr.release()
        if writer is not None:
            writer.release()
            print(f"Saved {out}")
        if a.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
