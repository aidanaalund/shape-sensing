"""
    Render the demo video of a take (1920 x 1080):

        +--------------------------+--------------------------+
        |  Camera L + photodiodes  |  Camera R                |
        |  (vs center baseline)    |                          |
        +-------- movement step caption (+x, circle, ...) ----+
        |  Phone video (synced)    |  3D: ML reconstruction   |
        |                          |  vs CV ground truth      |
        +--------------------------+--------------------------+

    plus each panel as its own clip, all starting at the same moment, for editing elsewhere:
        <take>/render/demo.mp4
        <take>/render/clips/cameras.mp4, shape3d.mp4, phone.mp4, steps.srt, timeline.txt

    Inputs besides the take: the phone video and its offset (sync.py writes them to sync.json, or
    pass --phone / --offset), and <take>/shapes.npz from your ML / CV post-processing (see
    take.save_shapes). Without shapes.npz the 3D panel says so; without a phone video the 3D panel
    takes the whole bottom row.

    Run from sw/data_collection:
      python demo/render.py ../data/demo/<take>
      python demo/render.py ../data/demo/<take> --phone phone.mp4 --offset 3.25 --spin 6
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from common import TEXT, cam, fit, label, message
from take import PhoneTrack, Take, load_shapes

W, H = 1920, 1080
CW, CH = W // 2, H // 2
HOLD = 1.0  # [s] default: a shape is shown until the next one, but not longer than this

# 3D plot (dark surface), colors validated as a categorical pair for this surface
HEX_SURFACE, HEX_TEXT, HEX_DIM, HEX_GRID = "#191919", "#efefef", "#9c9c9c", "#333333"
HEX_TRUTH, HEX_PRED = "#338ced", "#e76624"


class Plot3D:
    """ML reconstruction vs CV ground truth as a 3D line plot, rendered with matplotlib off screen."""

    def __init__(self, w, h, shapes, spin=0.0, hold=HOLD, center="origin", limits=None, units=None, legend=None):
        """`shapes` from take.load_shapes (render(t) picks the shape at each time), or None to draw shapes
        directly with draw(). `limits`: (center xyz, half-width) of the view instead of fitting `shapes`;
        `legend`: {"truth": name, "pred": name} to rename the lines."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self.shapes, self.spin, self.hold = shapes, spin, hold
        self.fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=HEX_SURFACE)
        ax = self.ax = self.fig.add_subplot(projection="3d", facecolor=HEX_SURFACE)
        self.fig.subplots_adjust(0, 0, 1, 1)
        units = self.units = units if units is not None else shapes["units"] if shapes else ""
        for axis, name in zip((ax.xaxis, ax.yaxis, ax.zaxis), "xyz"):
            axis.set_pane_color((0, 0, 0, 0))
            axis.line.set_color(HEX_GRID)
            axis._axinfo["grid"].update(color=HEX_GRID, linewidth=0.6)
            axis.set_tick_params(colors=HEX_DIM, labelsize=8)
            axis.label.set_color(HEX_DIM)
            axis.set_label_text(f"{name} [{units}]" if units else name, fontsize=9)
        pts = [xyz.reshape(-1, 3) for key in ("truth", "pred") if shapes and shapes[key] is not None
               for xyz in [shapes[key][1]]]
        pts = np.concatenate(pts) if pts else np.zeros((0, 3))
        pts = pts[np.isfinite(pts).all(1)]
        if limits is not None:
            c, r = np.asarray(limits[0], float), float(limits[1])
        elif len(pts):  # same scale on every axis, fixed for the whole video
            lo, hi = pts.min(0), pts.max(0)
            if center == "origin":  # x, y centred on 0 (straight below the clamp), z on the shapes
                c = np.array([0.0, 0.0, (lo[2] + hi[2]) / 2])
                r = max(np.abs(pts[:, :2]).max(), (hi[2] - lo[2]) / 2, 1e-9) * 1.1
            else:  # centred on the shapes' bounding box
                c, r = (lo + hi) / 2, max((hi - lo).max() / 2, 1e-9) * 1.1
        if limits is not None or len(pts):
            ax.set_xlim(c[0] - r, c[0] + r)
            ax.set_ylim(c[1] - r, c[1] + r)
            ax.set_zlim(c[2] - r, c[2] + r)
        ax.set_box_aspect((1, 1, 1), zoom=1.0)
        self.lines = {}
        # ground truth as a wider band under the prediction, so both stay visible where they agree
        names = {"truth": "CV ground truth", "pred": "ML reconstruction", **(legend or {})}
        for key, color, lw in (("truth", HEX_TRUTH, 5), ("pred", HEX_PRED, 2)):
            line, = ax.plot([], [], [], color=color, lw=lw, label=names[key], solid_capstyle="round")
            tip, = ax.plot([], [], [], "o", color=color, ms=9, mec=HEX_SURFACE, mew=2)
            self.lines[key] = (line, tip)
        self.legend = self.fig.legend(loc="upper right", bbox_to_anchor=(0.98, 0.97), frameon=False, labelcolor=HEX_TEXT,
                        fontsize=11, handlelength=1.5)
        self.info = self.fig.text(0.03, 0.04, "", color=HEX_TEXT, fontsize=11)
        if not shapes and limits is None:
            self.fig.text(0.5, 0.5, "No ML / CV shapes yet (shapes.npz)", color=HEX_DIM, fontsize=13,
                          ha="center", va="center")
        self._key, self._img = None, None

    def _index(self, key, t):
        if not self.shapes or self.shapes[key] is None:
            return None
        ts = self.shapes[key][0]
        i = int(np.searchsorted(ts, t, "right")) - 1
        return i if i >= 0 and t - ts[i] <= self.hold else None

    def render(self, t):
        idx = {k: self._index(k, t) for k in self.lines}
        azim = -60 + self.spin * t
        key = (idx["truth"], idx["pred"], round(azim, 1))
        if key == self._key:
            return self._img
        xyz = {k: None if idx[k] is None else self.shapes[k][1][idx[k]] for k in self.lines}
        tips = {k: v[np.isfinite(v).all(1)][-1] for k, v in xyz.items() if v is not None and np.isfinite(v).any()}
        info = f"tip error {np.linalg.norm(tips['truth'] - tips['pred']):.1f} {self.units}" if len(tips) == 2 else ""
        self._key, self._img = key, self.draw(xyz, azim, info)
        return self._img

    def draw(self, xyz, azim=-60.0, info=""):
        """BGR image of the shapes {"truth": (n, 3) or None, "pred": ...} (NaN points skipped)."""
        self.ax.view_init(elev=20, azim=azim)
        for k, (line, tip) in self.lines.items():
            pts = xyz.get(k)
            pts = np.zeros((0, 3)) if pts is None else pts[np.isfinite(pts).all(1)]
            line.set_data_3d(*pts.T)
            tip.set_data_3d(*pts[-1:].T)
        self.info.set_text(info)
        self.fig.canvas.draw()
        return cv2.cvtColor(np.asarray(self.fig.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)


def open_writer(path, fps, size):
    # MPEG-4 part 2: every OpenCV build can write it (pip builds have no H.264 encoder)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not w.isOpened():
        raise SystemExit(f"ERROR: can't write {path}")
    return w


def srt_time(s):
    ms = round(max(s, 0) * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_side_files(folder, tk, t0, t1, phone_path, offset):
    """steps.srt (captions) and timeline.txt (how the clips line up), relative to the clips' start."""
    steps = [(t, lab) for t, lab in tk.steps() if t < t1]
    with open(folder / "steps.srt", "w", encoding="utf8") as f:
        for n, (t, lab) in enumerate(steps, 1):
            end = steps[n][0] if n < len(steps) else t1
            if end > t0:
                f.write(f"{n}\n{srt_time(t - t0)} --> {srt_time(end - t0)}\n{lab}\n\n")
    lines = [f"take: {tk.folder}", f"clips start at take time {t0:.3f}s and run {t1 - t0:.3f}s", ""]
    if phone_path:
        lines += [f"phone video: {phone_path}", f"offset: phone time = take time {offset:+.3f}s",
                  f"-> to use the original phone file (with audio) in an editor, place it so that it starts at "
                  f"{-(t0 + offset):+.3f}s on the clips' timeline (negative: trim that much off its start)", ""]
    lines += ["steps (clip time):"] + [f"  {t - t0:8.3f}s  {lab}" for t, lab in steps]
    lines += ["sync markers (clip time):"] + [f"  {t - t0:8.3f}s" for t in tk.event_times("sync")]
    (folder / "timeline.txt").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take", help="Take folder")
    ap.add_argument("--phone", help="Phone video (default: from the take's sync.json)")
    ap.add_argument("--offset", type=float, help="Phone time minus take time [s] (default: from sync.json)")
    ap.add_argument("--shapes", help="ML / CV shapes (default: <take>/shapes.npz)")
    ap.add_argument("--out", help="Output folder (default: <take>/render)")
    ap.add_argument("--start", type=float, help="Start at this take time [s]")
    ap.add_argument("--end", type=float, help="End at this take time [s]")
    ap.add_argument("--fps", type=float, help="Output frame rate (default: the take's)")
    ap.add_argument("--spin", type=float, default=0.0, help="Rotate the 3D view by this many deg/s (default: 0)")
    ap.add_argument("--hold", type=float, default=HOLD,
                    help=f"Show each shape for up to this many s, until the next one (default: {HOLD:g}; "
                         "raise it if ML outputs are further apart)")
    ap.add_argument("--center", choices=("origin", "data"), default="origin",
                    help="3D view: 'origin' puts x, y = 0 (straight below the clamp) in the middle (default); "
                         "'data' centres on the shapes")
    ap.add_argument("--no-clips", dest="clips", action="store_false", help="Only demo.mp4")
    ap.add_argument("--no-composite", dest="composite", action="store_false", help="Only the clips")
    ap.add_argument("--no-captions", dest="captions", action="store_false", help="No movement step caption")
    a = ap.parse_args()

    tk = Take(a.take)
    sync = {}
    if (tk.folder / "sync.json").exists():
        sync = json.loads((tk.folder / "sync.json").read_text())
    phone_path = a.phone or sync.get("phone")
    offset = a.offset if a.offset is not None else sync.get("offset_s")
    if phone_path and offset is None:
        raise SystemExit("ERROR: phone video without an offset: run sync.py, or pass --offset")
    shapes_path = Path(a.shapes) if a.shapes else tk.folder / "shapes.npz"
    shapes = load_shapes(shapes_path) if shapes_path.exists() else None
    fps = a.fps or tk.fps
    t0, t1 = tk.span()
    t0, t1 = max(t0, a.start if a.start is not None else t0), min(t1, a.end if a.end is not None else t1)
    if t1 <= t0:
        raise SystemExit(f"ERROR: nothing to render between {t0:.2f}s and {t1:.2f}s")
    n = int((t1 - t0) * fps) + 1
    out = Path(a.out) if a.out else tk.folder / "render"
    clips = out / "clips"
    clips.mkdir(parents=True, exist_ok=True)

    phone = PhoneTrack(phone_path, offset) if phone_path else None
    plot = Plot3D(CW if phone else W, CH, shapes, a.spin, a.hold, a.center)
    tracks = {k: tk.track(k) for k in ("l", "r")}
    has_sensor = len(tk.sensor.get("t", ())) > 0
    baseline = tk.baseline

    writers = {}
    if a.composite:
        writers["demo"] = open_writer(out / "demo.mp4", fps, (W, H))
    if a.clips:
        writers["cameras"] = open_writer(clips / "cameras.mp4", fps, (W, CH))
        writers["shape3d"] = open_writer(clips / "shape3d.mp4", fps, (CW if phone else W, CH))
        if phone:
            writers["phone"] = open_writer(clips / "phone.mp4", fps, (W, H))
        write_side_files(clips, tk, t0, t1, phone_path, offset)

    print(f"Rendering {t1 - t0:.1f}s ({n} frames at {fps:g} fps) of {tk.folder}"
          f"\n  phone: {phone_path or 'none'}{f' (offset {offset:+.3f}s)' if phone else ''}"
          f"\n  shapes: {shapes_path if shapes else 'none'}   baseline: {'yes' if baseline else 'none'}")
    wall0 = last = time.perf_counter()
    try:
        for i in range(n):
            t = t0 + i / fps
            # cameras, photodiodes on the left one
            panels = []
            for k, name in (("l", "Camera L"), ("r", "Camera R")):
                f, _ = tracks[k].at(t)
                p = fit(f, CW, CH) if f is not None else message(CW, CH, f"{name}: no frame")
                label(p, name, 10, CH - 10, 0.6, TEXT, anchor="bl")
                panels.append(p)
            if has_sensor:
                reading, age = tk.reading_at(t)
                cam.draw_photodiodes(panels[0], reading, age or 0.0, baseline)
            cams_row = cv2.hconcat(panels)
            shape = plot.render(t)

            pf = phone.at(t) if phone else None
            if phone:
                phone_panel = fit(pf, CW, CH) if pf is not None else message(CW, CH, "phone video not running")
                label(phone_panel, "Phone", 10, CH - 10, 0.6, TEXT, anchor="bl")
                bottom = cv2.hconcat([phone_panel, shape])
            else:
                bottom = shape

            if "demo" in writers:
                frame = cv2.vconcat([cams_row, bottom])
                step = tk.step_at(t) if a.captions else ""
                if step:
                    label(frame, step, W // 2, CH + 12, 1.3, TEXT, pad=12, anchor="tc")
                writers["demo"].write(frame)
            if "cameras" in writers:
                writers["cameras"].write(cams_row)
                writers["shape3d"].write(shape)
            if "phone" in writers:
                writers["phone"].write(fit(pf, W, H, fill=(0, 0, 0)) if pf is not None
                                       else np.zeros((H, W, 3), np.uint8))
            now = time.perf_counter()
            if now - last > 2:
                last = now
                print(f"  {t - t0:6.1f}/{t1 - t0:.1f}s  ({(i + 1) / (now - wall0):.1f} frames/s)")
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        for tr in tracks.values():
            tr.release()
        if phone:
            phone.release()
        for w in writers.values():
            w.release()
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
