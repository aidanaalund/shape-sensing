"""
    CV ground truth for every camera frame of a take, offline.

    Live CV (live.py --cv) only keeps up with ~2 frame pairs/s, and demo.ipynb / takes_training.ipynb segment one
    frame pair per MCU reading (~4/s). This runs the same CV (fiber_cv.py = demo.ipynb's pipeline) on every frame
    pair of the recorded videos, in parallel, for a smooth ground truth in render.py.

        python demo/cv_frames.py ../data/training/<take>              # from sw/data_collection
        python demo/cv_frames.py ../data/training/<take> --workers 8 --redo

    1. Which camera is which and how much each turned since the calibration, from the take's median background
       (fiber_cv.align_cameras, as in demo.ipynb).
    2. Frame i of cam_l.avi is paired with frame i of cam_r.avi (record.py grabs both together; the pair's time is
       the mean of the two timestamps in frames.csv). Each view is segmented in a worker process, then the pair is
       triangulated into the rig frame (mm, z up, clamp -> tip, N_PTS points as the ML shapes).
    3. Saved to <take>/cv_frames.npz: every pair, NaN where the CV failed or failed the checks (`problem` says why).
       Cached: a second run only rewrites shapes.npz (--redo segments again).
    4. Unless --no-shapes, <take>/shapes.npz gets the valid shapes as its truth track (t_truth = frame time), and
       keeps its ML track. The previous file is kept once: as shapes_live.npz if it is live.py's (has
       t_capture_truth), else as shapes_prev.npz. A failed frame doesn't blank the 3D view: render.py keeps the last
       valid shape for up to --hold s.
"""

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import fiber_cv
from models import CAL_DIR, N_PTS
from take import Take

CAMS = ("l", "r")
N_BG = 15             # frames in the take's median background (camera alignment)
MAX_PAIR_DT = 0.030   # [s] warn if a frame pair's timestamps are further apart than this


def align(tk):
    t0, t1 = tk.span()
    raw = {k: [] for k in CAMS}
    for _, fr in tk.frames_at(np.linspace(t0, t1, N_BG)):
        for k in CAMS:
            if fr.get(k) is not None:
                raw[k].append(fr[k])
    al = fiber_cv.align_cameras(raw)
    print(f"cameras: {al['cam_map']} ({al['how']}); rig residual "
          f"{ {k: round(v, 2) for k, v in al['residual'].items()} } px, turn "
          f"{ {k: round(v, 2) for k, v in al['turn_deg'].items()} } deg")
    if not all(al["trusted"].values()):
        print("WARNING: the rig didn't match the calibration well: a camera is taken as unmoved")
    return al


def run_cv(tk, workers, cal_dir):
    """Segment + triangulate every frame pair. Returns the dict saved as cv_frames.npz."""
    ft = {k: tk.frame_times.get(k, np.array([])) for k in CAMS}
    caps = {k: cv2.VideoCapture(str(tk.folder / f"cam_{k}.avi")) for k in CAMS}
    counts = {k: int(caps[k].get(cv2.CAP_PROP_FRAME_COUNT)) for k in CAMS}
    n = min(len(ft["l"]), len(ft["r"]), *counts.values())
    if len({len(ft["l"]), len(ft["r"]), *counts.values()}) > 1:
        print(f"frames.csv {[len(ft[k]) for k in CAMS]} / videos {list(counts.values())} frames: using the first {n}")
    t_l, t_r = ft["l"][:n], ft["r"][:n]
    dt = np.abs(t_l - t_r)
    print(f"{n} frame pairs over {t_l[-1] - t_l[0]:.1f} s; l/r timestamps apart: median {1e3 * np.median(dt):.1f} ms,"
          f" max {1e3 * dt.max():.1f} ms")
    if (dt > MAX_PAIR_DT).any():
        print(f"WARNING: {(dt > MAX_PAIR_DT).sum()} pairs more than {1e3 * MAX_PAIR_DT:.0f} ms apart")

    al = align(tk)
    cls, errs = [dict() for _ in range(n)], [""] * n

    def drain(jobs):
        for i, fut in jobs:
            try:
                mc, cl = fut.result()
                cls[i][mc] = cl
            except Exception as e:  # segmentation failed (RuntimeError) or worse
                errs[i] = errs[i] or str(e)

    t_start, jobs = time.time(), []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        for i in range(n):
            for k in CAMS:
                ok, img = caps[k].read()
                if not ok:
                    errs[i] = errs[i] or f"no '{k}' frame"
                    continue
                jobs.append((i, ex.submit(fiber_cv.segment_view, img, k, al, str(cal_dir))))
            if len(jobs) >= 8 * workers:  # bounded: every job holds a raw frame
                drain(jobs)
                jobs = []
                el = time.time() - t_start
                print(f"  {i + 1}/{n} pairs, {el:.0f} s, ~{el / (i + 1) * (n - i - 1):.0f} s left   ", end="\r")
        drain(jobs)
    for c in caps.values():
        c.release()

    truth = np.full((n, N_PTS, 3), np.nan)
    length, frac, problem = np.full(n, np.nan), np.full(n, np.nan), list(errs)
    for i, c in enumerate(cls):
        if set(c) != {"l", "r"}:
            problem[i] = problem[i] or "segmentation failed"
            continue
        truth[i], length[i], frac[i], problem[i] = fiber_cv.shape(c["l"], c["r"], n_pts=N_PTS)
    print(f"  {n} pairs in {time.time() - t_start:.0f} s ({workers} workers)".ljust(70))
    return dict(t=(t_l + t_r) / 2, t_l=t_l, t_r=t_r, truth=truth, length=length, frac=frac,
                problem=np.array(problem), n_pts=N_PTS, units=np.array("mm"), cam_map=json.dumps(al["cam_map"]),
                cal_dir=str(cal_dir))


def update_shapes(tk, cv):
    """Put the valid CV shapes into shapes.npz as its truth track; keep the ML track; back up the old file once."""
    path = tk.folder / "shapes.npz"
    ok = np.isfinite(cv["truth"]).all((1, 2))
    out = {}
    if path.exists():
        old = dict(np.load(path))
        backup = tk.folder / ("shapes_live.npz" if "t_capture_truth" in old else "shapes_prev.npz")
        if not backup.exists():
            shutil.copy2(path, backup)
            print(f"previous shapes.npz kept as {backup.name}")
        out = {k: v for k, v in old.items() if k not in ("truth", "t_truth", "t_capture_truth")}
    if "t" not in out:  # no ML track: render.py still needs a t
        out["t"] = cv["t"][ok]
    out.update(truth=cv["truth"][ok], t_truth=cv["t"][ok], units=np.array("mm"))
    np.savez_compressed(path, **out)
    print(f"shapes.npz: {ok.sum()} CV shapes (every valid frame)"
          + (f", {len(out['pred'])} ML shapes kept" if "pred" in out else ", no ML shapes"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take", help="Take folder")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                    help="Segmentation processes (default: all cores but 2)")
    ap.add_argument("--cal", default=str(CAL_DIR), help="Calibration folder (default: demo_calibration)")
    ap.add_argument("--redo", action="store_true", help="Segment again even if cv_frames.npz exists")
    ap.add_argument("--no-shapes", dest="shapes", action="store_false", help="Don't update shapes.npz")
    a = ap.parse_args()

    tk = Take(a.take)
    fiber_cv.load(a.cal)
    out = tk.folder / "cv_frames.npz"
    n_frames = min(len(tk.frame_times.get(k, ())) for k in CAMS)
    cv = dict(np.load(out)) if out.exists() and not a.redo else None
    if cv is not None and len(cv["t"]) <= n_frames and int(cv["n_pts"]) == N_PTS:
        print(f"{out.name}: from the cache (--redo to segment again)")
    else:
        cv = run_cv(tk, a.workers, a.cal)
        np.savez_compressed(out, **cv)
        print(f"saved {out}")

    ok = np.isfinite(cv["truth"]).all((1, 2))
    reasons = {}
    for p in cv["problem"]:
        if p:
            key = "length off" if str(p).startswith("length") else "few matches" if "matched" in str(p) else str(p)
            reasons[key] = reasons.get(key, 0) + 1
    print(f"valid CV shapes: {ok.sum()} / {len(ok)} frame pairs ({ok.mean():.0%}); failed: "
          f"{dict(sorted(reasons.items(), key=lambda kv: -kv[1])) or 'none'}")
    if ok.any():
        print(f"triangulated length: median {np.nanmedian(cv['length'][ok]):.1f} mm "
              f"(fiber {fiber_cv.P.FIBER_LEN_MM:.1f} mm), sd {np.nanstd(cv['length'][ok]):.1f} mm")
    if a.shapes:
        update_shapes(tk, cv)


if __name__ == "__main__":
    sys.exit(main())
