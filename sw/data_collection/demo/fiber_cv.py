"""
    The CV ground truth of data_processing/notebooks/demo.ipynb (section "CV ground truth"), for live
    use: segment the fiber in both cameras, match along epipolar lines and triangulate into the rig
    frame. The functions are the notebook's, with the calibration and every parameter read from
    rig_calibration.json.

    Needs scipy and scikit-image (pip install scipy scikit-image). A shape takes about a second per
    camera, so live.py runs segment_view() in worker processes and the rest (shape()) in the app.

    Split for live use:
      align_cameras(frames)   once: which camera is which, how much each turned, clamp columns
      segment_view(...)       per camera frame (slow): raw image -> centerline in calibrated px
      shape(cl_l, cl_r)       per frame pair (fast): centerlines -> 3D points, length, match fraction
"""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.interpolate import make_smoothing_spline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from skimage.filters import sato
from skimage.graph import route_through_array

from models import CAL_DIR, N_PTS, load_calibration

P = SimpleNamespace()  # calibration + segmentation parameters, set by load()
ALIGN_MASK_X = (820, 1150)  # columns skipped when matching the rig (fiber + cap strip) [undistorted px]
MAX_LEN_DEV = 0.10          # shape rejected if its length is off the fiber length by more than this fraction
MIN_MATCH = 0.5             # ... or if fewer than this fraction of left-view points found a right-view match
MAX_RESIDUAL = 3.0          # [px] camera alignment trusted only below this residual (demo.ipynb warns above it)
MAX_TURN_DEG = 5.0          # ... and only for a small turn: a camera nudged, not a failed match


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def load(cal_dir=None):
    """Read the calibration (once per process; None: the one already loaded, else the default)."""
    if hasattr(P, "cal_dir") and (cal_dir is None or P.cal_dir == str(cal_dir)):
        return P
    cal_dir = Path(cal_dir or CAL_DIR)
    cal = load_calibration(cal_dir)
    P.__dict__.update(cal["segmentation"])                 # N_OUT, SIGMAS, CAP_HUE, ... LAM_UND
    P.cal_dir = str(cal_dir)
    P.CAMS = list(cal["cams"])
    P.K = {c: np.array(cal["K"][c]) for c in P.CAMS}
    P.D = {c: np.array(cal["D"][c]) for c in P.CAMS}
    P.R_LR, P.T_DIR, P.S_MM = np.array(cal["R_LR"]), np.array(cal["T_DIR"]), cal["S_MM"]
    P.RIG_B, P.RIG_O, P.FIBER_LEN_MM = np.array(cal["RIG_B"]), np.array(cal["RIG_O"]), cal["FIBER_LEN_MM"]
    P.N_3D, P.LAM_3D = cal["triangulation"]["N_3D"], cal["triangulation"]["LAM_3D"]
    P.P_L = P.K["l"] @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P.P_R = P.K["r"] @ np.hstack([P.R_LR, (P.S_MM * P.T_DIR)[:, None]])
    P.F_LR = np.linalg.inv(P.K["r"]).T @ skew(P.T_DIR) @ P.R_LR @ np.linalg.inv(P.K["l"])
    P.BG = {c: cv2.imread(str(cal_dir / f"background_{c}.png")) for c in P.CAMS}
    return P


# ----------------------------------------------------------------------------- the notebook's CV functions
def undistort_points(xy, cam):
    return cv2.undistortPoints(np.asarray(xy, np.float64).reshape(-1, 1, 2), P.K[cam], P.D[cam],
                               P=P.K[cam]).reshape(-1, 2)


def undistort_image(img, cam):
    return cv2.undistort(img, P.K[cam], P.D[cam])


def cap_mask(img):
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    m = ((h > P.CAP_HUE[0]) & (h < P.CAP_HUE[1]) & (s > P.CAP_SAT) & (v > P.CAP_VAL)).astype(np.uint8)
    m[:P.CAP_MIN_Y] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2 or st[1:, cv2.CC_STAT_AREA].max() < P.CAP_MIN_AREA:
        raise RuntimeError("cap not found")
    b = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    blob = (lab == b).astype(np.uint8)
    hull = np.zeros_like(blob)
    cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(blob)), 1)
    return hull, cen[b]


def grey(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def clamp_column(g, lo, hi):
    row = cv2.GaussianBlur(g, (9, 9), 0)[P.CLAMP_Y, lo:hi]
    return lo + int(np.argmin(row))


def sample(a, pts):
    pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    return cv2.remap(a, pts[..., 0], pts[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()


def fit_centerline(pts, n=None, lam=None):
    n, lam = n or P.N_OUT, P.LAM_PATH if lam is None else lam
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    keep = np.r_[True, np.diff(s) > 1e-6]
    pts, s = pts[keep], s[keep]
    sx, sy = make_smoothing_spline(s, pts[:, 0], lam=lam), make_smoothing_spline(s, pts[:, 1], lam=lam)
    tt = np.linspace(0, s[-1], 4 * n)
    xy = np.column_stack([sx(tt), sy(tt)])
    sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    su = np.linspace(0, sl[-1], n)
    tu = np.interp(su, sl, tt)
    dx, dy = sx.derivative()(tu), sy.derivative()(tu)
    ddx, ddy = sx.derivative(2)(tu), sy.derivative(2)(tu)
    theta = np.arctan2(dy, dx)
    kappa = (dx * ddy - dy * ddx) / np.maximum(dx ** 2 + dy ** 2, 1e-12) ** 1.5
    return np.column_stack([su, su / su[-1], sx(tu), sy(tu), theta, kappa])


def edge_profile(g, cl, step=0.25):
    half = P.EDGE_HALF
    g = cv2.GaussianBlur(g, (3, 3), 0)
    offs = np.arange(-half, half + step / 2, step)
    nb = int(3 / step)
    mid, width = np.full(len(cl), np.nan), np.full(len(cl), np.nan)
    for j, (x, y, th) in enumerate(cl[:, 2:5]):
        nrm = np.array([-np.sin(th), np.cos(th)])
        p = sample(g, np.array([x, y]) + offs[:, None] * nrm)
        d = np.clip(np.linspace(np.median(p[:nb]), np.median(p[-nb:]), len(p)) - p, 0, None)
        i0 = int(np.argmax(d * (np.abs(offs) < 8)))
        if d[i0] < P.MIN_DEPTH:
            continue
        lvl = 0.5 * d[i0]
        il, ir = np.flatnonzero(d[:i0] < lvl), np.flatnonzero(d[i0:] < lvl)
        if not len(il) or not len(ir):
            continue
        il, ir = il[-1], i0 + ir[0]
        lo = offs[il] + step * (lvl - d[il]) / (d[il + 1] - d[il])
        hi = offs[ir - 1] + step * (d[ir - 1] - lvl) / (d[ir - 1] - d[ir])
        mid[j], width[j] = 0.5 * (lo + hi), hi - lo
    return mid, width


def segment(img, clamp_x):
    """Raw image -> dict(centerline (raw px), clamp, cap_center). Same as the pipeline's segment()."""
    g = grey(img)
    cap, cap_c = cap_mask(img)
    clamp = np.array([clamp_column(g, clamp_x - P.CLAMP_SNAP, clamp_x + P.CLAMP_SNAP + 1), P.CLAMP_Y], float)
    ys, xs = np.nonzero(cap)
    x0 = int(max(0, min(clamp[0], xs.min()) - P.ROI_MARGIN))
    x1 = int(min(img.shape[1], max(clamp[0], xs.max()) + P.ROI_MARGIN))
    y1 = int(min(img.shape[0], ys.max() + 10))
    R = sato(g[:y1, x0:x1], sigmas=P.SIGMAS, black_ridges=True)
    R = np.clip(R / np.percentile(R, 99.5), 0, 1)
    Dk = np.clip((P.DARK[1] - g[:y1, x0:x1]) / (P.DARK[1] - P.DARK[0]), 0, 1)
    cx = int(round(cap_c[0]))
    top = np.flatnonzero(cap[:, cx])[0]
    cost = 1.0 / (np.maximum(R, 0.7 * Dk) + 0.02)
    path, _ = route_through_array(cost, (int(clamp[1]), int(clamp[0]) - x0),
                                  (top + 2, cx - x0), fully_connected=True, geometric=True)
    path = np.array(path)[:, ::-1].astype(float) + [x0, 0]
    i_in = np.flatnonzero(cap[path[:, 1].astype(int), path[:, 0].astype(int)])
    if len(i_in):
        path = path[:i_in[0] + 1]
    if len(path) < 50:
        raise RuntimeError("path too short")
    cl = fit_centerline(path)
    mid, width = edge_profile(g, cl)
    ok = np.isfinite(mid)
    if ok.sum() < 50:
        raise RuntimeError("fiber edges not found")
    off = make_smoothing_spline(cl[ok, 0], mid[ok], lam=P.LAM_OFFSET)(cl[:, 0])
    nrm = np.column_stack([-np.sin(cl[:, 4]), np.cos(cl[:, 4])])
    cl = fit_centerline(cl[:, 2:4] + off[:, None] * nrm, lam=P.LAM_FINAL)
    return dict(centerline=cl, clamp=clamp, cap_center=cap_c)


def match_epipolar(cl_l, cl_r):
    pl, pr = cl_l[:, 2:4], cl_r[:, 2:4]
    lines = np.column_stack([pl, np.ones(len(pl))]) @ P.F_LR.T
    d = (np.column_stack([pr, np.ones(len(pr))]) @ lines.T) / np.linalg.norm(lines[:, :2], axis=1)
    out = np.full((len(pl), 2), np.nan)
    for i in range(len(pl)):
        sc = np.flatnonzero(np.sign(d[:-1, i]) != np.sign(d[1:, i]))
        if len(sc):
            j = sc[np.argmin(np.abs(cl_r[sc, 1] - cl_l[i, 1]))]
            a = d[j, i] / (d[j, i] - d[j + 1, i])
            out[i] = pr[j] + a * (pr[j + 1] - pr[j])
    return out


def triangulate(pl, pr):
    X = cv2.triangulatePoints(P.P_L, P.P_R, np.asarray(pl, float).T, np.asarray(pr, float).T)
    return (X[:3] / X[3]).T


def to_rig(X):
    return (np.asarray(X) - P.RIG_O) @ P.RIG_B.T


def fiber_raw3d(cl_l, cl_r):
    pr = match_epipolar(cl_l, cl_r)
    ok = np.isfinite(pr[:, 0])
    return dict(s=cl_l[ok, 0], X=triangulate(cl_l[ok, 2:4], pr[ok]), frac=ok.mean(), pr=pr)


def fiber_smooth3d(r):
    Xr = to_rig(r["X"])
    sp = [make_smoothing_spline(r["s"], Xr[:, k], lam=P.LAM_3D) for k in range(3)]
    tt = np.linspace(r["s"][0], r["s"][-1], 4 * P.N_3D)
    Pt = np.column_stack([f(tt) for f in sp])
    sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pt, axis=0), axis=1))]
    su = np.linspace(0, sl[-1], P.N_3D)
    xyz = np.column_stack([np.interp(su, sl, Pt[:, k]) for k in range(3)])
    return dict(xyz=xyz, u=su / su[-1], length=sl[-1], frac=r["frac"])


# ----------------------------------------------------------------------------- which camera is which (+ small rotation)
_sift = None


def rig_rotation(img_take, img_main, Kc):
    """Camera rotation between the take and the calibration from rig features (pure rotation).
    Returns rotvec, inliers, median residual [px]."""
    global _sift
    _sift = _sift or cv2.SIFT_create(4000)

    def feats(img):
        m = np.full(img.shape[:2], 255, np.uint8)
        m[:, ALIGN_MASK_X[0]:ALIGN_MASK_X[1]] = 0
        m[:, :150] = 0
        m[:, -150:] = 0
        return _sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), m)
    k1, d1 = feats(img_take)
    k2, d2 = feats(img_main)
    if d1 is None or d2 is None or len(d1) < 2 or len(d2) < 2:
        return np.zeros(3), 0, np.inf
    mt = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
    if len(mt) < 8:
        return np.zeros(3), 0, np.inf
    a = np.float32([k1[m.queryIdx].pt for m in mt])
    b = np.float32([k2[m.trainIdx].pt for m in mt])
    _, inl = cv2.findHomography(a, b, cv2.RANSAC, 4.0)
    if inl is None:
        return np.zeros(3), 0, np.inf
    inl = inl.ravel().astype(bool)
    if inl.sum() < 8:
        return np.zeros(3), int(inl.sum()), np.inf
    ra = np.linalg.solve(Kc, np.c_[a[inl], np.ones(inl.sum())].T).T

    def res(r):
        q = (Kc @ (Rotation.from_rotvec(r).as_matrix() @ ra.T)).T
        return (q[:, :2] / q[:, 2:] - b[inl]).ravel()
    sol = least_squares(res, np.zeros(3), loss="soft_l1", f_scale=2.0)
    return sol.x, int(inl.sum()), float(np.median(np.linalg.norm(res(sol.x).reshape(-1, 2), axis=1)))


def align_cameras(raw_frames):
    """{camera key ('l' / 'r'): [raw frames]} -> alignment dict, as demo.ipynb does for a take:
      cam_map   {camera key: calibrated camera}   (the USB numbering can swap the cameras)
      rot       {calibrated camera: 3x3}          (small turn of a camera since calibration)
      clamp     {camera key: clamp column [px]}
      residual  {camera key: median px}           (> 3 px: the rig didn't match, see `trusted`)
      trusted   {camera key: bool}                False: no good match, so the camera is taken as unmoved
                                                  (rot = identity), and which camera is which is decided
                                                  from the hanging fiber's length (`how`)
    The frames' median is the background: the fiber strip is masked, so a straight fiber is fine."""
    load()
    bg = {tc: {mc: np.median(np.stack([undistort_image(f, mc) for f in fr]), 0).astype(np.uint8) for mc in P.CAMS}
          for tc, fr in raw_frames.items()}
    al = {(tc, mc): rig_rotation(bg[tc][mc], P.BG[mc], P.K[mc]) for tc in raw_frames for mc in P.CAMS}

    clamp = {tc: int(np.median([clamp_column(grey(f), *P.CLAMP_X) for f in fr])) for tc, fr in raw_frames.items()}
    maps = [{"l": "l", "r": "r"}, {"l": "r", "r": "l"}]

    def good(tc, mc):
        rv, _, res = al[tc, mc]
        return res <= MAX_RESIDUAL and np.degrees(np.linalg.norm(rv)) <= MAX_TURN_DEG
    cam_map = min(maps, key=lambda m: sum(al[tc, mc][2] for tc, mc in m.items()))
    how = "rig features"
    if not all(good(tc, mc) for tc, mc in cam_map.items()):
        # The rig didn't match (e.g. boards behind the rig removed, people in view): SIFT then finds wrong matches
        # and a nonsense rotation of tens of degrees. Don't turn such a camera, and decide which camera is which
        # from the hanging fiber instead: triangulated both ways, only the right pairing gives a fiber of its length.
        cam_map, how = maps[0], "as recorded (fiber not found)"
        try:
            raw = {tc: segment(fr[-1], clamp[tc])["centerline"] for tc, fr in raw_frames.items()}

            def misfit(m):  # (failed the checks, relative length error): smaller is better
                cls = {m[tc]: fit_centerline(undistort_points(raw[tc][:, 2:4], m[tc]), lam=P.LAM_UND) for tc in raw}
                _, length, _, problem = shape(cls["l"], cls["r"])
                return bool(problem), np.nan_to_num(abs(length / P.FIBER_LEN_MM - 1), nan=np.inf)
            fits = [misfit(m) for m in maps]
            best = min(range(len(maps)), key=lambda i: fits[i])
            if not fits[best][0]:
                cam_map, how = maps[best], "fiber length"
        except RuntimeError:
            pass
    trusted = {tc: good(tc, cam_map[tc]) for tc in raw_frames}
    return dict(cam_map=cam_map, how=how,
                rot={cam_map[tc]: Rotation.from_rotvec(al[tc, cam_map[tc]][0]).as_matrix() if trusted[tc]
                     else np.eye(3) for tc in raw_frames},
                clamp=clamp,
                residual={tc: al[tc, cam_map[tc]][2] for tc in raw_frames},
                turn_deg={tc: float(np.degrees(np.linalg.norm(al[tc, cam_map[tc]][0]))) for tc in raw_frames},
                inliers={tc: al[tc, cam_map[tc]][1] for tc in raw_frames},
                trusted=trusted)


def to_main_px(xy_und, mc, rot):
    """Undistorted px of a live frame -> px in the calibrated camera's frame (rotation correction)."""
    q = (P.K[mc] @ (rot @ np.linalg.solve(P.K[mc], np.c_[xy_und, np.ones(len(xy_und))].T))).T
    return q[:, :2] / q[:, 2:]


# ----------------------------------------------------------------------------- live use
def segment_view(img, cam, align, cal_dir=None):
    """One camera's raw frame -> its centerline in the calibrated camera's undistorted px (demo.ipynb's cv_shape,
    per camera). Slow (~1 s): live.py runs it in worker processes. Returns (calibrated cam, centerline) or raises
    RuntimeError."""
    load(cal_dir)
    mc = align["cam_map"][cam]
    raw = segment(img, align["clamp"][cam])["centerline"]
    return mc, fit_centerline(to_main_px(undistort_points(raw[:, 2:4], mc), mc, align["rot"][mc]), lam=P.LAM_UND)


def shape(cl_l, cl_r, n_pts=N_PTS):
    """Centerlines of the calibrated left and right camera -> (xyz (n_pts, 3) rig mm clamp -> tip, length mm,
    match fraction, problem or ''). xyz is NaN if the shape fails the notebook's checks."""
    load()
    r = fiber_raw3d(cl_l, cl_r)
    if len(r["s"]) < 20:
        return np.full((n_pts, 3), np.nan), np.nan, r["frac"], "too few epipolar matches"
    f = fiber_smooth3d(r)
    u = np.linspace(0, 1, n_pts)
    xyz = np.column_stack([np.interp(u, f["u"], f["xyz"][:, k]) for k in range(3)])
    problem = ""
    if abs(f["length"] / P.FIBER_LEN_MM - 1) > MAX_LEN_DEV:
        problem = f"length {f['length']:.0f} mm"
    elif f["frac"] < MIN_MATCH:
        problem = f"{f['frac']:.0%} matched"
    return (np.full_like(xyz, np.nan) if problem else xyz), f["length"], f["frac"], problem
