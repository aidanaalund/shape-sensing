"""
    The ML reconstruction of data_processing/notebooks/demo.ipynb, for live use: the bundle CNN that
    predicts the fiber's 3D B-spline from one MCU reading, and the rig calibration needed to draw
    shapes onto the camera images.

    Needs final_pipeline_out/demo_calibration/ (bspline_export.ipynb writes rig_calibration.json,
    demo.ipynb trains and saves bundle_cnn_bspline_mm.pt). Only numpy: the CNN is small (~8k
    parameters), so it runs in numpy in well under a millisecond, and its .pt file is read without
    torch. That keeps the rig's environment light; the results match the notebook's torch model.
"""

import json
import math
import pickle
import zipfile
from pathlib import Path

import cv2
import numpy as np

CAL_DIR = (Path(__file__).resolve().parents[2] / "data_processing" / "notebooks" / "final_pipeline_out"
           / "demo_calibration")
MODEL_NAME = "bundle_cnn_bspline_mm.pt"
N_PTS = 50  # points per shape, equally spaced in u, clamp -> tip (as in demo.ipynb)


def load_calibration(cal_dir=CAL_DIR):
    path = Path(cal_dir) / "rig_calibration.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run bspline_export.ipynb up to 'Calibration for the demo'")
    return json.loads(path.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- reading a torch .pt without torch
_DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
           "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16, "CharStorage": np.int8,
           "ByteStorage": np.uint8, "BoolStorage": np.bool_}


def _rebuild_tensor(storage, offset, size, stride, *_):
    item = storage.itemsize
    return np.lib.stride_tricks.as_strided(storage[offset:], shape=tuple(size),
                                           strides=tuple(s * item for s in stride)).copy()


class _TorchUnpickler(pickle.Unpickler):
    def __init__(self, f, zf, prefix):
        super().__init__(f)
        self.zf, self.prefix = zf, prefix

    def find_class(self, module, name):
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _rebuild_tensor
        if module == "torch" and name in _DTYPES:
            return _DTYPES[name]
        if module == "collections" and name == "OrderedDict":
            import collections
            return collections.OrderedDict
        if module == "builtins" and name in ("set", "frozenset", "tuple", "list", "dict"):
            return getattr(__import__("builtins"), name)
        raise pickle.UnpicklingError(f"unexpected {module}.{name} in the model file")

    def persistent_load(self, pid):  # ("storage", dtype, key, location, numel)
        _, dtype, key, _, numel = pid
        return np.frombuffer(self.zf.read(f"{self.prefix}/data/{key}"), dtype=dtype, count=numel)


def load_pt(path):
    """A torch.save() file of tensors / dicts / lists / numbers as numpy arrays and plain Python. Uses torch if
    it's installed (weights_only, as demo.ipynb), else reads the zip archive itself."""
    try:
        import torch
    except ImportError:
        with zipfile.ZipFile(path) as zf:
            pkl = next(n for n in zf.namelist() if n.endswith("/data.pkl"))
            with zf.open(pkl) as f:
                return _TorchUnpickler(f, zf, pkl.rsplit("/", 1)[0]).load()

    def conv(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        if isinstance(x, dict):
            return {k: conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(conv(v) for v in x)
        return x
    return conv(torch.load(path, weights_only=True, map_location="cpu"))


# ----------------------------------------------------------------------------- the bundle CNN (BundleNet in demo.ipynb)
_erf = np.frompyfunc(math.erf, 1, 1)


def _gelu(x):  # torch's default (exact) GELU
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)).astype(x.dtype))


def _conv1d_circular(x, w, b):
    """x (n, c_in, L), w (c_out, c_in, 3), padding 1, circular -> (n, c_out, L), as nn.Conv1d."""
    xp = np.concatenate([x[..., -1:], x, x[..., :1]], axis=2)
    cols = np.stack([xp[..., k:k + x.shape[2]] for k in range(3)], axis=-1)   # (n, c_in, L, 3)
    return np.einsum("nclk,ock->nol", cols, w) + b[None, :, None]


def bspline_basis(knots, degree, u):
    """(len(u), n_ctrl) B-spline basis matrix (Cox-de Boor), u in [knots[degree], knots[-degree-1]]."""
    t = np.asarray(knots, float)
    u = np.asarray(u, float)
    n = len(t) - degree - 1
    last = t[n]  # u at the very end belongs to the last non-empty span
    B = np.array([((t[i] <= u) & (u < t[i + 1])) | ((u == last) & (t[i] < last) & (t[i + 1] == last))
                  for i in range(len(t) - 1)], float).T
    for d in range(1, degree + 1):
        nb = np.zeros((len(u), len(t) - 1 - d))
        for i in range(len(t) - 1 - d):
            a = t[i + d] - t[i]
            c = t[i + d + 1] - t[i + 1]
            if a > 0:
                nb[:, i] += (u - t[i]) / a * B[:, i]
            if c > 0:
                nb[:, i] += (t[i + d + 1] - u) / c * B[:, i + 1]
        B = nb
    return B[:, :n]


class BundleCnn:
    """The trained bundle CNN from demo.ipynb: features (7,) -> 18 B-spline control-point coordinates [mm, rig
    frame], and from there points along the fiber."""

    def __init__(self, cal_dir=CAL_DIR, n_pts=N_PTS):
        path = Path(cal_dir) / MODEL_NAME
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run demo.ipynb once, it trains and saves the CNN")
        d = load_pt(path)
        self.info = {k: d.get(k) for k in ("trained_on", "settings", "feature_cols", "target_cols")}
        self.w = {k: np.asarray(v, np.float64) for k, v in d["state_dict"].items()}
        s = d["scaling"]
        self.c_mean, self.c_std, self.r_std = s["c_mean"], s["c_std"], s["r_std"]
        self.y_mean, self.y_std = np.array(s["y_mean"]), np.array(s["y_std"])
        self.ignore_pd1 = bool((d.get("settings") or {}).get("ignore_pd1"))
        cal = load_calibration(cal_dir)
        knots, degree = d.get("knots") or cal["bspline"]["knots"], d.get("degree") or cal["bspline"]["degree"]
        self.n_ctrl = cal["bspline"]["n_ctrl"]
        self.basis = bspline_basis(knots, degree, np.linspace(0, 1, n_pts))   # (n_pts, n_ctrl)
        self.current_cols = cal["features"]["current_columns"]                  # i1_pa .. i7_pa, in model order

    def features(self, currents, straight):
        """f_k = i_k / i_k,straight - 1 (demo.ipynb), for (7,) or (n, 7) currents [pA]."""
        x = np.asarray(currents, float) / np.asarray(straight, float) - 1
        if self.ignore_pd1:
            x = x.copy()
            x[..., 0] = 0.0
        return x

    def control_points(self, X):
        """(n, 7) features -> (n, n_ctrl, 3) control points [mm]."""
        X = np.atleast_2d(np.asarray(X, np.float64))
        centre = (X[:, :1] - self.c_mean) / self.c_std
        ring = X[:, 1:] / self.r_std
        w = self.w
        h = np.stack([ring, np.repeat(centre, ring.shape[1], 1)], axis=1)        # (n, 2, 6): ring, centre
        h = _gelu(_conv1d_circular(h, w["conv.0.weight"], w["conv.0.bias"]))
        h = _gelu(_conv1d_circular(h, w["conv.2.weight"], w["conv.2.bias"]))
        h = _gelu(h.reshape(len(h), -1) @ w["head.1.weight"].T + w["head.1.bias"])
        y = h @ w["head.3.weight"].T + w["head.3.bias"]
        return (y * self.y_std + self.y_mean).reshape(len(X), self.n_ctrl, 3)

    def shape(self, x):
        """(7,) features -> (n_pts, 3) points along the fiber, clamp -> tip [mm, rig frame]."""
        return self.basis @ self.control_points(x)[0]


# ----------------------------------------------------------------------------- drawing rig-frame shapes on the cameras
class Projector:
    """Rig frame [mm] -> raw pixels of each camera, so shapes can be drawn on the live images.

    `cam_map` {camera key: calibrated camera ('l' / 'r')} and `rot` {calibrated camera: 3x3} come from the camera
    alignment (fiber_cv.align_cameras, as demo.ipynb): which physical camera is which, and how much each was
    turned since calibration. Without them, cameras are taken as recorded and unmoved."""

    def __init__(self, cal, cam_map=None, rot=None):
        self.K = {c: np.array(cal["K"][c]) for c in ("l", "r")}
        self.D = {c: np.array(cal["D"][c]) for c in ("l", "r")}
        self.R_LR, self.t_LR = np.array(cal["R_LR"]), cal["S_MM"] * np.array(cal["T_DIR"])
        self.B, self.O = np.array(cal["RIG_B"]), np.array(cal["RIG_O"])
        self.cam_map = cam_map or {"l": "l", "r": "r"}
        self.rot = rot or {"l": np.eye(3), "r": np.eye(3)}

    def __call__(self, xyz, cam):
        """(n, 3) rig points -> (n, 2) raw pixels of camera `cam` (a key of cam_map)."""
        mc = self.cam_map[cam]
        X = np.asarray(xyz, float) @ self.B + self.O              # rig -> left camera: X = B^T rig + O
        if mc == "r":
            X = X @ self.R_LR.T + self.t_LR
        X = X @ self.rot[mc]                                       # calibrated -> this camera's turn: R^T X
        X = X[X[:, 2] > 1]                                         # in front of the camera
        if not len(X):
            return np.zeros((0, 2))
        px, _ = cv2.projectPoints(X.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K[mc], self.D[mc])
        return px.reshape(-1, 2)
