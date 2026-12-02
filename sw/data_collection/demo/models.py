"""
    The ML reconstruction of data_processing/notebooks/demo.ipynb, for live use: the bundle CNN that
    predicts the fiber's 3D B-spline from one MCU reading, and the rig calibration needed to draw
    shapes onto the camera images.

    Needs final_pipeline_out/demo_calibration/ (bspline_export.ipynb writes rig_calibration.json,
    demo.ipynb trains and saves bundle_cnn_bspline_mm.pt). Only numpy: the CNN is small (~8k
    parameters), so it runs in numpy in well under a millisecond, and its .pt file is read without
    torch. That keeps the rig's environment light; the results match the notebook's torch model.

    The training data's light is the firmware's LED_TRAIN setting (colour A0/20/20, reported as
    1064: what the old firmware's "white 0x40" boot frame really showed, led_colour_test.py).
    Readings at LED_FULL (the same colour x1.6: less noise) are converted to it with the dark
    currents from led_calibration.py, if present (to_train_level; led_correction.ipynb).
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
MODEL_NAME = "bundle_cnn_bspline_mm.pt"   # trained on the grid (demo.ipynb)
TAKES_MODEL_NAME = "bundle_cnn_takes.pt"  # trained on recorded takes (takes_training.ipynb): used when it exists
LED_FILE = "led_correction.json"  # written by led_calibration.py
LED_TRAIN = 1064  # LED setting of the ML training data's light (firmware LED_TRAIN: colour A0/20/20)
LED_FULL = 1255   # the same colour as bright as it goes (firmware LED_FULL: FF/33/33)
LED_GAIN = {LED_FULL: 255 / 160}  # light relative to LED_TRAIN, for settings without a calibration


def nominal_gain(level, train):
    """Light at LED setting `level` relative to `train` when both are the same colour (PWM duty), else None."""
    if 0 < level <= 0xFF and 0 < train <= 0xFF:
        return level / train                     # white levels
    if train == LED_TRAIN and level in LED_GAIN:
        return LED_GAIN[level]
    return None
N_PTS = 50  # points per shape, equally spaced in u, clamp -> tip (as in demo.ipynb)


def load_calibration(cal_dir=CAL_DIR):
    path = Path(cal_dir) / "rig_calibration.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run bspline_export.ipynb up to 'Calibration for the demo'")
    return json.loads(path.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- LED brightness
def load_led_correction(cal_dir=CAL_DIR):
    """led_correction.json from led_calibration.py, or None."""
    path = Path(cal_dir) / LED_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def led_model(level, correction, train=LED_TRAIN):
    """(dark c (7,), gain G (7,), note) for converting currents read at LED setting `level` to the training light:
        i_train = c + (i_level - c) / G
    i.e. each reading = dark/offset current c + light, and the light scales with the LED's PWM duty when the colour
    stays the same (white 0xFF / 0x40: 3.980-3.987 for 255/64 while the fiber bends, led_correction.ipynb;
    FF 33 33 / A0 20 20: 1.595-1.598 for 255/160). G is the measured gain_after_dark of a calibrated setting, else
    LED_GAIN. (None, None, note) when there is nothing to convert: setting unknown (older firmware), the training
    light, another colour (white: the light reaches the photodiodes differently), or no matching calibration.
    `train`: the LED setting the model was trained at (BundleCnn.train_led)."""
    if correction and correction.get("train_level", LED_TRAIN) != train:
        correction = None  # made for another training light
    if level is None:
        return None, None, "LED setting unknown"
    level = int(level)
    if level == train:
        return None, None, f"LED {level} (training light)"
    if not correction or "dark_pa" not in correction:
        return None, None, f"LED {level}: not calibrated (demo/led_calibration.py)"
    if level <= 0:
        return None, None, f"LED {level}: off"
    cal = correction.get("levels", {}).get(str(level))
    if cal is not None and "gain_after_dark" in cal:
        return np.asarray(correction["dark_pa"], float), np.asarray(cal["gain_after_dark"], float), \
            f"LED {level}: corrected"
    gain = nominal_gain(level, train)
    if gain is not None:
        return np.asarray(correction["dark_pa"], float), np.full(7, gain), \
            f"LED {level}: corrected (nominal gain {gain:.3f})"
    return None, None, f"LED {level}: another colour than the training light, can't be converted"


def to_train_level(currents, level, correction, train=LED_TRAIN):
    """Photodiode currents (..., 7) [pA] read at LED `level` -> what they'd be at the training level (unchanged
    when led_model has nothing to convert). Features computed from converted currents, against a converted
    straight baseline, are on the training data's scale."""
    c, g, _ = led_model(level, correction, train)
    i = np.asarray(currents, float)
    return i if c is None else c + (i - c) / g


def led_scale(level, correction, straight=None, train=LED_TRAIN):
    """Per-photodiode factors k (7,), f_train = k * f_level, and a short note: the same correction as
    to_train_level, for features already computed against a straight baseline `straight` (currents at `level`;
    default: the calibration's straight fiber). k = (1 - c / i_straight,train) / (1 - c / i_straight,level)."""
    c, g, note = led_model(level, correction, train)
    if c is None:
        return np.ones(7), note
    s = np.asarray(straight if straight is not None else correction["levels"][str(int(level))]["straight_pa"], float)
    return (1 - c / to_train_level(s, level, correction, train)) / (1 - c / s), note


def detect_level(straight, correction, max_ratio=2.5):
    """LED setting of a recording without an led column (firmware before 2026-12-01), from its straight-fiber
    currents (7,) [pA]. That firmware set the LED once at boot, one bit shifted: "0x40" showed the training light
    (LED_TRAIN), "0xFF" white plus the white die at half (~4-5x brighter, a light nothing else reproduces). So:
    LED_TRAIN if the dark-corrected brightness is within `max_ratio` of the calibration's straight fiber in the
    training light (fiber position and sessions vary it ~0.5-2x), else None (unknown). None without a calibration."""
    if not correction or "train_straight_pa" not in correction or correction.get("train_level") != LED_TRAIN:
        return None
    c, ref = np.asarray(correction["dark_pa"], float), np.asarray(correction["train_straight_pa"], float)
    ratio = np.nanmedian((np.asarray(straight, float) - c) / (ref - c))
    if not np.isfinite(ratio) or ratio <= 0:
        return None
    return LED_TRAIN if ratio < max_ratio else None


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

    def __init__(self, cal_dir=CAL_DIR, n_pts=N_PTS, model_name=None):
        names = [model_name] if model_name else [TAKES_MODEL_NAME, MODEL_NAME]
        path = next((Path(cal_dir) / n for n in names if (Path(cal_dir) / n).exists()), Path(cal_dir) / names[-1])
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run demo.ipynb (grid) or takes_training.ipynb once")
        d = load_pt(path)
        self.path = path
        self.info = {k: d.get(k) for k in ("trained_on", "settings", "feature_cols", "target_cols")}
        self.train_led = int(d.get("led", LED_TRAIN))  # LED setting of the training data (older files: the grid's)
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
        self.led_correction = load_led_correction(cal_dir)

    def features(self, currents, straight, led=None):
        """f_k = i_k / i_k,straight - 1 (demo.ipynb), for (7,) or (n, 7) currents [pA], both at LED level `led`.
        At another level than the training data's, both are converted to the training level first (to_train_level)."""
        x = (to_train_level(currents, led, self.led_correction, self.train_led)
             / to_train_level(straight, led, self.led_correction, self.train_led) - 1)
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
