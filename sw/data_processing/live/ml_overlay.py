"""
    Overlay: fiber shape predicted from the photodiodes by the scikit-learn model trained in
    `notebooks/final pipeline.ipynb`, drawn as a B-spline in each camera view.

        python app --overlay ../data_processing/live/ml_overlay.py:MlOverlay           (capture app)
        python app/replay.py <recording> --overlay ../data_processing/live/ml_overlay.py:MlOverlay

    STUB: until the notebook saves a model, it only computes the features and prints them in the
    view. To finish it, save a bundle at the end of the notebook's modelling section, e.g.

        import joblib
        X, y, _ = get_xy("bspline")
        model = MODELS["nonlinear"]().fit(X, y)                  # the model you settle on
        joblib.dump(dict(model=model, features=F_COLS, targets=TARGETS["bspline"], knots=KNOTS, deg=DEG,
                         ctrl0={k: v.tolist() for k, v in ctrl0.items()}, ref_i_pa=ref_i.tolist()),
                    OUT / "model.joblib")

    and go through the TODOs below. Needs joblib, scipy and scikit-learn in the app's environment
    (the same scikit-learn version as the notebook, or unpickling the model can fail).
"""

from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parents[1] / "notebooks" / "final_pipeline_out" / "model.joblib"
N_PD = 7
I_COLS = [f"i{k}_pa" for k in range(1, N_PD + 1)]
COLOR = (255, 0, 255)  # BGR magenta


class MlOverlay:
    name = "ml"
    color = COLOR
    needs_frames = False  # photodiodes only: in fast mode it reruns on every new MCU reading
    # Seconds of readings averaged into one prediction (MCU sends ~4 / s). The model was trained on
    # 5 s means, so a shorter window is noisier but follows the fiber faster.
    sensor_window = 1.0

    def __init__(self, meta):
        self.bundle = None
        if MODEL.exists():
            import joblib  # only needed once there is a model
            self.bundle = joblib.load(MODEL)
            print(f"ml overlay: model from {MODEL}")
        else:
            print(f"ml overlay: no model at {MODEL}, showing features only")
        self._u = np.linspace(0, 1, 100)

    def features(self, s):
        """f_di1..7 = mean current / straight-fiber reference - 1, as in the notebook."""
        r = s.readings
        if not len(r.get("t", ())):
            return None
        cur = np.array([np.nanmean(r[c]) for c in I_COLS])
        # TODO: reference. The session's own straight-fiber recording (s.baseline, the experiment's
        # center position) cancels the offsets between MCU sessions the notebook found; the training
        # reference (ref_i_pa) matches the model exactly. Pick one once you've compared them.
        ref = s.baseline or (self.bundle or {}).get("ref_i_pa")
        if ref is None:
            return None
        return cur / np.asarray(ref, float) - 1

    def process(self, s):
        f = self.features(s)
        if f is None:
            return None
        out = {"features": f, "curves": {}}
        if self.bundle is None:
            return out
        from scipy.interpolate import BSpline

        b = self.bundle
        y = b["model"].predict(f.reshape(1, -1))[0]
        pred = dict(zip(b["targets"], y))
        # TODO: this assumes target "bspline" (y_{cam}_c{j}_{x,y}, control point 0 = mean clamp point).
        # For another target (e.g. "grid" or "tip_px"), change this and draw().
        for cam, c0 in b["ctrl0"].items():
            js = sorted({int(t.split("_c")[1].split("_")[0]) for t in b["targets"] if t.startswith(f"y_{cam}_c")})
            if not js:
                continue
            ctrl = np.vstack([c0] + [[pred[f"y_{cam}_c{j}_x"], pred[f"y_{cam}_c{j}_y"]] for j in js])
            out["curves"][cam] = BSpline(np.asarray(b["knots"]), ctrl, b["deg"])(self._u)  # (100, 2) camera px
        return out

    def draw(self, view, res):
        for cam, xy in res["curves"].items():
            view.polyline(cam, xy, COLOR, 3)
            view.point(cam, xy[-1], COLOR, 8, -1)  # predicted tip
        if not res["curves"]:  # stub: no model yet, show the features
            x0, y0, x1, _ = view.rects["l"]
            txt = "ml features: " + " ".join(f"{100 * v:+.1f}%" for v in res["features"])
            cv2.putText(view.img, txt, (x0 + 10, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR, 1, cv2.LINE_AA)
