"""
    Overlay: CV ground truth, the fiber centerline segmented in each camera image as in
    `notebooks/final pipeline.ipynb`.

        python app --overlay ../data_processing/live/cv_overlay.py:CvOverlay --overlay-mode sync
        python app/replay.py <recording> --overlay ../data_processing/live/cv_overlay.py:CvOverlay

    STUB: `segment()` returns nothing yet. To finish it, move the notebook's segmentation
    (cap_mask, the clamp search, the min-cost path and the edge refinement) into a module, e.g.
    `data_processing/pipeline/segment.py`, import it in the notebook and here, and return the
    centerline. Two things the notebook does over the whole dataset need to become fixed settings
    for single images: the clamp column per camera (now a median over all images) and the tuned
    constants (CAP_*, CLAMP_*, ...). Needs scipy and scikit-image in the app's environment.

    Segmentation takes long per 1080p image, so live it lags behind the cameras. Render footage
    with replay.py: `--timing offline` has ground truth on every frame.
"""

import sys
from pathlib import Path

import cv2

sys.path.append(str(Path(__file__).resolve().parents[1]))  # sw/data_processing, for shared pipeline code
COLOR = (80, 255, 80)  # BGR green


def segment(img, cam):
    """Fiber centerline in camera `cam` ("l" / "r") as (N, 2) image px, clamp -> cap, or None.

    TODO: e.g.
        from pipeline.segment import segment_image
        return segment_image(img, CLAMP_X[cam])["centerline"][:, 2:4]
    """
    return None


class CvOverlay:
    name = "cv"
    color = COLOR
    needs_frames = True
    sensor_window = 0.0

    def __init__(self, meta):
        pass  # TODO: load per-camera settings (clamp column, thresholds) here

    def process(self, s):
        out = {}
        for cam, img in s.frames.items():
            if img is not None:
                out[cam] = segment(img, cam)
        return out

    def draw(self, view, res):
        for cam, xy in res.items():
            if xy is None:
                x0, y0, _, _ = view.rects[cam]
                cv2.putText(view.img, "cv: segment() not implemented", (x0 + 10, y0 + 340),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR, 1, cv2.LINE_AA)
                continue
            view.polyline(cam, xy, COLOR, 2)
            view.point(cam, xy[-1], COLOR, 8, 2)  # tip (cap)
