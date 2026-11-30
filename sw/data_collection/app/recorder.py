"""
    Continuous recording of both cameras and the MCU stream, for rendering footage later with
    replay.py (where ML / CV overlays can be rerun as often as the pipeline changes).

    <experiment>/recordings/<timestamp>/
        cam_l.avi, cam_r.avi   every frame the cameras delivered (MJPG)
        frames.csv             cam, idx, t      (idx = frame number in that camera's video)
        sensor.csv             t, t_ms, vref_uv, ..., i7_pa   (every MCU reading)
        meta.json              config, cameras, photodiode baseline, start time, counts

    t is in seconds since the recording started, on one clock (time.monotonic()) for cameras and
    sensor alike. Frames are written from each camera's reader thread through a queue, so the
    GUI loop's frame rate doesn't matter; if the disk can't keep up, frames are dropped (and
    counted in meta.json) rather than stalling the cameras.
"""

import csv
import json
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

QUEUE_FRAMES = 30  # per camera; a 1080p BGR frame is ~6 MB


class _CamWriter:
    """Encodes one camera's frames on its own thread."""

    def __init__(self, recorder, cam, path, fps):
        self.rec, self.cam, self.path, self.fps = recorder, cam, path, fps
        self.q = queue.Queue(QUEUE_FRAMES)
        self.writer, self.size = None, None
        self.written = self.dropped = 0
        self.thread = threading.Thread(target=self._run, name=f"rec {cam}", daemon=True)
        self.thread.start()

    def push(self, frame, t):  # called from the camera's reader thread: must not block
        try:
            self.q.put_nowait((frame, t))
        except queue.Full:
            self.dropped += 1

    def _open(self, frame):
        h, w = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        # OpenCV's own MJPEG encoder: always available, no ffmpeg needed
        self.writer = cv2.VideoWriter(str(self.path), cv2.CAP_OPENCV_MJPEG, fourcc, self.fps, (w, h))
        if not self.writer.isOpened():
            self.writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, (w, h))
        if not self.writer.isOpened():
            raise OSError(f"can't open {self.path} for writing")
        self.size = (w, h)

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            frame, t = item
            if frame.ndim == 2 or frame.shape[2] == 1:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            try:
                if self.writer is None:
                    self._open(frame)
                if (frame.shape[1], frame.shape[0]) != self.size:  # camera came back in another mode
                    frame = cv2.resize(frame, self.size)
                self.writer.write(frame)
            except (OSError, cv2.error) as e:
                print(f"recording {self.cam}: {e}")
                self.dropped += 1
                continue
            self.rec._frame_row(self.cam, self.written, t)
            self.written += 1

    def close(self):
        self.q.put(None)  # after the frames still queued
        self.thread.join()
        if self.writer is not None:
            self.writer.release()


class Recorder:
    def __init__(self, folder, cams, mcu, meta, fps):
        """`cams`: {"l": Camera, "r": Camera}; `mcu`: Mcu or None; `meta`: extra info for meta.json."""
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.cams, self.mcu = cams, mcu
        self.t0 = time.monotonic()
        self.started = datetime.now()
        self.meta = {**meta, "started": self.started.isoformat(timespec="milliseconds"), "fps": fps}
        self._lock = threading.Lock()
        self._frames_f = open(self.folder / "frames.csv", "w", newline="", encoding="utf8")  # noqa: SIM115
        self._frames = csv.writer(self._frames_f)
        self._frames.writerow(["cam", "idx", "t"])
        self._fields = list(meta.get("sensor_fields", []))
        self._sensor_f = open(self.folder / "sensor.csv", "w", newline="", encoding="utf8")  # noqa: SIM115
        self._sensor = csv.writer(self._sensor_f)
        self._sensor.writerow(["t", *self._fields])
        self.sensor_rows = 0
        self._write_meta()
        self.writers = {k: _CamWriter(self, k, self.folder / f"cam_{k}.avi", fps) for k in cams}
        self._cbs = {}
        for k, c in cams.items():
            self._cbs[k] = lambda frame, t, w=self.writers[k]: w.push(frame, t - self.t0)
            c.add_listener(self._cbs[k])
        if mcu:
            mcu.add_listener(self._on_reading)

    @property
    def elapsed(self):
        return time.monotonic() - self.t0

    def _frame_row(self, cam, idx, t):
        with self._lock:
            self._frames.writerow([cam, idx, f"{t:.4f}"])

    def _on_reading(self, t, reading):  # MCU reader thread
        with self._lock:
            self._sensor.writerow([f"{t - self.t0:.4f}", *(reading.get(f, "") for f in self._fields)])
            self.sensor_rows += 1

    def _write_meta(self):
        (self.folder / "meta.json").write_text(json.dumps(self.meta, indent=1, default=str))

    def stop(self):
        for k, c in self.cams.items():
            c.remove_listener(self._cbs[k])
        if self.mcu:
            self.mcu.remove_listener(self._on_reading)
        for w in self.writers.values():
            w.close()
        with self._lock:
            self._frames_f.close()
            self._sensor_f.close()
        self.meta.update(duration_s=round(self.elapsed, 3),
                         frames={k: w.written for k, w in self.writers.items()},
                         dropped_frames={k: w.dropped for k, w in self.writers.items()},
                         sensor_rows=self.sensor_rows)
        self._write_meta()
        drops = sum(w.dropped for w in self.writers.values())
        print(f"Recording saved to {self.folder} ({self.elapsed:.1f}s, "
              + ", ".join(f"{k}: {w.written} frames" for k, w in self.writers.items())
              + f", {self.sensor_rows} sensor rows" + (f", {drops} frames dropped" if drops else "") + ")")
