# Data Collection Application

## Requirements

- Python 3.12>=

## How to use

In your terminal of choice, create a virtual environment in the `data_collection` folder (optional) and run `pip install -r requirements.txt` to install dependencies.

Once everything installs, run `python app` in your shell from this folder.

Before using the application, ensure the following:

- You are plugged in to the cameras
- You are plugged into the MCU
- Connections to photodiodes, LEDs, and other equipment are secure
- Config:
  - 20x20 grid
  - 5 second snapshot length
  - 1920x1080 images @ 30FPS
  - If you are resuming from an in-progress experiment, use the folder browser button to select that folder

Once you click start, check that:

- The left camera feed matches the camera marked 'L', and the right camera feed matches the camera marked 'R'
  - If not, close the app and start again, changing which camera maps to what

As you collect snapshots, periodically check that data is being saved properly. Cameras may momentarily disconnect if the connectors are touched. The app will attempt to recover if this happens.

Quit the app by pressing 'q' when you're done!

## Measurement mode (extra snapshots for repeatability / drift)

Press `m` to take extra snapshots of positions you pick, instead of stepping through the grid. The preview gets an orange border while it's on.

- Move to a position with `WASD`/arrows, then press `SPACE` for each extra snapshot. The position doesn't advance.
- The mini map shows each position's count of extra snapshots in an orange cell, and the top line shows the count for the current position.
- `m` again returns to normal grid capture.

Extra snapshots are saved apart from the grid, so they never count as (or overwrite) grid positions:

```
<experiment>/repeat/grid_data/img_r02_c03_t001_l.png, ..._r.png, log.csv (includes a trial column)
<experiment>/repeat/sensor_data/img_r02_c03_t001.csv
```

Snapshot numbers (`t001`, `t002`, ...) continue from what's already on disk, so resuming an experiment keeps counting.

## Recording footage (with ML / CV overlays)

Press `r` to start a continuous recording of both cameras and the MCU stream, and `r` again to stop. It's saved
next to the experiment's data, independent of snapshots (you can take snapshots while recording):

```
<experiment>/recordings/<timestamp>/cam_l.avi, cam_r.avi, frames.csv, sensor.csv, meta.json
```

Recordings are large (several MB/s per camera at 1080p). Render a video from one with `app/replay.py`, from this
folder:

```
python app/replay.py <recording> --overlay ../data_processing/live/ml_overlay.py:MlOverlay \
    --overlay ../data_processing/live/cv_overlay.py:CvOverlay --mode sync --out demo.mp4
```

Overlays are plain classes in any `.py` file (`file.py:ClassName`, interface in `app/overlays.py`); the stubs for
ML inference and CV ground truth are in `../data_processing/live/`. They rerun on the raw recording, so the footage
can be rendered again whenever the model or the segmentation changes. The same `--overlay` options work live in
the capture app (`python app --overlay ...`), drawn on the preview.

- `--mode fast` (`--overlay-mode` in the app): each overlay updates as often as it can. ML reruns on every MCU
  reading, CV whenever it finishes, so ML stays live while CV lags behind.
- `--mode sync`: all overlays run on the same frames and sensor window and update together, so prediction and
  ground truth always show the same instant.
- `--timing live` (replay default): results show up after as long as they took to compute, like in the app.
  `--timing offline`: every overlay runs on every frame with no latency (slow with CV, but ground truth on every
  frame).

Overlays run inside the app's Python, so their packages (scikit-learn, scipy, joblib, scikit-image) must be
installed in this environment, with the same scikit-learn version the model was trained with.
