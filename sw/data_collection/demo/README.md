# Demo video

Tools for the demo video. The rig records cameras and photodiodes live. The ML reconstruction and CV ground truth
are computed afterwards, so each ML output gets a CV comparison at the same moment. Then everything is rendered
into one video, with the phone footage of the team doing the movements.

```
+--------------------------+--------------------------+
|  Camera L + photodiodes  |  Camera R                |
|  (vs center baseline)    |                          |
+------- movement step caption (+x, circle, ...) -----+
|  Phone video (synced)    |  3D: ML reconstruction   |
|                          |  vs CV ground truth      |
+--------------------------+--------------------------+
```

The tools use the same environment as the grid capture app (`pip install -r requirements.txt`, which now includes
matplotlib). Run them from `sw/data_collection`.

## 1. Record takes: `demo/record.py`

```
python demo/record.py --list                 # cameras and serial ports
python demo/record.py                        # last used cameras / port, or --cam0 / --cam1 / --device
```

1. Start the phone recording.
2. Hold the fiber straight at the center and press `b`. The photodiode panel then shows each diode's change from
   this baseline, as in the grid capture app. Alternatively, start with `--baseline <experiment>/sensor_data/<center>.csv`.
3. Press `r` to start a take.
4. Clap or tap the fiber where both the phone and a rig camera can see it, and press `k` at the same time. This
   marker makes the moment easy to find later.
5. Before each movement, press `n`: `+x`, `-x`, `+y`, `-y`, then `circle` (change the list with `--steps`). The steps
   become captions in the video.
6. Press `r` to stop. Each take is saved to `../data/demo/<timestamp>/` (folder layout in `demo/take.py`).

Camera videos are large (several MB/s per camera at 1080p). The `.avi` and `.mp4` files under `sw/data/demo` are
gitignored, because GitHub rejects files over 100 MB. The small csv / json files are still tracked.

## 2. Post-process: ML and CV → `shapes.npz`

In a notebook, load the take and save 3D shapes for the renderer:

```python
import sys; sys.path.append("../../data_collection/demo")
from take import Take, save_shapes

tk = Take("../../data/demo/<take>")
t = tk.sensor["t"]                                # one ML output per MCU reading, for example
for ti, frames in tk.frames_at(t):                # camera frames at the same moments: frames["l"], frames["r"]
    ...                                           # CV ground truth from the frames, ML from the readings
save_shapes(tk.folder, t=t, pred=pred_xyz, truth=truth_xyz, units="mm")   # (N, points, 3), z up, clamp -> tip
```

`tk.baseline` holds the straight-fiber currents and `tk.steps()` the movement steps. If CV runs at other times than
ML, pass `t_truth=...`.

### Real-time effect

To show what the ML would have looked like live, run it through `realtime()`. It runs one sample at a time:
samples that arrive while it's still busy are skipped, and each result appears when it would have finished.

```python
from take import realtime

runs = realtime(t, lambda i: predict(i), latency=0.25)    # [(i, t_start, t_done, result)]
idx = [i for i, *_ in runs]
t_done = [d for _, _, d, _ in runs]
pred = [r for *_, r in runs]

# ground truth of the same samples, shown together with the prediction (both delayed):
save_shapes(tk.folder, t=t_done, pred=pred, truth=truth_xyz[idx], units="mm")
# or ground truth when it happened, so the prediction visibly lags behind it:
save_shapes(tk.folder, t=t_done, pred=pred, truth=truth_xyz, t_truth=t, units="mm")
```

- `latency`: seconds per run. Leave it out to use `predict`'s measured time on this computer. That is only
  realistic if `predict` does everything the live system would: windowing, features and the model. A scikit-learn
  model on 7 features alone takes about a millisecond and would drop nothing.
- `policy`: `"latest"` (default) means that once free, the worker takes the newest sample that has arrived. At 5 Hz
  samples and 4 runs/s, one sample in five is dropped. `"drop"` skips everything that arrived while busy and waits
  for the next sample, which runs only every other one in that example.
- If outputs end up more than 1 s apart, render with `--hold <seconds>` so the shape stays on screen until the
  next one.

## 3. Line up the phone video: `demo/sync.py`

```
python demo/sync.py ../data/demo/<take> phone.mp4
```

Find the clap in both views. `m` jumps the rig camera to the `k` marker. Step the rig with `a`/`d` and the phone with
`j`/`l` (one frame; Shift for one second), check with `SPACE` (plays both), and press `s` to save the offset to
`<take>/sync.json`.

## 4. Render: `demo/render.py`

```
python demo/render.py ../data/demo/<take>                  # phone + offset from sync.json, shapes.npz if present
python demo/render.py ../data/demo/<take> --spin 6         # slowly rotate the 3D view
python demo/render.py ../data/demo/<take> --phone phone.mp4 --offset 3.25 --start 5 --end 65
```

Output in `<take>/render/`:

- `demo.mp4`: the full layout, 1920 x 1080.
- `clips/`: `cameras.mp4`, `shape3d.mp4` and `phone.mp4`, all starting at the same moment, for editing elsewhere.
  - `steps.srt`: the movement captions as subtitles.
  - `timeline.txt`: step and marker times, and where to place the original phone file (with its audio) in an
    editor timeline.

Without `shapes.npz`, the 3D panel says that no shapes exist yet. Without a phone video, the 3D panel takes the
whole bottom row. The renderer drops audio; use the original phone file in an editor if you need it.
