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

### CV on every camera frame: `demo/cv_frames.py`

The notebook segments one frame pair per MCU reading (~4/s), and `live.py --cv` keeps up with ~2/s. For a smooth
ground truth in the video, run the same CV (`fiber_cv.py`) on every frame pair of the recorded videos (~15/s):

```
python demo/cv_frames.py ../data/training/<take>           # all cores but 2; --workers N, --redo
```

It saves every pair to `<take>/cv_frames.npz` (NaN where the CV failed, `problem` says why) and puts the valid
shapes into `shapes.npz` as the truth track, keeping its ML track (`--no-shapes` to leave it alone). The previous
`shapes.npz` is kept once, as `shapes_live.npz` if it came from `live.py`, else `shapes_prev.npz`. Run it after
the notebook if you use both: the notebook writes `shapes.npz` without it.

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

## Live demo: `demo/live.py`

Shows the ML reconstruction in real time: a 3D plot, with the predicted fiber also drawn onto both camera images.
The CV ground truth can run live next to it.

```
+-------------------------------+-----------------+
|  3D: ML reconstruction        |  Camera L       |
|  (+ CV ground truth)          |  + shapes drawn |
|  photodiodes vs baseline      +-----------------+
|                               |  Camera R       |
+-------------------------------+-----------------+
```

```
python demo/live.py                                        # last used cameras / port, like record.py
python demo/live.py --cv                                   # CV ground truth on from the start
python demo/live.py --replay ../data/demo/<take> --cv      # play a recorded take instead (rehearsal, no rig)
```

It needs `final_pipeline_out/demo_calibration/` from the notebooks: run `bspline_export.ipynb` up to *Calibration
for the demo*, then `demo.ipynb` once to train and save the CNN.

1. Hold the fiber straight and press `b`. The ML needs this baseline, as in `record.py` (or use `--baseline <csv>`).
2. From then on, every MCU reading gives an ML shape (orange).
3. Press `c` to turn the CV ground truth (blue) on or off. When it's turned on, the app first matches the cameras to
   the calibration (about 5 s; the fiber should hang straight). It works out which camera is which and corrects
   small camera movements, as `demo.ipynb` does for a take. Press `a` to match the cameras again.

Other keys: `v` turns the shapes on the camera images on or off, `f` toggles full screen, `r` / `n` / `k` record a
take as in `record.py`, and `q` quits.

**Performance.** Tested on the recorded take with `--replay`:

- ML: The CNN runs in numpy (the same results as the notebook's torch model, to 0.0001 mm). Each reading takes
  about 0.3 ms, so the ML never falls behind the MCU (4 readings/s). It doesn't need torch.
- CV: Segmentation takes about 0.4 s per camera frame. It runs in worker processes on the newest frames, so it never
  slows the ML or the display. Each frame pair is split into its left and right views, which are segmented at the
  same time.
  - The default `--cv-workers 2` gives about 2 shapes/s, shown 0.5 s after the frames were taken.
  - `--cv-workers 4` gives about 4 shapes/s with the same delay, if the computer has the cores.
- Display: about 45 fps with CV on. `--spin` redraws the 3D view 8 times/s, which brings the display down to
  about 18 fps.

The 3D panel shows the newest ML and the newest CV shape. The CV shape is about 0.5 s older, so during fast movement
the two differ by more than the ML error. To avoid counting that lag, the *tip error* compares the CV shape with the
ML from the same moment.

**Dependencies.** The ML needs only `requirements.txt`. The CV also needs `pip install scipy scikit-image`.
Without them, `c` says so and the ML keeps running.

**Takes recorded here.** A take recorded with `r` is the same as one from `record.py`. It also gets
`shapes_live.npz`, the shapes as they were shown live, timed by when they appeared. To render it:

```
python demo/render.py ../data/demo/<take> --shapes ../data/demo/<take>/shapes_live.npz
```

The ML/CV code lives in `demo/models.py` and `demo/fiber_cv.py`, copied from `demo.ipynb`. If the notebook's model
or CV changes, update these too.

## Training data from takes: `takes_training.ipynb`

The quick way to collect training data: continuous takes, labelled afterwards by the cameras (every MCU reading,
~4 per second). Record at white 0xFF (the firmware's boot setting since 2026-12-01), after ~10 min of warm-up:

```
python demo/record.py --out ../data/training
```

Per take: `r`, hold the fiber **straight and still for 3 s** (the take's baseline), then move it **slowly**
(tip < 40 mm/s: faster readings are dropped) through every shape you want the model to know, incl. the demo moves;
keep hands out of the fiber between the clamp and the green cap; `r` to stop. 2-3 min per take, several takes.
Then run `data_processing/notebooks/takes_training.ipynb`: it labels the readings in parallel (~2 min per 3-min
take on 16 cores, cached), drops failed / fast ones, trains the bundle CNN, reports the error with blocks of time
held out, and saves `bundle_cnn_takes.pt` next to the grid model. `live.py` and `demo.ipynb` use it whenever it
exists (delete or rename it to go back to the grid CNN); its LED setting is saved with it, so readings at that
setting need no conversion.

## LED brightness: `demo/led_calibration.py`

> **Since 2026-12-01** the training data's light is known to be the colour G/R/B = A0/20/20, not white 0x40 (see
> *LED colour of the training data* below). The firmware's `m` is now that colour (reported as `led` 1064) and `f` the
> same colour as bright as it goes (FF/33/33, 1255, ×1.6 the light, about half the noise); `w` / `W` are white
> 0x40 / 0xFF, for diagnostics only. The firmware boots at `f`. Everything below works the same with train = 1064 and
> full = 1255; the numbers quoted are from the white calibration. `led_correction.json` is currently the interim one
> from `led_colour_test.py` (straight + dark only); run `led_calibration.py` once with the new firmware to replace it
> and get the paired check.

The ML training data (grid, 2026-11-23) was recorded with the LED at 0x40. At full brightness (0xFF), the readings
have 3–6× less noise. The features (`i / i_straight − 1`) cancel a per-photodiode gain but not an offset (dark
current, amplifier and reference offsets). So at 0x40 the same bend gives a smaller feature, and by a different
amount for each photodiode. This script measures each photodiode's dark current `c` (LED off) and checks the
model: every reading is `c` plus light that scales with the LED level. Readings at 0xFF are then converted to
0x40 before the features are computed: `i_0x40 = c + (i_0xFF − c) / G`, with `G` ≈ 255/64 = 3.98
(`models.to_train_level`). For features, this is a factor `k` per photodiode, `f_0x40 = k · f_0xFF`. It needs
about 2 minutes and no ground truth. `data_processing/notebooks/led_correction.ipynb` plots the calibration and
compares the corrections.

1. Flash the sensor firmware (`fw/apps/sensor`). It adds LED commands: `x` off, `m` 0x40, `f` full, `a` alternate
   0x40/0xFF every sample. It also adds the LED level as the last CSV column (older software ignores it). It starts
   at full brightness.
2. Close the other apps (they hold the serial port), then run `python demo/led_calibration.py`. Follow the
   prompts:
   - fiber hanging straight while the LED alternates and warms up (until it drifts less than 0.05 %/min; Ctrl+C
     skips the wait), then 12 s of straight readings
   - about 60 s of slowly bending the fiber in all directions
   - straight again, then LED off for the dark readings (last, so the LED doesn't cool down before the rest)
3. It prints a table and saves `led_correction.json` next to the model. It also saves the raw readings to
   `../data/led_calibration/<timestamp>/`.

Reading the table:

- `gain after dark` should be about 3.98 (255/64) on every photodiode. If it is, the model holds. If it isn't,
  the light reaching the photodiodes changed between brightness levels.
- `k offset (used)` is the model's factor, from the dark and straight readings.
- `k paired (check)` is the slope of the 0x40 feature against the 0xFF feature while bending, through 0 and with
  an intercept. It is only a check. It also absorbs whatever else changed while you moved the fiber: on 12-01,
  the gain of PD2 and PD3 rose by 0.1–0.2 % while the fiber was moving, so their slope through 0 came out as 1.13
  and 1.24 instead of the model's 0.91 and 0.89. The first version of this script used this slope.
- `--refit <folder>` fits a saved calibration again (no MCU needed).
- The drift row compares the two straight phases. Slow drift is removed by interpolating each level's baseline
  between them, but large values mean the LED was still warming up.

`live.py` then converts every reading at 0xFF automatically. The status bar shows `LED 255: corrected`, or
`not calibrated` if the file is missing. Take the baseline (`b`) at the same LED level you run at; `live.py` warns
if the level changed since. For firmware that doesn't report the LED level, pass `--led 255`.

Takes from `record.py` / `live.py` save the LED level with every reading (`led` column of `sensor.csv`) and in
`meta.json`. `demo.ipynb` converts takes at another level automatically (`LED_CORRECTION = "model"`; `"paired"`
and `"none"` are there to compare against the CV ground truth). For older takes without the column, it detects
the level from the currents (`TAKE_LED` overrides it). Elsewhere:

```python
from models import CAL_DIR, load_led_correction, to_train_level
cor = load_led_correction(CAL_DIR)
X = to_train_level(I, led, cor) / to_train_level(I_straight, led, cor) - 1   # currents (n, 7) at LED `led`
```

### LED colour of the training data: `demo/led_colour_test.py`

The NeoPixel is an SK6812 RGBW (4 dies, 32-bit frames). Until 2026-12-01 the firmware set it only at boot, and the
first frame after power-up arrives shifted by one bit, because the data line sits high until the first SPI transfer.
So "white 0x40" was shown as G R B = A0 20 20 (green-heavy), and "white 0xFF" also lit the white die at half. The
firmware now sends a throwaway frame first. It has two extra settings: `g` (A0 20 20, the old boot colour) and `G`
(FF 33 33, the same colour as bright as it goes). The test records white 0x40, `g`, `G`, white 0xFF and dark with
the fiber straight, and checks which one matches the straight fiber of the 11-30 demo takes. Result (12-01, 18:36):
`g` matched to 2.3 % rms, white 0x40 15 %; `G` / `g` = 1.595–1.598 on every photodiode. So `m` / `f` are now `g` / `G`.
Recordings without an `led` column (before 12-01) are the training light, unless they were booted at full brightness
(white die on, ~4–5× brighter): those can't be converted (`models.detect_level` returns None).

## LED warm-up: `demo/led_warmup.py`

After being dark (power-up, LED off, or a change of level), the LED's light keeps changing for minutes while it
warms up. Every photodiode changes by about the same percentage: on 12-01, 8.5–10 min after power-up, it was still
about +0.04 %/min. A typical bend signal is about 0.3%, so a baseline taken during warm-up drifts into false
bends. The common part can't just be removed from the features, because about a third of the real bend signal is
common to all photodiodes too. Instead, wait until the LED is warm before taking a baseline.

The firmware reports `led_ms`, the time since the LED was last set (last CSV column). This script measures once how
long warm-up takes:

```
python demo/led_warmup.py              # LED off 5 min, then full; records until stable (< 0.03 %/min for 2 min)
python demo/led_warmup.py --off 0      # from now: run it right after plugging in the MCU for the cold-start case
```

The fiber has to hang still for the whole measurement, up to `--minutes` (default 30); Ctrl+C stops early. It
fits an exponential and saves `stable_after_s` to `led_warmup.json` next to the model. If it stopped before the
drift settled, the time is extrapolated from the fit. The result holds for that much time dark: after longer (a
night), warm-up takes longer.

`live.py` then shows `LED warming up: ~N min left` while `led_ms` is shorter than that. Until the warm-up is
measured, it assumes 10 min. A baseline (`b`) taken during warm-up gets a warning to take it again later. After
`led_calibration.py`, the LED warms up again: it alternated during the calibration, so it is cooler than at full
brightness.
