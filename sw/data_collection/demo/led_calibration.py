"""
    LED brightness calibration: lets the ML use readings taken with more light than its training
    data. The training data's light is the firmware's LED_TRAIN ('m': colour A0/20/20, reported as
    1064), the brightest setting in that colour LED_FULL ('f': FF/33/33, 1255, x1.6 the light).
    (Until 2026-12-01 this compared white 0x40 / 0xFF, below; the training light turned out to be
    that colour, led_colour_test.py. The maths is the same; "0x40" / "0xFF" stand for train / full.)

    Why it's needed: features are f = i / i_straight - 1. A pure per-photodiode gain cancels in
    that ratio, but an offset c (dark current, amplifier and reference offsets) doesn't:
        f = g ds / (g s0 + c)
    At 0x40 the offset is a larger share of the reading, so the same bend gives a smaller f.
    Per photodiode, f_0x40 = k f_0xFF; this script measures k and saves it next to the model
    (led_correction.json), where models.BundleCnn applies it to readings taken at 0xFF.

    What is used (models.to_train_level): readings at 0xFF are converted to 0x40 with the LED-off
    (dark) currents c and the gain G = (i_0xFF - c) / (i_0x40 - c), i_0x40 = c + (i_0xFF - c) / G,
    which for features is k = (1 - c / i_straight,0x40) / (1 - c / i_straight,0xFF) ("k offset").
    The paired readings check it: the firmware alternates 0x40 / 0xFF every sample while you bend
    the fiber in all directions. G should be 255/64 = 3.98 for every photodiode, and stay that while
    the fiber moves (2026-12-01: 3.980-3.987, within 0.1 %). The table also shows the paired slopes
    of f_0x40 against f_0xFF (through 0, and with an intercept), for comparison only: they also
    absorb whatever else changed while the fiber was moved (e.g. stray light), so they don't carry
    over to other recordings. data_processing/notebooks/led_correction.ipynb plots all of this.

    Needs the sensor firmware with the LED commands (x / m / f / a; fw/apps/sensor). Steps, with
    prompts: fiber straight (the LED alternates and warms up until its drift is below
    WARM_THRESHOLD; Ctrl+C skips the wait), fiber moved around, fiber straight again (the two
    straight phases give each level's baseline, interpolated in between for slow drift), and
    finally LED off for the dark readings (last, so the LED doesn't cool down before the rest).
    The LED is left at full brightness (--final): it then warms up again (led_warmup.py).
    Raw readings are saved to ../data/led_calibration/<timestamp>/.

    Run from sw/data_collection (close the other apps first: they hold the serial port):
      python demo/led_calibration.py                  port from .demo.json (last used), or --device
"""

import argparse
import csv
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from common import esp
from led_warmup import drift, mcu_port
from models import CAL_DIR, LED_FILE, LED_FULL, LED_GAIN, LED_TRAIN

I_COLS = [f"i{k}_pa" for k in range(1, 8)]
DARK_S, STRAIGHT_S, MOTION_S, SETTLE_S = 6.0, 12.0, 60.0, 0.8
WARM_THRESHOLD = 0.05  # [%/min] start measuring below this drift (slow drift is interpolated out)
WARM_MAX_S = 900.0


class Collector:
    """Every MCU reading with the phase it was taken in (reader thread -> list)."""

    def __init__(self, mcu):
        self.rows, self.phase, self.lock = [], None, threading.Lock()
        mcu.add_listener(self._on)

    def _on(self, t, reading):
        if self.phase is not None:
            with self.lock:
                self.rows.append((t, self.phase, dict(reading)))

    def run(self, mcu, phase, seconds, cmd=None, show=None):
        if cmd:
            mcu.send_cmd(cmd)
            time.sleep(SETTLE_S)  # a command can land mid-sample: skip the readings around it
        self.phase = phase
        t_end = time.monotonic() + seconds
        while (left := t_end - time.monotonic()) > 0:
            msg = f"  {phase}: {left:4.0f} s left"
            if show:
                msg += "  " + show(self)
            print(msg.ljust(100), end="\r", flush=True)
            time.sleep(0.5)
        self.phase = None
        print(f"  {phase}: done, {sum(1 for r in self.rows if r[1] == phase)} readings".ljust(100))

    def warm_up(self, level, threshold=WARM_THRESHOLD, max_s=WARM_MAX_S):
        """Collect "warmup" readings until the drift at `level` stays below `threshold` for 30 s (fiber still).
        Ctrl+C skips the rest of the wait. Returns (seconds waited, last drift [%/min])."""
        self.phase, t0, since, rate = "warmup", time.monotonic(), None, np.nan
        try:
            while time.monotonic() - t0 < max_s:
                time.sleep(1.0)
                t, i = phase_arrays(self.rows, "warmup", level)
                if len(t) < 2:
                    continue
                rate, se = drift(t, i)
                ok = np.isfinite(rate) and abs(rate) < threshold
                since = (since or t[-1]) if ok else None
                print(f"  warming up {time.monotonic() - t0:4.0f} s: drift {rate:+.3f} +/- {se:.3f} %/min "
                      f"(waiting for < {threshold}; Ctrl+C to go on now)".ljust(100), end="\r", flush=True)
                if since is not None and t[-1] - since >= 30:
                    break
        except KeyboardInterrupt:
            pass
        self.phase = None
        waited = time.monotonic() - t0
        print(f"  warm-up: {waited:.0f} s, drift {rate:+.3f} %/min".ljust(100))
        return waited, rate


def phase_arrays(rows, phase, led=None):
    sel = [(t, r) for t, p, r in rows if p == phase and (led is None or r.get("led") == led)]
    return (np.array([t for t, _ in sel]), np.array([[r[c] for c in I_COLS] for _, r in sel], float).reshape(-1, 7))


def fit(rows, train=LED_TRAIN, full=LED_FULL):
    """k per photodiode from the collected rows. Returns a dict (saved as led_correction.json)."""
    _, dark = phase_arrays(rows, "dark")
    base = {}
    for lvl in (train, full):
        ta, a = phase_arrays(rows, "straight", lvl)
        tb, b = phase_arrays(rows, "straight_after", lvl)
        if len(a) < 3:
            raise RuntimeError(f"too few straight readings at LED {lvl}: is the firmware alternating?")
        base[lvl] = dict(t=[ta.mean(), tb.mean() if len(b) >= 3 else ta.mean()],
                         i=[a.mean(0), b.mean(0) if len(b) >= 3 else a.mean(0)], sd=a.std(0) / a.mean(0))

    def feats(lvl):
        t, i = phase_arrays(rows, "motion", lvl)
        bt, bi = base[lvl]["t"], base[lvl]["i"]
        w = np.clip((t - bt[0]) / (bt[1] - bt[0]), 0, 1)[:, None] if bt[1] > bt[0] else np.zeros((len(t), 1))
        return t, i / ((1 - w) * bi[0] + w * bi[1]) - 1      # baseline drifting linearly between the two

    t_lo, f_lo = feats(train)
    t_hi, f_hi = feats(full)
    if len(t_lo) < 10 or len(t_hi) < 10:
        raise RuntimeError("too few readings while moving the fiber")
    # f_full at the moments of the train-level readings (neighbours are one sample, 0.25 s, away)
    j = np.searchsorted(t_hi, t_lo)
    ok = (j > 0) & (j < len(t_hi))
    ok[ok] &= (t_hi[j[ok]] - t_hi[j[ok] - 1]) < 0.8
    f_hi_at = np.column_stack([np.interp(t_lo[ok], t_hi, f_hi[:, d]) for d in range(7)])
    f_lo_ok = f_lo[ok]

    i_lo0, i_hi0 = base[train]["i"][0], base[full]["i"][0]
    c = dark.mean(0) if len(dark) else np.zeros(7)
    k_off = (1 - c / i_lo0) / (1 - c / i_hi0)
    k_pair = (f_lo_ok * f_hi_at).sum(0) / np.maximum((f_hi_at ** 2).sum(0), 1e-30)
    r2 = 1 - ((f_lo_ok - k_pair * f_hi_at) ** 2).sum(0) / np.maximum((f_lo_ok ** 2).sum(0), 1e-30)
    k_icpt, icpt = np.array([np.polyfit(f_hi_at[:, d], f_lo_ok[:, d], 1) for d in range(7)]).T
    signal = np.percentile(np.abs(f_lo_ok), 95, axis=0) / np.maximum(base[train]["sd"], 1e-12)
    k = k_off                                                 # the model (models.to_train_level); paired: check only
    drift = {lvl: (100 * (base[lvl]["i"][1] / base[lvl]["i"][0] - 1)).tolist() for lvl in (train, full)}
    return {
        "description": "f_train = k * f_level per photodiode (i1..i7): features at LED `level` scaled to the "
                       "training level; written by demo/led_calibration.py",
        "train_level": train,
        "levels": {str(full): {
            "k": k.tolist(), "method": ["offset"] * 7,
            "k_paired": k_pair.tolist(), "k_offset": k_off.tolist(), "r2_paired": r2.tolist(),
            "k_paired_intercept": k_icpt.tolist(), "intercept_pct": (100 * icpt).tolist(),
            "signal_over_noise": signal.tolist(), "straight_pa": i_hi0.tolist(),
            "noise_pct": (100 * base[full]["sd"]).tolist(),
            "gain_after_dark": ((i_hi0 - c) / (i_lo0 - c)).tolist(),
        }},
        "train_straight_pa": i_lo0.tolist(), "train_noise_pct": (100 * base[train]["sd"]).tolist(),
        "dark_pa": c.tolist(), "drift_pct": {str(k_): v for k_, v in drift.items()},
        "pairs": int(ok.sum()), "recorded": datetime.now().isoformat(timespec="seconds"),
    }


def report(res):
    lv = next(iter(res["levels"].values()))
    full, train = int(next(iter(res["levels"]))), res["train_level"]
    expect = LED_GAIN.get(full) if train == LED_TRAIN else full / train if max(full, train) <= 0xFF else None
    rows = [("", [f"i{d}" for d in range(1, 8)]),
            (f"straight {train} [nA]", [f"{x / 1e3:.1f}" for x in res["train_straight_pa"]]),
            (f"straight {full} [nA]", [f"{x / 1e3:.1f}" for x in lv["straight_pa"]]),
            ("dark (LED off) [nA]", [f"{x / 1e3:.1f}" for x in res["dark_pa"]]),
            (f"gain after dark ({expect:.2f}?)" if expect else "gain after dark",
             [f"{x:.3f}" for x in lv["gain_after_dark"]]),
            ("noise train / full [%]", [f"{a:.3f}/{b:.3f}" for a, b in zip(res["train_noise_pct"], lv["noise_pct"])]),
            ("k offset (used)", [f"{x:.3f}" for x in lv["k_offset"]]),
            ("k paired (check)", [f"{x:.3f}" for x in lv["k_paired"]]),
            ("  R^2, signal/noise", [f"{a:.2f},{b:.0f}" for a, b in zip(lv["r2_paired"], lv["signal_over_noise"])])]
    if "k_paired_intercept" in lv:
        rows.append(("  w/ intercept: k, b [%]", [f"{a:.3f},{b:+.2f}" for a, b in zip(lv["k_paired_intercept"],
                                                                                     lv["intercept_pct"])]))
    for name, vals in rows:
        print(f"  {name:24s}" + "".join(f"{v:>13s}" for v in vals))
    print("  straight drift between the two straight phases [%]:",
          {k: np.round(v, 2).tolist() for k, v in res["drift_pct"].items()})


def refit(folder, cal_dir):
    """Fit again from <folder>/readings.csv; keeps the other fields of <folder>/led_correction.json and saves it
    there and to cal_dir."""
    folder = Path(folder)
    rows = []
    with open(folder / "readings.csv", newline="", encoding="utf8") as f:
        for r in csv.DictReader(f):
            reading = {c: int(r[c]) for c in (*esp.FIELDNAMES, "led") if r.get(c, "") != ""}
            if not esp.is_corrupt(reading):
                rows.append((float(r["t"]), r["phase"], reading))
    old_file = folder / LED_FILE
    old = json.loads(old_file.read_text(encoding="utf-8")) if old_file.exists() else {}
    levels = sorted({r["led"] for _, ph, r in rows if ph == "straight" and "led" in r})
    if len(levels) != 2:
        raise SystemExit(f"ERROR: expected two LED settings in the straight phase, found {levels}")
    train = old.get("train_level", min(levels))
    res = fit(rows, train=train, full=next(lv for lv in levels if lv != train))
    for key in ("recorded", "data", "warmup_s", "warmup_drift_pct_per_min"):
        if key in old:
            res[key] = old[key]
    res["refit"] = datetime.now().isoformat(timespec="seconds")
    print(f"{res['pairs']} paired readings while moving ({folder}):")
    report(res)
    old_file.write_text(json.dumps(res, indent=1))
    Path(cal_dir).mkdir(parents=True, exist_ok=True)
    (Path(cal_dir) / LED_FILE).write_text(json.dumps(res, indent=1))
    print(f"\nSaved to {Path(cal_dir) / LED_FILE} and {old_file}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", help="MCU serial port (default: last used, from .demo.json)")
    ap.add_argument("--cal", type=Path, default=CAL_DIR, help="Where led_correction.json goes (default: %(default)s)")
    ap.add_argument("--out", type=Path, default=Path("../data/led_calibration"), help="Raw readings folder")
    ap.add_argument("--motion", type=float, default=MOTION_S, help=f"Seconds of moving the fiber (default {MOTION_S:g})")
    ap.add_argument("--final", choices=("full", "train", "off"), default="full", help="LED level to leave (default full)")
    ap.add_argument("--yes", action="store_true", help="Don't wait for Enter between phases")
    ap.add_argument("--refit", type=Path, metavar="FOLDER",
                    help="No MCU: fit again from a calibration's saved readings.csv (e.g. after a change to fit())")
    a = ap.parse_args()
    if a.refit:
        return refit(a.refit, a.cal)

    port = mcu_port(a.device)
    mcu = esp.Mcu(port)
    print(f"Connected to {port}")
    col = Collector(mcu)

    def ask(text):
        print(text)
        if not a.yes:
            input("  press Enter to start ")

    try:
        t0 = time.monotonic()
        while mcu.latest is None and time.monotonic() - t0 < 3:
            time.sleep(0.1)
        if mcu.latest is None:
            raise SystemExit("ERROR: no readings from the MCU (streaming paused? press p in another app)")
        if "led" not in mcu.latest:
            raise SystemExit("ERROR: this firmware doesn't report the LED level: flash fw/apps/sensor first")

        ask("\n1/3  Let the fiber hang straight and still: the LED alternates train / full and warms up to that "
            f"(until its drift is below {WARM_THRESHOLD} %/min), then {STRAIGHT_S:g} s of straight readings.")
        mcu.send_cmd("a")
        warm = col.warm_up(LED_FULL)
        col.run(mcu, "straight", STRAIGHT_S)

        def coverage(c):  # largest change so far per photodiode at the training level [%]
            t, i = phase_arrays(c.rows, "motion", LED_TRAIN)
            _, s = phase_arrays(c.rows, "straight", LED_TRAIN)
            if not len(i) or not len(s):
                return ""
            return "change [%]: " + " ".join(f"{x:.1f}" for x in 100 * np.abs(i / s.mean(0) - 1).max(0))
        ask(f"\n2/3  Move the fiber slowly in all directions for {a.motion:g} s: circles, side to side, small and "
            "large bends. Slow is better (the two levels are 0.25 s apart).")
        col.run(mcu, "motion", a.motion, show=coverage)
        ask(f"\n3/3  Let the fiber hang straight and still again (about {STRAIGHT_S + DARK_S + SETTLE_S:.0f} s; "
            "the LED goes off for the last part).")
        col.run(mcu, "straight_after", STRAIGHT_S)
        col.run(mcu, "dark", DARK_S, cmd="x")
    except KeyboardInterrupt:
        print("\nInterrupted")
        return
    finally:
        mcu.send_cmd({"full": "f", "train": "m", "off": "x"}[a.final])
        time.sleep(0.3)
        mcu.close()

    folder = a.out / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "readings.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["t", "phase", *esp.FIELDNAMES, "led"])
        t0 = col.rows[0][0] if col.rows else 0
        for t, p, r in col.rows:
            w.writerow([f"{t - t0:.4f}", p, *(r.get(c, "") for c in esp.FIELDNAMES), r.get("led", "")])

    try:
        res = fit(col.rows)
    except RuntimeError as e:
        raise SystemExit(f"ERROR: {e} (readings saved to {folder})") from e
    res["data"] = str(folder.resolve())
    res["warmup_s"], res["warmup_drift_pct_per_min"] = warm[0], float(warm[1])
    print(f"\n{res['pairs']} paired readings while moving:")
    report(res)
    (folder / LED_FILE).write_text(json.dumps(res, indent=1))
    a.cal.mkdir(parents=True, exist_ok=True)
    (a.cal / LED_FILE).write_text(json.dumps(res, indent=1))
    print(f"\nSaved to {a.cal / LED_FILE} (used by live.py / models.py) and {folder}")


if __name__ == "__main__":
    sys.exit(main())
