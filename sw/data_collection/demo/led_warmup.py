"""
    LED warm-up: how long after the LED comes on (power-up, or after being off / at another level)
    its light keeps changing. A straight-fiber baseline taken during warm-up drifts, and the drift
    looks like a bend to the ML: all photodiodes change together by ~0.04 %/min even 10 min after
    power-up, while a typical bend signal is ~0.3 %. That common change can't simply be removed
    from the features: about a third of the real bend signal is common to all photodiodes too.

    This script measures it once: with the fiber hanging still, the LED is turned off for --off s,
    then on at --level, and the readings are recorded until the drift of the photodiodes' mean
    stays below --threshold for --hold s (or --minutes runs out; Ctrl+C stops early, and the data
    so far is still used). It saves `stable_after_s` per LED level to led_warmup.json next to the
    model; live.py then shows "LED warming up, ~N min left" using the firmware's led_ms column.

    The result holds for that much time dark: after a longer dark time (e.g. power-up after a
    night) warm-up takes longer. To measure exactly that, plug the MCU in and run with --off 0
    right away (the time axis is the firmware's led_ms, time since the LED was set).

    Run from sw/data_collection (close the other apps first: they hold the serial port):
      python demo/led_warmup.py                        LED off 5 min, then full brightness
      python demo/led_warmup.py --off 0                from now (e.g. right after plugging in)
"""

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from common import DEFAULTS, SETTINGS_FILE, esp
from models import CAL_DIR, LED_FULL, LED_TRAIN

WARMUP_FILE = "led_warmup.json"
I_COLS = [f"i{k}_pa" for k in range(1, 8)]
WINDOW_S = 30.0       # drift = slope of the photodiodes' mean over this window
THRESHOLD = 0.03      # [%/min] "stable" below this: 0.1 % (a third of a typical bend) takes > 3 min
HOLD_S = 120.0        # stable for this long before stopping
UNMEASURED_S = 600.0  # live.py: warm-up assumed this long when it hasn't been measured


def mcu_port(device=None):
    if device:
        return device
    try:
        port = json.loads(SETTINGS_FILE.read_text()).get("mcu")
    except (OSError, ValueError):
        port = None
    return port or DEFAULTS["mcu"]


def drift(t, I, window=WINDOW_S):
    """Drift [%/min] of the photodiodes' mean over the last `window` s of (t [s], currents (n, 7)), with its
    standard error, or (nan, nan) with too little data. Valid only while the fiber is still."""
    t, I = np.asarray(t, float), np.asarray(I, float).reshape(-1, 7)
    sel = t >= t[-1] - window if len(t) else np.zeros(0, bool)
    if sel.sum() < 8 or t[sel][-1] - t[sel][0] < 0.6 * window:
        return np.nan, np.nan
    m = 100 * (I[sel] / I[sel].mean(0) - 1).mean(1)
    tm = (t[sel] - t[sel].mean()) / 60
    slope = (tm * m).sum() / (tm ** 2).sum()
    resid = m - m.mean() - slope * tm
    return slope, np.sqrt((resid ** 2).sum() / (len(m) - 2) / (tm ** 2).sum())


def load_warmup(cal_dir=CAL_DIR):
    path = Path(cal_dir) / WARMUP_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def warmup_left(reading, warmup):
    """(seconds of warm-up left (0 when warm, None if unknown), measured?) for an MCU reading with led / led_ms."""
    if not reading or "led_ms" not in reading or not reading.get("led"):
        return None, False
    lv = (warmup or {}).get("levels", {}).get(str(reading["led"]))
    need = lv["stable_after_s"] if lv else UNMEASURED_S
    return max(0.0, need - reading["led_ms"] / 1000), lv is not None


def fit_warmup(t, m, threshold):
    """m(t) = B + A exp(-t / tau) by grid search on tau; returns (A, tau, B, t where |dm/dt| < threshold)."""
    best = None
    for tau in np.geomspace(10, 7200, 300):
        X = np.column_stack([np.ones_like(t), np.exp(-t / tau)])
        coef, res, *_ = np.linalg.lstsq(X, m, rcond=None)
        err = ((X @ coef - m) ** 2).sum()
        if best is None or err < best[0]:
            best = (err, coef[1], tau, coef[0])
    _, A, tau, B = best
    rate0 = abs(A) / tau * 60  # %/min at t = 0
    t_stable = tau * np.log(rate0 / threshold) if rate0 > threshold else 0.0
    return A, tau, B, max(0.0, t_stable)


def analyse(t, I, threshold=THRESHOLD):
    """Warm-up from readings of a still fiber, t = time since the LED came on [s]."""
    t, I = np.asarray(t, float), np.asarray(I, float)
    rates = np.array([drift(t[:j + 1], I[:j + 1])[0] for j in range(len(t))])
    ok = np.isfinite(rates)
    if not ok.any():
        raise RuntimeError("recording too short to measure the drift")
    above = np.flatnonzero(ok & (np.abs(rates) >= threshold))
    t_last_above = t[above[-1]] if len(above) else t[ok][0]   # warm from then on, if it stayed below until the end
    reached = t[-1] - t_last_above >= WINDOW_S
    m = 100 * (I / I[-max(8, len(I) // 20):].mean(0) - 1).mean(1)       # mean change, relative to the end
    A, tau, B, t_fit = fit_warmup(t, m, threshold)
    return {"stable_after_s": float(t_last_above if reached else max(t_fit, t[-1])), "measured": bool(reached),
            "fit_stable_after_s": float(t_fit), "tau_s": float(tau), "amplitude_pct": float(A),
            "change_pct": float(m[-1] - m[0]), "final_drift_pct_per_min": float(rates[ok][-1]) if ok.any() else None,
            "threshold_pct_per_min": threshold, "recorded_s": float(t[-1] - t[0])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", help="MCU serial port (default: last used, from .demo.json)")
    ap.add_argument("--level", choices=("full", "train"), default="full", help="LED level to warm up (default full)")
    ap.add_argument("--off", type=float, default=300, help="Seconds with the LED off first (default 300; 0: none)")
    ap.add_argument("--minutes", type=float, default=30, help="Record at most this long (default 30)")
    ap.add_argument("--threshold", type=float, default=THRESHOLD, help=f"Stable below this %%/min (default {THRESHOLD})")
    ap.add_argument("--hold", type=float, default=HOLD_S, help=f"Stop after this long stable [s] (default {HOLD_S:g})")
    ap.add_argument("--cal", type=Path, default=CAL_DIR, help="Where led_warmup.json goes (default: %(default)s)")
    ap.add_argument("--out", type=Path, default=Path("../data/led_warmup"), help="Raw readings folder")
    a = ap.parse_args()

    mcu = esp.Mcu(mcu_port(a.device))
    rows = []
    try:
        t0 = time.monotonic()
        while mcu.latest is None and time.monotonic() - t0 < 3:
            time.sleep(0.1)
        if not mcu.latest or "led_ms" not in mcu.latest:
            raise SystemExit("ERROR: no readings with the LED columns: flash fw/apps/sensor (and close other apps)")
        print("Let the fiber hang straight and untouched for the whole measurement.")
        if a.off > 0:
            mcu.send_cmd("x")
            t_end = time.monotonic() + a.off
            while (left := t_end - time.monotonic()) > 0:
                print(f"  LED off, {left:4.0f} s left ".ljust(60), end="\r", flush=True)
                time.sleep(0.5)
            mcu.send_cmd({"full": "f", "train": "m"}[a.level])
            time.sleep(0.6)
        level = {"full": LED_FULL, "train": LED_TRAIN}[a.level] if a.off > 0 else mcu.latest["led"]
        mcu.add_listener(lambda t, r: rows.append(dict(r)) if r.get("led") == level else None)
        stable_since, t_end = None, time.monotonic() + 60 * a.minutes
        while time.monotonic() < t_end:
            time.sleep(1.0)
            if len(rows) < 2:
                continue
            t = np.array([r["led_ms"] for r in rows]) / 1000
            rate, se = drift(t, [[r[c] for c in I_COLS] for r in rows])
            stable = np.isfinite(rate) and abs(rate) < a.threshold
            stable_since = (stable_since or t[-1]) if stable else None
            print(f"  LED {level} on for {t[-1] / 60:5.1f} min: drift {rate:+.3f} +/- {se:.3f} %/min"
                  + (f", stable for {t[-1] - stable_since:3.0f} s" if stable_since else "").ljust(30), end="\r", flush=True)
            if stable_since is not None and t[-1] - stable_since >= a.hold:
                break
        print()
    except KeyboardInterrupt:
        print("\nStopped: using the readings so far")
    finally:
        mcu.close()
    if len(rows) < 20:
        raise SystemExit("ERROR: too few readings")

    folder = a.out / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "readings.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow([*esp.FIELDNAMES, "led", "led_ms"])
        w.writerows([[r.get(c, "") for c in [*esp.FIELDNAMES, "led", "led_ms"]] for r in rows])
    t = np.array([r["led_ms"] for r in rows]) / 1000
    try:
        res = analyse(t, [[r[c] for c in I_COLS] for r in rows], a.threshold)
    except RuntimeError as e:
        raise SystemExit(f"ERROR: {e} (readings saved to {folder})") from e
    res.update(off_s=a.off, recorded=datetime.now().isoformat(timespec="seconds"), data=str(folder.resolve()))
    print(f"LED {level}: {res['change_pct']:+.2f} % change from {t[0] / 60:.1f} to {t[-1] / 60:.1f} min; "
          f"exponential fit tau {res['tau_s'] / 60:.1f} min")
    print(f"  drift below {a.threshold} %/min after {res['stable_after_s'] / 60:.1f} min of being on"
          + ("" if res["measured"] else " (extrapolated from the fit: not reached while recording)"))
    out = load_warmup(a.cal) or {"description": "LED warm-up per level, written by demo/led_warmup.py", "levels": {}}
    out["levels"][str(level)] = res
    (folder / WARMUP_FILE).write_text(json.dumps(out, indent=1))
    a.cal.mkdir(parents=True, exist_ok=True)
    (a.cal / WARMUP_FILE).write_text(json.dumps(out, indent=1))
    print(f"Saved to {a.cal / WARMUP_FILE} (used by live.py) and {folder}")


if __name__ == "__main__":
    main()
