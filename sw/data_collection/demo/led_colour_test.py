"""
    LED colour test: was the ML training data recorded in the colour the old firmware's shifted
    boot frame showed?

    Before 2026-12-01 the firmware set the LED only at boot, and the first frame after power-up
    arrives shifted by one bit: "white 0x40" was shown as G R B = A0 20 20 (green-heavy), not
    40 40 40. If so, the training data's light is the firmware's new 'g' setting, not 'm' (white
    0x40), and the photodiodes' relative brightness with the fiber straight should match the
    straight readings of the 2026-11-30 demo takes (same old firmware) much better with 'g'.

    With the fiber hanging straight and still, this records a few seconds at each setting:
      w  white 0x40            the assumed training light
      g  A0 20 20              the old boot frame's light (hypothesis)
      G  FF 33 33              the same colour, as bright as it goes (should be x1.59 on every
                               photodiode after removing the dark current, if the colour is equal)
      W  white 0xFF
      x  off                   dark currents
    and compares each setting's pattern (dark-corrected currents, relative to their mean) with the
    11-30 takes. Needs the firmware with 'g' / 'G' (fw/apps/sensor, 2026-12-01 or later).

    Run from sw/data_collection (close the other apps first: they hold the serial port):
      python demo/led_colour_test.py
"""

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from common import esp
from led_calibration import Collector, phase_arrays
from led_warmup import mcu_port

I_COLS = [f"i{k}_pa" for k in range(1, 8)]
DEMO_DATA = Path(__file__).resolve().parents[2] / "data" / "demo"
SETTINGS = [("w", 64, "white 0x40"), ("g", 1064, "colour A0/20/20"), ("G", 1255, "colour FF/33/33"),
            ("W", 255, "white 0xFF"), ("x", 0, "off (dark)")]   # firmware keys since m / f became g / G
SETTLE_S = 4.0   # after each change: the reading around the switch is mixed, and the LED's temperature settles
RECORD_S = 8.0


def reference(before="2026-12-01"):
    """Straight-fiber currents (7,) of the demo takes recorded before `before` with the old firmware (mean of
    their 'b' baselines), and their names."""
    takes = sorted(p.parent for p in DEMO_DATA.glob("*/meta.json") if p.parent.name < before)
    base = [json.loads((t / "meta.json").read_text()).get("baseline_i_pa") for t in takes]
    use = [(t.name, b) for t, b in zip(takes, base) if b]
    if not use:
        raise SystemExit(f"ERROR: no demo takes with a baseline before {before} in {DEMO_DATA}")
    return np.mean([b for _, b in use], axis=0), [n for n, _ in use]


def pattern(i, dark):
    """Dark-corrected currents relative to their mean over the photodiodes: the light's distribution,
    independent of the overall brightness."""
    light = np.asarray(i, float) - dark
    return light / light.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", help="MCU serial port (default: last used, from .demo.json)")
    ap.add_argument("--final", choices=("f", "m", "w", "W", "x"), default="f",
                    help="LED setting to leave (default f: training colour at full, the boot setting)")
    ap.add_argument("--out", type=Path, default=Path("../data/led_colour_test"), help="Raw readings folder")
    a = ap.parse_args()

    ref, ref_names = reference()
    mcu = esp.Mcu(mcu_port(a.device))
    col = Collector(mcu)
    try:
        t0 = time.monotonic()
        while mcu.latest is None and time.monotonic() - t0 < 3:
            time.sleep(0.1)
        if mcu.latest is None or "led" not in mcu.latest:
            raise SystemExit("ERROR: no readings with the LED column: flash fw/apps/sensor (and close other apps)")
        print("Let the fiber hang straight and still for the whole test (~1 min).")
        for cmd, code, label in SETTINGS:
            mcu.send_cmd(cmd)
            time.sleep(SETTLE_S)
            if mcu.latest.get("led") != code:
                raise SystemExit(f"ERROR: the MCU reports LED {mcu.latest.get('led')} after '{cmd}', expected "
                                 f"{code}: flash the firmware with the colour commands")
            col.run(mcu, cmd, RECORD_S)
    except KeyboardInterrupt:
        raise SystemExit("\nInterrupted") from None
    finally:
        mcu.send_cmd(a.final)
        time.sleep(0.3)
        mcu.close()

    folder = a.out / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "readings.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["t", "setting", *esp.FIELDNAMES, "led"])
        t_first = col.rows[0][0] if col.rows else 0
        for t, p, r in col.rows:
            w.writerow([f"{t - t_first:.4f}", p, *(r.get(c, "") for c in esp.FIELDNAMES), r.get("led", "")])

    cur = {cmd: phase_arrays(col.rows, cmd)[1] for cmd, *_ in SETTINGS}
    if any(len(v) < 4 for v in cur.values()):
        raise SystemExit(f"ERROR: too few readings at some setting (saved to {folder})")
    mean = {k: v.mean(0) for k, v in cur.items()}
    dark = mean["x"]
    ref_p = pattern(ref, dark)

    print(f"\nReference: straight fiber of the 11-30 demo takes ({', '.join(ref_names)}), old firmware.")
    print("Light pattern of each setting relative to the reference [%] (0 everywhere = same colour/distribution):")
    print(f"  {'':22s}" + "".join(f"{f'PD{k}':>8s}" for k in range(1, 8)) + f"{'rms':>8s}")
    rms = {}
    lo = SETTINGS[0][0]
    for cmd, code, label in SETTINGS[:4]:
        d = 100 * (pattern(mean[cmd], dark) / ref_p - 1)
        rms[cmd] = float(np.sqrt((d ** 2).mean()))
        print(f"  {cmd} {label:20s}" + "".join(f"{x:8.1f}" for x in d) + f"{rms[cmd]:8.1f}")

    def gain(hi, lo):
        return (mean[hi] - dark) / (mean[lo] - dark)
    print("\nBrightness ratios after removing the dark current (equal on every photodiode = same colour):")
    print("  G / g (expect 1.59)   " + "".join(f"{x:8.3f}" for x in gain("G", "g")))
    print("  W / w (expect 3.98)   " + "".join(f"{x:8.3f}" for x in gain("W", "w")))

    if rms["g"] < 0.5 * rms[lo]:
        verdict = ("SUPPORTED: 'g' matches the 11-30 takes much better than white 0x40, so the training data was "
                   "most likely recorded in that colour")
    elif rms["g"] < rms[lo]:
        verdict = "UNCLEAR: 'g' matches a little better than white 0x40 (the fiber may have moved since 11-30)"
    else:
        verdict = "NOT SUPPORTED: white 0x40 matches the 11-30 takes at least as well as 'g'"
    print(f"\n{verdict}.\nRaw readings saved to {folder}")


if __name__ == "__main__":
    main()
