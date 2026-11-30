"""
    Demo recorder: records takes of both cameras and the MCU stream for the demo video, with the
    photodiodes shown against the straight-fiber (center) baseline. ML reconstruction, CV ground
    truth and the phone video are added afterwards (sync.py, render.py).

    Keys:
      b        baseline: hold the fiber straight at the center, then press b (averages BASELINE_S s)
      r        start / stop a take
      n        next movement step (+x, -x, +y, -y, circle by default); captioned in the video
      k        sync marker: press as you clap / tap the fiber in view of the phone
      p / o    MCU commands, as in the grid capture app
      q / ESC  quit

    Run from sw/data_collection:
      python demo/record.py                       last used cameras / port
      python demo/record.py --list                show cameras and serial ports
      python demo/record.py --cam0 0 --cam1 2 --device COM3 --steps "+x,-x,+y,-y,circle"
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import serial.serialutil

from common import FONT, cam, esp, fit, label, message
from recorder import Recorder

SETTINGS_FILE = Path.cwd() / ".demo.json"
BASELINE_S = 3.0
PREVIEW_W = 1400
DEFAULTS = {"cam0": 0, "cam1": 1, "cam0_name": "", "cam1_name": "", "width": 1920, "height": 1080, "fps": 30,
            "fourcc": "MJPG", "mcu": "COM3" if sys.platform == "win32" else "/dev/ttyACM0",
            "out": "../data/demo", "steps": "+x,-x,+y,-y,circle"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", dest="mcu", help="MCU serial port (default: last used)")
    ap.add_argument("--cam0", type=int, help="OpenCV index of the left camera (default: last used)")
    ap.add_argument("--cam1", type=int, help="OpenCV index of the right camera (default: last used)")
    ap.add_argument("--width", type=int, help="Camera width [px] (default: 1920)")
    ap.add_argument("--height", type=int, help="Camera height [px] (default: 1080)")
    ap.add_argument("--fps", type=int, help="Camera FPS (default: 30)")
    ap.add_argument("--fourcc", help="Camera format (default: MJPG)")
    ap.add_argument("--out", help="Folder for takes (default: ../data/demo)")
    ap.add_argument("--steps", help="Comma-separated movement steps (default: +x,-x,+y,-y,circle)")
    ap.add_argument("--baseline", metavar="CSV",
                    help="Use the mean of a straight-fiber sensor csv as baseline (e.g. a grid experiment's center)")
    ap.add_argument("--list", action="store_true", help="List cameras and serial ports, then exit")
    a = ap.parse_args()

    cams_found = cam.list_cams(probe=True)
    if a.list:
        print("Cameras:", *[f"  {i}: {n}" for i, n in cams_found] or ["  none"], sep="\n")
        print("Serial ports:", *[f"  {d}: {n}" for d, n in cam.list_ports()] or ["  none"], sep="\n")
        return

    # defaults < last used < command line
    cfg = dict(DEFAULTS)
    try:
        cfg.update(json.loads(SETTINGS_FILE.read_text()))
    except (OSError, ValueError):
        pass
    cfg.update({k: v for k, v in vars(a).items() if v is not None and k in cfg})
    names = dict(cams_found)
    for k in ("cam0", "cam1"):
        if getattr(a, k) is not None:  # given explicitly: use that index, whatever was there before
            cfg[k + "_name"] = names.get(cfg[k], "")
        else:  # last used camera if it's still connected (by name)
            cfg[k], cfg[k + "_name"] = cam.pick_cam(cams_found, cfg[k], cfg[k + "_name"])
    SETTINGS_FILE.write_text(json.dumps(cfg, indent=1))
    steps = [s.strip() for s in cfg["steps"].split(",") if s.strip()]
    out_root = Path(cfg["out"])

    mcu = None
    try:
        mcu = esp.Mcu(cfg["mcu"])
        print(f"Connected to {cfg['mcu']}")
    except serial.serialutil.SerialException:
        print(f"ERROR: couldn't open {cfg['mcu']}; continuing without sensor data (see --list)")

    mode = (cfg["width"], cfg["height"], cfg["fps"], cfg["fourcc"])
    cap0 = cam.Camera(cfg["cam0"], cfg["cam0_name"], *mode, label="left cam")
    if cfg["cam1"] == cfg["cam0"]:
        print("Both cameras use the same device: mirroring it for the right camera")
        cap1 = cam.MirrorCamera(cap0, label="right cam")
    else:
        cap1 = cam.Camera(cfg["cam1"], cfg["cam1_name"], *mode, label="right cam")
    cams = {"l": cap0, "r": cap1}

    baseline, baseline_src = None, None
    if a.baseline:
        baseline, baseline_src = cam.load_baseline(a.baseline), str(Path(a.baseline).resolve())
        print(f"Baseline from {a.baseline}" if baseline else f"ERROR: no readings in {a.baseline}")
    capturing = None  # time.monotonic() the running baseline capture started
    recorder, step = None, 0
    msg, msg_t = "", 0.0
    win = "Demo recorder"

    def meta():
        return {"config": cfg, "steps": steps, "sensor_fields": esp.FIELDNAMES, "baseline_i_pa": baseline,
                "baseline_source": baseline_src,
                "cams": {k: {"label": c.label, "idx": c.idx, "name": c.name} for k, c in cams.items()}}

    def say(text):
        nonlocal msg, msg_t
        msg, msg_t = text, time.monotonic()
        print(text)

    try:
        while True:
            now = time.monotonic()
            half = PREVIEW_W // 2
            ph = round(half * cfg["height"] / cfg["width"])
            panels = []
            for k, c in cams.items():
                f = c.latest()
                panels.append(fit(f, half, ph) if f is not None else message(half, ph, f"{c.label}: no frame"))
            img = cv2.hconcat(panels)
            if mcu:
                cam.draw_photodiodes(img, mcu.latest, now - mcu.latest_t, baseline)

            # finish a baseline capture
            if capturing is not None and now - capturing >= BASELINE_S:
                rows = mcu.recent(capturing)
                if len(rows) >= 2:
                    baseline = np.mean([[r[f] for f in cam.PD_FIELDS] for _, r in rows], axis=0).tolist()
                    baseline_src = f"captured {datetime.now().isoformat(timespec='seconds')} ({len(rows)} readings)"
                    if recorder:
                        recorder.mark("baseline_end", t=now)
                        recorder.set_baseline(baseline, baseline_src)
                    say(f"baseline set from {len(rows)} readings")
                else:
                    say("baseline failed: no MCU readings")
                capturing = None

            # status
            label(img, "b baseline | r take | n next step | k sync clap | q quit", 250, 6, 0.6)
            bar = []
            if recorder:
                nxt = f"n: {steps[step]}" if step < len(steps) else "all steps done, r to stop"
                cur = f"step {step}/{len(steps)} {steps[step - 1]}" if step else "ready"
                bar.append(f"REC {recorder.elapsed:4.0f}s  {recorder.folder.name}  |  {cur}  |  {nxt}")
            else:
                bar.append("r: start a take")
            if capturing is not None:
                bar.append(f"hold straight... {BASELINE_S - (now - capturing):.1f}s")
            elif baseline is None and mcu:
                bar.append("no baseline: hold the fiber straight, press b")
            if now - msg_t < 3:
                bar.append(msg)
            cv2.rectangle(img, (0, img.shape[0] - 40), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
            cv2.putText(img, "   ".join(bar), (10, img.shape[0] - 13), FONT, 0.65,
                        (80, 80, 255) if recorder else (255, 255, 255), 2)
            if recorder:
                cv2.circle(img, (img.shape[1] - 25, 25), 10, (0, 0, 255), -1)
                if step:
                    label(img, steps[step - 1], img.shape[1] // 2, img.shape[0] - 50, 1.2, anchor="bc")

            cv2.imshow(win, img)
            k = cv2.waitKeyEx(15)
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == -1:
                continue
            ch = chr(k & 0xFF).lower() if k < 256 else ""
            if ch == "q" or k == 27:
                break
            elif ch == "r":
                if recorder:
                    recorder.stop()
                    say(f"take saved: {recorder.folder}")
                    recorder = None
                else:
                    folder = out_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                    recorder = Recorder(folder, cams, mcu, meta(), cfg["fps"])
                    step = 0
                    if capturing is not None:
                        recorder.mark("baseline_start", t=capturing)
                    say(f"recording {folder}")
            elif ch == "n" and recorder and step < len(steps):
                recorder.mark("step", steps[step])
                step += 1
            elif ch == "k":
                if recorder:
                    t = recorder.mark("sync")
                    say(f"sync marker at {t:.2f}s")
                else:
                    say("sync markers are only saved during a take")
            elif ch == "b":
                if not mcu:
                    say("no MCU connected")
                elif capturing is None:
                    capturing = now
                    if recorder:
                        recorder.mark("baseline_start", t=now)
            elif ch in ("p", "o") and mcu:
                mcu.send_cmd(ch)
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        if recorder:
            recorder.stop()
        cap0.release()
        cap1.release()
        if mcu:
            mcu.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
