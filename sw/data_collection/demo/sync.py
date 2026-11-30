"""
    Line up the phone video with a take: find the same moment (a clap, a tap on the fiber) in a
    rig camera and in the phone video, and save the offset to <take>/sync.json for render.py.

    Keys:
      a / d    rig camera -1 / +1 frame        A / D   -1 / +1 s
      j / l    phone video -1 / +1 frame       J / L   -1 / +1 s
      c        switch rig camera (left / right)
      m        jump the rig to the next sync marker (k in record.py)
      SPACE    play / pause both with the current offset, to check it
      s        save the offset          q / ESC   quit

    Run from sw/data_collection:
      python demo/sync.py ../data/demo/<take> phone.mp4
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from common import TEXT, TEXT_DIM, fit, label, message
from take import Take, Video

PANEL_W, PANEL_H = 800, 600


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take", help="Take folder")
    ap.add_argument("phone", nargs="?", help="Phone video (default: the one in the take's sync.json)")
    a = ap.parse_args()

    tk = Take(a.take)
    sync_path = tk.folder / "sync.json"
    saved = json.loads(sync_path.read_text()) if sync_path.exists() else {}
    phone_path = Path(a.phone or saved.get("phone", ""))
    if not phone_path.is_file():
        raise SystemExit("ERROR: give the phone video (no sync.json with one in the take)")
    phone = Video(phone_path)

    cams = [k for k in ("l", "r") if len(tk.frame_times.get(k, ()))]
    cam_i = 0
    videos = {k: tk.video(k) for k in cams}
    markers = tk.event_times("sync")
    times = tk.frame_times
    ri = int(np.searchsorted(times[cams[0]], markers[0])) if markers else 0
    if "offset_s" in saved:  # start where the last saved alignment was
        ri = int(np.searchsorted(times[cams[0]], saved.get("rig_t", 0.0)))
        pi = max(0, round(saved.get("phone_t", 0.0) * phone.fps))
    else:
        pi = 0
    playing, play_t0, play_wall0, play_offset = False, 0.0, 0.0, 0.0
    msg = ""
    print(f"Phone video: {phone.n} frames at {phone.fps:.2f} fps; take: {len(times[cams[0]])} frames, "
          f"{len(markers)} sync marker(s)")

    while True:
        k_cam = cams[cam_i]
        ts = times[k_cam]
        ri = int(np.clip(ri, 0, len(ts) - 1))
        pi = int(np.clip(pi, 0, max(0, phone.n - 1)))
        rig_f, _ = videos[k_cam].get(ri)
        ph_f, ph_t = phone.get(pi)
        rig_t = float(ts[ri])
        if ph_t is None:
            ph_t = pi / phone.fps
        offset = ph_t - rig_t

        left = fit(rig_f, PANEL_W, PANEL_H) if rig_f is not None else message(PANEL_W, PANEL_H, "no frame")
        right = fit(ph_f, PANEL_W, PANEL_H) if ph_f is not None else message(PANEL_W, PANEL_H, "no frame")
        label(left, f"RIG {k_cam.upper()}  t {rig_t:8.3f}s  frame {ri}   a/d A/D  c", 10, 10)
        label(right, f"PHONE  t {ph_t:8.3f}s  frame {pi}   j/l J/L", 10, 10)
        img = cv2.hconcat([left, right])
        near = [m for m in markers if abs(m - rig_t) < 0.5]
        if near:
            label(img, "sync marker", 10, 50, color=(80, 80, 255))
        label(img, f"offset (phone - rig) = {offset:+.3f} s" + (f"   {msg}" if msg else ""),
              img.shape[1] // 2, img.shape[0] - 50, 0.8, TEXT, anchor="bc")
        label(img, "SPACE play/pause   m next marker   s save   q quit", img.shape[1] // 2, img.shape[0] - 10,
              0.55, TEXT_DIM, anchor="bc")
        cv2.imshow("sync", img)

        key = cv2.waitKeyEx(1 if playing else 30)
        if cv2.getWindowProperty("sync", cv2.WND_PROP_VISIBLE) < 1:
            break
        if playing:  # rig advances in real time, phone follows at the current offset
            t = play_t0 + (time.monotonic() - play_wall0)
            ri = int(np.searchsorted(ts, t, "right")) - 1
            pi = round((t + play_offset) * phone.fps)
            if ri >= len(ts) - 1:
                playing = False
        if key == -1:
            continue
        ch = chr(key & 0xFF) if key < 256 else ""
        fr = round(tk.fps)
        steps = {"a": (-1, 0), "d": (1, 0), "A": (-fr, 0), "D": (fr, 0),
                 "j": (0, -1), "l": (0, 1), "J": (0, -round(phone.fps)), "L": (0, round(phone.fps))}
        if ch in ("q", "Q") or key == 27:
            break
        elif ch in steps:
            playing = False
            ri += steps[ch][0]
            pi += steps[ch][1]
            msg = ""
        elif ch == " ":
            playing = not playing
            if playing:
                play_t0, play_wall0, play_offset = rig_t, time.monotonic(), offset
        elif ch == "c" and len(cams) > 1:
            cam_i = (cam_i + 1) % len(cams)
            ri = int(np.searchsorted(times[cams[cam_i]], rig_t))
        elif ch == "m" and markers:
            later = [m for m in markers if m > rig_t + 0.05]
            ri = int(np.searchsorted(ts, (later or markers)[0]))
        elif ch == "s":
            data = {"phone": str(phone_path.resolve()), "offset_s": round(offset, 4),
                    "rig_t": round(rig_t, 4), "phone_t": round(ph_t, 4), "rig_cam": k_cam}
            sync_path.write_text(json.dumps(data, indent=1))
            msg = "saved"
            print(f"Saved {sync_path}: phone time = take time {offset:+.3f} s")

    for v in videos.values():
        v.release()
    phone.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
