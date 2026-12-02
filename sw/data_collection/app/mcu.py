"""
    Serial link to the MCU, which streams csv-formatted sensor readings.

    A background thread reads the port continuously. Readings are only written
    to disk while a snapshot is active; each snapshot gets its own csv file.
"""

import csv
import threading
import time
from collections import deque
from pathlib import Path

import serial

FIELDNAMES = ['t_ms', 'vref_uv', 'vo1_uv', 'vo2_uv', 'vo3_uv',
              'vo4_uv', 'vo5_uv', 'vo6_uv', 'vo7_uv', 'i1_pa', 'i2_pa',
              'i3_pa', 'i4_pa', 'i5_pa', 'i6_pa', 'i7_pa']


HISTORY = 2000  # readings kept in memory (~8 min at 4 Hz)
VOLT_FIELDS = FIELDNAMES[1:9]  # vref_uv, vo1_uv .. vo7_uv
CORRUPT_WINDOW_S = 60.0        # Mcu.health() counts corrupted readings over this long


def is_corrupt(reading):
    """True for a reading the ADC got wrong. The reference and the photodiode amplifier outputs are always positive
    (~50-210 mV, even with the LED off), but a failed ADC read gives exactly 0 or large negative values on some
    channels (seen on 2026-12-01: vo3 = vo5 = 0, vo6 = -859 mV, vo7 = -1181 mV). `reading`: {field: number or
    str}; a field that doesn't parse counts as corrupt."""
    try:
        return any(float(reading[f]) <= 0 for f in VOLT_FIELDS)
    except (KeyError, TypeError, ValueError):
        return True


class Mcu:
    def __init__(self, device_name: str, baud: int = 115200):
        # Raises serial.serialutil.SerialException if the port can't be opened
        self.ser = serial.Serial(device_name, baud, timeout=0.1)
        self._lock = threading.Lock()
        self._file = None
        self._writer = None
        self._deadline = 0.0
        self._rows = 0
        self.latest = None    # most recent reading as {field: int}, updated even outside snapshots
        self.latest_t = 0.0   # time.monotonic() when `latest` arrived
        self.history = deque(maxlen=HISTORY)  # (time.monotonic(), reading) of recent readings, for overlays
        self._listeners = []  # fn(t, reading) for every reading, on the reader thread (recording)
        self.corrupt = 0      # corrupted readings dropped (is_corrupt); still written to snapshot csvs, raw
        self._after_corrupt = False  # the reading after a corrupted one has had a channel too high: dropped too
        self._corrupt_t = deque(maxlen=1000)
        self._corrupt_said = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def send_cmd(self, cmd: str):
        self.ser.write(cmd.encode())

    def add_listener(self, fn):
        with self._lock:
            self._listeners.append(fn)

    def remove_listener(self, fn):
        with self._lock:
            if fn in self._listeners:
                self._listeners.remove(fn)

    def recent(self, since: float):
        """[(t, reading)] of the readings that arrived after time.monotonic() `since`, oldest first."""
        with self._lock:
            out = []
            for item in reversed(self.history):
                if item[0] <= since:
                    break
                out.append(item)
        return out[::-1]

    @property
    def collecting(self) -> bool:
        return self._file is not None

    @property
    def remaining(self) -> float:
        """Seconds left in the running snapshot (0 if none)."""
        return max(0.0, self._deadline - time.monotonic()) if self._file is not None else 0.0

    last_rows = 0  # row count of the most recently finished snapshot

    def start_snapshot(self, path, duration: float) -> bool:
        """Begin writing readings to `path` for `duration` seconds.
        Returns False if a snapshot is already running."""
        with self._lock:
            if self._file is not None:
                return False
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(path, 'w', newline='', encoding='utf8')  # noqa: SIM115
            self._writer = csv.DictWriter(self._file, fieldnames=FIELDNAMES)
            self._writer.writeheader()
            self._rows = 0
            self._deadline = time.monotonic() + duration
            self.ser.reset_input_buffer()  # drop stale readings from before the snapshot
            return True

    def _end_snapshot(self):  # call with lock held
        self._file.close()
        self.last_rows = self._rows
        print(f"snapshot done ({self._rows} rows)")
        self._file = self._writer = None

    def _run(self):
        while not self._stop.is_set():
            try:
                line = self.ser.readline().decode(errors="replace").strip()
            except (serial.SerialException, OSError):
                print("ERROR: lost connection to MCU")
                break
            with self._lock:
                if line.startswith("#"):  # Status/log
                    print(line)
                elif line:  # Data
                    parts = line.split(',')
                    row = dict(zip(FIELDNAMES, parts))  # snapshot csvs keep FIELDNAMES only
                    try:
                        reading = {k: int(v) for k, v in row.items()}
                        # newer firmware: LED level (0-255), then ms since the LED was last set
                        for name, v in zip(("led", "led_ms"), parts[len(FIELDNAMES):]):
                            reading[name] = int(v)
                        if is_corrupt(reading):  # not shown, not used, not recorded in demo takes
                            raise ValueError("corrupt")
                        if self._after_corrupt:
                            self._after_corrupt = False
                            raise ValueError("after corrupt")
                        self.latest = reading
                        self.latest_t = time.monotonic()
                        self.history.append((self.latest_t, self.latest))
                        for fn in self._listeners:
                            fn(self.latest_t, self.latest)
                    except ValueError as e:  # garbled or corrupted line; still saved below if recording
                        self._after_corrupt = str(e) != "after corrupt"
                        self.corrupt += 1
                        now = time.monotonic()
                        self._corrupt_t.append(now)
                        if now - self._corrupt_said > 10:
                            self._corrupt_said = now
                            print(f"WARNING: corrupted MCU reading dropped ({self.corrupt} so far): {line[:80]}")
                    if self._writer:
                        self._writer.writerow(row)
                        self._rows += 1
                if self._file and time.monotonic() >= self._deadline:
                    self._end_snapshot()

    def health(self):
        """'' or a warning when readings were corrupted recently (ADC / wiring trouble)."""
        now = time.monotonic()
        n = sum(1 for t in self._corrupt_t if now - t < CORRUPT_WINDOW_S)
        return f"ADC: {n} bad reading{'s' * (n != 1)} dropped ({CORRUPT_WINDOW_S:.0f} s)" if n else ""

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1)
        with self._lock:
            if self._file:
                self._end_snapshot()
        self.ser.close()
