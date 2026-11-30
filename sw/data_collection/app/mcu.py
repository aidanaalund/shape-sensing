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
                    row = dict(zip(FIELDNAMES, line.split(',')))
                    try:
                        self.latest = {k: int(v) for k, v in row.items()}
                        self.latest_t = time.monotonic()
                        self.history.append((self.latest_t, self.latest))
                        for fn in self._listeners:
                            fn(self.latest_t, self.latest)
                    except ValueError:
                        pass  # garbled line; still saved below if recording
                    if self._writer:
                        self._writer.writerow(row)
                        self._rows += 1
                if self._file and time.monotonic() >= self._deadline:
                    self._end_snapshot()

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1)
        with self._lock:
            if self._file:
                self._end_snapshot()
        self.ser.close()
