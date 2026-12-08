import csv
import threading
import time
from pathlib import Path

NANO_IIO = Path("/sys/bus/i2c/drivers/ina3221x/6-0040/iio:device0")
ORIN_RAILS = ("VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC")


def _nano_reader(root=NANO_IIO):
    files = [root / f"in_power{i}_input" for i in range(3)]
    if not all(f.exists() for f in files):
        return None
    return "jetson-nano", ("VDD_IN", "GPU", "CPU"), lambda: [int(f.read_text()) / 1000.0 for f in files]


def _orin_reader(root=Path("/sys/class/hwmon")):
    for hw in sorted(root.glob("hwmon*")):
        labels = {}
        for lab in hw.glob("in*_label"):
            labels[lab.read_text().strip()] = lab.name[2:-6]
        if all(r in labels for r in ORIN_RAILS):
            pairs = [(hw / f"in{labels[r]}_input", hw / f"curr{labels[r]}_input") for r in ORIN_RAILS]
            if not all(v.exists() and c.exists() for v, c in pairs):
                continue
            return "jetson-orin", ORIN_RAILS, lambda: [
                int(v.read_text()) * int(c.read_text()) / 1e6 for v, c in pairs]
    return None


def detect():
    found = _nano_reader() or _orin_reader()
    if found is None:
        raise RuntimeError("no supported INA3221 power monitor found")
    return found


_detected = None


def _sensor():
    global _detected
    if _detected is None:
        _detected = detect()
    return _detected


def __getattr__(name):
    # SENSOR, RAILS and read_watts are found on first use, not at import, so this
    # module (and src.run without --energy) also loads on machines with no power monitor.
    index = {"SENSOR": 0, "RAILS": 1, "read_watts": 2}.get(name)
    if index is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return _sensor()[index]


# Column names are kept from the Jetson Nano for every board:
#   in_w  / power_in_w  = VDD_IN, total board input (the only rail the analysis uses)
#   gpu_w / power_gpu_w = Nano: GPU rail.  Orin: VDD_CPU_GPU_CV (CPU + GPU + CV together)
#   cpu_w / power_cpu_w = Nano: CPU rail.  Orin: VDD_SOC (SoC rail)
class PowerSampler:
    def __init__(self, period_s=0.01):
        self.read_watts = _sensor()[2]
        self.period_s = period_s
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def _loop(self):
        next_t = time.monotonic()
        while not self._stop.is_set():
            t = time.monotonic()
            try:
                self.samples.append((t, *self.read_watts()))
            except (OSError, ValueError):
                pass
            next_t += self.period_s
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def mean_watts(self, t0, t1):
        sel = [s for s in list(self.samples) if t0 <= s[0] <= t1]
        if not sel:
            return None
        return [sum(s[i] for s in sel) / len(sel) for i in (1, 2, 3)]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "in_w", "gpu_w", "cpu_w"])
            w.writerows(list(self.samples))
