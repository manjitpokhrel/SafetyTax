"""GPU power monitoring via nvidia-smi.

Provides :class:`NvidiaSmiMonitor`, a background thread that polls
``nvidia-smi --query-gpu=power.draw`` at a fixed interval and integrates
the power curve with the trapezoid rule to yield energy in Joules.

This implementation is shared by all experiment phases (previously the
class was copy-pasted into ``phase1/run_phase1.py`` and
``phase2/run_phase2.py``).
"""

from __future__ import annotations

import subprocess
import threading
import time
from typing import Optional

import numpy as np


class NvidiaSmiMonitor:
    """Background nvidia-smi power monitor.

    Usage::

        monitor = NvidiaSmiMonitor(poll_ms=100)
        monitor.start()
        # ... inference ...
        monitor.stop()
        joules = monitor.energy_joules()
    """

    def __init__(self, poll_ms: int = 100):
        self.poll_ms = poll_ms
        self.readings: list[tuple[float, float]] = []  # (t_s, power_W)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t0: Optional[float] = None

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        self.readings = []
        self._stop.clear()
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def _poll(self) -> None:
        assert self._t0 is not None
        cmd = [
            "nvidia-smi",
            "--query-gpu=power.draw",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=0.5,
                )
                line = out.stdout.strip().split("\n")[0].strip()
                # nvidia-smi sometimes returns "N/A" on startup
                if line and line != "N/A":
                    power_w = float(line)
                    t_s = time.perf_counter() - self._t0
                    self.readings.append((t_s, power_w))
            except Exception:
                # Swallow transient nvidia-smi failures; keep polling.
                pass
            time.sleep(self.poll_ms / 1000.0)

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    # -- energy / power metrics -------------------------------------------

    def energy_joules(self) -> float:
        """Trapezoid integration of power over time (Joules)."""
        if len(self.readings) < 2:
            return float("nan")
        t = np.array([r[0] for r in self.readings])
        p = np.array([r[1] for r in self.readings])
        return float(np.trapezoid(p, t))

    def mean_power_w(self) -> float:
        if not self.readings:
            return float("nan")
        return float(np.mean([r[1] for r in self.readings]))

    def peak_power_w(self) -> float:
        if not self.readings:
            return float("nan")
        return float(np.max([r[1] for r in self.readings]))

    def n_readings(self) -> int:
        return len(self.readings)
