"""Low-overhead, read-only process and cgroup resource telemetry.

Sampling is cached so frequent health requests do not repeatedly read procfs.
Missing procfs/cgroup files are reported as unavailable rather than guessed.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Callable


class ResourceMonitor:
    def __init__(
        self,
        cache_seconds: float = 5.0,
        proc_root: str = "/proc",
        cgroup_root: str = "/sys/fs/cgroup",
        clock: Callable[[], float] = time.monotonic,
        page_size: int | None = None,
    ) -> None:
        self.cache_seconds = max(0.0, float(cache_seconds))
        self.proc_root = Path(proc_root)
        self.cgroup_root = Path(cgroup_root)
        self.clock = clock
        self.page_size = page_size or int(os.sysconf("SC_PAGE_SIZE"))
        self._lock = threading.Lock()
        self._cached_at: float | None = None
        self._cached: dict = {}
        self._previous_at: float | None = None
        self._previous_process_ticks: int | None = None
        self._previous_cgroup_usage_usec: int | None = None

    @staticmethod
    def _read_int(path: Path) -> int | None:
        try:
            return int(path.read_text(encoding="ascii").strip())
        except (OSError, ValueError):
            return None

    @staticmethod
    def _read_process_ticks(path: Path) -> int | None:
        try:
            raw = path.read_text(encoding="ascii")
            # comm is parenthesized and may itself contain spaces or ')'.
            tail = raw[raw.rfind(")") + 1 :].split()
            return int(tail[11]) + int(tail[12])  # utime + stime (fields 14+15)
        except (OSError, ValueError, IndexError):
            return None

    @staticmethod
    def _read_cpu_usage_usec(path: Path) -> int | None:
        try:
            for line in path.read_text(encoding="ascii").splitlines():
                key, value = line.split()
                if key == "usage_usec":
                    return int(value)
        except (OSError, ValueError):
            return None
        return None

    def _sample(self, now: float) -> dict:
        rss_pages = None
        try:
            fields = (self.proc_root / "self" / "statm").read_text(encoding="ascii").split()
            rss_pages = int(fields[1])
        except (OSError, ValueError, IndexError):
            pass
        rss_bytes = rss_pages * self.page_size if rss_pages is not None else None

        process_ticks = self._read_process_ticks(self.proc_root / "self" / "stat")
        try:
            clock_ticks = int(os.sysconf("SC_CLK_TCK"))
        except (ValueError, OSError, AttributeError):
            clock_ticks = 100

        memory_current = self._read_int(self.cgroup_root / "memory.current")
        memory_max_raw = None
        try:
            memory_max_raw = (self.cgroup_root / "memory.max").read_text(encoding="ascii").strip()
        except OSError:
            pass
        memory_limit = None
        if memory_max_raw and memory_max_raw != "max":
            try:
                memory_limit = int(memory_max_raw)
            except ValueError:
                pass

        cpu_quota_cores = None
        try:
            quota, period = (self.cgroup_root / "cpu.max").read_text(encoding="ascii").split()
            if quota != "max" and int(period) > 0:
                cpu_quota_cores = int(quota) / int(period)
        except (OSError, ValueError):
            pass
        cgroup_usage_usec = self._read_cpu_usage_usec(self.cgroup_root / "cpu.stat")

        elapsed = now - self._previous_at if self._previous_at is not None else None
        process_cpu_percent = None
        if (
            elapsed is not None and elapsed > 0
            and process_ticks is not None
            and self._previous_process_ticks is not None
        ):
            process_cpu_percent = max(
                0.0,
                (process_ticks - self._previous_process_ticks) / clock_ticks / elapsed * 100.0,
            )

        cgroup_cpu_percent_of_limit = None
        if (
            elapsed is not None and elapsed > 0
            and cpu_quota_cores is not None and cpu_quota_cores > 0
            and cgroup_usage_usec is not None
            and self._previous_cgroup_usage_usec is not None
        ):
            used_seconds = (cgroup_usage_usec - self._previous_cgroup_usage_usec) / 1_000_000.0
            cgroup_cpu_percent_of_limit = max(
                0.0, used_seconds / (elapsed * cpu_quota_cores) * 100.0
            )

        self._previous_at = now
        self._previous_process_ticks = process_ticks
        self._previous_cgroup_usage_usec = cgroup_usage_usec

        memory_percent = None
        if memory_current is not None and memory_limit and memory_limit > 0:
            memory_percent = memory_current / memory_limit * 100.0

        return {
            "sampling": "CACHED_PROCFS_CGROUP_V2",
            "sample_interval_seconds": self.cache_seconds,
            "process_rss_bytes": rss_bytes,
            "cgroup_memory_current_bytes": memory_current,
            "cgroup_memory_limit_bytes": memory_limit,
            "cgroup_memory_percent": round(memory_percent, 2) if memory_percent is not None else None,
            "process_cpu_percent_one_core": round(process_cpu_percent, 2) if process_cpu_percent is not None else None,
            "cgroup_cpu_quota_cores": round(cpu_quota_cores, 3) if cpu_quota_cores is not None else None,
            "cgroup_cpu_percent_of_limit": round(cgroup_cpu_percent_of_limit, 2) if cgroup_cpu_percent_of_limit is not None else None,
            "available": any(value is not None for value in (rss_bytes, memory_current, process_cpu_percent, cgroup_cpu_percent_of_limit)),
        }

    def snapshot(self) -> dict:
        now = self.clock()
        with self._lock:
            if self._cached_at is not None and now - self._cached_at < self.cache_seconds:
                return dict(self._cached)
            self._cached = self._sample(now)
            self._cached_at = now
            return dict(self._cached)


_default_monitor = ResourceMonitor()


def get_resource_metrics() -> dict:
    """Return cached, best-effort resource metrics without affecting decisions."""
    return _default_monitor.snapshot()
