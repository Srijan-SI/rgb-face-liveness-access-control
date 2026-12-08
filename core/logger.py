"""
Thread-safe CSV audit logger with strict per-person cooldown isolation.

Keyed independently by each individual's normalized identity so Person A's
15-second cooldown suppresses duplicate logs/prints for Person A while never
blocking or delaying Person B when Person B steps in front of the camera.
"""

from __future__ import annotations

import csv
import threading
import time
from datetime import datetime
from pathlib import Path

from core.config import ACCESS_LOG_PATH, LOG_COOLDOWN_SEC

LOG_COLUMNS = ("timestamp", "name", "distance_score", "status")


def _normalize_person_key(name: str) -> str:
    return " ".join(name.strip().lower().split())


def write_access_row(
    log_path: Path,
    name: str,
    distance_score: float,
    status: str = "ACCESS GRANTED",
) -> None:
    """Append a single audit log row to `access_log.csv`, writing headers if new."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = log_path.exists() and log_path.stat().st_size > 0
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with log_path.open("a", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        if not file_exists:
            writer.writerow(LOG_COLUMNS)
        writer.writerow([timestamp, name, f"{distance_score:.4f}", status])


class AuditLogger:
    """
    Thread-safe CSV audit logger enforcing a strict per-person cooldown
    (default 15.0 seconds).

    - Person A staying in view: holds ACCESS GRANTED cleanly without duplicate
      CSV rows or terminal spam, returning live remaining cooldown seconds.
    - Person B stepping in view right after: evaluated and logged immediately
      with zero delay because cooldown timers are tracked per individual.
    """

    def __init__(
        self,
        log_path: Path = ACCESS_LOG_PATH,
        cooldown_sec: float = LOG_COOLDOWN_SEC,
    ) -> None:
        self._log_path = log_path
        self._cooldown_sec = max(0.0, float(cooldown_sec))
        self._last_logged_by_person: dict[str, float] = {}
        self._lock = threading.Lock()

    @property
    def log_path(self) -> Path:
        return self._log_path

    @property
    def cooldown_sec(self) -> float:
        return self._cooldown_sec

    def cooldown_remaining(
        self, name: str, now: float | None = None
    ) -> float:
        """Return remaining cooldown seconds (0.0 if expired/never logged) for `name`."""
        current_time = time.monotonic() if now is None else now
        key = _normalize_person_key(name)
        with self._lock:
            last_time = self._last_logged_by_person.get(key)
            if last_time is None:
                return 0.0
            return max(0.0, self._cooldown_sec - (current_time - last_time))

    def record_grant(
        self,
        name: str,
        distance_score: float,
        status: str = "ACCESS GRANTED",
        now: float | None = None,
    ) -> tuple[bool, float, float]:
        """
        Attempt to log an `ACCESS GRANTED` event for `name`.

        Returns:
            `(was_logged, cooldown_remaining_sec, cooldown_expires_at_monotonic)`
            - When logged (first grant or cooldown expired): writes 1 CSV row,
              starts a fresh `cooldown_sec` timer for `name`, and returns
              `(True, cooldown_sec, now + cooldown_sec)`.
            - When suppressed (same person within cooldown): skips CSV write
              and returns `(False, remaining_sec, last_logged + cooldown_sec)`.
        """
        current_time = time.monotonic() if now is None else now
        key = _normalize_person_key(name)
        with self._lock:
            last_time = self._last_logged_by_person.get(key)
            if last_time is not None:
                elapsed = current_time - last_time
                if elapsed < self._cooldown_sec:
                    expires_at = last_time + self._cooldown_sec
                    remaining = max(0.0, expires_at - current_time)
                    return False, remaining, expires_at

            write_access_row(
                log_path=self._log_path,
                name=name,
                distance_score=distance_score,
                status=status,
            )
            self._last_logged_by_person[key] = current_time
            expires_at = current_time + self._cooldown_sec
            return True, self._cooldown_sec, expires_at

    def maybe_log(
        self,
        name: str,
        distance_score: float,
        status: str = "ACCESS GRANTED",
        now: float | None = None,
    ) -> bool:
        """Backwards-compatible boolean wrapper around `record_grant`."""
        logged, _, _ = self.record_grant(
            name=name,
            distance_score=distance_score,
            status=status,
            now=now,
        )
        return logged

    def read_recent(self, limit: int = 50) -> list[dict[str, str]]:
        """Read the most recent audit log rows (newest first)."""
        with self._lock:
            if not self._log_path.exists() or self._log_path.stat().st_size == 0:
                return []
            try:
                with self._log_path.open("r", newline="", encoding="utf-8") as csvfile:
                    reader = csv.DictReader(csvfile)
                    rows = [
                        {
                            "timestamp": (row.get("timestamp") or "").strip(),
                            "name": (row.get("name") or "").strip(),
                            "distance_score": (row.get("distance_score") or "").strip(),
                            "status": (row.get("status") or "").strip(),
                        }
                        for row in reader
                        if row and any(row.values())
                    ]
            except OSError:
                return []
        return list(reversed(rows[-limit:]))

    def export_csv_text(self) -> str:
        """Return full CSV contents (with header even if no events yet)."""
        with self._lock:
            if self._log_path.exists() and self._log_path.stat().st_size > 0:
                return self._log_path.read_text(encoding="utf-8")
        return ",".join(LOG_COLUMNS) + "\n"
