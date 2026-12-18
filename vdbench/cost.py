"""Cost ledger. Seconds are measured INSIDE the container (client wall clock includes offline time: that bug cost a documented $12 in the SD run)."""

import csv
import os
from datetime import UTC, datetime

from . import config as C

FIELDS = ["utc", "label", "seconds", "usd_est", "cumulative_usd_est", "note"]


def read_total(path) -> float:
    if not os.path.exists(path):
        return 0.0
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return float(rows[-1]["cumulative_usd_est"]) if rows else 0.0


def add(path, label: str, seconds: float, note: str = "", usd_per_s: float = C.GPU_USD_PER_SECOND) -> float:
    total = read_total(path)
    usd = seconds * usd_per_s
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(
            {
                "utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "label": label,
                "seconds": round(seconds, 1),
                "usd_est": round(usd, 4),
                "cumulative_usd_est": round(total + usd, 4),
                "note": note,
            }
        )
    return total + usd


def check(path, planned_usd: float, budget: float = C.BUDGET_USD, warn: float = C.WARN_AT_USD) -> str:
    """Returns 'ok' | 'warn'; raises if the planned spend would cross the budget. Called before every paid launch."""
    total = read_total(path)
    if total + planned_usd > budget:
        raise RuntimeError(f"refusing: spent ${total:.2f} + planned ${planned_usd:.2f} > budget ${budget:.2f}")
    return "warn" if total + planned_usd > warn else "ok"
