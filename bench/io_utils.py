"""Logging, atomic file writes, csv helpers. Stdlib only."""
import csv
import logging
import math
import os
import sys
from pathlib import Path


def setup_logging(log_path: str = None, name: str = "bench") -> logging.Logger:
    """Logger writing to stdout (Modal streams it live) and, if given, appending to a file on the volume."""
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(sh)
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, mode="a")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    log.propagate = False
    return log


def atomic_write_bytes(path, data: bytes) -> None:
    """Write via tmp + rename, so a killed run never leaves a half-written file that a resume would trust."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_text(path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float) and math.isnan(v):
        return ""
    return v


def rows_to_csv_text(rows: list, columns: list) -> str:
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n", extrasaction="raise")
    w.writeheader()
    allowed = set(columns)
    for r in rows:
        extra = set(r) - allowed
        if extra:                                   # a misspelled key must fail loudly, never silently drop a measurement
            raise ValueError(f"row has columns not in the schema: {sorted(extra)}")
        w.writerow({k: _fmt(r.get(k)) for k in columns})
    return buf.getvalue()


def write_csv(path, rows: list, columns: list) -> None:
    atomic_write_text(path, rows_to_csv_text(rows, columns))
