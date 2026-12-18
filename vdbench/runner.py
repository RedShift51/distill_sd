"""Resumable orchestration. Everything GPU-related is injected, so the resume / shard / reference logic is tested offline with fakes.

One shard = results/<run>/shards/<config>/<prompt_id>.json (list of raw.csv rows). A shard exists <=> that (config, prompt) is finished:
rerunning the same command skips it. Shards are written atomically (tmp + rename), so a killed container never leaves a half shard.
"""

import csv
import io
import json
import time
from pathlib import Path

import numpy as np

from . import config as C
from .io_utils import atomic_write_bytes, atomic_write_text
from .schema import COLUMNS, RECORD_TYPES, sort_key


def shard_path(run_dir, config: str, prompt_id: str) -> Path:
    return Path(run_dir) / "shards" / config / f"{prompt_id}.json"


def teacher_path(run_dir, prompt_id: str) -> Path:
    return Path(run_dir) / "teacher_frames" / f"{prompt_id}.npy"


def save_npy(path, arr: np.ndarray) -> None:
    buf = io.BytesIO()
    np.save(buf, arr)
    atomic_write_bytes(path, buf.getvalue())


def plan(prompts: list, configs: list) -> list:
    """[(config, prompt)] in execution order; the teacher-rerun config only runs on the noise-floor subset."""
    rerun = C.rerun_prompt_ids(prompts)
    return [(c, p) for c in configs for p in prompts if not (c.name.endswith("_rerun") and p["id"] not in rerun)]


def run_stage1(run_id, run_dir, prompts, configs, generate_fn, evaluate_fn, save_video_fn, log, commit=None, commit_every=10, max_new=None) -> dict:
    """generate_fn(cfg, prompt) -> uint8 [T,H,W,3];  evaluate_fn(cfg, prompt, frames, ref_frames|None) -> rows (without run_id);
    save_video_fn(path, frames). max_new limits how many NEW shards this call makes (smoke runs)."""
    done = new = 0
    for cfg, p in plan(prompts, configs):
        sp = shard_path(run_dir, cfg.name, p["id"])
        if sp.exists():
            done += 1
            continue
        if max_new is not None and new >= max_new:
            break
        t0 = time.perf_counter()
        frames = generate_fn(cfg, p)
        t_gen = time.perf_counter() - t0
        is_ref = cfg.name == C.REFERENCE_CONFIG
        if is_ref:
            save_npy(teacher_path(run_dir, p["id"]), frames)
            ref = None
        else:
            tp = teacher_path(run_dir, p["id"])
            if not tp.exists():
                raise RuntimeError(f"reference video for {p['id']} missing ({tp}): the teacher config must run first")
            ref = np.load(tp)
        t0 = time.perf_counter()
        rows = evaluate_fn(cfg, p, frames, ref)
        t_eval = time.perf_counter() - t0
        for r in rows:
            r["run_id"] = run_id
        save_video_fn(Path(run_dir) / "videos" / cfg.name / f"{p['id']}.mp4", frames)
        atomic_write_text(sp, json.dumps(rows))
        new += 1
        log.info("done %s/%s: generate %.1fs, evaluate %.1fs (%d new, %d resumed)", cfg.name, p["id"], t_gen, t_eval, new, done)
        if commit and new % commit_every == 0:
            commit()
    if commit:
        commit()
    return {"new": new, "skipped": done}


def collect_rows(run_dir) -> list:
    rows = []
    for p in sorted(Path(run_dir).glob("shards/*/*.json")):
        rows += json.loads(p.read_text())
    return rows


def rows_to_csv(rows: list) -> str:
    for r in rows:
        if r["record_type"] not in RECORD_TYPES:
            raise ValueError(f"unknown record_type {r['record_type']!r}")
    rows = sorted(rows, key=sort_key)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n", extrasaction="raise")
    w.writeheader()
    for r in rows:
        extra = set(r) - set(COLUMNS)
        if extra:  # a misspelled key must fail loudly, never silently drop a measurement
            raise ValueError(f"row has columns not in the schema: {sorted(extra)}")
        w.writerow({k: ("" if r.get(k) is None or (isinstance(r.get(k), float) and np.isnan(r[k])) else r.get(k)) for k in COLUMNS})
    return buf.getvalue()


def rebuild_raw(results_dir) -> int:
    """results/raw.csv = concatenation of results/raw_<run_id>.csv for all runs (same convention as the SD experiment)."""
    results_dir = Path(results_dir)
    rows = []
    for p in sorted(results_dir.glob("raw_*.csv")):
        with open(p, newline="") as f:
            rows += list(csv.DictReader(f))
    rows = sorted(rows, key=sort_key)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n", extrasaction="raise")
    w.writeheader()
    w.writerows(rows)
    atomic_write_text(results_dir / "raw.csv", buf.getvalue())
    return len(rows)
