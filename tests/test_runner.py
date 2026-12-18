import json
import logging

import numpy as np
import pytest

from vdbench import config as C
from vdbench import runner
from vdbench.schema import COLUMNS

LOG = logging.getLogger("t")
PROMPTS = [{"id": f"h{i:02d}", "group": "human", "prompt": "x", "seed": i} for i in range(6)] + [
    {"id": f"s{i:02d}", "group": "scene", "prompt": "y", "seed": 100 + i} for i in range(6)
]
CFGS = [
    C.Config(C.REFERENCE_CONFIG, "wan_base", 50, 5.0),
    C.Config("teacher_wan50_rerun", "wan_base", 50, 5.0),
    C.Config("anyflow_s1", "anyflow", 1, 1.0),
]


class Fakes:
    def __init__(self):
        self.gen, self.saved = [], []

    def generate(self, cfg, p):
        self.gen.append((cfg.name, p["id"]))
        return np.full((3, 4, 4, 3), p["seed"] % 255, np.uint8)

    def evaluate(self, cfg, p, frames, ref):
        dist = None if ref is None else float(np.abs(frames.astype(int) - ref.astype(int)).mean())
        rows = [{"record_type": "quality", "config": cfg.name, "prompt_id": p["id"], "lpips": dist}]
        if p["group"] == "human":
            rows.append({"record_type": "identity", "config": cfg.name, "prompt_id": p["id"], "k": 8, "arcface_cos": 0.5})
        return rows

    def save(self, path, frames):
        self.saved.append(str(path))


def go(tmp_path, fk, **kw):
    return runner.run_stage1("t", tmp_path, PROMPTS, CFGS, fk.generate, fk.evaluate, fk.save, LOG, **kw)


def test_plan_runs_rerun_only_on_subset():
    pl = runner.plan(PROMPTS, CFGS)
    assert sum(c.name == "teacher_wan50_rerun" for c, _ in pl) == 2 * C.RERUN_PROMPTS_PER_GROUP
    assert sum(c.name == "anyflow_s1" for c, _ in pl) == 12 and pl[0][0].name == C.REFERENCE_CONFIG


def test_full_run_then_resume_generates_nothing(tmp_path):
    fk = Fakes()
    r1 = go(tmp_path, fk)
    n = len(fk.gen)
    assert r1["new"] == n == 12 + 8 + 12
    r2 = go(tmp_path, fk)
    assert r2["new"] == 0 and r2["skipped"] == n and len(fk.gen) == n


def test_interrupted_run_resumes_where_it_stopped(tmp_path):
    fk = Fakes()
    go(tmp_path, fk, max_new=15)
    assert len(fk.gen) == 15
    go(tmp_path, fk)
    assert len(fk.gen) == 32 and len(set(fk.gen)) == 32  # nothing generated twice


def test_student_without_reference_fails_loudly(tmp_path):
    fk = Fakes()
    with pytest.raises(RuntimeError, match="reference video"):
        runner.run_stage1("t", tmp_path, PROMPTS, [CFGS[2]], fk.generate, fk.evaluate, fk.save, LOG)


def test_student_gets_reference_frames_and_run_id_is_stamped(tmp_path):
    fk = Fakes()
    go(tmp_path, fk)
    rows = runner.collect_rows(tmp_path)
    assert all(r["run_id"] == "t" for r in rows)
    a1 = [r for r in rows if r["config"] == "anyflow_s1" and r["record_type"] == "quality"]
    assert all(r["lpips"] is not None for r in a1)  # evaluated against the teacher video
    ref_row = [r for r in rows if r["config"] == C.REFERENCE_CONFIG and r["record_type"] == "quality"]
    assert all(r["lpips"] is None for r in ref_row)


def test_commit_called_periodically_and_at_end(tmp_path):
    calls = []
    go(tmp_path, Fakes(), commit=lambda: calls.append(1), commit_every=10)
    assert len(calls) == 32 // 10 + 1


def test_atomic_shard_no_tmp_left(tmp_path):
    go(tmp_path, Fakes())
    assert not list(tmp_path.rglob("*.tmp"))


def test_rows_to_csv_schema_enforced():
    good = [{"run_id": "t", "record_type": "quality", "config": "c", "lpips": 0.5}]
    text = runner.rows_to_csv(good)
    assert text.splitlines()[0].split(",") == COLUMNS
    with pytest.raises(ValueError):
        runner.rows_to_csv([{"run_id": "t", "record_type": "bogus", "config": "c"}])
    with pytest.raises(ValueError):
        runner.rows_to_csv([{"run_id": "t", "record_type": "quality", "config": "c", "lpisp": 0.1}])  # misspelled column must fail


def test_rows_to_csv_blanks_none_and_nan():
    text = runner.rows_to_csv([{"run_id": "t", "record_type": "quality", "config": "c", "lpips": None, "psnr": float("nan")}])
    row = text.splitlines()[1].split(",")
    assert row[COLUMNS.index("lpips")] == "" and row[COLUMNS.index("psnr")] == ""


def test_rebuild_raw_merges_runs_in_stable_order(tmp_path):
    for rid in ("a", "b"):
        (tmp_path / f"raw_{rid}.csv").write_text(
            runner.rows_to_csv(
                [
                    {"run_id": rid, "record_type": "latency", "config": "c", "rep": 1, "latency_s": 1.0},
                    {"run_id": rid, "record_type": "quality", "config": "c", "prompt_id": "h01"},
                ]
            )
        )
    n = runner.rebuild_raw(tmp_path)
    lines = (tmp_path / "raw.csv").read_text().splitlines()
    assert n == 4 and len(lines) == 5 and lines[1].split(",")[1] == "quality"


def test_shard_json_roundtrip_is_valid(tmp_path):
    go(tmp_path, Fakes(), max_new=1)
    sp = runner.shard_path(tmp_path, C.REFERENCE_CONFIG, "h00")
    assert json.loads(sp.read_text())[0]["config"] == C.REFERENCE_CONFIG


def test_log_reports_generation_and_evaluation_seconds(tmp_path, caplog):
    log = logging.getLogger("timing")
    with caplog.at_level(logging.INFO, logger="timing"):
        fk = Fakes()
        runner.run_stage1("t", tmp_path, PROMPTS, CFGS[:1], fk.generate, fk.evaluate, fk.save, log, max_new=1)
    assert any("generate" in r.message and "evaluate" in r.message for r in caplog.records)
