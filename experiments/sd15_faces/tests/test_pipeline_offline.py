"""Offline tests (no GPU, no torch): prompts, csv schema / shard merging, analysis maths on a synthetic raw.csv with known answers."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import analyze  # noqa: E402
from bench import config as C  # noqa: E402
from bench.io_utils import rows_to_csv_text, write_csv  # noqa: E402
from bench.schema import COLUMNS, merge_shards, rebuild_raw  # noqa: E402


def test_prompts_invariants():
    p = json.load(open(ROOT / "prompts.json"))
    assert len(p) == 60
    assert sum(x["group"] == "face" for x in p) == 30 and sum(x["group"] == "noface" for x in p) == 30
    assert len({x["id"] for x in p}) == 60 and len({x["seed"] for x in p}) == 60
    assert C.LATENCY_PROMPT_ID in {x["id"] for x in p}
    for x in p:
        assert x["group"] == "face" or "person" not in x["prompt"].lower() and "people" not in x["prompt"].lower().replace("no people", "")


def test_configs():
    names = [c.name for c in C.stage1_configs()]
    assert len(names) == len(set(names)) and names[0] == C.REFERENCE_CONFIG
    assert {c.steps for c in C.stage1_configs() if c.model == "lcm_lora_official"} == set(C.STUDENT_STEPS)
    assert all(c.guidance == 1.0 for c in C.stage1_configs() if c.sampler == "lcm")


def test_csv_roundtrip_and_nan_handling(tmp_path):
    rows = [{"run_id": "r", "record_type": "quality", "config": "a", "prompt_id": "f01", "arcface_cos": float("nan"), "psnr": math.inf, "face_detected": True}]
    t = rows_to_csv_text(rows, COLUMNS)
    df = pd.read_csv(pd.io.common.StringIO(t))
    assert math.isnan(df.arcface_cos[0]) and math.isinf(df.psnr[0]) and df.face_detected[0] == 1
    with pytest.raises(ValueError):
        rows_to_csv_text([{"run_id": "r", "bogus": 1}], COLUMNS)


def test_merge_rejects_foreign_run(tmp_path):
    write_csv(tmp_path / "a.csv", [{"run_id": "other", "record_type": "quality", "config": "c"}], COLUMNS)
    with pytest.raises(ValueError):
        merge_shards(tmp_path, "mine")


def _synthetic_raw(rng):
    """Teacher + rerun + one student config. Student identity: cos(own)=0.8 for 20 of 30 faces detected; impostors ~0.1."""
    rows = []

    def base(cfg, model, steps, p, rtype):
        return {"run_id": "t", "record_type": rtype, "model": model, "config": cfg, "sampler": "x", "steps": steps, "guidance": 1.0,
                "prompt_id": p[0], "group": p[1], "seed": 1}
    prompts = [(f"f{i:02d}", "face") for i in range(30)] + [(f"n{i:02d}", "noface") for i in range(30)]
    for cfg, model, steps in (("teacher_dpm50", "teacher", 50), ("teacher_dpm50_rerun", "teacher", 50), ("lcm_official_s2", "lcm_lora_official", 2)):
        for k, p in enumerate(prompts):
            r = base(cfg, model, steps, p, "quality")
            student = cfg == "lcm_official_s2"
            det = 1 if (not student or k < 20 or p[1] == "noface") else 0
            r.update(psnr=math.inf if not student else 20.0, lpips=0.0 if not student else 0.5, clip_score=30.0,
                     face_detected=det if p[1] == "face" else 0, n_faces=det, ref_face_detected=1 if p[1] == "face" else 0,
                     arcface_cos=(0.8 if student else 1.0) if (p[1] == "face" and det) else None)
            rows.append(r)
        for k in range(20):
            r = base(cfg, model, steps, ("f05", "face"), "latency")
            r.update(rep=k + 1, latency_s=0.1 * (k + 1), peak_mem_gb=3.0)
            rows.append(r)
        for i in range(30):
            if cfg == "lcm_official_s2" and i >= 20:
                continue
            for j in range(30):
                if i != j:
                    r = base(cfg, model, steps, (f"f{i:02d}", "face"), "impostor")
                    r.update(ref_prompt_id=f"f{j:02d}", arcface_cos=0.1 + 0.01 * rng.random())
                    rows.append(r)
    return rows


def test_summary_known_values():
    rng = np.random.default_rng(1)
    raw = pd.read_csv(pd.io.common.StringIO(rows_to_csv_text(_synthetic_raw(rng), COLUMNS)))
    S = analyze.summarize(raw)
    g = lambda cfg, metric, grp: S[(S.config == cfg) & (S.metric == metric) & (S.group == grp)].iloc[0]  # noqa: E731
    lat = g("lcm_official_s2", "latency_median_s", "all")
    assert lat.value == pytest.approx(1.05) and lat.n == 20          # median of 0.1..2.0
    assert g("lcm_official_s2", "latency_min_s", "all").value == pytest.approx(0.1)
    d = g("lcm_official_s2", "face_detect_rate", "face")
    assert d.value == pytest.approx(20 / 30) and d.n == 30 and 0.48 < d.ci_lo < d.value < d.ci_hi < 0.82
    a = g("lcm_official_s2", "arcface_mean", "face")
    assert a.value == pytest.approx(0.8) and a.n == 20
    assert g("lcm_official_s2", "id_rank1", "face").value == pytest.approx(1.0) and g("lcm_official_s2", "id_rank1", "face").n == 20
    assert 0.1 <= g("teacher_dpm50", "impostor_arcface_mean", "face").value <= 0.11
    assert g("lcm_official_s2", "lpips_mean", "noface").value == pytest.approx(0.5)
    p = g("teacher_dpm50", "psnr_mean_finite", "face")
    assert p.n == 0 and math.isnan(p.value) and g("teacher_dpm50", "psnr_n_identical", "face").value == 30


def test_plot_renders(tmp_path):
    rng = np.random.default_rng(2)
    raw = pd.read_csv(pd.io.common.StringIO(rows_to_csv_text(_synthetic_raw(rng), COLUMNS)))
    analyze.plot(analyze.summarize(raw), tmp_path / "c.png")
    assert (tmp_path / "c.png").stat().st_size > 20000


def test_rebuild_raw(tmp_path):
    write_csv(tmp_path / "raw_a.csv", [{"run_id": "a", "record_type": "quality", "config": "c"}], COLUMNS)
    write_csv(tmp_path / "raw_b.csv", [{"run_id": "b", "record_type": "quality", "config": "c"}], COLUMNS)
    assert rebuild_raw(tmp_path) == 2
    assert pd.read_csv(tmp_path / "raw.csv").run_id.tolist() == ["a", "b"]


def test_family_pairs():
    from bench.pairwise import family_pairs
    pairs = [(a.name, b.name) for a, b in family_pairs(C.stage1_configs())]
    assert len(pairs) == 10 + 3
    assert ("lcm_official_s4", "lcm_official_s16") in pairs and ("dpm_baseline_s4", "dpm_baseline_s8") in pairs
    assert all(a.split("_s")[0] == b.split("_s")[0] and int(a.split("_s")[1]) < int(b.split("_s")[1]) for a, b in pairs)


def test_pairwise_summary():
    rows = []
    for i in range(30):
        rows.append({"run_id": "t", "record_type": "pairwise", "model": "lcm_lora_official", "config": "lcm_official_s4", "ref_config": "lcm_official_s16",
                     "steps": 4, "prompt_id": f"f{i:02d}", "group": "face", "lpips": 0.3, "face_detected": 1, "ref_face_detected": 1 if i < 25 else 0,
                     "arcface_cos": 0.5 if i < 25 else None})
    S = analyze.summarize(pd.read_csv(pd.io.common.StringIO(rows_to_csv_text(rows, COLUMNS))))
    a = S[S.metric == "pw_arcface_mean"].iloc[0]
    assert a.value == pytest.approx(0.5) and a.n == 25 and a.ref_config == "lcm_official_s16"
    assert S[S.metric == "pw_lpips_mean"].iloc[0].value == pytest.approx(0.3)
