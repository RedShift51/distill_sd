import json
from pathlib import Path

import pytest

from vdbench import config as C
from vdbench.pipelines import fastwan_sigmas

PROMPTS = json.load(open(Path(__file__).resolve().parent.parent / "prompts.json"))


def test_prompts_shape_and_uniqueness():
    assert len(PROMPTS) == 40
    assert sum(p["group"] == "human" for p in PROMPTS) == 20 and sum(p["group"] == "scene" for p in PROMPTS) == 20
    assert len({p["id"] for p in PROMPTS}) == 40 and len({p["seed"] for p in PROMPTS}) == 40
    assert len({p["prompt"] for p in PROMPTS}) == 40


def test_human_prompts_describe_face_and_motion_scene_prompts_have_no_people():
    human = [p["prompt"].lower() for p in PROMPTS if p["group"] == "human"]
    assert all(("close-up" in t or "portrait" in t or "talking" in t or "speaking" in t) for t in human)
    people = ("man", "woman", "girl", "boy", "child", "person", "people ")
    # crowds are explicitly part of the scene group, individual portraits are not
    for p in (q for q in PROMPTS if q["group"] == "scene"):
        t = " " + p["prompt"].lower() + " "
        assert not any(f" {w} " in t for w in ("man", "woman", "girl", "boy", "child")), p["id"]


def test_latency_prompt_exists():
    assert C.LATENCY_PROMPT_ID in {p["id"] for p in PROMPTS}


def test_stage1_configs_unique_teacher_first_and_native_flags():
    cfgs = C.stage1_configs()
    names = [c.name for c in cfgs]
    assert len(names) == len(set(names)) and names[0] == C.REFERENCE_CONFIG
    assert {f"anyflow_s{s}" for s in C.STUDENT_STEPS} <= set(names) and "fastwan_s3" in names
    assert not any(n.startswith("wan_baseline") for n in [c.name for c in C.stage1_configs(with_baseline=False)])
    assert all(c.guidance == 1.0 for c in cfgs if c.family in ("anyflow", "fastwan"))      # distilled students: no CFG
    assert all(c.guidance == C.TEACHER_GUIDANCE for c in cfgs if c.family == "wan_base")


def test_rerun_subset_is_balanced_and_fixed():
    ids = C.rerun_prompt_ids(PROMPTS)
    assert len(ids) == 2 * C.RERUN_PROMPTS_PER_GROUP
    assert {p["group"] for p in PROMPTS if p["id"] in ids} == {"human", "scene"}


def test_frames_math_fits_wan_vae():
    assert (C.NUM_FRAMES - 1) % 4 == 0 and C.HEIGHT % 16 == 0 and C.WIDTH % 16 == 0
    assert all(k < C.NUM_FRAMES for k in C.IDENTITY_KS)
    assert C.FLOW_SIZE[0] % 8 == 0 and C.FLOW_SIZE[1] % 8 == 0


def test_budget_constants_are_consistent():
    assert C.WARN_AT_USD < C.BUDGET_USD and C.STAGE1_TARGET_USD < C.WARN_AT_USD


def test_fastwan_sigmas_modes():
    raw = fastwan_sigmas("raw")
    assert raw == [1.0, 0.757, 0.522]
    sh = fastwan_sigmas("shifted", shift=3.0)
    assert sh[0] == pytest.approx(1.0) and sh == sorted(sh, reverse=True) and all(a > b for a, b in zip(sh[1:], raw[1:]))
    with pytest.raises(ValueError):
        fastwan_sigmas("bogus")
