"""Cross-file consistency: pins, schema, prompts reproducibility, the Makefile guard on paid targets."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import pins
from vdbench import config as C
from vdbench import schema

ROOT = Path(__file__).resolve().parent.parent


def test_every_revision_is_a_full_commit_hash():
    revs = [pins.WAN_REV, pins.ANYFLOW_REV, pins.ANYFLOW_CODE_REV, pins.FASTWAN_REV, pins.CLIP_REVISION]
    assert all(re.fullmatch(r"[0-9a-f]{40}", r) for r in revs) and len(set(revs)) == len(revs)


def test_config_reexports_the_pins_exactly():
    for name in ("WAN_REPO", "WAN_REV", "ANYFLOW_REPO", "ANYFLOW_REV", "FASTWAN_REPO", "FASTWAN_REV", "CLIP_REPO", "FASTWAN_DMD_STEPS"):
        assert getattr(C, name) == getattr(pins, name)


def test_pins_module_is_dependency_free():
    """The Modal image bakes pins.py before vdbench exists, so it must import nothing but the stdlib."""
    src = (ROOT / "pins.py").read_text()
    assert not re.search(r"^\s*(import|from)\s+(?!__future__)", src, flags=re.M)


def test_smoke_configs_cover_every_family_and_both_fastwan_readings():
    cfgs = C.smoke_configs()
    names = [c.name for c in cfgs]
    assert len(names) == len(set(names)) and names[0] == C.REFERENCE_CONFIG
    assert {"anyflow_s1", "anyflow_s4", "fastwan_s3", "fastwan_s3_shifted"} <= set(names)
    assert {c.family for c in cfgs} == {"wan_base", "anyflow", "fastwan", "fastwan_shifted"}
    ids = {p["id"] for p in json.loads((ROOT / "prompts.json").read_text())}
    assert set(C.SMOKE_PROMPTS) <= ids
    assert {p[0] for p in C.SMOKE_PROMPTS} == {"h", "s"}  # one person prompt, one scene prompt


def test_schema_columns_are_unique_and_cover_what_the_code_emits():
    assert len(schema.COLUMNS) == len(set(schema.COLUMNS))
    assert {"run_id", "record_type", "config", "prompt_id", "k", "rep", "latency_s", "arcface_cos", "warp_err", "ghost_acf", "ghost_spec"} <= set(
        schema.COLUMNS
    )


def test_sort_key_orders_types_then_config_prompt_k_rep_and_tolerates_blanks():
    rows = [
        {"record_type": "latency", "config": "a", "rep": "2"},
        {"record_type": "latency", "config": "a", "rep": "10"},
        {"record_type": "identity", "config": "a", "prompt_id": "h01", "k": "16"},
        {"record_type": "identity", "config": "a", "prompt_id": "h01", "k": "8"},
        {"record_type": "quality", "config": "b", "prompt_id": "h01"},
        {"record_type": "quality", "config": "a", "prompt_id": "h02"},
        {"record_type": "quality", "config": "a", "prompt_id": "h01"},
    ]
    out = sorted(rows, key=schema.sort_key)
    assert [(r["record_type"], r["config"], r.get("prompt_id"), r.get("k"), r.get("rep")) for r in out] == [
        ("quality", "a", "h01", None, None),
        ("quality", "a", "h02", None, None),
        ("quality", "b", "h01", None, None),
        ("identity", "a", "h01", "8", None),
        ("identity", "a", "h01", "16", None),
        ("latency", "a", None, None, "2"),
        ("latency", "a", None, None, "10"),
    ]  # numeric, not lexical, order


def test_prompts_json_is_reproducible_from_make_prompts(tmp_path):
    shutil.copy(ROOT / "make_prompts.py", tmp_path / "make_prompts.py")
    subprocess.run([sys.executable, "-I", "make_prompts.py"], cwd=tmp_path, check=True, capture_output=True)
    assert json.loads((tmp_path / "prompts.json").read_text()) == json.loads((ROOT / "prompts.json").read_text())


@pytest.mark.skipif(shutil.which("make") is None, reason="make not installed")
class TestMakefileGuard:
    def run(self, *args):
        return subprocess.run(["make", "-n", *args], cwd=ROOT, capture_output=True, text=True)

    @pytest.mark.parametrize("target", ["smoke", "run", "latency"])
    def test_paid_targets_refuse_without_confirm(self, target):
        r = subprocess.run(["make", target], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode != 0 and "CONFIRM=1" in r.stdout + r.stderr and "modal run" not in r.stdout

    @pytest.mark.parametrize("target", ["smoke", "run", "latency"])
    def test_paid_targets_only_plan_a_modal_run_with_confirm(self, target):
        r = self.run(target, "CONFIRM=1")
        assert r.returncode == 0 and "modal run modal_app.py" in r.stdout and "--confirm" in r.stdout

    def test_free_targets_never_call_modal_run_with_confirm(self):
        for t in ("test", "lint", "prompts", "lock", "raw", "ledger", "test-sd"):
            assert "--confirm" not in self.run(t).stdout, t
