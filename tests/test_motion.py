import numpy as np
import pytest

from vdbench import config as C
from vdbench import motion as M

torch = pytest.importorskip("torch")


def const_flow(dx, dy=0.0):
    def fn(a, b):
        f = torch.zeros(1, 2, *a.shape[-2:])
        f[:, 0], f[:, 1] = dx, dy
        return f

    return fn


def frames(n=9, h=24, w=32):
    return np.zeros((n, h, w, 3), np.uint8)


def test_constant_flow_has_that_norm_in_every_statistic():
    s = M.flow_norm_stats(frames(), const_flow(3.0, 4.0), stride=2, size=(24, 32))
    assert s == {k: pytest.approx(5.0) for k in M.STAT_KEYS}


def test_quantiles_follow_the_pooled_pixel_distribution_and_are_ordered():
    def fn(a, b):  # half of the pixels move 1 px, 10 percent move 10 px, the rest 0
        f = torch.zeros(1, 2, *a.shape[-2:])
        flat = f[:, 0].reshape(-1)
        n = flat.numel()
        flat[: n // 2] = 1.0
        flat[-n // 10 :] = 10.0
        return flat.reshape(f[:, 0].shape).unsqueeze(1).expand(1, 2, *a.shape[-2:]).clone() * torch.tensor([1.0, 0.0]).view(1, 2, 1, 1)

    s = M.flow_norm_stats(frames(), fn, size=(24, 32))
    assert 0 <= s["flow_q50"] <= s["flow_q90"] <= s["flow_q99"] == pytest.approx(10.0)
    assert s["flow_mean"] == pytest.approx(0.5 * 1 + 0.1 * 10, abs=0.05)


def test_static_video_has_zero_motion_and_one_frame_is_nan():
    assert M.flow_norm_stats(frames(), const_flow(0.0), size=(24, 32))["flow_mean"] == 0.0
    assert np.isnan(M.flow_norm_stats(frames(1), const_flow(1.0), size=(24, 32))["flow_mean"])


def test_pairs_follow_the_stride():
    calls = []

    def fn(a, b):
        calls.append(1)
        return torch.zeros(1, 2, *a.shape[-2:])

    M.flow_norm_stats(frames(9), fn, stride=2, size=(24, 32))
    assert len(calls) == 4  # pairs (0,1) (2,3) (4,5) (6,7)


def mrow(cfg, pid, mean):
    return {"record_type": "motion", "config": cfg, "prompt_id": pid, **{k: mean for k in M.STAT_KEYS}}


def qrow(cfg, pid, warp, tc):
    return {"record_type": "quality", "config": cfg, "prompt_id": pid, "warp_err": warp, "lpips_tc": tc}


def test_vs_teacher_is_a_per_prompt_ratio_and_skips_teacher_and_unmatched():
    rows = [mrow("teacher_wan50", "a", 4.0), mrow("s", "a", 2.0), mrow("s", "b", 9.0), mrow("teacher_wan50", "c", 1.0)]
    out = M.vs_teacher(rows)
    assert out == [{"config": "s", "prompt_id": "a", **{f"{k}_ratio": 0.5 for k in M.STAT_KEYS}}]


def _suite(student_mean, student_warp, student_tc=0.09):
    T = C.REFERENCE_CONFIG
    rows = []
    for pid in "ab":
        rows += [mrow(T, pid, 4.0), mrow("s", pid, student_mean), qrow(T, pid, 0.02, 0.10), qrow("s", pid, student_warp, student_tc)]
    return M.static_artifact_flags(rows)[0]


def test_better_consistency_with_lost_motion_is_flagged_as_an_artifact():
    r = _suite(student_mean=1.0, student_warp=0.01)
    assert r["consistency_better"] and r["motion_lost"] and r["suspect_static"] and r["flow_mean_ratio_median"] == pytest.approx(0.25)


def test_better_consistency_with_kept_motion_is_not_flagged():
    r = _suite(student_mean=3.9, student_warp=0.01)
    assert r["consistency_better"] and not r["motion_lost"] and not r["suspect_static"]


def test_lost_motion_with_worse_consistency_is_not_this_flag():
    r = _suite(student_mean=1.0, student_warp=0.05, student_tc=0.12)
    assert r["motion_lost"] and not r["consistency_better"] and not r["suspect_static"]


def test_either_consistency_metric_improving_is_enough_to_raise_the_flag():
    r = _suite(student_mean=1.0, student_warp=0.05, student_tc=0.05)  # warp worse, frame-to-frame LPIPS better
    assert r["consistency_better"] and r["suspect_static"]
