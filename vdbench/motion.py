"""Motion magnitude: the norm of the optical flow between consecutive frames, student against teacher.

Why it exists: warp error and frame-to-frame LPIPS fall when a video simply stops moving. If consistency improves while the flow norm drops,
the student did not become more consistent, it became static: an artifact, not an improvement. `static_artifact_flags` raises exactly that flag.
Flow is RAFT at C.FLOW_SIZE, in pixels of that size.
"""

import numpy as np

from . import config as C
from .temporal import _to_tensor


def flow_norm_stats(frames: np.ndarray, flow_fn, stride: int = C.FLOW_PAIR_STRIDE, size=C.FLOW_SIZE, quantiles=C.FLOW_QUANTILES) -> dict:
    """Mean and quantiles of ||flow(t -> t+1)|| (px), pooled over every pixel of the pairs (0,1), (stride,stride+1), ...
    flow_fn(a, b) -> [1,2,H,W], a and b float [1,3,H,W] in [0,1] at the working resolution."""
    norms = []
    for t in range(0, len(frames) - 1, stride):
        f = flow_fn(_to_tensor(frames[t], size), _to_tensor(frames[t + 1], size))
        norms.append(((f**2).sum(1) ** 0.5).flatten().numpy())
    if not norms:
        return {"flow_mean": float("nan"), **{f"flow_q{round(q * 100)}": float("nan") for q in quantiles}}
    x = np.concatenate(norms)
    return {"flow_mean": float(x.mean()), **{f"flow_q{round(q * 100)}": float(np.quantile(x, q)) for q in quantiles}}


STAT_KEYS = ("flow_mean", "flow_q50", "flow_q90", "flow_q99")


def vs_teacher(rows: list, teacher: str = C.REFERENCE_CONFIG) -> list:
    """For every non-teacher motion row: its stats divided by the teacher's on the SAME prompt (ratio < 1: the student moves less).
    rows: dicts with record_type 'motion'. Prompts without a teacher row are skipped."""
    mo = [r for r in rows if r["record_type"] == "motion"]
    ref = {r["prompt_id"]: r for r in mo if r["config"] == teacher}
    out = []
    for r in mo:
        t = ref.get(r["prompt_id"])
        if r["config"] == teacher or t is None:
            continue
        out.append(
            {"config": r["config"], "prompt_id": r["prompt_id"], **{f"{k}_ratio": float(r[k]) / float(t[k]) for k in STAT_KEYS if float(t[k]) > 0}}
        )
    return out


def static_artifact_flags(
    rows: list, teacher: str = C.REFERENCE_CONFIG, collapse=C.MOTION_COLLAPSE_RATIO, consistency=("warp_err", "lpips_tc")
) -> list:
    """Per config (median over prompts, paired by prompt): is each temporal-consistency metric BETTER than the teacher's (lower), and does the
    mean flow norm fall below `collapse` x the teacher's? 'suspect_static' = better consistency AND lost motion:
    an artifact, not an improvement.
    The numbers are returned next to the flag; the threshold is a judgment parameter (config.MOTION_COLLAPSE_RATIO), so look at the numbers too."""
    q = {(r["config"], r["prompt_id"]): r for r in rows if r["record_type"] == "quality"}
    ratios = {}
    for r in vs_teacher(rows, teacher):
        ratios.setdefault(r["config"], {})[r["prompt_id"]] = r["flow_mean_ratio"]
    out = []
    for cfg, per_prompt in sorted(ratios.items()):
        res = {"config": cfg, "n_prompts": len(per_prompt), "flow_mean_ratio_median": float(np.median(list(per_prompt.values())))}
        better = {}
        for m in consistency:
            diffs = []
            for pid in per_prompt:
                s, t = q.get((cfg, pid)), q.get((teacher, pid))
                if s and t and s.get(m) not in (None, "") and t.get(m) not in (None, ""):
                    diffs.append(float(s[m]) - float(t[m]))
            res[f"{m}_minus_teacher_median"] = float(np.median(diffs)) if diffs else float("nan")
            better[m] = bool(diffs) and float(np.median(diffs)) < 0
        res["consistency_better"] = any(better.values())
        res["motion_lost"] = res["flow_mean_ratio_median"] < collapse
        res["suspect_static"] = res["consistency_better"] and res["motion_lost"]
        out.append(res)
    return out


def load_raft(device="cuda"):
    import torch
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    raft = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).to(device).eval()

    def flow_fn(a, b):
        with torch.no_grad():
            return raft(a.to(device) * 2 - 1, b.to(device) * 2 - 1)[-1].cpu()

    return flow_fn


def motion_row(run_id: str, cfg, prompt: dict, frames: np.ndarray, flow_fn) -> dict:
    return {
        "run_id": run_id,
        "record_type": "motion",
        "model": cfg.family,
        "config": cfg.name,
        "family": cfg.family,
        "steps": cfg.steps,
        "guidance": cfg.guidance,
        "native": int(cfg.native),
        "prompt_id": prompt["id"],
        "group": prompt["group"],
        "seed": prompt["seed"],
        **flow_norm_stats(frames, flow_fn),
    }
