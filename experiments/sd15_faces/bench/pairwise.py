"""Inter-step comparison inside one model family: how different is LCM@4 from LCM@16 (LPIPS, ArcFace), independent of the teacher.

Needs no GPU: ArcFace embeddings were stored by stage 1 (emb/<config>.npz); only LPIPS is recomputed, on CPU, from the saved PNGs.
"""
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from . import config as C
from .io_utils import write_csv
from .schema import COLUMNS

FAMILIES = ("lcm_lora_official", "dpm_baseline")


def family_pairs(configs: list) -> list:
    """[(candidate, reference)] with candidate = fewer steps, reference = more steps, within each family. Pure function."""
    out = []
    for fam in FAMILIES:
        cs = sorted((c for c in configs if c.model == fam), key=lambda c: c.steps)
        out += list(combinations(cs, 2))
    return out


def run_pairwise(run_id: str, run_dir: str, prompts: list, configs: list, log, gpu_label: str = "cpu") -> str:
    import lpips
    import torch
    from .metrics import load_rgb, psnr
    net = lpips.LPIPS(net=C.LPIPS_NET, verbose=False).eval()
    emb = {}
    for c in configs:
        z = np.load(Path(run_dir, "emb", f"{c.name}.npz"), allow_pickle=False)
        emb[c.name] = {str(i): (z["emb"][k] if bool(z["valid"][k]) else None) for k, i in enumerate(z["ids"])}

    def t(x):
        return torch.from_numpy(x).permute(2, 0, 1).float().div(127.5).sub(1.0)[None]
    rows = []
    for cand, ref in family_pairs(configs):
        t0 = time.time()
        for p in prompts:
            a = load_rgb(Path(run_dir, "images", cand.name, f"{p['id']}.png"))
            b = load_rgb(Path(run_dir, "images", ref.name, f"{p['id']}.png"))
            with torch.no_grad():
                lp = float(net(t(a), t(b)).item())
            ea, eb = emb[cand.name][p["id"]], emb[ref.name][p["id"]]
            rows.append({"run_id": run_id, "record_type": "pairwise", "model": cand.model, "config": cand.name, "ref_config": ref.name,
                         "sampler": cand.sampler, "steps": cand.steps, "guidance": cand.guidance, "prompt_id": p["id"], "group": p["group"],
                         "seed": p["seed"], "psnr": psnr(a, b), "lpips": lp, "face_detected": int(ea is not None), "ref_face_detected": int(eb is not None),
                         "arcface_cos": float(np.dot(ea, eb)) if (ea is not None and eb is not None) else None, "gpu": gpu_label})
        log.info("pairwise %s vs %s: %.1fs", cand.name, ref.name, time.time() - t0)
    write_csv(Path(run_dir, "pairwise.csv"), rows, COLUMNS)
    return Path(run_dir, "pairwise.csv").read_text()
