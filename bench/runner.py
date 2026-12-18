"""Stage-1 orchestration, resumable. Layout under run_dir (a Modal Volume path):

  images/<config>/<prompt_id>.png      generated images (existing file => skipped on resume)
  shards/latency.<config>.csv          20 timed calls   (existing file => skipped)
  shards/quality.<config>.csv          per-prompt metrics (written LAST, it is the completion marker of the metrics phase for the config)
  shards/impostor.<config>.csv         face-identity impostor cosines
  emb/<config>.npz                     ArcFace embeddings (ids, emb[N,512], valid[N])
  sessions.jsonl                       one json line per invocation (versions, GPU) -- never overwritten
  run.log                              full log, appended

Phases run in this order so that nothing else touches the GPU while latency is measured:  generate -> latency -> metrics.
"""
import hashlib
import io
import json
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
from PIL import Image

from . import config as C
from .io_utils import atomic_write_bytes, atomic_write_text, write_csv
from .schema import COLUMNS, merge_shards

PKGS = ["torch", "diffusers", "transformers", "peft", "accelerate", "numpy", "lpips", "insightface", "onnxruntime", "huggingface_hub"]


def _versions() -> dict:
    out = {}
    for p in PKGS:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def _gpu_name() -> str:
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def _is_student(cfg: C.Config) -> bool:
    return cfg.sampler == "lcm"


class _Pipes:
    """Lazy loader: a pipeline is built only when a configuration that needs it is actually missing work (cheap resumes)."""

    def __init__(self, log, student_sources: dict):
        self.log, self._teacher, self._students, self.student_sources = log, None, {}, student_sources

    def get(self, cfg: C.Config):
        from . import pipelines
        if not _is_student(cfg):
            if self._teacher is None:
                t0 = time.time()
                self._teacher = pipelines.load_teacher()
                self.log.info("loaded teacher pipeline in %.1fs", time.time() - t0)
            return self._teacher
        if cfg.model not in self._students:
            repo, rev = self.student_sources[cfg.model]
            t0 = time.time()
            self._students[cfg.model] = pipelines.load_lcm_student(repo, rev)
            self.log.info("loaded student pipeline %s (lora=%s rev=%s) in %.1fs", cfg.model, repo, rev, time.time() - t0)
        return self._students[cfg.model]


def _base_row(run_id, cfg, p, rtype, meta) -> dict:
    return {"run_id": run_id, "record_type": rtype, "model": cfg.model, "config": cfg.name, "sampler": cfg.sampler,
            "steps": cfg.steps, "guidance": cfg.guidance, "prompt_id": p["id"], "group": p["group"], "seed": p["seed"],
            "gpu": meta["gpu"], "torch_version": meta["versions"]["torch"], "diffusers_version": meta["versions"]["diffusers"]}


def phase_generate(run_dir, prompts, configs, pipes, log, commit):
    from .pipelines import generate
    for cfg in configs:
        d = Path(run_dir, "images", cfg.name)
        missing = [p for p in prompts if not (d / f"{p['id']}.png").exists()]
        if not missing:
            log.info("generate %s: all %d images present, skip", cfg.name, len(prompts))
            continue
        pipe = pipes.get(cfg)
        log.info("generate %s: %d/%d missing (steps=%d guidance=%s sampler=%s)", cfg.name, len(missing), len(prompts), cfg.steps, cfg.guidance, cfg.sampler)
        t0 = time.time()
        for p in missing:
            t1 = time.time()
            img = generate(pipe, cfg, p["prompt"], p["seed"])
            buf = io.BytesIO()
            img.save(buf, format="PNG", compress_level=1)
            atomic_write_bytes(d / f"{p['id']}.png", buf.getvalue())
            log.info("generate %s %s seed=%d -> %.2fs", cfg.name, p["id"], p["seed"], time.time() - t1)
        log.info("generate %s: done in %.1fs", cfg.name, time.time() - t0)
        commit()


def phase_latency(run_id, run_dir, prompts, configs, pipes, meta, log, commit):
    from . import latency
    lp = next(p for p in prompts if p["id"] == C.LATENCY_PROMPT_ID)
    for cfg in configs:
        shard = Path(run_dir, "shards", f"latency.{cfg.name}.csv")
        if shard.exists():
            log.info("latency %s: shard present, skip", cfg.name)
            continue
        pipe = pipes.get(cfg)
        log.info("latency %s: prompt=%s seed=%d warmup=%d reps=%d", cfg.name, lp["id"], lp["seed"], C.LATENCY_WARMUP, C.LATENCY_REPS)
        got = latency.measure(pipe, cfg, lp["prompt"], lp["seed"], log)
        rows = []
        for g in got:
            r = _base_row(run_id, cfg, lp, "latency", meta)
            r.update(rep=g["rep"], latency_s=g["latency_s"], peak_mem_gb=g["peak_mem_gb"])
            rows.append(r)
        write_csv(shard, rows, COLUMNS)
        lat = sorted(g["latency_s"] for g in got)
        log.info("latency %s: median=%.4fs min=%.4fs max=%.4fs", cfg.name, lat[len(lat) // 2], lat[0], lat[-1])
        commit()


def _load_emb(path):
    z = np.load(path, allow_pickle=False)
    return {str(i): (z["emb"][k] if bool(z["valid"][k]) else None) for k, i in enumerate(z["ids"])}


def phase_metrics(run_id, run_dir, prompts, configs, meta, log, commit):
    from .metrics import Evaluator, load_rgb, psnr
    ref_cfg = next(c for c in configs if c.name == C.REFERENCE_CONFIG)
    ordered = [ref_cfg] + [c for c in configs if c.name != C.REFERENCE_CONFIG]    # reference first: others need its embeddings
    evaluator = None
    sh = Path(run_dir, "shards")
    ref_emb = None
    for cfg in ordered:
        qshard = sh / f"quality.{cfg.name}.csv"
        epath = Path(run_dir, "emb", f"{cfg.name}.npz")
        if qshard.exists():
            log.info("metrics %s: shard present, skip", cfg.name)
            if cfg.name == C.REFERENCE_CONFIG:
                ref_emb = _load_emb(epath)
            continue
        if evaluator is None:
            evaluator = Evaluator(log)
        t0 = time.time()
        qrows, embs = [], {}
        for p in prompts:
            img = load_rgb(Path(run_dir, "images", cfg.name, f"{p['id']}.png"))
            ref = load_rgb(Path(run_dir, "images", C.REFERENCE_CONFIG, f"{p['id']}.png"))
            f = evaluator.faces(img)
            embs[p["id"]] = f.pop("embedding")
            r = _base_row(run_id, cfg, p, "quality", meta)
            r.update(f)
            r.update(psnr=psnr(img, ref), lpips=evaluator.lpips_dist(img, ref), clip_score=evaluator.clip_score(img, p["prompt"]),
                     img_sha256=hashlib.sha256(img.tobytes()).hexdigest())
            qrows.append(r)
        if cfg.name == C.REFERENCE_CONFIG:
            ref_emb = embs
        # ArcFace cosine to the teacher image of the SAME prompt (only where both have a detected face), and the impostor table
        irows = []
        for r in qrows:
            e, er = embs[r["prompt_id"]], ref_emb[r["prompt_id"]]
            r["ref_face_detected"] = int(er is not None)
            r["arcface_cos"] = float(np.dot(e, er)) if (e is not None and er is not None) else None
            if r["group"] != "face" or e is None:
                continue
            for p2 in prompts:
                if p2["group"] != "face" or p2["id"] == r["prompt_id"] or ref_emb[p2["id"]] is None:
                    continue
                ir = _base_row(run_id, cfg, next(p for p in prompts if p["id"] == r["prompt_id"]), "impostor", meta)
                ir.update(ref_prompt_id=p2["id"], arcface_cos=float(np.dot(e, ref_emb[p2["id"]])))
                irows.append(ir)
        ids = [p["id"] for p in prompts]
        buf = io.BytesIO()
        np.savez(buf, ids=np.array(ids), valid=np.array([embs[i] is not None for i in ids]),
                 emb=np.stack([embs[i] if embs[i] is not None else np.zeros(512, np.float32) for i in ids]))
        atomic_write_bytes(epath, buf.getvalue())
        write_csv(sh / f"impostor.{cfg.name}.csv", irows, COLUMNS)
        write_csv(qshard, qrows, COLUMNS)               # completion marker, written last
        nf = [r for r in qrows if r["group"] == "face"]
        log.info("metrics %s: %.1fs | faces detected %d/%d | noface detected %d/%d | impostor rows %d", cfg.name, time.time() - t0,
                 sum(r["face_detected"] for r in nf), len(nf),
                 sum(r["face_detected"] for r in qrows if r["group"] != "face"), len(qrows) - len(nf), len(irows))
        commit()


def run_stage1(run_id: str, run_dir: str, prompts: list, configs: list, student_sources: dict, log, commit=lambda: None) -> dict:
    """Idempotent: re-invoking with the same run_id continues where the previous invocation stopped."""
    t_start = time.time()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    freeze = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions())
    meta = {"run_id": run_id, "gpu": _gpu_name(), "versions": _versions(), "freeze": freeze, "started_utc": datetime.now(timezone.utc).isoformat(),
            "configs": [c.__dict__ for c in configs], "n_prompts": len(prompts),
            "sources": {"sd": [C.SD_REPO, C.SD_REVISION], "students": student_sources, "clip": [C.CLIP_REPO, C.CLIP_REVISION],
                        "face": C.FACE_MODEL_NAME, "lpips": C.LPIPS_NET}}
    with open(run_dir / "sessions.jsonl", "a") as f:
        f.write(json.dumps(meta) + "\n")
    atomic_write_text(run_dir / "meta.json", json.dumps(meta, indent=2))
    log.info("run %s on %s | versions %s", run_id, meta["gpu"], meta["versions"])
    pipes = _Pipes(log, student_sources)
    phase_generate(run_dir, prompts, configs, pipes, log, commit)
    phase_latency(run_id, run_dir, prompts, configs, pipes, meta, log, commit)
    phase_metrics(run_id, run_dir, prompts, configs, meta, log, commit)
    raw = merge_shards(run_dir / "shards", run_id)
    atomic_write_text(run_dir / "raw.csv", raw)
    commit()
    secs = time.time() - t_start
    log.info("run %s finished: %d csv rows, %.1fs", run_id, raw.count("\n") - 1, secs)
    return {"raw_csv": raw, "meta": meta, "seconds": secs}
