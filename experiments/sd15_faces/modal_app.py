"""Modal entrypoint for stage 1.   Nothing paid happens unless `--confirm` is passed.

  modal run modal_app.py --smoke --confirm          # ~4 prompts x 4 configs, a few minutes: checks the whole chain
  modal run modal_app.py --run-id s1 --confirm      # full stage 1 (resumable: re-run the same command after any failure)

Image: Python 3.11, every package pinned in requirements.lock (generated from requirements.in with `uv pip compile`).
Models are downloaded at image-build time (CPU, not billed as GPU) at pinned revisions, and the runtime is HF-offline.
"""
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

HERE = Path(__file__).parent
RESULTS = HERE / "results"
VOL_NAME = "distill-sd-vol"


def _download_models():
    """Build-time step: fetch every weight file at its pinned revision and prove they load."""
    import os

    import lpips
    import torch
    from diffusers import StableDiffusionPipeline
    from huggingface_hub import snapshot_download
    from insightface.utils.storage import ensure_available

    from bench import config as C
    path = snapshot_download(C.SD_REPO, revision=C.SD_REVISION, allow_patterns=[
        "model_index.json", "scheduler/*", "tokenizer/*", "feature_extractor/*",
        "text_encoder/config.json", "text_encoder/model.safetensors",
        "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
        "vae/config.json", "vae/diffusion_pytorch_model.safetensors"])
    StableDiffusionPipeline.from_pretrained(path, torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False, use_safetensors=True)
    snapshot_download(C.LCM_LORA_REPO, revision=C.LCM_LORA_REVISION)
    snapshot_download(C.CLIP_REPO, revision=C.CLIP_REVISION, allow_patterns=["*.json", "*.txt", "model.safetensors"])
    lpips.LPIPS(net=C.LPIPS_NET, verbose=False)
    ensure_available("models", C.FACE_MODEL_NAME, root=os.environ["INSIGHTFACE_ROOT"])
    print("models ready")


base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential", "libgl1", "libglib2.0-0")
    # insightface only ships an sdist whose setup.py needs Cython/numpy at build time -> build without isolation, in the pinned env
    .run_commands("python -m pip install setuptools==75.1.0 wheel==0.44.0 cython==3.3.2 numpy==1.26.4")
    .pip_install_from_requirements(str(HERE / "requirements.lock"), extra_options="--no-build-isolation")
    .env({"HF_HOME": "/models/hf", "TORCH_HOME": "/models/torch", "INSIGHTFACE_ROOT": "/models/insightface"})
    .add_local_python_source("bench", copy=True)
    .run_function(_download_models)
)
# runtime image: HF-offline, so every weight is the pinned one baked at build time. `base_image` (online) is used only to fetch training data.
image = base_image.env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}).add_local_file(str(HERE / "prompts.json"), "/root/prompts.json")
prep_image = base_image
app = modal.App("distill-sd-bench", image=image)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

SMOKE_PROMPTS = ("f05", "f01", "n01", "n02")
SMOKE_CONFIGS = ("teacher_dpm50", "teacher_dpm50_rerun", "lcm_official_s1", "lcm_official_s4")


@app.function(gpu="A100-40GB", cpu=8, memory=32768, timeout=3 * 3600, volumes={"/vol": vol}, retries=0)
def stage1(run_id: str, smoke: bool = False, include_baseline: bool = True) -> dict:
    from bench import config as C
    from bench.io_utils import setup_logging
    from bench.runner import run_stage1
    run_dir = f"/vol/runs/{run_id}"
    log = setup_logging(f"{run_dir}/run.log")
    prompts = json.load(open("/root/prompts.json"))
    configs = C.stage1_configs(include_baseline=include_baseline)
    if smoke:
        prompts = [p for p in prompts if p["id"] in SMOKE_PROMPTS]
        configs = [c for c in configs if c.name in SMOKE_CONFIGS]
    log.info("stage1 run_id=%s smoke=%s prompts=%d configs=%s", run_id, smoke, len(prompts), [c.name for c in configs])
    sources = {"lcm_lora_official": (C.LCM_LORA_REPO, C.LCM_LORA_REVISION)}
    return run_stage1(run_id, run_dir, prompts, configs, sources, log, commit=vol.commit)


N_FFHQ, N_COCO, N_COCO_IN_PORTRAIT_MIX = 12000, 16000, 4000


@app.function(image=prep_image, gpu="A100-40GB", cpu=8, memory=32768, timeout=2 * 3600, volumes={"/vol": vol}, retries=0)
def prep_data(n_ffhq: int = N_FFHQ, n_coco: int = N_COCO) -> dict:
    """Stage 2 data: caches (VAE latent params + token ids) of FFHQ and COCO on the volume, plus the two training mixes. Resumable per source."""
    from bench.data_prep import build_cache, make_mix
    from bench.io_utils import setup_logging
    log = setup_logging("/vol/data/prep.log")
    t0 = time.time()
    build_cache("ffhq", n_ffhq, "/vol/data", log)
    vol.commit()
    build_cache("coco", n_coco, "/vol/data", log)
    vol.commit()
    make_mix("/vol/data/mix_portrait.json", [("ffhq", n_ffhq), ("coco", N_COCO_IN_PORTRAIT_MIX)])
    make_mix("/vol/data/mix_neutral.json", [("coco", n_coco)])
    vol.commit()
    log.info("prep done in %.0fs", time.time() - t0)
    return {"seconds": time.time() - t0, "n_ffhq": n_ffhq, "n_coco": n_coco}


@app.function(image=prep_image, cpu=4, memory=8192, timeout=1800, retries=0)
def prep_check(n: int = 12) -> dict:
    """CPU-only dry run of the data readers (no GPU, no volume writes): pulls a few items per source and reports sizes / captions."""
    import logging
    from bench.data_prep import iter_source
    log = logging.getLogger("check")
    out = {}
    for name in ("ffhq", "coco"):
        t0 = time.time()
        items = list(iter_source(name, n, log))
        out[name] = {"n": len(items), "sizes": sorted({im.size for im, _, _ in items}), "unique_src": len({s for _, _, s in items}),
                     "captions": [c for _, c, _ in items[:3]], "seconds": round(time.time() - t0, 1)}
    return out


@app.function(gpu="A100-40GB", cpu=8, memory=32768, timeout=1800, volumes={"/vol": vol}, retries=0)
def lora_loadcheck(lora_dir: str = "/vol/ckpt/smoke_portrait/final") -> dict:
    """Does diffusers load OUR saved LoRA cleanly, and does it change the output? Compares base SD / SD+our LoRA / SD+official LoRA (LCM, 4 steps, same seeds)."""
    import gc
    import io
    import logging

    import numpy as np
    import torch
    from diffusers import LCMScheduler, StableDiffusionPipeline
    from PIL import Image
    from safetensors.torch import load_file

    from bench import config as C
    log = logging.getLogger("loadcheck")
    logging.basicConfig(level=logging.INFO)
    records = []

    class H(logging.Handler):
        def emit(self, r):
            records.append(f"{r.levelname}: {r.getMessage()}"[:400])
    logging.getLogger("diffusers").addHandler(H())
    logging.getLogger("peft").addHandler(H())
    prompts = {p["id"]: p for p in json.load(open("/root/prompts.json"))}
    ids = ["f01", "f05", "n01"]

    def keyinfo(path):
        sd = load_file(path)
        return {"n_keys": len(sd), "sample": sorted(sd)[:3], "prefixes": sorted({k.split(".")[0] for k in sd}),
                "lora_B_max_abs": float(max((v.abs().max().item() for k, v in sd.items() if "lora_B" in k or "lora_up" in k), default=-1))}
    info = {"ours_file": keyinfo(f"{lora_dir}/{C.LORA_WEIGHT_NAME}")}
    from huggingface_hub import hf_hub_download
    info["official_file"] = keyinfo(hf_hub_download(C.LCM_LORA_REPO, C.LORA_WEIGHT_NAME, revision=C.LCM_LORA_REVISION))
    variants = {"base_sd_lcm_sched_no_lora": None, "ours_smoke30": (lora_dir, None), "official": (C.LCM_LORA_REPO, C.LCM_LORA_REVISION)}
    imgs, report = {}, {}
    for name, src in variants.items():
        records.clear()
        pipe = StableDiffusionPipeline.from_pretrained(C.SD_REPO, revision=C.SD_REVISION, torch_dtype=torch.float16, safety_checker=None,
                                                       requires_safety_checker=False, use_safetensors=True)
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        n_layers = 0
        if src is not None:
            kw = {"revision": src[1]} if src[1] else {}
            pipe.load_lora_weights(src[0], weight_name=C.LORA_WEIGHT_NAME, adapter_name="a", **kw)
            n_layers = sum(1 for _, m in pipe.unet.named_modules() if hasattr(m, "lora_A"))
            pipe.fuse_lora()
        pipe = pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        out = {}
        for i in ids:
            g = torch.Generator("cuda").manual_seed(prompts[i]["seed"])
            im = pipe(prompt=prompts[i]["prompt"], num_inference_steps=4, guidance_scale=1.0, generator=g, height=512, width=512).images[0]
            out[i] = np.asarray(im, dtype=np.uint8)
        imgs[name] = out
        report[name] = {"n_lora_layers_before_fuse": n_layers, "log_records": list(records),
                        "pixel_std": {i: float(out[i].std()) for i in ids}, "has_nan_or_blank": bool(any(out[i].std() < 3 for i in ids))}
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    base = imgs["base_sd_lcm_sched_no_lora"]
    for name in ("ours_smoke30", "official"):
        report[name]["mean_abs_pixel_diff_vs_base"] = {i: float(np.abs(imgs[name][i].astype(float) - base[i].astype(float)).mean()) for i in ids}
    report["ours_smoke30"]["mean_abs_pixel_diff_vs_official"] = {i: float(np.abs(imgs["ours_smoke30"][i].astype(float) - imgs["official"][i].astype(float)).mean()) for i in ids}
    sheet = Image.new("RGB", (256 * len(ids), 256 * len(variants)))
    for r, name in enumerate(variants):
        for c, i in enumerate(ids):
            sheet.paste(Image.fromarray(imgs[name][i]).resize((256, 256)), (c * 256, r * 256))
    b = io.BytesIO()
    sheet.save(b, format="PNG")
    return {"files": info, "variants": report, "sheet_png": b.getvalue()}


@app.function(gpu="A100-40GB", cpu=8, memory=32768, timeout=4 * 3600, volumes={"/vol": vol}, retries=0)
def train_lora(name: str, mix: str, max_steps: int = 2000, micro_bs: int = 8, accum: int = 2, grad_ckpt: bool = False) -> dict:
    """Resumable: re-invoking with the same `name` continues from the latest complete checkpoint in /vol/ckpt/<name>."""
    from bench.io_utils import setup_logging
    from bench.train_lcm_lora import TrainConfig, train
    meta = json.load(open("/vol/data/ffhq/meta.json"))
    cfg = TrainConfig(name=name, mix_path=f"/vol/data/mix_{mix}.json", data_dir="/vol/data", out_dir=f"/vol/ckpt/{name}", max_steps=max_steps,
                      micro_bs=micro_bs, accum=accum, grad_checkpointing=grad_ckpt, extra={"uncond_ids": meta["uncond_ids"]})
    log = setup_logging(f"/vol/ckpt/{name}/train.log")
    t0 = time.time()
    final = train(cfg, log, commit=vol.commit)
    return {"final": final, "seconds": time.time() - t0, "train_log": open(f"/vol/ckpt/{name}/train_log.csv").read()}


@app.function(gpu="A100-40GB", cpu=8, memory=32768, timeout=3 * 3600, volumes={"/vol": vol}, retries=0)
def stage2_eval(run_id: str = "s2") -> dict:
    """The stage-1 protocol (same prompts, seeds, metrics, latency) on teacher + official LoRA + both of our LoRAs."""
    from bench import config as C
    from bench.io_utils import setup_logging
    from bench.runner import run_stage1
    run_dir = f"/vol/runs/{run_id}"
    log = setup_logging(f"{run_dir}/run.log")
    prompts = json.load(open("/root/prompts.json"))
    sources = {"lcm_lora_official": (C.LCM_LORA_REPO, C.LCM_LORA_REVISION),
               "lcm_lora_ours_portrait": ("/vol/ckpt/portrait/final", None), "lcm_lora_ours_neutral": ("/vol/ckpt/neutral/final", None)}
    return run_stage1(run_id, run_dir, prompts, C.stage2_configs(), sources, log, commit=vol.commit)


@app.function(cpu=8, memory=16384, timeout=3600, volumes={"/vol": vol}, retries=0)
def pairwise_cpu(run_id: str) -> str:
    """Inter-step comparison for a finished stage-1 run. CPU only (embeddings come from the volume)."""
    from bench import config as C
    from bench.io_utils import setup_logging
    from bench.pairwise import run_pairwise
    run_dir = f"/vol/runs/{run_id}"
    log = setup_logging(f"{run_dir}/run.log")
    prompts = json.load(open("/root/prompts.json"))
    log.info("pairwise run_id=%s", run_id)
    text = run_pairwise(run_id, run_dir, prompts, C.stage1_configs(), log)
    vol.commit()
    return text


# ---------------------------------------------------------------- local side: cost ledger + result files ----
LEDGER = RESULTS / "cost_ledger.csv"
LEDGER_COLS = ["utc", "run_id", "wall_seconds", "est_usd", "cum_usd", "note"]


def _ledger_total() -> float:
    if not LEDGER.exists():
        return 0.0
    return sum(float(r["est_usd"]) for r in csv.DictReader(open(LEDGER)))


def _ledger_add(run_id: str, wall: float, note: str = "") -> float:
    from bench import config as C
    est = wall * C.GPU_USD_PER_SECOND
    cum = _ledger_total() + est
    new = not LEDGER.exists()
    with open(LEDGER, "a", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if new:
            w.writerow(LEDGER_COLS)
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), run_id, f"{wall:.1f}", f"{est:.4f}", f"{cum:.4f}", note])
    return cum


@app.local_entrypoint()
def run(run_id: str = "s1", smoke: bool = False, no_baseline: bool = False, confirm: bool = False):
    from bench import config as C
    from bench.schema import rebuild_raw
    spent = _ledger_total()
    print(f"[cost] ledger so far: ${spent:.2f} (budget ${C.BUDGET_USD:.0f}, warn at ${C.WARN_AT_USD:.0f}); price assumption ${C.GPU_USD_PER_SECOND * 3600:.2f}/h")
    if not confirm:
        raise SystemExit("refusing to start a paid run without --confirm")
    if spent >= C.BUDGET_USD - 1.0:
        raise SystemExit(f"ledger ${spent:.2f} is within $1 of the ${C.BUDGET_USD:.0f} budget: stop and ask the user")
    if spent >= C.WARN_AT_USD:
        print(f"[cost] WARNING: ${spent:.2f} already spent, over the ${C.WARN_AT_USD:.0f} warning line")
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    out = None
    try:
        out = stage1.remote(run_id, smoke, not no_baseline)
    finally:
        wall = time.time() - t0     # wall clock incl. container start: an upper bound of what is billed. Modal's dashboard is the source of truth.
        cum = _ledger_add(run_id, wall)
        print(f"[cost] this call: {wall:.0f}s ~ ${wall * C.GPU_USD_PER_SECOND:.2f}; cumulative estimate ${cum:.2f}")
    if smoke:
        d = RESULTS / "smoke"
        d.mkdir(exist_ok=True)
        (d / f"raw_{run_id}.csv").write_text(out["raw_csv"])
        (d / f"meta_{run_id}.json").write_text(json.dumps(out["meta"], indent=2))
        print(f"[smoke] wrote {d}/raw_{run_id}.csv (not merged into raw.csv)")
        return
    (RESULTS / f"raw_{run_id}.csv").write_text(out["raw_csv"])
    (RESULTS / f"meta_{run_id}.json").write_text(json.dumps(out["meta"], indent=2))
    n = rebuild_raw(RESULTS)
    print(f"[done] results/raw_{run_id}.csv written; results/raw.csv rebuilt ({n} rows)")
    print(f"[images] modal volume get {VOL_NAME} runs/{run_id} results/runs/{run_id}")


@app.local_entrypoint()
def pairwise(run_id: str = "s1", confirm: bool = False):
    """CPU-only; the cost estimate below uses the GPU price as a deliberately pessimistic upper bound."""
    from bench import config as C
    from bench.schema import rebuild_raw
    spent = _ledger_total()
    print(f"[cost] ledger so far: ${spent:.2f}")
    if not confirm:
        raise SystemExit("refusing to start without --confirm")
    t0 = time.time()
    text = None
    try:
        text = pairwise_cpu.remote(run_id)
    finally:
        wall = time.time() - t0
        cum = _ledger_add(f"{run_id}-pairwise", wall)
        print(f"[cost] this call: {wall:.0f}s <= ${wall * C.GPU_USD_PER_SECOND:.2f} (CPU, upper bound); cumulative estimate ${cum:.2f}")
    (RESULTS / f"raw_{run_id}_pairwise.csv").write_text(text)
    print(f"[done] results/raw_{run_id}_pairwise.csv written; results/raw.csv rebuilt ({rebuild_raw(RESULTS)} rows)")


# ---------------------------------------------------------------- stage 2 entrypoints (each is a PAID call: --confirm required) ----
def _paid_call(label: str, fn, confirm: bool, est_note: str):
    from bench import config as C
    spent = _ledger_total()
    print(f"[cost] ledger so far: ${spent:.2f} (budget ${C.BUDGET_USD:.0f}, warn at ${C.WARN_AT_USD:.0f}). Expected for this call: {est_note}")
    if not confirm:
        raise SystemExit("refusing to start a paid run without --confirm")
    if spent >= C.BUDGET_USD - 1.0:
        raise SystemExit(f"ledger ${spent:.2f} is within $1 of the ${C.BUDGET_USD:.0f} budget: stop and ask the user")
    if spent >= C.WARN_AT_USD:
        print(f"[cost] WARNING: ${spent:.2f} already spent, over the ${C.WARN_AT_USD:.0f} warning line")
    t0, out, ok = time.time(), None, False
    try:
        out = fn()
        ok = True
    finally:
        wall = time.time() - t0
        # On failure the client wall clock is NOT billed time: if the machine slept / lost network the clock kept running while no container
        # existed (this inflated the ledger by ~$12 once). Flag it; real container time is in runs/<id>/sessions.jsonl and the Modal dashboard.
        cum = _ledger_add(label, wall, "" if ok else "CALL FAILED: client wall clock, upper bound, may include client offline time")
        print(f"[cost] this call: {wall:.0f}s ~ ${wall * C.GPU_USD_PER_SECOND:.2f}; cumulative estimate ${cum:.2f}")
    return out


@app.local_entrypoint()
def prep(confirm: bool = False):
    out = _paid_call("s2-prep", lambda: prep_data.remote(), confirm, "~10-20 min A100 (download dominated), ~$0.4-0.7")
    print("[done]", out)


@app.local_entrypoint()
def train(name: str = "portrait", steps: int = 2000, micro_bs: int = 8, accum: int = 2, grad_ckpt: bool = False, confirm: bool = False):
    """name = portrait | neutral. `--steps 30` is the throughput/memory smoke test (use --name smoke_portrait? no: use name=portrait only for real runs)."""
    mix = "portrait" if "portrait" in name else "neutral"
    out = _paid_call(f"s2-train-{name}-{steps}", lambda: train_lora.remote(name, mix, steps, micro_bs, accum, grad_ckpt), confirm,
                     "depends on measured s/step; see the smoke run")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"train_log_{name}.csv").write_text(out["train_log"])
    print(f"[done] {out['final']} in {out['seconds']:.0f}s; per-step log -> results/train_log_{name}.csv")


@app.local_entrypoint()
def eval2(run_id: str = "s2", confirm: bool = False):
    from bench.schema import rebuild_raw
    out = _paid_call(f"{run_id}-eval", lambda: stage2_eval.remote(run_id), confirm, "~17 configs, ~15-20 min A100, ~$0.6-0.8")
    (RESULTS / f"raw_{run_id}.csv").write_text(out["raw_csv"])
    (RESULTS / f"meta_{run_id}.json").write_text(json.dumps(out["meta"], indent=2))
    print(f"[done] results/raw_{run_id}.csv; raw.csv rebuilt ({rebuild_raw(RESULTS)} rows)")


@app.local_entrypoint()
def prepcheck(confirm: bool = False):
    out = _paid_call("s2-prepcheck", lambda: prep_check.remote(), confirm, "CPU only, ~2-5 min, pennies (ledger uses the GPU rate as an upper bound)")
    print(json.dumps(out, indent=2))


@app.local_entrypoint()
def loadcheck(lora_dir: str = "/vol/ckpt/smoke_portrait/final", confirm: bool = False):
    out = _paid_call("s2-loadcheck", lambda: lora_loadcheck.remote(lora_dir), confirm, "~3-5 min A100, ~$0.1-0.2")
    d = RESULTS / "loadcheck"
    d.mkdir(exist_ok=True)
    (d / "sheet_rows_base_ours_official.png").write_bytes(out.pop("sheet_png"))
    (d / "report.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
