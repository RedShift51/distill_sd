"""Modal entrypoint, video stage 1. Nothing paid happens unless --confirm is passed; every launch first checks the cost ledger.

  modal run modal_app.py::smoke --confirm                  # 2 prompts x 5 configs (~$1): checks the chain, calibrates real s/video
  modal run modal_app.py::run --run-id s1 --confirm        # full stage 1 (resumable: re-run the same command after any failure)
  modal run modal_app.py::latency_run --run-id lat1 --confirm  # latency of every config in ONE container (one host)

Image: Python 3.11, every package pinned in requirements.lock; weights are downloaded at image-build time (CPU)
at pinned revisions; the runtime is HF-offline.
The ledger lives on the volume (/vol/cost_ledger.csv); seconds are measured inside the container. Prices are ASSUMED (vdbench/config.py).
"""

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
VOL_NAME = "distill-video-vol"
GPU = "H100"


def _download(pins: dict):
    """Build-time step: fetch every weight at its pinned revision. Pins are passed in (not imported), so this layer
    does not depend on the vdbench source and is NOT rebuilt when the code changes."""
    import os

    import lpips
    from huggingface_hub import snapshot_download
    from insightface.utils.storage import ensure_available
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    for repo, rev in pins["models"]:
        snapshot_download(repo, revision=rev, ignore_patterns=["assets/*", "examples/*", "*.mp4"])
    snapshot_download(pins["clip"][0], revision=pins["clip"][1], allow_patterns=["*.json", "*.txt", "model.safetensors"])
    lpips.LPIPS(net=pins["lpips_net"], verbose=False)
    raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2)
    ensure_available("models", pins["face_model"], root=os.environ["INSIGHTFACE_ROOT"])
    print("models ready")


import pins  # noqa: E402  (baked into the image first; vdbench is NOT importable while the weights are downloaded)

PINS = {
    "models": [(pins.WAN_REPO, pins.WAN_REV), (pins.ANYFLOW_REPO, pins.ANYFLOW_REV), (pins.FASTWAN_REPO, pins.FASTWAN_REV)],
    "clip": (pins.CLIP_REPO, pins.CLIP_REVISION),
    "lpips_net": pins.LPIPS_NET,
    "face_model": pins.FACE_MODEL_NAME,
}

base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential", "libgl1", "libglib2.0-0", "git", "ffmpeg")
    .run_commands("python -m pip install setuptools==75.1.0 wheel==0.44.0 cython==3.3.2 numpy==1.26.4")
    .pip_install_from_requirements(str(HERE / "requirements.lock"), extra_options="--no-build-isolation")
    .env({"HF_HOME": "/models/hf", "TORCH_HOME": "/models/torch", "INSIGHTFACE_ROOT": "/models/insightface"})
    .add_local_python_source("pins", copy=True)
    .run_function(_download, kwargs={"pins": PINS})
)
# code and prompts are mounted last (not baked), so editing them never re-downloads the weights
image = (
    base_image.env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    .add_local_python_source("vdbench")
    .add_local_file(str(HERE / "prompts.json"), "/root/prompts.json")
)
app = modal.App("distill-video-bench", image=image)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
LEDGER = "/vol/cost_ledger.csv"  # inside the container
LOCAL_LEDGER = "results/cost_ledger.csv"  # synced copy on the Mac


def _paths() -> dict:
    from huggingface_hub import snapshot_download

    from vdbench import config as C

    return {
        "wan_base": snapshot_download(C.WAN_REPO, revision=C.WAN_REV),
        "anyflow": snapshot_download(C.ANYFLOW_REPO, revision=C.ANYFLOW_REV),
        "fastwan": snapshot_download(C.FASTWAN_REPO, revision=C.FASTWAN_REV),
    }


def _fps() -> int:
    from vdbench import config as C

    return C.FPS


def _save_video(path, frames):
    import imageio

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(str(path), list(frames), fps=_fps(), codec="libx264", quality=8)


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=6 * 3600, volumes={"/vol": vol}, retries=0)
def stage1(run_id: str, smoke: bool = False, with_baseline: bool = True, max_new: int = 0) -> dict:
    from vdbench import config as C
    from vdbench import cost, runner
    from vdbench.evaluate import Models, evaluate_video
    from vdbench.io_utils import setup_logging
    from vdbench.pipelines import Router

    t0 = time.time()
    run_dir = f"/vol/runs/{run_id}"
    log = setup_logging(f"{run_dir}/run.log")
    prompts = _load_prompts()
    configs = C.smoke_configs() if smoke else C.stage1_configs(with_baseline)
    if smoke:
        prompts = [p for p in prompts if p["id"] in C.SMOKE_PROMPTS]
    log.info("stage1 run_id=%s smoke=%s prompts=%d configs=%s", run_id, smoke, len(prompts), [c.name for c in configs])
    models, router = Models(), Router(_paths())
    try:
        res = runner.run_stage1(
            run_id,
            run_dir,
            prompts,
            configs,
            router.generate,
            lambda c, p, f, r: evaluate_video(models, c, p, f, r),
            _save_video,
            log,
            commit=vol.commit,
            max_new=max_new or None,
        )
    finally:
        secs = time.time() - t0
        total = cost.add(LEDGER, f"stage1:{run_id}", secs, note="container wall clock")
        vol.commit()
    log.info("%s; %.0fs; ledger total ~$%.2f (assumed price)", res, secs, total)
    return {"csv": runner.rows_to_csv(runner.collect_rows(run_dir)), "seconds": secs, "ledger_total": total, **res}


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=4 * 3600, volumes={"/vol": vol}, retries=0)
def latency(run_id: str, with_baseline: bool = True, smoke: bool = False) -> dict:
    import torch

    from vdbench import config as C
    from vdbench import cost, runner
    from vdbench.io_utils import setup_logging
    from vdbench.latency import measure
    from vdbench.pipelines import Router

    t0 = time.time()
    log = setup_logging(f"/vol/runs/{run_id}/run.log")
    prompt = next(p for p in _load_prompts() if p["id"] == C.LATENCY_PROMPT_ID)
    configs = [c for c in (C.smoke_configs() if smoke else C.stage1_configs(with_baseline)) if not c.name.endswith("_rerun")]
    router, rows = Router(_paths()), []
    log.info("host gpu: %s", torch.cuda.get_device_name(0))
    try:
        for c in configs:
            router.generate(c, prompt)  # loads the family before timing starts
            for r in measure(router.generate, c, prompt, log):
                rows.append(
                    {
                        "run_id": run_id,
                        "record_type": "latency",
                        "model": c.family,
                        "config": c.name,
                        "family": c.family,
                        "steps": c.steps,
                        "guidance": c.guidance,
                        "native": int(c.native),
                        "prompt_id": prompt["id"],
                        "group": prompt["group"],
                        "seed": prompt["seed"],
                        "gpu": torch.cuda.get_device_name(0),
                        **r,
                    }
                )
    finally:
        secs = time.time() - t0
        total = cost.add(LEDGER, f"latency:{run_id}", secs, note="container wall clock")
        vol.commit()
    return {"csv": runner.rows_to_csv(rows), "seconds": secs, "ledger_total": total}


@app.function(gpu=GPU, cpu=8, memory=32768, timeout=2 * 3600, volumes={"/vol": vol}, retries=0)
def motion(run_id: str, smoke: bool = False) -> dict:
    """Flow-norm statistics (mean, q50/q90/q99) of every saved video of a run, one row per (config, prompt). Resumable: shards in runs/<id>/motion/.
    Reads the mp4 files, the teacher's too, so every config goes through the same codec."""
    import imageio.v2 as imageio
    import numpy as np

    from vdbench import config as C
    from vdbench import cost, runner
    from vdbench.io_utils import setup_logging
    from vdbench.motion import load_raft, motion_row

    t0 = time.time()
    run_dir = Path(f"/vol/runs/{run_id}")
    log = setup_logging(str(run_dir / "motion.log"))
    prompts = {p["id"]: p for p in _load_prompts()}
    configs = {c.name: c for c in (C.stage1_configs(True) if not smoke else C.smoke_configs())}
    flow_fn, rows, n_new = load_raft(), [], 0
    try:
        for cfg_dir in sorted((run_dir / "videos").iterdir()):
            cfg = configs.get(cfg_dir.name)
            if cfg is None:
                continue
            for mp4 in sorted(cfg_dir.glob("*.mp4")):
                shard = run_dir / "motion" / cfg.name / f"{mp4.stem}.json"
                if shard.exists():
                    rows.append(json.loads(shard.read_text()))
                    continue
                frames = np.stack(list(imageio.get_reader(str(mp4))))
                row = motion_row(run_id, cfg, prompts[mp4.stem], frames, flow_fn)
                shard.parent.mkdir(parents=True, exist_ok=True)
                shard.write_text(json.dumps(row))
                rows.append(row)
                n_new += 1
                log.info("motion %s/%s: mean %.2f px q99 %.2f", cfg.name, mp4.stem, row["flow_mean"], row["flow_q99"])
                if n_new % 25 == 0:
                    vol.commit()
    finally:
        secs = time.time() - t0
        total = cost.add(LEDGER, f"motion:{run_id}", secs, note="container wall clock")
        vol.commit()
    return {"csv": runner.rows_to_csv(rows), "seconds": secs, "ledger_total": total, "new": n_new}


def _limits() -> tuple:
    from vdbench import config as C

    return C.BUDGET_USD, C.WARN_AT_USD


def _load_prompts() -> list:
    with open("/root/prompts.json") as f:
        return json.load(f)


def _sync_ledger() -> float:
    """The ledger on the volume is the single source of truth: container seconds survive a lost or crashed client.
    Copies it to results/cost_ledger.csv and returns the cumulative estimate (0.0 if nothing was spent yet)."""
    from vdbench import cost

    try:
        data = b"".join(vol.read_file("cost_ledger.csv"))
    except Exception as e:  # noqa: BLE001 - a missing ledger just means nothing was spent; anything else is shown
        print(f"[ledger] not synced: {e!r}")
        return cost.read_total(LOCAL_LEDGER)
    Path(LOCAL_LEDGER).parent.mkdir(exist_ok=True)
    Path(LOCAL_LEDGER).write_bytes(data)
    return cost.read_total(LOCAL_LEDGER)


def _guard(confirm: bool, planned_usd: float):
    from vdbench import cost

    if not confirm:
        raise SystemExit("dry run: nothing launched. Add --confirm to spend money.")
    _sync_ledger()
    try:
        verdict = cost.check(LOCAL_LEDGER, planned_usd)
    except RuntimeError as e:
        raise SystemExit(str(e)) from None
    if verdict == "warn":
        print(f"!! WARNING: planned spend crosses the ${_limits()[1]:.0f} warning line")


def _launch(run_id: str, planned_usd: float, confirm: bool, call, suffix: str = ""):
    """Guard -> remote call -> always sync the ledger (money is spent even when the run fails) -> write raw_<run>.csv."""
    from vdbench import runner

    _guard(confirm, planned_usd)
    try:
        out = call()
    finally:
        print(f"[ledger] cumulative ~${_sync_ledger():.2f} (assumed price)")
    Path("results").mkdir(exist_ok=True)
    (Path("results") / f"raw_{run_id}{suffix}.csv").write_text(out["csv"])
    print(f"[done] results/raw_{run_id}{suffix}.csv; raw.csv rebuilt ({runner.rebuild_raw('results')} rows)")


@app.local_entrypoint()
def smoke(confirm: bool = False, run_id: str = "smoke1"):
    _launch(run_id, 2.0, confirm, lambda: stage1.remote(run_id, smoke=True, with_baseline=False))
    print(f"videos: modal volume get {VOL_NAME} runs/{run_id}/videos results/runs/{run_id}/videos")


@app.local_entrypoint()
def run(confirm: bool = False, run_id: str = "s1", planned_usd: float = 10.0, baseline: bool = True):
    _launch(run_id, planned_usd, confirm, lambda: stage1.remote(run_id, with_baseline=baseline))


@app.local_entrypoint()
def run_bg(confirm: bool = False, run_id: str = "s1", planned_usd: float = 10.0, baseline: bool = True):
    """Launch stage 1 with .spawn(): the function lives on Modal and does NOT depend on this client (a plain .remote() call is cancelled when the
    client dies, even with --detach: that is how the first s1 attempt was lost when the laptop went offline). Use with `modal run --detach`.
    Afterwards: `modal run modal_app.py::collect --run-id s1` (free) downloads the shards and the ledger."""
    _guard(confirm, planned_usd)
    call = stage1.spawn(run_id, with_baseline=baseline)
    print(f"spawned stage1 {run_id}: function call {call.object_id}. Safe to disconnect.")


@app.local_entrypoint()
def motion_run(confirm: bool = False, run_id: str = "s1", planned_usd: float = 2.0, smoke: bool = False):
    """Flow-norm statistics of a finished run's saved videos -> results/raw_<run>_motion.csv (~400 videos, a few minutes of GPU)."""
    _launch(run_id, planned_usd, confirm, lambda: motion.remote(run_id, smoke=smoke), suffix="_motion")


@app.local_entrypoint()
def latency_run(confirm: bool = False, run_id: str = "lat1", planned_usd: float = 3.0, baseline: bool = True):
    _launch(run_id, planned_usd, confirm, lambda: latency.remote(run_id, with_baseline=baseline))


@app.local_entrypoint()
def collect(run_id: str = "s1"):
    """Free. For a run launched with --detach (no client was alive to receive the result): download the shards from the volume and write
    results/raw_<run>.csv. Also takes the motion shards if they exist."""
    import subprocess
    import tempfile

    from vdbench import runner

    with tempfile.TemporaryDirectory() as tmp:
        for sub in ("shards", "motion"):
            subprocess.run(["modal", "volume", "get", VOL_NAME, f"runs/{run_id}/{sub}", f"{tmp}/{sub}", "--force"], check=False)
        Path("results").mkdir(exist_ok=True)
        for sub, suffix in (("shards", ""), ("motion", "_motion")):
            files = sorted(Path(tmp, sub).rglob("*.json"))
            if files:
                loaded = [json.loads(f.read_text()) for f in files]
                rows = [r for x in loaded for r in (x if isinstance(x, list) else [x])]
                (Path("results") / f"raw_{run_id}{suffix}.csv").write_text(runner.rows_to_csv(rows))
                print(f"results/raw_{run_id}{suffix}.csv: {len(rows)} rows")
    print(f"raw.csv rebuilt ({runner.rebuild_raw('results')} rows); ledger ~${_sync_ledger():.2f}")


@app.local_entrypoint()
def ledger():
    """Free: print the cumulative estimated spend from the volume ledger."""
    print(f"cumulative ~${_sync_ledger():.2f} (assumed price) of ${_limits()[0]:.0f}; see results/cost_ledger.csv")
