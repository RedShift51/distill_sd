"""LCM-LoRA distillation of SD 1.5 on cached latents. Resumable (checkpoint every `ckpt_every` steps), deterministic given (seed, step).

Precision: frozen base weights bf16, LoRA parameters + optimizer fp32, forward under bf16 autocast, TF32 for the remaining fp32 matmuls.
Data: <data_dir>/<source>/{latent_params.npy [N,8,64,64] fp16, input_ids.npy [N,77] int32}; a mix is a json list of [source, index].
"""
import csv
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import config as C
from .io_utils import atomic_write_text
from .lcm_math import DDIMSolver, lcm_lora_loss

# diffusers' default LCM-LoRA target modules (examples/consistency_distillation, v0.31.0)
TARGET_MODULES = ["to_q", "to_k", "to_v", "to_out.0", "proj_in", "proj_out", "ff.net.0.proj", "ff.net.2", "conv1", "conv2", "conv_shortcut",
                  "downsamplers.0.conv", "upsamplers.0.conv", "time_emb_proj"]


@dataclass
class TrainConfig:
    name: str
    mix_path: str
    data_dir: str
    out_dir: str
    max_steps: int = 2000
    micro_bs: int = 8
    accum: int = 2
    lr: float = 1e-4
    weight_decay: float = 1e-2
    max_grad_norm: float = 1.0
    rank: int = 64
    alpha: int = 64
    w_min: float = 5.0
    w_max: float = 15.0
    num_ddim: int = 50
    timestep_scaling: float = 10.0
    loss_type: str = "l2"
    seed: int = 0
    ckpt_every: int = 250
    keep_ckpts: int = 2
    log_every: int = 10
    amp: str = "bf16"                      # bf16 | none (none = everything fp32; used by the CPU unit test)
    grad_checkpointing: bool = False
    extra: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------------------------ data ---------
def sample_position(i: int, n: int, seed: int, _cache={}) -> int:
    """i-th sample of an infinite stream of per-epoch random permutations of range(n): pure function of (i, n, seed), so resume is exact."""
    epoch, off = divmod(i, n)
    key = (epoch, n, seed)
    if key not in _cache:
        _cache.clear()
        _cache[key] = np.random.default_rng(seed * 1_000_003 + epoch).permutation(n)
    return int(_cache[key][off])


class CachedData:
    def __init__(self, data_dir, mix_path):
        self.mix = json.load(open(mix_path))
        self.arrays = {}
        for src in sorted({s for s, _ in self.mix}):
            d = Path(data_dir, src)
            self.arrays[src] = (np.load(d / "latent_params.npy", mmap_mode="r"), np.load(d / "input_ids.npy", mmap_mode="r"))

    def __len__(self):
        return len(self.mix)

    def get(self, positions, device):
        lp, ids = [], []
        for p in positions:
            src, idx = self.mix[p]
            lp.append(np.asarray(self.arrays[src][0][idx]))
            ids.append(np.asarray(self.arrays[src][1][idx]))
        return (torch.from_numpy(np.stack(lp)).to(device).float(), torch.from_numpy(np.stack(ids)).to(device).long())


def sample_latents(params: torch.Tensor, scaling: float, generator) -> torch.Tensor:
    """Same as vae.encode(x).latent_dist.sample() * scaling_factor, from cached [mean, logvar] channels."""
    mean, logvar = params.chunk(2, dim=1)
    std = torch.exp(0.5 * torch.clamp(logvar, -30.0, 20.0))
    return (mean + std * torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)) * scaling


# ------------------------------------------------------------------------------------------------ checkpoints --
def save_ckpt(cfg: TrainConfig, unet, opt, step: int, log):
    from diffusers import StableDiffusionPipeline
    from peft.utils import get_peft_model_state_dict
    out = Path(cfg.out_dir)
    tmp = out / f"tmp_step_{step}"
    final = out / f"step_{step}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    sd = get_peft_model_state_dict(unet)
    # A peft-wrapped model prefixes every key with "base_model.model."; diffusers' loader expects the bare UNet module path
    # (it then adds/strips its own "unet." prefix). Without this the pipeline refuses to load the file (found by the Modal load check).
    pipe_sd = {k.removeprefix("base_model.model."): v.detach().cpu() for k, v in sd.items()}
    StableDiffusionPipeline.save_lora_weights(str(tmp), unet_lora_layers=pipe_sd)
    torch.save({"peft_state": {k: v.cpu() for k, v in sd.items()}, "opt": opt.state_dict(), "step": step, "cfg": asdict(cfg)}, tmp / "trainer_state.pt")
    (tmp / "COMPLETE").write_text(str(step))
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)
    done = sorted((p for p in out.glob("step_*") if (p / "COMPLETE").exists()), key=lambda p: int(p.name.split("_")[1]))
    for p in done[:-cfg.keep_ckpts]:
        shutil.rmtree(p)
    log.info("checkpoint saved: %s", final)


def latest_ckpt(out_dir):
    done = sorted((p for p in Path(out_dir).glob("step_*") if (p / "COMPLETE").exists()), key=lambda p: int(p.name.split("_")[1]))
    return done[-1] if done else None


# ------------------------------------------------------------------------------------------------ model ---------
def build_models(cfg: TrainConfig, device, unet=None, text_encoder=None, alphas_cumprod=None, tiny: bool = False):
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model
    from transformers import CLIPTextModel
    bf = torch.bfloat16 if cfg.amp == "bf16" else torch.float32
    if unet is None:
        unet = UNet2DConditionModel.from_pretrained(C.SD_REPO, subfolder="unet", revision=C.SD_REVISION, torch_dtype=bf)
        text_encoder = CLIPTextModel.from_pretrained(C.SD_REPO, subfolder="text_encoder", revision=C.SD_REVISION, torch_dtype=bf)
        sched = DDPMScheduler.from_pretrained(C.SD_REPO, subfolder="scheduler", revision=C.SD_REVISION)
        alphas_cumprod = sched.alphas_cumprod.numpy()
    unet.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet = get_peft_model(unet, LoraConfig(r=cfg.rank, lora_alpha=cfg.alpha, lora_dropout=0.0, target_modules=TARGET_MODULES))
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.float()              # LoRA weights (and so their grads / optimizer state) in fp32
    if cfg.grad_checkpointing:
        unet.enable_gradient_checkpointing()
    return unet.to(device), text_encoder.to(device), alphas_cumprod


def train(cfg: TrainConfig, log, commit=lambda: None, models=None, data=None):
    """Returns the path of the final LoRA directory. `models`/`data` can be injected (unit tests use a tiny UNet)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out / "train_config.json", json.dumps(asdict(cfg), indent=2))
    if cfg.alpha != cfg.rank:        # diffusers rebuilds the LoRA config from the file with alpha == rank; anything else would be silently mis-scaled
        raise ValueError(f"lora alpha ({cfg.alpha}) must equal rank ({cfg.rank}) for the saved file to load with the right scale")
    unet, text_encoder, alphas_cumprod = build_models(cfg, device, *(models or (None, None, None)))
    params = [p for p in unet.parameters() if p.requires_grad]
    log.info("trainable params: %.2fM (rank %d)", sum(p.numel() for p in params) / 1e6, cfg.rank)
    opt = torch.optim.AdamW(params, lr=cfg.lr, betas=(0.9, 0.999), weight_decay=cfg.weight_decay, eps=1e-8)
    data = data or CachedData(cfg.data_dir, cfg.mix_path)
    solver = DDIMSolver(alphas_cumprod, 1000, cfg.num_ddim).to(device)
    ac = torch.from_numpy(alphas_cumprod).to(device).float()
    alphas, sigmas = ac.sqrt(), (1 - ac).sqrt()
    amp = torch.bfloat16 if cfg.amp == "bf16" else torch.float32
    start = 0
    ck = latest_ckpt(out)
    if ck is not None:
        from peft.utils import set_peft_model_state_dict
        st = torch.load(ck / "trainer_state.pt", map_location="cpu", weights_only=False)
        set_peft_model_state_dict(unet, st["peft_state"])
        for p in params:
            p.data = p.data.float()
        opt.load_state_dict(st["opt"])
        start = int(st["step"])
        log.info("RESUMED from %s at step %d", ck, start)
    with torch.no_grad():                         # empty-prompt embedding, tokens for "" are cached as row 0 of the tokenizer output
        uncond_ids = torch.tensor([cfg.extra["uncond_ids"]], device=device).long()
        uncond = text_encoder(uncond_ids)[0]
    n = len(data)
    log_path = out / "train_log.csv"
    new = not log_path.exists()
    logf = open(log_path, "a", newline="")
    w = csv.writer(logf, lineterminator="\n")
    if new:
        w.writerow(["step", "loss", "grad_norm", "lr", "sec_per_step", "peak_mem_gb"])
    unet.train()
    t_last = time.time()
    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
    for step in range(start, cfg.max_steps):
        gen = torch.Generator(device=device).manual_seed(cfg.seed * 100_003 + step)          # per-step RNG: exact resume
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for a in range(cfg.accum):
            base = (step * cfg.accum + a) * cfg.micro_bs
            pos = [sample_position(base + j, n, cfg.seed) for j in range(cfg.micro_bs)]
            lat_params, ids = data.get(pos, device)
            with torch.no_grad():
                latents = sample_latents(lat_params, cfg.extra.get("scaling", 0.18215), gen)
                emb = text_encoder(ids)[0]
            loss = lcm_lora_loss(unet, latents, emb, uncond.expand(emb.shape[0], -1, -1), solver, alphas, sigmas, w_min=cfg.w_min, w_max=cfg.w_max,
                                 num_ddim=cfg.num_ddim, timestep_scaling=cfg.timestep_scaling, loss_type=cfg.loss_type, generator=gen, amp_dtype=amp)
            (loss / cfg.accum).backward()
            tot += float(loss.detach()) / cfg.accum
        if not np.isfinite(tot):
            raise FloatingPointError(f"non-finite loss at step {step}: {tot}")
        gn = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
        opt.step()
        s = step + 1
        if s % cfg.log_every == 0 or s == 1:
            now = time.time()
            sps = (now - t_last) / (cfg.log_every if s != 1 else 1)
            t_last = now
            mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            w.writerow([s, tot, gn, cfg.lr, sps, mem])
            logf.flush()
            log.info("step %d/%d loss %.5f grad_norm %.3f %.2fs/step peak_mem %.1fGB", s, cfg.max_steps, tot, gn, sps, mem)
        if s % cfg.ckpt_every == 0 and s < cfg.max_steps:
            save_ckpt(cfg, unet, opt, s, log)
            commit()
    save_ckpt(cfg, unet, opt, cfg.max_steps, log)
    final = out / "final"
    if final.exists():
        shutil.rmtree(final)
    shutil.copytree(out / f"step_{cfg.max_steps}", final)
    commit()
    logf.close()
    return str(final)
