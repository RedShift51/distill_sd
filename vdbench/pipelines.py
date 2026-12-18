"""Pipeline adapters (GPU). One `Runner` object per family; `generate(cfg, prompt) -> uint8 [T,H,W,3]`.
NOT exercised on the Mac: these are verified only by the smoke run. Offline-mode at runtime: weights are baked into the Modal image."""

import numpy as np

from . import config as C


def _to_uint8(video) -> np.ndarray:
    v = np.asarray(video)
    if v.dtype != np.uint8:
        v = (np.clip(v, 0, 1) * 255).round().astype(np.uint8)
    return v


class WanBase:
    """Teacher and the undistilled few-step control: diffusers WanPipeline, UniPC (flow_shift 5), CFG with the standard Wan negative prompt."""

    def __init__(self, path):
        import torch
        from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline

        vae = AutoencoderKLWan.from_pretrained(path, subfolder="vae", torch_dtype=torch.float32)
        self.pipe = WanPipeline.from_pretrained(path, vae=vae, torch_dtype=torch.bfloat16).to("cuda")
        self.pipe.scheduler = UniPCMultistepScheduler.from_config(self.pipe.scheduler.config, flow_shift=C.FLOW_SHIFT)
        self.torch = torch

    def generate(self, cfg, prompt):
        g = self.torch.Generator("cuda").manual_seed(prompt["seed"])
        out = self.pipe(
            prompt=prompt["prompt"],
            negative_prompt=C.NEGATIVE_PROMPT,
            height=C.HEIGHT,
            width=C.WIDTH,
            num_frames=C.NUM_FRAMES,
            num_inference_steps=cfg.steps,
            guidance_scale=cfg.guidance,
            generator=g,
            output_type="np",
        )
        return _to_uint8(out.frames[0])


class AnyFlow:
    """NVIDIA AnyFlow (flow-map distillation, any step count) through diffusers' own `AnyFlowPipeline` (added in diffusers 0.39.0).
    The weights repo already declares AnyFlowPipeline / AnyFlowTransformer3DModel / FlowMapEulerDiscreteScheduler,
    so NVLabs' separate code is NOT used (its pipeline calls the transformer with an `is_causal` argument that
    diffusers' class does not take: the second smoke run failed on that).
    The released checkpoints have guidance folded in: guidance_scale 1.0 means no CFG.
    Sampling is plain Euler in mean-velocity form, no re-noising."""

    def __init__(self, path):
        import torch
        from diffusers import AnyFlowPipeline

        self.pipe = AnyFlowPipeline.from_pretrained(path, torch_dtype=torch.bfloat16).to("cuda")
        self.torch = torch

    def generate(self, cfg, prompt):
        g = self.torch.Generator("cuda").manual_seed(prompt["seed"])
        out = self.pipe(
            prompt=prompt["prompt"],
            height=C.HEIGHT,
            width=C.WIDTH,
            num_frames=C.NUM_FRAMES,
            num_inference_steps=cfg.steps,
            guidance_scale=cfg.guidance,
            generator=g,
        )
        return _to_uint8(out.frames[0])


def fastwan_sigmas(steps=C.FASTWAN_DMD_STEPS) -> list:
    """Noise levels (0..1) of the DMD student's steps: sigma = t / 1000.
    Verified against FastVideo's sampler (fastvideo/pipelines/basic/wan/stages/dmd.py): the model is called with timestep t, and the
    sigma used for x0 = x - sigma*v and for re-noising is looked up in the scheduler table whose `timesteps = sigmas * 1000`
    (scheduling_flow_match_euler_discrete.py), so for any flow shift the lookup of t gives sigma = t/1000."""
    return [t / 1000 for t in steps]


def dmd_sample(velocity_fn, noise_fn, sigmas):
    """Few-step DMD sampler. velocity_fn(x, sigma) -> flow velocity v (x_t = (1-s)*x0 + s*eps, v = eps - x0);
    noise_fn() -> fresh Gaussian noise. Each step predicts x0 = x - sigma*v, then re-noises to the next level with FRESH noise.
    Returns the last x0. Pure function so the arithmetic is unit-tested without a GPU."""
    x = noise_fn()
    for i, s in enumerate(sigmas):
        x0 = x - s * velocity_fn(x, s)
        x = x0 if i + 1 == len(sigmas) else (1 - sigmas[i + 1]) * x0 + sigmas[i + 1] * noise_fn()
    return x0


class FastWan:
    """FastVideo DMD student (3 steps). Its own pipeline class (WanDMDPipeline) is not in diffusers, so the loop is re-implemented here:
    x0 = x_t - sigma * v (flow prediction), then re-noise to the next level with FRESH noise.
    The arithmetic and the timestep convention were checked against FastVideo's DmdDenoisingStage; whether the output
    equals FastVideo's own pipeline bit for bit has not been tested."""

    def __init__(self, path):
        import torch
        from diffusers import AutoencoderKLWan, WanPipeline

        vae = AutoencoderKLWan.from_pretrained(path, subfolder="vae", torch_dtype=torch.float32)
        self.pipe = WanPipeline.from_pretrained(path, vae=vae, torch_dtype=torch.bfloat16).to("cuda")
        self.torch = torch

    def generate(self, cfg, prompt):
        torch, p = self.torch, self.pipe
        g = torch.Generator("cuda").manual_seed(prompt["seed"])
        with torch.no_grad():
            emb, _ = p.encode_prompt(prompt=prompt["prompt"], do_classifier_free_guidance=False, device="cuda")
            tr = p.transformer
            shape = (1, tr.config.in_channels, (C.NUM_FRAMES - 1) // 4 + 1, C.HEIGHT // 8, C.WIDTH // 8)

            def noise():
                return torch.randn(shape, generator=g, device="cuda", dtype=torch.float32)

            def velocity(x, s):
                t = torch.tensor([s * 1000], device="cuda")
                return tr(hidden_states=x.to(tr.dtype), timestep=t, encoder_hidden_states=emb.to(tr.dtype), return_dict=False)[0].float()

            x0 = dmd_sample(velocity, noise, fastwan_sigmas())
            mean = torch.tensor(p.vae.config.latents_mean, device="cuda").view(1, -1, 1, 1, 1)
            std = 1.0 / torch.tensor(p.vae.config.latents_std, device="cuda").view(1, -1, 1, 1, 1)
            video = p.vae.decode(x0 / std + mean, return_dict=False)[0]
            video = p.video_processor.postprocess_video(video, output_type="np")[0]
        return _to_uint8(video)


class Router:
    """Loads each family lazily and keeps only one on the GPU at a time (1.3B fits together, but the text encoder is 5 GB per copy)."""

    def __init__(self, paths: dict):
        self.paths, self.cur, self.cur_family = paths, None, None

    def generate(self, cfg, prompt):
        if cfg.family != self.cur_family:
            import gc

            import torch

            self.cur = None
            gc.collect()
            torch.cuda.empty_cache()
            self.cur = {"wan_base": WanBase, "anyflow": AnyFlow, "fastwan": FastWan}[cfg.family](self.paths[cfg.family])
            self.cur_family = cfg.family
        return self.cur.generate(cfg, prompt)
