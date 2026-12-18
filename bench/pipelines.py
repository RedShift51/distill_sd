"""Pipeline construction and single-image generation. torch/diffusers are imported lazily (module imports fine without them)."""
from . import config as C


def load_teacher(device: str = "cuda"):
    """SD1.5, fp16, DPM-Solver++ (2nd order multistep, no Karras sigmas), safety checker off. Also used for the non-distilled DPM baselines."""
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained(
        C.SD_REPO, revision=C.SD_REVISION, torch_dtype=torch.float16,
        safety_checker=None, requires_safety_checker=False, use_safetensors=True)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", solver_order=2, use_karras_sigmas=False)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def load_lcm_student(lora_repo_or_dir: str = C.LCM_LORA_REPO, lora_revision: str = C.LCM_LORA_REVISION, device: str = "cuda"):
    """SD1.5 + LCM-LoRA fused into the UNet (fused = no LoRA overhead at inference) + LCMScheduler.

    A separate pipeline from the teacher on purpose: fusing mutates the UNet weights in place.
    """
    import torch
    from diffusers import LCMScheduler, StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained(
        C.SD_REPO, revision=C.SD_REVISION, torch_dtype=torch.float16,
        safety_checker=None, requires_safety_checker=False, use_safetensors=True)
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    kw = {"revision": lora_revision} if lora_revision else {}
    pipe.load_lora_weights(lora_repo_or_dir, weight_name=C.LORA_WEIGHT_NAME, **kw)
    pipe.fuse_lora()
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def generate(pipe, cfg: C.Config, prompt: str, seed: int):
    """One PIL image. The generator is re-seeded on every call, so teacher and students start from the identical initial latent."""
    import torch
    g = torch.Generator(device="cuda").manual_seed(int(seed))
    out = pipe(prompt=prompt, height=C.HEIGHT, width=C.WIDTH, num_inference_steps=cfg.steps,
               guidance_scale=cfg.guidance, generator=g, output_type="pil")
    return out.images[0]
