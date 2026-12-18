"""All experiment constants in one place. Nothing here depends on torch, so it imports on the Mac too."""
from dataclasses import dataclass

# ---- pinned model sources ------------------------------------------------------------------------------------------
# The original runwayml/stable-diffusion-v1-5 repo was removed from the Hub; this is the community mirror of the same weights.
SD_REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SD_REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
LCM_LORA_REPO = "latent-consistency/lcm-lora-sdv1-5"
LCM_LORA_REVISION = "cf2fced511dbe7e26c8d1d397e728fbab875db4b"
LORA_WEIGHT_NAME = "pytorch_lora_weights.safetensors"   # diffusers cannot guess the file name in HF-offline mode
CLIP_REPO = "openai/clip-vit-large-patch14"
CLIP_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
FACE_MODEL_NAME = "buffalo_l"          # insightface pack: SCRFD detector + ArcFace (w600k_r50) recognizer
LPIPS_NET = "alex"

# ---- generation ----------------------------------------------------------------------------------------------------
HEIGHT = WIDTH = 512
TEACHER_STEPS = 50
TEACHER_GUIDANCE = 7.5
STUDENT_GUIDANCE = 1.0                  # LCM-LoRA is trained without CFG; diffusers disables CFG when guidance_scale <= 1
STUDENT_STEPS = (1, 2, 4, 8, 16)
BASELINE_STEPS = (4, 8, 16)             # extra control (not in the original brief): plain DPM-Solver++ without distillation

# ---- latency protocol ----------------------------------------------------------------------------------------------
LATENCY_WARMUP = 5
LATENCY_REPS = 20
LATENCY_PROMPT_ID = "f05"               # one fixed (prompt, seed) pair for the latency measurement of every configuration

# ---- cost guard ----------------------------------------------------------------------------------------------------
# Modal A100-40GB list price per second -- an ASSUMPTION used only for the running estimate; check modal.com/pricing.
GPU_USD_PER_SECOND = 0.000583
BUDGET_USD = 15.0
WARN_AT_USD = 10.0

REFERENCE_CONFIG = "teacher_dpm50"      # every quality metric is computed against this configuration's image


@dataclass(frozen=True)
class Config:
    name: str
    model: str          # teacher | lcm_lora_official | dpm_baseline   (stage 2 adds lcm_lora_ours ...)
    sampler: str        # dpmpp | lcm
    steps: int
    guidance: float


def stage1_configs(include_baseline: bool = True) -> list:
    cfgs = [
        Config(REFERENCE_CONFIG, "teacher", "dpmpp", TEACHER_STEPS, TEACHER_GUIDANCE),
        # identical settings a second time: measures run-to-run nondeterminism, i.e. the floor of every "distance to teacher" metric
        Config("teacher_dpm50_rerun", "teacher", "dpmpp", TEACHER_STEPS, TEACHER_GUIDANCE),
    ]
    cfgs += [Config(f"lcm_official_s{s}", "lcm_lora_official", "lcm", s, STUDENT_GUIDANCE) for s in STUDENT_STEPS]
    if include_baseline:
        cfgs += [Config(f"dpm_baseline_s{s}", "dpm_baseline", "dpmpp", s, TEACHER_GUIDANCE) for s in BASELINE_STEPS]
    return cfgs


# ---- stage 2: our own LCM-LoRAs, evaluated with the identical protocol ----------------------------------------------
OURS_MODELS = ("lcm_lora_ours_portrait", "lcm_lora_ours_neutral")      # A: 75% FFHQ + 25% COCO ; B: 100% COCO (same recipe, same steps)


def stage2_configs() -> list:
    """Reference teacher + the official LoRA again (same run, for a same-session comparison) + both of our LoRAs at every step count."""
    cfgs = [Config(REFERENCE_CONFIG, "teacher", "dpmpp", TEACHER_STEPS, TEACHER_GUIDANCE)]
    cfgs += [Config(f"lcm_official_s{s}", "lcm_lora_official", "lcm", s, STUDENT_GUIDANCE) for s in STUDENT_STEPS]
    for m in OURS_MODELS:
        tag = m.replace("lcm_lora_", "")
        cfgs += [Config(f"lcm_{tag}_s{s}", m, "lcm", s, STUDENT_GUIDANCE) for s in STUDENT_STEPS]
    return cfgs
