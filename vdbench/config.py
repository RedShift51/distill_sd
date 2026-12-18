"""All video-experiment constants. No torch import, so it works on the Mac.

Model sources were looked up on the Hugging Face API on 2026-12-18 (not from memory); revisions are the commits seen that day.
"""
from dataclasses import dataclass

# ---- pinned sources ------------------------------------------------------------------------------------------------
WAN_REPO, WAN_REV = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "0fad780a534b6463e45facd96134c9f345acfa5b"
ANYFLOW_REPO, ANYFLOW_REV = "nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers", "4c2ec05c7fa4dbafbca131ad32430905c7ff2974"   # NVIDIA License: non-commercial research only
ANYFLOW_CODE_REPO, ANYFLOW_CODE_REV = "https://github.com/NVLabs/AnyFlow", "4574824f514fbd34db6e67e4e80ba52dd31e254c"  # package lives in AnyFlow1.0/anyflow
FASTWAN_REPO, FASTWAN_REV = "FastVideo/FastWan2.1-T2V-1.3B-Diffusers", "25e7ed7f41fd8ce2fdd108688c65e8caf0ce3aef"       # Apache-2.0, DMD + sparse attention, 3 steps
FASTWAN_DMD_STEPS = (1000, 757, 522)                                                                                      # from the model card
CLIP_REPO, CLIP_REVISION = "openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41"
FACE_MODEL_NAME = "buffalo_l"
LPIPS_NET = "alex"

# ---- generation ----------------------------------------------------------------------------------------------------
HEIGHT, WIDTH, NUM_FRAMES, FPS = 480, 832, 81, 16
TEACHER_STEPS, TEACHER_GUIDANCE, FLOW_SHIFT = 50, 5.0, 5.0
STUDENT_STEPS = (1, 2, 4, 8, 16)
BASELINE_STEPS = (4, 8, 16)           # control: the SAME base model, SAME UniPC+CFG, few steps, no distillation
RERUN_PROMPTS_PER_GROUP = 4           # teacher run twice on 4+4 prompts = noise floor of every "distance to teacher" number
NEGATIVE_PROMPT = ("Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, "
                   "worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, "
                   "deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards")

# ---- metrics -------------------------------------------------------------------------------------------------------
IDENTITY_KS = (8, 16, 32)             # ArcFace cosine between frame 0 and frame k
CLIP_FRAME_STRIDE = 8                 # CLIPScore on frames 0, 8, 16 ...
FLOW_PAIR_STRIDE = 2                  # warp error on pairs (0,1), (2,3), ...
FLOW_SIZE = (240, 416)                # RAFT runs on downscaled frames (divisible by 8); documented deviation to save GPU time
GHOST_FRAME_STRIDE = 8
GHOST_MIN_SHIFT, GHOST_MAX_SHIFT = 6, 80   # px; horizontal duplicates in this range count as ghosts

# ---- latency protocol ----------------------------------------------------------------------------------------------
LATENCY_WARMUP, LATENCY_REPS = 3, 10
LATENCY_PROMPT_ID = "h01"

# ---- cost guard ----------------------------------------------------------------------------------------------------
# ASSUMED Modal list prices per second (check modal.com/pricing before trusting): H100 ~ $3.95/h.
GPU_NAME = "H100"
GPU_USD_PER_SECOND = 3.95 / 3600
BUDGET_USD, WARN_AT_USD = 40.0, 25.0
STAGE1_TARGET_USD = 10.0

REFERENCE_CONFIG = "teacher_wan50"


@dataclass(frozen=True)
class Config:
    name: str
    family: str          # wan_base | anyflow | fastwan
    steps: int
    guidance: float
    native: bool = True  # False = step count the student was NOT trained for (reported separately, never silently mixed)


def stage1_configs(with_baseline: bool = True) -> list:
    cfgs = [Config(REFERENCE_CONFIG, "wan_base", TEACHER_STEPS, TEACHER_GUIDANCE),
            Config("teacher_wan50_rerun", "wan_base", TEACHER_STEPS, TEACHER_GUIDANCE)]
    cfgs += [Config(f"anyflow_s{s}", "anyflow", s, 1.0) for s in STUDENT_STEPS]   # any-step model: every count is native
    cfgs += [Config("fastwan_s3", "fastwan", 3, 1.0)]                              # DMD student, fixed 3-step schedule
    if with_baseline:
        cfgs += [Config(f"wan_baseline_s{s}", "wan_base", s, TEACHER_GUIDANCE) for s in BASELINE_STEPS]
    return cfgs


def rerun_prompt_ids(prompts: list) -> set:
    out = set()
    for g in ("human", "scene"):
        out |= {p["id"] for p in [q for q in prompts if q["group"] == g][:RERUN_PROMPTS_PER_GROUP]}
    return out

# FastWan DMD schedule is NOT verified: the model card lists timesteps 1000,757,522 but I could not read FastVideo's sampler to see whether they are
# raw (sigma = t/1000) or indices into the flow-shifted schedule. The smoke run renders one prompt both ways and a human picks (see PLAN.md).
FASTWAN_TIMESTEP_MODE = "raw"          # "raw" | "shifted"
FASTWAN_FLOW_SHIFT = 3.0               # scheduler_config.json of the FastWan repo (used only in "shifted" mode)


def smoke_configs() -> list:
    """Smoke run only: one teacher, AnyFlow at 1 and 4 steps, FastWan with BOTH timestep readings (a human picks the right one), no baseline."""
    keep = {REFERENCE_CONFIG, "anyflow_s1", "anyflow_s4", "fastwan_s3"}
    return [c for c in stage1_configs(with_baseline=False) if c.name in keep] + [Config("fastwan_s3_shifted", "fastwan_shifted", 3, 1.0)]


SMOKE_PROMPTS = ("h01", "s01")
