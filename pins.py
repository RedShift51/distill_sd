"""Pinned model and code sources (looked up on the Hugging Face API / GitHub on 2026-12-18, not from memory).

Kept separate and dependency-free so the Modal image can bake it before the weights are downloaded: editing vdbench/ never re-downloads them.
"""

WAN_REPO, WAN_REV = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "0fad780a534b6463e45facd96134c9f345acfa5b"
# NVIDIA License: non-commercial research only
ANYFLOW_REPO, ANYFLOW_REV = "nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers", "4c2ec05c7fa4dbafbca131ad32430905c7ff2974"
# the python package lives in AnyFlow1.0/anyflow
ANYFLOW_CODE_REPO, ANYFLOW_CODE_REV = "https://github.com/NVLabs/AnyFlow", "4574824f514fbd34db6e67e4e80ba52dd31e254c"
# Apache-2.0, DMD + sparse attention, 3 steps
FASTWAN_REPO, FASTWAN_REV = "FastVideo/FastWan2.1-T2V-1.3B-Diffusers", "25e7ed7f41fd8ce2fdd108688c65e8caf0ce3aef"
FASTWAN_DMD_STEPS = (1000, 757, 522)  # from the model card
CLIP_REPO, CLIP_REVISION = "openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41"
FACE_MODEL_NAME = "buffalo_l"
LPIPS_NET = "alex"
