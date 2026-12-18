"""Schema of results/raw.csv: ONE tidy file; record_type says what a row is.

  quality   one row per (config, prompt): video-vs-teacher metrics, CLIPScore, temporal consistency, ghosting.
  identity  one row per (config, human prompt, k): ArcFace cosine between frame 0 and frame k (k in IDENTITY_KS).
  latency   one row per (config, rep): one timed end-to-end call (text encoder + loop + VAE decode), after warm-up.
  motion    one row per (config, prompt): norm of the RAFT flow between consecutive frames (px at C.FLOW_SIZE):
            mean and quantiles q50/q90/q99 pooled over all pixels and frame pairs. Computed from the saved mp4 by a separate pass,
            for the teacher too, so every config is read the same way.
Empty cell = not applicable / not measured / face not found (face_* columns say which).
"""

COLUMNS = [
    "run_id",
    "record_type",
    "model",
    "config",
    "family",
    "steps",
    "guidance",
    "native",
    "prompt_id",
    "group",
    "seed",
    "rep",
    "k",
    "latency_s",
    "peak_mem_gb",
    "psnr",
    "lpips",
    "clip_score",
    "warp_err",
    "lpips_tc",
    "ghost_acf",
    "ghost_spec",
    "flow_mean",
    "flow_q50",
    "flow_q90",
    "flow_q99",
    "face_first",
    "face_k",
    "arcface_cos",
    "vid_sha256",
    "gpu",
    "torch_version",
    "diffusers_version",
]
RECORD_TYPES = ("quality", "identity", "latency", "motion")
_SORT = {t: i for i, t in enumerate(RECORD_TYPES)}


def sort_key(r: dict):
    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return -1.0

    return (_SORT[r["record_type"]], r["config"], r.get("prompt_id") or "", num(r.get("k")), num(r.get("rep")))
