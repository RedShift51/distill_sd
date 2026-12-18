"""Per-video evaluation on GPU: builds the raw.csv rows of one (config, prompt). Models are loaded once by `Models`; the metric math is in temporal.py.
NOT exercised on the Mac: first real run is the smoke test."""
import hashlib

import numpy as np

from . import config as C
from . import temporal as T


class Models:
    def __init__(self, device="cuda"):
        import lpips
        import torch
        from insightface.app import FaceAnalysis
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        from transformers import CLIPModel, CLIPProcessor
        self.torch, self.device = torch, device
        self.lpips = lpips.LPIPS(net=C.LPIPS_NET, verbose=False).to(device).eval()
        self.clip = CLIPModel.from_pretrained(C.CLIP_REPO, revision=C.CLIP_REVISION).to(device).eval().half()
        self.clip_proc = CLIPProcessor.from_pretrained(C.CLIP_REPO, revision=C.CLIP_REVISION)
        self.raft = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).to(device).eval()
        self.face = FaceAnalysis(name=C.FACE_MODEL_NAME, providers=["CPUExecutionProvider"])
        self.face.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.5)

    # ---- helpers
    def _t(self, frames):   # uint8 [T,H,W,3] -> float [-1,1] [T,3,H,W] on device
        return self.torch.from_numpy(frames).to(self.device).permute(0, 3, 1, 2).float() / 127.5 - 1

    def lpips_pair(self, a, b, bs=16) -> float:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(a), bs):
                out.append(self.lpips(self._t(a[i:i + bs]), self._t(b[i:i + bs])).flatten())
        return float(self.torch.cat(out).mean())

    def lpips_adjacent(self, a) -> float:
        return self.lpips_pair(a[:-1], a[1:])

    def clip_score(self, frames, prompt) -> float:
        idx = list(range(0, len(frames), C.CLIP_FRAME_STRIDE))
        with self.torch.no_grad():
            inp = self.clip_proc(text=[prompt], images=[frames[i] for i in idx], return_tensors="pt", padding=True, truncation=True).to(self.device)
            inp["pixel_values"] = inp["pixel_values"].half()
            o = self.clip(**inp)
            t, v = o.text_embeds, o.image_embeds
            cos = (self.torch.nn.functional.normalize(v.float(), dim=-1) * self.torch.nn.functional.normalize(t.float(), dim=-1)).sum(-1)
        return float(100 * cos.clamp(min=0).mean())

    def flow_fn(self, a, b):
        import torch.nn.functional as F
        from torchvision.models.optical_flow import Raft_Large_Weights
        h, w = C.FLOW_SIZE
        sa = F.interpolate(a.to(self.device), size=(h, w), mode="bilinear", align_corners=False)
        sb = F.interpolate(b.to(self.device), size=(h, w), mode="bilinear", align_corners=False)
        with self.torch.no_grad():
            f = self.raft(sa * 2 - 1, sb * 2 - 1)[-1]
        return f.cpu()

    def embed(self, frame):
        faces = self.face.get(frame[:, :, ::-1].copy())          # insightface expects BGR
        if not faces:
            return None
        f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        e = np.asarray(f.normed_embedding, dtype=np.float64)
        return e / np.linalg.norm(e)


def evaluate_video(models: Models, cfg: C.Config, prompt: dict, frames: np.ndarray, ref: "np.ndarray|None") -> list:
    import diffusers
    import torch
    base = {"record_type": "quality", "model": cfg.family, "config": cfg.name, "family": cfg.family, "steps": cfg.steps, "guidance": cfg.guidance,
            "native": int(cfg.native), "prompt_id": prompt["id"], "group": prompt["group"], "seed": prompt["seed"],
            "gpu": torch.cuda.get_device_name(0), "torch_version": torch.__version__, "diffusers_version": diffusers.__version__}
    q = dict(base)
    q["vid_sha256"] = hashlib.sha256(frames.tobytes()).hexdigest()
    if ref is not None:
        a, b = T.align_frames(frames, ref)
        q["psnr"], q["lpips"] = T.psnr_frames(a, b), models.lpips_pair(a, b)
    q["clip_score"] = models.clip_score(frames, prompt["prompt"])
    q["warp_err"] = T.warp_error(frames, models.flow_fn, C.FLOW_PAIR_STRIDE)
    q["lpips_tc"] = models.lpips_adjacent(frames)
    q["ghost_acf"], q["ghost_spec"] = T.ghost_metrics(frames, C.GHOST_FRAME_STRIDE, C.GHOST_MIN_SHIFT, C.GHOST_MAX_SHIFT)
    rows = [q]
    if prompt["group"] == "human":
        for r in T.identity_rows(models.embed, frames, C.IDENTITY_KS):
            rows.append({**base, "record_type": "identity", **r})
    return rows
