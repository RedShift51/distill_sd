"""Per-image metrics: PSNR, LPIPS (vs teacher), CLIPScore, face detection (SCRFD) and ArcFace embeddings (insightface buffalo_l).

Face models run on CPU (onnxruntime CPU provider) on purpose: it removes any onnxruntime-gpu / CUDA / cuDNN version coupling with torch.
"""
import math
import os

import numpy as np
from PIL import Image

from . import config as C


def load_rgb(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR in dB over uint8 RGB, data range 255. Identical images give +inf (stored as 'inf' in the csv, handled in analysis)."""
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return math.inf if mse == 0.0 else 10.0 * math.log10(255.0 ** 2 / mse)


class Evaluator:
    def __init__(self, log, device: str = "cuda"):
        import lpips
        import torch
        from insightface.app import FaceAnalysis
        from transformers import CLIPModel, CLIPProcessor
        self.torch, self.log, self.device = torch, log, device
        self.lpips = lpips.LPIPS(net=C.LPIPS_NET, verbose=False).to(device).eval()
        self.clip = CLIPModel.from_pretrained(C.CLIP_REPO, revision=C.CLIP_REVISION, torch_dtype=torch.float32).to(device).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(C.CLIP_REPO, revision=C.CLIP_REVISION)
        root = os.environ.get("INSIGHTFACE_ROOT", "~/.insightface")
        self.face = FaceAnalysis(name=C.FACE_MODEL_NAME, root=root, allowed_modules=["detection", "recognition"],
                                 providers=["CPUExecutionProvider"])
        self.face.prepare(ctx_id=-1, det_thresh=0.5, det_size=(640, 640))
        log.info("evaluator ready: lpips=%s clip=%s@%s face=%s(cpu, det_thresh=0.5, det_size=640)",
                 C.LPIPS_NET, C.CLIP_REPO, C.CLIP_REVISION[:8], C.FACE_MODEL_NAME)

    # ---- pair metrics (student vs teacher image) ----
    def lpips_dist(self, a: np.ndarray, b: np.ndarray) -> float:
        torch = self.torch

        def t(x):
            return (torch.from_numpy(x).permute(2, 0, 1).float().div(127.5).sub(1.0))[None].to(self.device)
        with torch.no_grad():
            return float(self.lpips(t(a), t(b)).item())

    # ---- single-image metrics ----
    def clip_score(self, img: np.ndarray, prompt: str) -> float:
        """100 * max(cos(image_emb, text_emb), 0) -- the torchmetrics CLIPScore convention. Prompts are truncated to CLIP's 77 tokens."""
        torch = self.torch
        inp = self.clip_proc(text=[prompt], images=[Image.fromarray(img)], return_tensors="pt", padding=True, truncation=True, max_length=77)
        with torch.no_grad():
            ie = self.clip.get_image_features(pixel_values=inp["pixel_values"].to(self.device))
            te = self.clip.get_text_features(input_ids=inp["input_ids"].to(self.device), attention_mask=inp["attention_mask"].to(self.device))
        ie, te = ie / ie.norm(dim=-1, keepdim=True), te / te.norm(dim=-1, keepdim=True)
        return float(100.0 * max(float((ie * te).sum()), 0.0))

    def faces(self, img: np.ndarray) -> dict:
        """Largest detected face (by bbox area). embedding is the L2-normalised ArcFace vector, or None when nothing is detected."""
        bgr = np.ascontiguousarray(img[:, :, ::-1])
        found = self.face.get(bgr)
        if not found:
            return {"face_detected": 0, "n_faces": 0, "face_det_score": None, "face_area_frac": None, "embedding": None}
        areas = [float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])) for f in found]
        k = int(np.argmax(areas))
        f = found[k]
        return {"face_detected": 1, "n_faces": len(found), "face_det_score": float(f.det_score),
                "face_area_frac": areas[k] / float(img.shape[0] * img.shape[1]),
                "embedding": np.asarray(f.normed_embedding, dtype=np.float32)}
