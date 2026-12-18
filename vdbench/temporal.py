"""Video metrics that need no model weights beyond an injected callable: warp error, ghosting, identity drift, frame alignment.

Frames are uint8 numpy arrays [T, H, W, 3]. Everything model-dependent (RAFT, ArcFace) is injected, so these functions are unit-tested on the Mac.
"""

import numpy as np


# ---- optical-flow warp error ---------------------------------------------------------------------------------------
def _warp(img, flow):
    """Backward-warp img [1,C,H,W] by flow [1,2,H,W] (pixels): out(x) = img(x + flow(x)), bilinear, border padding."""
    import torch
    import torch.nn.functional as F

    _, _, h, w = img.shape
    ys, xs = torch.meshgrid(torch.arange(h, dtype=img.dtype), torch.arange(w, dtype=img.dtype), indexing="ij")
    gx = (xs + flow[0, 0]) * 2 / max(w - 1, 1) - 1
    gy = (ys + flow[0, 1]) * 2 / max(h - 1, 1) - 1
    return F.grid_sample(img, torch.stack([gx, gy], -1)[None], mode="bilinear", padding_mode="border", align_corners=True)


def _to_tensor(frame: np.ndarray, size=None):
    """uint8 [H,W,3] -> float [1,3,H,W] in [0,1], optionally bilinearly resized to size=(H, W)."""
    import torch
    import torch.nn.functional as F

    x = torch.from_numpy(frame).permute(2, 0, 1)[None].float() / 255
    return x if size is None else F.interpolate(x, size=tuple(size), mode="bilinear", align_corners=False)


def warp_error(frames: np.ndarray, flow_fn, stride: int = 2, size=None) -> float:
    """Mean |I_t - warp(I_{t+1}, flow t->t+1)| in [0,1] over non-occluded pixels (forward-backward consistency),
    on the pairs (0,1), (stride,stride+1), ...
    flow_fn(a, b) -> flow [1,2,H,W] from tensor a to tensor b (both [1,3,H,W] float in [0,1], already at the working resolution).
    size=(H, W) downsizes every frame first, so flow, warp and error all live at ONE resolution
    (a mismatch crashed the first smoke run)."""
    errs = []
    for t in range(0, len(frames) - 1, stride):
        a, b = _to_tensor(frames[t], size), _to_tensor(frames[t + 1], size)
        fwd, bwd = flow_fn(a, b), flow_fn(b, a)
        bw_at_a = _warp(bwd, fwd)  # backward flow sampled where forward flow lands
        incons = ((fwd + bw_at_a) ** 2).sum(1)
        mag = (fwd**2).sum(1) + (bw_at_a**2).sum(1)
        valid = incons < 0.01 * mag + 0.5  # standard occlusion test (Sundaram et al.)
        diff = (a - _warp(b, fwd)).abs().mean(1)
        if valid.any():
            errs.append(float(diff[valid].mean()))
    return float(np.mean(errs)) if errs else float("nan")


# ---- ghosting / horizontal duplicates ------------------------------------------------------------------------------
def _gray_hp(frame: np.ndarray) -> np.ndarray:
    g = frame.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    k = 9
    pad = np.pad(g, ((0, 0), (k // 2, k // 2)), mode="edge")
    blur = np.stack([pad[:, i : i + g.shape[1]] for i in range(k)]).mean(0)
    return g - blur  # remove low frequencies: only edges / texture remain


def ghost_frame(frame: np.ndarray, min_shift: int, max_shift: int):
    """(acf_peak, spec_peak) of one frame. acf_peak = max over lags in [min_shift,max_shift] of the row-averaged normalised horizontal
    autocorrelation of the high-passed image; spec_peak = (max / median) of the row-averaged horizontal power spectrum in the band of periods
    [min_shift, max_shift] px. A doubled image gives a high acf peak at the shift and a comb in the spectrum."""
    hp = _gray_hp(frame)
    w = hp.shape[1]
    f = np.fft.rfft(hp, n=2 * w, axis=1)
    p = (f * np.conj(f)).real
    ac = np.fft.irfft(p, axis=1)[:, : max_shift + 1]
    acf = (ac.mean(0) / max(ac[:, 0].mean(), 1e-9))[min_shift : max_shift + 1]
    freqs = np.fft.rfftfreq(2 * w)
    band = (freqs >= 1.0 / max_shift) & (freqs <= 1.0 / min_shift)
    ps = p.mean(0)[band]
    return float(acf.max()), float(ps.max() / max(np.median(ps), 1e-9))


def ghost_metrics(frames: np.ndarray, stride: int, min_shift: int, max_shift: int):
    vals = [ghost_frame(frames[t], min_shift, max_shift) for t in range(0, len(frames), stride)]
    return float(np.mean([v[0] for v in vals])), float(np.mean([v[1] for v in vals]))


# ---- identity over time --------------------------------------------------------------------------------------------
def identity_rows(embed_fn, frames: np.ndarray, ks) -> list:
    """embed_fn(frame) -> unit-norm embedding or None (no face).
    Returns [{'k', 'face_first', 'face_k', 'arcface_cos'}]; the cosine is None if either frame has no face."""
    e0 = embed_fn(frames[0])
    rows = []
    for k in ks:
        ek = embed_fn(frames[k]) if k < len(frames) else None
        cos = float(np.dot(e0, ek)) if (e0 is not None and ek is not None) else None
        rows.append({"k": k, "face_first": int(e0 is not None), "face_k": int(ek is not None), "arcface_cos": cos})
    return rows


# ---- alignment -----------------------------------------------------------------------------------------------------
def align_frames(a: np.ndarray, b: np.ndarray):
    """Same length and size for the pairwise metrics: truncate to the shorter clip; a size mismatch is an error, never silently resized."""
    if a.shape[1:] != b.shape[1:]:
        raise ValueError(f"frame size mismatch {a.shape[1:]} vs {b.shape[1:]}")
    n = min(len(a), len(b))
    return a[:n], b[:n]


def psnr_frames(a: np.ndarray, b: np.ndarray) -> float:
    """Mean per-frame PSNR in dB over frames with nonzero error; identical frames are skipped (inf), all-identical -> nan."""
    mse = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean(axis=(1, 2, 3))
    mse = mse[mse > 0]
    return float((10 * np.log10(255.0**2 / mse)).mean()) if len(mse) else float("nan")
