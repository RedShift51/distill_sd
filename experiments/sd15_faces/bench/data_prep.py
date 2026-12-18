"""Build the training caches on the Modal volume: VAE latent distribution parameters + CLIP token ids + captions, per source.

  ffhq  = cld07/captioned_ffhq_50k_512   (FFHQ 512x512, LLaVA captions; per-image FFHQ licences, dataset compilation CC BY-NC-SA)
  coco  = jxie/coco_captions             (COCO 2014; 5 captions per image -> the FIRST caption of every cocoid is used)
Images are taken in file order (no cherry-picking), resized (short side 512, bicubic) and centre-cropped to 512; no flip augmentation.
Needs network access to the Hub (run in an image without HF_HUB_OFFLINE).
"""
import io
import json
import time
from pathlib import Path

import numpy as np

from . import config as C
from .io_utils import atomic_write_bytes, atomic_write_text

SOURCES = {
    "ffhq": {"repo": "cld07/captioned_ffhq_50k_512", "pattern": "data/train-{i:05d}-of-00042.parquet", "n_files": 42,
             "img_col": "source_image", "cap_col": "caption", "id_col": None},
    "coco": {"repo": "jxie/coco_captions", "pattern": None, "n_files": 182, "img_col": "image", "cap_col": "caption", "id_col": "cocoid"},
}


def center_square_512(img):
    from PIL import Image
    img = img.convert("RGB")
    w, h = img.size
    s = 512 / min(w, h)
    if (w, h) != (512, 512):
        img = img.resize((max(512, round(w * s)), max(512, round(h * s))), Image.BICUBIC)
        w, h = img.size
        l, t = (w - 512) // 2, (h - 512) // 2
        img = img.crop((l, t, l + 512, t + 512))
    return img


def iter_source(name: str, n_wanted: int, log):
    """Yields (PIL image 512x512, caption, source_id). Files are read in order; for COCO only the first caption row of each cocoid is decoded."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image
    spec = SOURCES[name]
    if name == "coco":
        files = sorted(f for f in HfApi().list_repo_files(spec["repo"], repo_type="dataset") if f.startswith("data/train-"))
    else:
        files = [spec["pattern"].format(i=i) for i in range(spec["n_files"])]
    seen, got = set(), 0
    for f in files:
        if got >= n_wanted:
            return
        t0 = time.time()
        path = hf_hub_download(spec["repo"], f, repo_type="dataset")
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=[c for c in (spec["img_col"], spec["cap_col"], spec["id_col"]) if c])
            caps, imgs = tbl[spec["cap_col"]].to_pylist(), tbl[spec["img_col"]].to_pylist()
            ids = tbl[spec["id_col"]].to_pylist() if spec["id_col"] else list(range(len(caps)))
            for cap, im, sid in zip(caps, imgs, ids):
                if got >= n_wanted:
                    return
                key = (name, sid) if spec["id_col"] else None
                if key is not None:
                    if key in seen:
                        continue
                    seen.add(key)
                yield center_square_512(Image.open(io.BytesIO(im["bytes"]))), (cap or "").strip(), f"{name}:{f}:{sid}"
                got += 1
        log.info("prep %s: file %s done in %.1fs, %d/%d images", name, f, time.time() - t0, got, n_wanted)


def build_cache(name: str, n: int, out_root: str, log, batch: int = 32, device: str = "cuda"):
    import torch
    from diffusers import AutoencoderKL
    from transformers import CLIPTokenizer
    out = Path(out_root, name)
    if (out / "meta.json").exists():
        log.info("cache %s present, skip", name)
        return
    out.mkdir(parents=True, exist_ok=True)
    vae = AutoencoderKL.from_pretrained(C.SD_REPO, subfolder="vae", revision=C.SD_REVISION, torch_dtype=torch.float16).to(device).eval()
    tok = CLIPTokenizer.from_pretrained(C.SD_REPO, subfolder="tokenizer", revision=C.SD_REVISION)
    lat = np.lib.format.open_memmap(out / "latent_params.npy", mode="w+", dtype=np.float16, shape=(n, 8, 64, 64))
    ids = np.zeros((n, 77), np.int32)
    caps, srcs, k, buf, bufc = [], [], 0, [], []

    def flush():
        nonlocal k, buf, bufc
        if not buf:
            return
        x = torch.from_numpy(np.stack(buf)).to(device).permute(0, 3, 1, 2).half().div(127.5).sub(1.0)
        with torch.no_grad():
            p = vae.encode(x).latent_dist.parameters          # [B, 8, 64, 64] = mean(4) ++ logvar(4)
        lat[k:k + len(buf)] = p.float().cpu().numpy().astype(np.float16)
        ids[k:k + len(buf)] = tok(bufc, padding="max_length", max_length=77, truncation=True, return_tensors="np").input_ids
        k += len(buf)
        buf, bufc = [], []
    t0 = time.time()
    for img, cap, sid in iter_source(name, n, log):
        buf.append(np.asarray(img, dtype=np.uint8))
        bufc.append(cap)
        caps.append(cap)
        srcs.append(sid)
        if len(buf) == batch:
            flush()
    flush()
    if k != n:
        raise RuntimeError(f"{name}: wanted {n} images, source gave {k}")
    lat.flush()
    atomic_write_bytes(out / "input_ids.npy", _npy_bytes(ids))
    atomic_write_text(out / "captions.json", json.dumps([{"src": s, "caption": c} for s, c in zip(srcs, caps)]))
    uncond = tok([""], padding="max_length", max_length=77, truncation=True, return_tensors="np").input_ids[0].tolist()
    atomic_write_text(out / "meta.json", json.dumps({"n": n, "repo": SOURCES[name]["repo"], "seconds": time.time() - t0, "uncond_ids": uncond,
                                                    "sd_revision": C.SD_REVISION}))
    log.info("cache %s: %d items in %.0fs", name, n, time.time() - t0)


def _npy_bytes(a):
    b = io.BytesIO()
    np.save(b, a)
    return b.getvalue()


def make_mix(path: str, parts: list, seed: int = 0) -> None:
    """parts = [(source, n_take)] -> json list of [source, index]; first n_take indices of each source (file order, no cherry-picking)."""
    mix = [[s, i] for s, n in parts for i in range(n)]
    atomic_write_text(path, json.dumps(mix))
