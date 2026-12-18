"""Schema of results/raw.csv: ONE tidy file, record_type says what a row is.

  quality   one row per (config, prompt): image-vs-teacher metrics + CLIPScore + face detection. Empty cell = not applicable / not measured.
  latency   one row per (config, rep): a single timed end-to-end pipeline call.
  pairwise  one row per (candidate config, reference config, prompt) INSIDE one model family (e.g. LCM 4 steps vs LCM 16 steps): lpips, psnr, arcface_cos.
  impostor  one row per (config, face prompt i, teacher image of another prompt j): ArcFace cosine between student_i and teacher_j,
            used to turn a raw cosine into "is the student still closer to its own teacher than to other people".
"""
import csv
import io
from pathlib import Path

COLUMNS = [
    "run_id", "record_type", "model", "config", "ref_config", "sampler", "steps", "guidance",
    "prompt_id", "group", "seed", "ref_prompt_id", "rep",
    "latency_s", "peak_mem_gb",
    "psnr", "lpips", "clip_score",
    "face_detected", "n_faces", "face_det_score", "face_area_frac",
    "ref_face_detected", "arcface_cos",
    "img_sha256", "gpu", "torch_version", "diffusers_version",
]
RECORD_TYPES = ("quality", "latency", "impostor", "pairwise")
_SORT = {"quality": 0, "latency": 1, "impostor": 2, "pairwise": 3}


def _sort_key(r: dict):
    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return -1.0
    return (_SORT[r["record_type"]], r["config"], r.get("ref_config") or "", r.get("prompt_id") or "", r.get("ref_prompt_id") or "", num(r.get("rep")))


def read_csv_rows(path) -> list:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def merge_shards(shard_dir, run_id: str) -> str:
    """Concatenate every *.csv shard of a run into one csv text with the canonical column order and a stable row order."""
    rows = []
    for p in sorted(Path(shard_dir).glob("*.csv")):
        got = read_csv_rows(p)
        for r in got:
            if r["run_id"] != run_id:
                raise ValueError(f"{p}: row of run {r['run_id']!r} inside run {run_id!r}")
            if r["record_type"] not in RECORD_TYPES:
                raise ValueError(f"{p}: unknown record_type {r['record_type']!r}")
        rows += got
    rows.sort(key=_sort_key)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n", extrasaction="raise")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def rebuild_raw(results_dir) -> int:
    """results/raw.csv = concatenation of results/raw_<run_id>.csv for all runs. Returns the number of data rows."""
    results_dir = Path(results_dir)
    out_rows = []
    for p in sorted(results_dir.glob("raw_*.csv")):
        out_rows += read_csv_rows(p)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n", extrasaction="raise")
    w.writeheader()
    w.writerows(out_rows)
    (results_dir / "raw.csv").write_text(buf.getvalue())
    return len(out_rows)
