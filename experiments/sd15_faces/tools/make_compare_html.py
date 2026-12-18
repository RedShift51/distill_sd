"""Stage-2 side-by-side viewer: writes <out>/index.html (teacher vs official vs our LoRAs, per prompt).

Usage: python tools/make_compare_html.py OUT_DIR
OUT_DIR must contain images/<config>/<prompt_id>.png (modal volume get distill-sd-vol runs/s2/images/ OUT_DIR/images;
the volume is in the winterge77 workspace: MODAL_PROFILE=winterge77) and, optionally, charts/*.png.
"""
import csv, json, sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
out = Path(sys.argv[1]).expanduser()
prompts = json.load(open(root / "prompts.json"))
met = {}
for r in csv.DictReader(open(root / "results/raw_s2.csv")):
    if r["record_type"] != "quality":
        continue
    f = lambda k: round(float(r[k]), 3) if r[k] else None
    met.setdefault(r["prompt_id"], {})[r["config"]] = {
        "lpips": f("lpips"), "arc": f("arcface_cos"), "clip": round(float(r["clip_score"]), 1) if r["clip_score"] else None}
data = [{"id": p["id"], "group": p["group"], "prompt": p["prompt"], "seed": p["seed"]} for p in prompts]
html = (root / "tools/compare_template.html").read_text()
html = html.replace("__PROMPTS__", json.dumps(data, ensure_ascii=False)).replace("__MET__", json.dumps(met))
(out / "index.html").write_text(html)
print(f"wrote {out/'index.html'} ({len(data)} prompts)")
