"""results/raw.csv -> results/summary.csv (every number the README may quote) + results/curves.png.

    .venv/bin/python analyze.py [--raw results/raw.csv] [--out results]

Conventions
  * quality metrics are distances to the teacher image (config teacher_dpm50) of the same prompt and seed;
  * CI = 95% bootstrap over prompts (10000 resamples, fixed seed) for means; Wilson interval for rates;
  * ArcFace cosine is averaged only over prompts where BOTH teacher and candidate have a detected face (n is reported);
  * id_rank1 = share of face prompts whose candidate image is closer (ArcFace) to ITS OWN teacher image than to the teacher image of any other face prompt;
  * PSNR mean is over finite values (identical images give +inf); n_identical is reported.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

REF = "teacher_dpm50"
RERUN = "teacher_dpm50_rerun"
N_BOOT = 10000
SEED = 0


def boot_ci(x: np.ndarray, rng) -> tuple:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (math.nan, math.nan)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def _row(model, config, steps, group, metric, n, value, lo=math.nan, hi=math.nan, run_id="", ref_config=""):
    return {"run_id": run_id, "ref_config": ref_config, "model": model, "config": config, "steps": steps, "group": group, "metric": metric,
            "n": n, "value": value, "ci_lo": lo, "ci_hi": hi}


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    out = []
    q, lat, imp = (raw[raw.record_type == t] for t in ("quality", "latency", "impostor"))
    keys = raw[["run_id", "model", "config", "steps"]].drop_duplicates().sort_values(["run_id", "steps", "config"])
    for _, k in keys.iterrows():
        rid, model, cfg, steps = k.run_id, k.model, k.config, int(k.steps)
        R = lambda *a, **kw: out.append(_row(model, cfg, steps, *a, run_id=rid, **kw))     # noqa: E731
        # ---- latency (one row per timed call) ----
        l = lat[(lat.run_id == rid) & (lat.config == cfg)].latency_s.to_numpy(float)
        if len(l):
            R("all", "latency_median_s", len(l), float(np.median(l)))
            for name, v in (("latency_p25_s", np.percentile(l, 25)), ("latency_p75_s", np.percentile(l, 75)),
                            ("latency_min_s", l.min()), ("latency_max_s", l.max()), ("latency_std_s", l.std(ddof=1) if len(l) > 1 else math.nan)):
                R("all", name, len(l), float(v))
            R("all", "peak_mem_gb", len(l), float(lat[(lat.run_id == rid) & (lat.config == cfg)].peak_mem_gb.max()))
        # ---- quality per group ----
        for grp in ("face", "noface"):
            d = q[(q.run_id == rid) & (q.config == cfg) & (q.group == grp)]
            if d.empty:
                continue
            n = len(d)
            for col, name in (("lpips", "lpips_mean"), ("clip_score", "clip_mean")):
                v = d[col].to_numpy(float)
                lo, hi = boot_ci(v, rng)
                R(grp, name, int(np.isfinite(v).sum()), float(np.nanmean(v)), lo, hi)
            ps = d.psnr.to_numpy(float)
            fin = ps[np.isfinite(ps)]
            lo, hi = boot_ci(fin, rng)
            R(grp, "psnr_mean_finite", len(fin), float(fin.mean()) if len(fin) else math.nan, lo, hi)
            R(grp, "psnr_n_identical", n, int(np.isinf(ps).sum()))
            k_det = int(d.face_detected.sum())
            lo, hi = wilson(k_det, n)
            R(grp, "face_detect_rate", n, k_det / n, lo, hi)
            det = d[d.face_detected == 1]
            if len(det):
                for col, name in (("face_det_score", "face_det_score_mean"), ("face_area_frac", "face_area_frac_mean")):
                    v = det[col].to_numpy(float)
                    lo, hi = boot_ci(v, rng)
                    R(grp, name, len(v), float(v.mean()), lo, hi)
            both = d[(d.face_detected == 1) & (d.ref_face_detected == 1)]
            cs = both.arcface_cos.to_numpy(float)
            if len(cs):
                lo, hi = boot_ci(cs, rng)
                R(grp, "arcface_mean", len(cs), float(cs.mean()), lo, hi)
                R(grp, "arcface_median", len(cs), float(np.median(cs)))
        # ---- identity retrieval + impostor level (faces) ----
        iq = q[(q.run_id == rid) & (q.config == cfg) & (q.group == "face") & (q.face_detected == 1) & (q.ref_face_detected == 1)]
        ii = imp[(imp.run_id == rid) & (imp.config == cfg)]
        if len(ii):
            R("face", "impostor_arcface_mean", len(ii), float(ii.arcface_cos.mean()))
            R("face", "impostor_arcface_p95", len(ii), float(np.percentile(ii.arcface_cos, 95)))
            best_other = ii.groupby("prompt_id").arcface_cos.max()
            hit = [bool(r.arcface_cos > best_other[r.prompt_id]) for r in iq.itertuples() if r.prompt_id in best_other.index]
            if hit:
                lo, hi = wilson(sum(hit), len(hit))
                R("face", "id_rank1", len(hit), sum(hit) / len(hit), lo, hi)
    # ---- paired comparison of two configs on the SAME prompts (e.g. our portrait LoRA vs our neutral LoRA at the same step count) ----
    for rid in sorted(set(q.run_id)):
        for steps in (1, 2, 4, 8, 16):
            for a_name, b_name in (("lcm_ours_portrait", "lcm_ours_neutral"), ("lcm_ours_portrait", "lcm_official"), ("lcm_ours_neutral", "lcm_official")):
                A = q[(q.run_id == rid) & (q.config == f"{a_name}_s{steps}") & (q.group == "face")].set_index("prompt_id")
                B = q[(q.run_id == rid) & (q.config == f"{b_name}_s{steps}") & (q.group == "face")].set_index("prompt_id")
                ids = sorted(set(A.index) & set(B.index))
                if not ids:
                    continue
                A, B = A.loc[ids], B.loc[ids]
                for metric, col, need_both in (("face_detected", "face_detected", False), ("arcface_cos", "arcface_cos", True), ("lpips", "lpips", False), ("clip_score", "clip_score", False)):
                    d = (A[col] - B[col]).to_numpy(float)
                    if need_both:
                        ok = (A.face_detected == 1) & (A.ref_face_detected == 1) & (B.face_detected == 1) & (B.ref_face_detected == 1)
                        d = d[ok.to_numpy()]
                    d = d[np.isfinite(d)]
                    if len(d) < 2:
                        continue
                    lo, hi = boot_ci(d, rng)
                    out.append(_row(A.model.iloc[0], f"{a_name}_s{steps}", steps, "face", f"paired_diff_{metric}", len(d), float(d.mean()), lo, hi, run_id=rid, ref_config=f"{b_name}_s{steps}"))
    # ---- inter-step comparison inside a model family (candidate = fewer steps, ref_config = more steps) ----
    pw = raw[raw.record_type == "pairwise"]
    for (rid, model, cfg, rcfg), d0 in pw.groupby(["run_id", "model", "config", "ref_config"]):
        steps = int(d0.steps.iloc[0])
        for grp in ("face", "noface"):
            d = d0[d0.group == grp]
            if d.empty:
                continue
            R = lambda *a, **kw: out.append(_row(model, cfg, steps, *a, run_id=rid, ref_config=rcfg, **kw))      # noqa: E731
            v = d.lpips.to_numpy(float)
            lo, hi = boot_ci(v, rng)
            R(grp, "pw_lpips_mean", len(v), float(v.mean()), lo, hi)
            cs = d[(d.face_detected == 1) & (d.ref_face_detected == 1)].arcface_cos.to_numpy(float)
            if len(cs):
                lo, hi = boot_ci(cs, rng)
                R(grp, "pw_arcface_mean", len(cs), float(cs.mean()), lo, hi)
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ plotting ----
COLORS = {"lcm_lora_official": "#257de0", "dpm_baseline": "#f47230", "lcm_lora_ours_portrait": "#00b894", "lcm_lora_ours_neutral": "#6a4ce2"}   # validated with the dataviz skill (light surface)
LABELS = {"lcm_lora_official": "LCM-LoRA (official)", "dpm_baseline": "DPM-Solver++, no distillation (CFG 7.5)", "lcm_lora_ours_portrait": "LCM-LoRA ours: portrait-heavy data", "lcm_lora_ours_neutral": "LCM-LoRA ours: COCO only"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _get(S, model, metric, group, run_id=None):
    d = S[(S.model == model) & (S.metric == metric) & (S.group == group)]
    if run_id:
        d = d[d.run_id == run_id]
    return d.sort_values("steps")


def plot(S: pd.DataFrame, path, run_id: str = None) -> None:
    if run_id is not None:
        S = S[S.run_id == run_id]            # the same config can be measured in several runs (e.g. official LoRA in s1 and s2): never mix them in one line
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.5))
    models = [m for m in COLORS if m in set(S.model)]
    xt = [1, 2, 4, 8, 16, 50]

    def style(ax, title, ylabel):
        ax.set_xscale("log", base=2)
        ax.set_xticks(xt)
        ax.set_xticklabels([str(x) for x in xt])
        ax.minorticks_off()
        ax.set_xlabel("sampling steps")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)

    # A: latency
    ax = axs[0, 0]
    for m in models:
        d, lo, hi = (_get(S, m, k, "all") for k in ("latency_median_s", "latency_p25_s", "latency_p75_s"))
        if d.empty:
            continue
        ax.errorbar(d.steps, d.value, yerr=[d.value.to_numpy() - lo.value.to_numpy(), hi.value.to_numpy() - d.value.to_numpy()],
                    color=COLORS[m], marker="o", ms=6, lw=2, capsize=3, mec="white", mew=1.2)
    t = S[(S.config == REF) & (S.metric == "latency_median_s")]
    if len(t):
        ax.plot(t.steps, t.value, marker="D", ms=8, color=INK, ls="none", mec="white", mew=1.2)
        ax.annotate("teacher\n50 steps", (t.steps.iloc[0], t.value.iloc[0]), textcoords="offset points", xytext=(-8, -26), ha="right", fontsize=9, color=INK2)
    style(ax, "Latency per image (median, bars = IQR of 20 calls)", "seconds, end-to-end, batch 1")
    ax.set_ylim(bottom=0)

    # B: ArcFace cosine on faces
    ax = axs[0, 1]
    for m in models:
        d = _get(S, m, "arcface_mean", "face")
        if d.empty:
            continue
        ax.fill_between(d.steps, d.ci_lo, d.ci_hi, color=COLORS[m], alpha=0.15, lw=0)
        ax.plot(d.steps, d.value, color=COLORS[m], marker="o", ms=6, lw=2, mec="white", mew=1.2)
    for cfg, lab, ls in ((RERUN, "teacher vs. its own re-run (noise floor of the metric)", ":"),):
        v = S[(S.config == cfg) & (S.metric == "arcface_mean") & (S.group == "face")]
        if len(v):
            ax.axhline(v.value.iloc[0], color=INK2, ls=ls, lw=1.2)
            ax.text(0.02, v.value.iloc[0], lab, va="bottom", ha="left", fontsize=8.5, color=INK2, transform=ax.get_yaxis_transform())
    v = S[(S.config == REF) & (S.metric == "impostor_arcface_mean")]
    if len(v):
        ax.axhline(v.value.iloc[0], color=INK2, ls="--", lw=1.2)
        ax.text(0.02, v.value.iloc[0], "mean cosine between DIFFERENT people (teacher images)", va="bottom", ha="left", fontsize=8.5, color=INK2, transform=ax.get_yaxis_transform())
    style(ax, "Identity kept: ArcFace cosine to teacher, faces (95% CI)", "cosine similarity (both faces detected)")
    ax.set_xlim(0.8, 20)
    ax.set_xticks(xt[:-1])
    ax.set_xticklabels([str(x) for x in xt[:-1]])

    # C: LPIPS, both groups
    ax = axs[1, 0]
    for m in models:
        for grp, ls, mk in (("face", "-", "o"), ("noface", "--", "s")):
            d = _get(S, m, "lpips_mean", grp)
            if d.empty:
                continue
            ax.fill_between(d.steps, d.ci_lo, d.ci_hi, color=COLORS[m], alpha=0.12, lw=0)
            ax.plot(d.steps, d.value, color=COLORS[m], ls=ls, marker=mk, ms=6, lw=2, mec="white", mew=1.2)
    style(ax, "LPIPS to teacher (lower = closer; 95% CI)", "LPIPS (alex)")
    ax.set_xticks(xt[:-1])
    ax.set_xticklabels([str(x) for x in xt[:-1]])
    ax.set_xlim(0.8, 20)

    # D: face detection rate
    ax = axs[1, 1]
    for m in models:
        d = _get(S, m, "face_detect_rate", "face")
        if d.empty:
            continue
        ax.fill_between(d.steps, d.ci_lo, d.ci_hi, color=COLORS[m], alpha=0.15, lw=0)
        ax.plot(d.steps, d.value, color=COLORS[m], marker="o", ms=6, lw=2, mec="white", mew=1.2)
    t = S[(S.config == REF) & (S.metric == "face_detect_rate") & (S.group == "face")]
    if len(t):
        ax.axhline(t.value.iloc[0], color=INK2, ls=":", lw=1.2)
        ax.text(0.02, t.value.iloc[0], "teacher, 50 steps", va="bottom", ha="left", fontsize=8.5, color=INK2, transform=ax.get_yaxis_transform())
    style(ax, "Face detected in the portrait prompts (Wilson 95% CI)", "share of images with a detected face")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(xt[:-1])
    ax.set_xticklabels([str(x) for x in xt[:-1]])
    ax.set_xlim(0.8, 20)

    handles = [Line2D([0], [0], color=COLORS[m], lw=2, marker="o", mec="white", label=LABELS[m]) for m in models]
    handles += [Line2D([0], [0], color=INK2, lw=2, ls="-", marker="o", mec="white", label="portraits (LPIPS panel)"),
                Line2D([0], [0], color=INK2, lw=2, ls="--", marker="s", mec="white", label="no people (LPIPS panel)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_interstep(S: pd.DataFrame, path) -> None:
    """Candidate (fewer steps) vs the 16-step image of the SAME family: teacher-independent view of where outputs stop changing."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    xt = [1, 2, 4, 8]
    for ax, metric, title, ylab in ((axs[0], "pw_arcface_mean", "Same person? ArcFace cosine to the 16-step image, faces", "cosine (both faces detected)"),
                                    (axs[1], "pw_lpips_mean", "LPIPS to the 16-step image", "LPIPS (alex)")):
        for m in ("lcm_official_s", "dpm_baseline_s"):
            model = "lcm_lora_official" if m.startswith("lcm") else "dpm_baseline"
            for grp, ls, mk in (("face", "-", "o"), ("noface", "--", "s")):
                if metric == "pw_arcface_mean" and grp == "noface":
                    continue
                d = S[(S.model == model) & (S.metric == metric) & (S.group == grp) & (S.ref_config == f"{m}16")].sort_values("steps")
                if d.empty:
                    continue
                ax.fill_between(d.steps, d.ci_lo, d.ci_hi, color=COLORS[model], alpha=0.13, lw=0)
                ax.plot(d.steps, d.value, color=COLORS[model], ls=ls, marker=mk, ms=6, lw=2, mec="white", mew=1.2,
                        label=f"{LABELS[model]}" + (f", {grp}" if metric == "pw_lpips_mean" else ""))
        ax.set_xscale("log", base=2)
        ax.set_xticks(xt)
        ax.set_xticklabels([str(x) for x in xt])
        ax.minorticks_off()
        ax.set_xlabel("sampling steps (candidate; reference = 16 steps of the same sampler)")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8.5)
    v = S[(S.config == REF) & (S.metric == "impostor_arcface_mean")]
    if len(v):
        axs[0].axhline(v.value.iloc[0], color=INK2, ls="--", lw=1.2)
        axs[0].text(0.98, v.value.iloc[0], "mean cosine between DIFFERENT people", ha="right", va="bottom", fontsize=8.5, color=INK2, transform=axs[0].get_yaxis_transform())
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw.csv")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    raw = pd.read_csv(a.raw)
    S = summarize(raw)
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    S.to_csv(out / "summary.csv", index=False)
    runs = sorted(set(S.run_id))
    first = "s1" if "s1" in runs else runs[0]
    plot(S, out / "curves.png", run_id=first)                  # stage-1 deliverable
    if "s2" in runs:
        plot(S, out / "curves_stage2.png", run_id="s2")
    if (S.metric == "pw_lpips_mean").any():
        plot_interstep(S[S.run_id == first], out / "curves_interstep.png")
    print(f"wrote {out/'summary.csv'} ({len(S)} rows) and {out/'curves.png'}")


if __name__ == "__main__":
    main()
