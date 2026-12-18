"""results/summary.csv -> results/tables.md (markdown tables pasted verbatim into README). No number is typed by hand."""
import sys

import pandas as pd

RUN = sys.argv[1] if len(sys.argv) > 1 else "s1"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/tables.md"
S = pd.read_csv("results/summary.csv")
S = S[S.run_id == RUN]          # one run per table: the same config name can exist in several runs
ORDER = [c for c in (["teacher_dpm50", "teacher_dpm50_rerun"] + [f"lcm_official_s{s}" for s in (1, 2, 4, 8, 16)] + [f"lcm_ours_portrait_s{s}" for s in (1, 2, 4, 8, 16)]
                     + [f"lcm_ours_neutral_s{s}" for s in (1, 2, 4, 8, 16)] + [f"dpm_baseline_s{s}" for s in (4, 8, 16)]) if c in set(S.config)]


def v(cfg, metric, grp, col="value", nd=3):
    d = S[(S.config == cfg) & (S.metric == metric) & (S.group == grp)]
    if d.empty or pd.isna(d[col].iloc[0]):
        return "–"
    return f"{d[col].iloc[0]:.{nd}f}"


def ci(cfg, metric, grp, nd=2):
    d = S[(S.config == cfg) & (S.metric == metric) & (S.group == grp)]
    if d.empty or pd.isna(d.ci_lo.iloc[0]):
        return ""
    return f" [{d.ci_lo.iloc[0]:.{nd}f}, {d.ci_hi.iloc[0]:.{nd}f}]"


def n(cfg, metric, grp):
    d = S[(S.config == cfg) & (S.metric == metric) & (S.group == grp)]
    return "–" if d.empty else str(int(d.n.iloc[0]))


out = []
out.append("### Latency (one fixed prompt+seed, 5 warm-up + 20 timed calls, batch 1, fp16, A100-40GB)\n")
out.append("| config | median, s | p25–p75, s | min–max, s | std, s | peak mem, GB |\n|---|---|---|---|---|---|")
for c in ORDER:
    out.append(f"| {c} | {v(c,'latency_median_s','all',nd=4)} | {v(c,'latency_p25_s','all',nd=4)}–{v(c,'latency_p75_s','all',nd=4)} | "
               f"{v(c,'latency_min_s','all',nd=4)}–{v(c,'latency_max_s','all',nd=4)} | {v(c,'latency_std_s','all',nd=4)} | {v(c,'peak_mem_gb','all',nd=2)} |")
out.append("\n### Faces (30 portrait prompts)\n")
out.append("| config | face detected, share [Wilson 95%] | det. score | ArcFace cos to teacher [boot 95%] | n both detected | identity rank-1 | n rank-1 | LPIPS [boot 95%] | CLIPScore |\n|---|---|---|---|---|---|---|---|---|")
for c in ORDER:
    out.append(f"| {c} | {v(c,'face_detect_rate','face',nd=2)}{ci(c,'face_detect_rate','face')} | {v(c,'face_det_score_mean','face',nd=3)} | "
               f"{v(c,'arcface_mean','face')}{ci(c,'arcface_mean','face')} | {n(c,'arcface_mean','face')} | {v(c,'id_rank1','face',nd=2)} | {n(c,'id_rank1','face')} | "
               f"{v(c,'lpips_mean','face')}{ci(c,'lpips_mean','face')} | {v(c,'clip_mean','face',nd=2)} |")
out.append("\n### No-people prompts (30)\n")
out.append("| config | LPIPS [boot 95%] | PSNR, dB (finite only) | CLIPScore | face detected (false positives), share |\n|---|---|---|---|---|")
for c in ORDER:
    out.append(f"| {c} | {v(c,'lpips_mean','noface')}{ci(c,'lpips_mean','noface')} | {v(c,'psnr_mean_finite','noface',nd=2)} | {v(c,'clip_mean','noface',nd=2)} | {v(c,'face_detect_rate','noface',nd=2)} |")
out.append("\n### Reference levels for ArcFace cosine (teacher images, different prompts = different people)\n")
out.append(f"- mean cosine between different people: {v('teacher_dpm50','impostor_arcface_mean','face')} ; 95th percentile: {v('teacher_dpm50','impostor_arcface_p95','face')} "
           f"(n pairs = {n('teacher_dpm50','impostor_arcface_mean','face')})")
if "teacher_dpm50_rerun" in set(S.config):
  out.append(f"- teacher vs. its own re-run: ArcFace cos {v('teacher_dpm50_rerun','arcface_mean','face')}, LPIPS {v('teacher_dpm50_rerun','lpips_mean','face')}, "
           f"identical images (PSNR = inf): {v('teacher_dpm50_rerun','psnr_n_identical','face',nd=0)} of 30 faces, {v('teacher_dpm50_rerun','psnr_n_identical','noface',nd=0)} of 30 no-people")
def pw(cand, ref, metric, grp="face"):
    d = S[(S.config == cand) & (S.ref_config == ref) & (S.metric == metric) & (S.group == grp)]
    return "–" if d.empty else f"{d.value.iloc[0]:.3f} (n={int(d.n.iloc[0])})" if metric == "pw_arcface_mean" else f"{d.value.iloc[0]:.3f}"


if (S.metric == "pw_lpips_mean").any():
    out.append("\n### Inter-step comparison (teacher-independent): candidate vs. a reference with more steps, same sampler\n")
    out.append("| candidate | reference | ArcFace cos, faces (n both detected) | LPIPS faces | LPIPS no-people |\n|---|---|---|---|---|")
    for fam, steps in (("lcm_official_s", (1, 2, 4, 8, 16)), ("dpm_baseline_s", (4, 8, 16))):
        for i, a in enumerate(steps):
            for b in steps[i + 1:]:
                ca, cb = f"{fam}{a}", f"{fam}{b}"
                out.append(f"| {ca} | {cb} | {pw(ca, cb, 'pw_arcface_mean')} | {pw(ca, cb, 'pw_lpips_mean')} | {pw(ca, cb, 'pw_lpips_mean', 'noface')} |")
if (S.metric == "paired_diff_face_detected").any():
    out.append("\n### Paired differences on the same 30 portrait prompts (A minus B; bootstrap 95% CI of the mean difference; the CI excluding 0 is the only reading of 'different')\n")
    out.append("| step | A vs B | face detected | ArcFace cos to teacher (n) | LPIPS | CLIPScore |\n|---|---|---|---|---|---|")

    def pd_(a, b, m):
        d = S[(S.config == a) & (S.ref_config == b) & (S.metric == f"paired_diff_{m}")]
        return "–" if d.empty else f"{d.value.iloc[0]:+.3f} [{d.ci_lo.iloc[0]:+.3f}, {d.ci_hi.iloc[0]:+.3f}]" + (f" (n={int(d.n.iloc[0])})" if m == "arcface_cos" else "")
    for st_ in (1, 2, 4, 8, 16):
        for an, bn in (("lcm_ours_portrait", "lcm_ours_neutral"), ("lcm_ours_portrait", "lcm_official"), ("lcm_ours_neutral", "lcm_official")):
            a, b = f"{an}_s{st_}", f"{bn}_s{st_}"
            out.append(f"| {st_} | {an.replace('lcm_','')} vs {bn.replace('lcm_','')} | {pd_(a,b,'face_detected')} | {pd_(a,b,'arcface_cos')} | {pd_(a,b,'lpips')} | {pd_(a,b,'clip_score')} |")
open(OUT, "w").write("\n".join(out) + "\n")
print(f"wrote {OUT} for run {RUN}")
