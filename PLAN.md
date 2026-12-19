# Plan: where few-step distillation of video diffusion breaks (Wan 2.1 T2V-1.3B)

Status as of 2026-12-18: code and offline tests are ready (`make test`, 35 passed). **No paid run has been made.** Waiting for the go-ahead.
All cost and time numbers below are **assumptions, not measurements**. The smoke run gives the real ones, and the plan will be recomputed after it.

## Students: what actually exists on Hugging Face (checked through the API on 2026-12-18)

| candidate | what it is | steps | license | status in the plan |
|---|---|---|---|---|
| `nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers` | flow-map distillation, **one checkpoint for any step count**, full weights (not a LoRA) | 1, 2, 4, 8, 16 | NVIDIA License: non-commercial research only | **main student**: the only one for which a "steps -> quality" curve makes sense |
| `FastVideo/FastWan2.1-T2V-1.3B-Diffusers` | DMD + sparse attention (VSA), full weights | 3 only (1000, 757, 522) | Apache-2.0 | **second point**: a single step budget; the step schedule is not verified (see risks) |
| `Perflow-Shuai/...NonAR-DMD-4Step-LoRA-r64-iter1600-Teacher14B` | LoRA r64, DMD, 14B teacher; intermediate checkpoint (1600 of 3000), experimental | 4 only | Apache-2.0 | **not included**: needs the LightX2V format, key mapping to diffusers unverified |
| `VisualGenMi/StepBridge-2step-LoRA` | LoRA, 2 steps, needs their code | 2 only | CC-BY-NC-SA | **not included**: own inference code, a single point |
| `lightx2v/Wan2.1-Distill-Loras` | 4-step LoRA | 4 | Apache-2.0 | **not applicable: 14B only** (checked the file list) |
| `gdhe17/Self-Forcing` | autoregressive (causal) | 4 | Apache-2.0 | **not applicable**: different architecture, not a drop-in |

Worth knowing: **I did not find an LCM-style LoRA that works for any step count on Wan 2.1 1.3B.** The published students are full-weight models, either with a fixed step count (DMD) or AnyFlow.
So "run at 1, 2, 4, 8, 16" is meaningful only for AnyFlow. DMD students at a step count they were not trained for are outside their recipe, and I do not run them (the schema has a `native` flag for that case).
Control (as in the SD experiment): the same Wan + UniPC + CFG at 4/8/16 steps without distillation. In SD it beat LCM on ArcFace, so I recommend keeping it.

## What is measured (everything goes to `results/raw.csv`)
Latency (3 warm-ups + 10 timed calls, median and spread, `cuda.synchronize`), peak VRAM, LPIPS/PSNR to the teacher on aligned frames, CLIPScore over frames, warp error (RAFT, with an occlusion mask), frame-to-frame LPIPS, ArcFace cosine between frame 0 and frames 8/16/32 (people), ghosting metrics (shift autocorrelation + spectral peak). The ghosting and warp metrics are checked offline on synthetic clips (`tests/test_temporal.py`), not yet on real Wan videos.
Deviations from the brief: RAFT runs on 240x416 frames (to save GPU time) and on every second pair; CLIPScore uses every 8th frame. All of it is recorded in `vdbench/config.py`.

## Cost and time (assumptions: H100 $3.95/h, teacher ~100 s per 480x832x81 video, 1 s per forward pass without CFG, 8 s fixed overhead, 6 s metrics)

| step | time | cost |
|---|---|---|
| **smoke**: 2 prompts x (teacher, AnyFlow at 1 and 4 steps, FastWan with both readings of the schedule) | ~13 min | ~$0.9 |
| Stage 1, generation + metrics, 40 prompts: teacher (+ rerun on 8) + AnyFlow x5 + FastWan | ~2.9 h | ~$11 |
| same + undistilled control (4/8/16 steps with CFG) | +1.1 h | +$4.3 |
| latency of every config in one session | ~1 h | ~$3.7 |
| **Stage 1 total** | **~5 h** | **~$16-19** |

**This is above the $10 target.** Ways to fit: drop the control (-$4.3), cut to 10+10 prompts (almost half the cost, but the brief asks for 40), reduce latency repeats. To be decided after the smoke run, when the real seconds per video are known.
Stage 2 (rough estimate): precomputing latents + 2000 training steps at 256p x 33 frames is about $5-8, the re-evaluation about $5-8. With Stage 1 that is about $30, so the $25 warning will fire in Stage 2.

## Risks and what is not verified
1. **FastWan schedule: resolved by reading the source** (FastVideo `wan/stages/dmd.py`, `models/utils.py`, `scheduling_flow_match_euler_discrete.py`). The sampler calls the model with timestep `t` and looks `sigma` up in a table whose `timesteps = sigmas * 1000`, so `sigma = t/1000` for any flow shift: the "raw" reading is correct and the "shifted" variant was dropped. Not tested: bit-for-bit equality with FastVideo's own pipeline (our loop is a re-implementation).
2. **AnyFlow: resolved.** The adapter now uses diffusers' native `AnyFlowPipeline` (the weights repo declares it). NVLabs' code is not used any more: its pipeline passes an `is_causal` argument that diffusers' `AnyFlowTransformer3DModel.forward` does not accept.
3. **Versions.** The lock comes from `uv pip compile`. AnyFlow needs `diffusers>=0.39.0` (the repo's own requirements say 0.38.0, which lacks the scheduler and the pipeline). Anything else incompatible: we stop and discuss, no trial and error.
4. **AnyFlow license:** non-commercial research only. Fine for a write-up or a repository, not for a product.
5. **Stage 2 data.** The known candidate `FastVideo/Wan-Syn_77x448x832_600k` is **synthetic latents generated by Wan itself**, not real video. Using it means distilling on teacher data, and the README will say so. I have not yet searched for real video-text pairs (licenses, size); that needs a discussion first.
6. **Pixel metrics at few steps are weak**, which is why the frame contact sheets are mandatory and the final verdict is yours.

## Decision: Stage 2 is full-weight distillation (decided by the user, 2026-12-18)
Stage 2 trains the whole 1.3B model (initialised from the teacher), not a LoRA. This replaces the "rank-64 LoRA" line of the original brief. Stage 1 is unaffected (it only evaluates published students).
Consequences, none of them measured yet:
- Memory: trainable student + EMA target + frozen teacher, AdamW state in fp32. Estimated ~25-30 GB plus activations; fits an 80 GB H100 at 256p x 33 frames with gradient checkpointing.
- Cost: the budget cannot reproduce what AnyFlow / FastWan did (FastWan: 768 H200 GPU-hours). A short full-weight run of 1000-2000 steps shows at best a partial effect, and it may not be visible at 1 step. This is stated up front so a weak result is not read as a method failure.
- Method (recommendation, not yet implemented): full-weight consistency distillation, initialised from the teacher, EMA target, CFG-augmented teacher ODE step, trained at low resolution on precomputed latents and text embeddings. DMD needs a third trainable network and is unstable at this budget.
- Data candidates (HF API, 2026-12-18): `nkp37/OpenVid-1M` is real video with captions, CC-BY-4.0 on the card (individual videos come from other sources; the card says it is for research). `FastVideo/Wan-Syn_77x448x832_600k` is synthetic Wan latents with no license on the card, i.e. teacher data, not real video. Nothing is downloaded yet; which one to use is still the user's call.

## Stage 3: NVFP4 (decided by the user, 2026-12-18)
After the full-weight distillation of Stage 2, quantise the distilled student to NVFP4 (quantization-aware distillation: fake-quant linear layers while distilling from the bf16 teacher). Kept as a separate stage so a failure can be attributed to *steps* or to *4-bit precision*, not to both at once. The comparison grid is 2x2: {50-step teacher, few-step student} x {bf16, NVFP4}, including post-training quantisation of the teacher as the quantisation-only control.
- Prior art (HF API, 2026-12-18): `FastVideo/FastWan-QAD-1.3B` (3 steps, NVFP4 linears + SageAttention3 FP4, Apache-2.0, aimed at RTX 5090, training code "coming soon") and an FP8 variant. They need FastVideo's own kernels; compatibility with a B200 is not verified.
- Real NVFP4 speed can only be measured on Blackwell (B200); fake-quant training and quality evaluation can run on an H100. The B200 price on Modal is not checked and is not in the estimates.

## Smoke runs so far (measured, not assumed)
| run | what happened | cost (assumed price) |
|---|---|---|
| smoke1 #1 | image built; teacher video generated; **evaluation crashed**: RAFT flow at 240x416 applied to 480x832 frames. Fixed, regression test added | $0.16 |
| smoke1 #2 | teacher OK on both prompts; evaluation OK on GPU (RAFT, LPIPS, CLIP, faces); **AnyFlow adapter failed to import** (below) | $0.27 |

Measured on the H100 (n = 2 videos, so a first calibration, not a distribution): teacher generation **116.0 s and 101.0 s** per 480x832x81 video at 50 steps with CFG (~1.95 s per step), evaluation **3.8 s and 2.8 s** per video. The assumptions in the cost table (100 s and 6 s) were close for generation and too high for evaluation. Student speeds are still unmeasured.

| smoke2 #3 | diffusers 0.39.0, NVLabs adapter: AnyFlow import passed, then `TypeError ... unexpected keyword argument 'is_causal'` | $0.28 |
| smoke2 #4 | native `AnyFlowPipeline`: **all 5 configs x 2 prompts completed**, 25 rows in `raw.csv` (smoke data, to be rebuilt by the real run) | $0.17 |

Cumulative ledger: about $0.88 of $40 (assumed price).

**Measured on the smoke run (n = 2 prompts, a calibration, not a distribution).** Generation seconds per video: AnyFlow 1 step 3.4, 4 steps 6.5; FastWan 3 steps 6.8; teacher 99-113 (50 steps with CFG). The first video of a family also pays model loading (AnyFlow 17.9 s, FastWan 24.9 s once); the real run loads each family once. Evaluation 3.7-6.0 s per video. Students are therefore about 15-30x cheaper than the teacher, and the cost of Stage 1 is the teacher.

**Re-estimate of Stage 1 from these seconds** (rough; AnyFlow 2/8/16 steps interpolated from 1 and 4): per prompt about 105 s teacher + 46 s AnyFlow (5 step counts) + 7 s FastWan + ~40 s evaluation = ~200 s, so 40 prompts = ~2.2 h, plus 8 teacher reruns (~0.25 h) = ~2.4 h = **~$9.5**; the undistilled control adds ~0.8 h = ~$3; latency ~$2-4. This is **inside the $10 target without the control, about $13-16 with it and latency**.

## Stage 1 run log (run_id `s1`, 2026-12-18 to 2026-12-19)
Facts only; the numbers live in `results/raw.csv` (rows of run `s1`: 408 quality + 612 identity = 1020; 11 configs x 40 prompts; teacher rerun on 8 prompts).

| when (UTC) | what | cost (assumed price) |
|---|---|---|
| 12-18 13:15-13:33 | attached `modal run`, 11 teacher videos, stopped by me to move to `--detach` | $1.41 |
| 12-18 13:33-13:58 | `--detach` with `.remote()`: the laptop lost internet, the client crashed in its ledger sync, **Modal cancelled the function** (detach keeps only the last *spawned* call alive). 7 more teacher videos, then lost time (~6 h wall clock, not money) | $0.93 |
| 12-18 20:07-22:47 | `make run-bg` (`.spawn()`, client gone): resumed 18 done videos, finished the remaining **390** in 9554 s, no errors in the log | $10.48 |

Ledger after Stage 1: **$13.70 of $40** (price assumed, not billed); the $25 warning line was not crossed. Estimate before the run: $12-13 for the same scope.
Lesson recorded in the code (`run_bg`, `make run-bg`, `make collect`): never rely on `.remote()` plus `--detach` for a long run.

Seen while collecting (not conclusions; the contact sheets and the motion pass come first):
- `teacher_wan50_rerun` has LPIPS 0.000 to the teacher: the same seed reproduces the video exactly, so the noise floor from reruns is zero, not a spread. It cannot be used as an error bar.
- PSNR/LPIPS of every student to the teacher are poor (PSNR about 10), as in the smoke run: students draw a different video, not an approximation of the teacher's. Pixel distance to the teacher is not a quality measure here.
- Face identity over time (ArcFace) is *higher* for AnyFlow at 2-16 steps than for the teacher itself. By the rule "consistency up, motion down = artifact, not improvement" this must be checked with the flow-norm pass (`make` target not yet added: `modal run modal_app.py::motion_run --confirm --run-id s1`, ~$1-2, awaiting your go) before it is read as an improvement.
- `face_first` (a face was found in frame 0) is 0.65 for `wan_baseline_s4` and 0.95 for `anyflow_s1` / `fastwan_s3`: some few-step videos have no detectable face, and their identity rows are missing, not zero.

## Next
1. Your look at the Stage 1 contact sheets (to build: videos are on the volume, `modal volume get distill-video-vol runs/s1/videos results/runs/s1/videos`, ~400 mp4; then `python -m vdbench.grids`).
2. Motion pass (flow norm mean/quantiles, student/teacher ratio, `suspect_static` flag), ~$1-2: needs your go.
3. Latency in one session, ~$2-4: needs your go.
4. Analysis: `results/curves.png`, `results/grids/`, README with numbers only from `raw.csv`.
