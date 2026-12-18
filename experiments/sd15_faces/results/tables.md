### Latency (one fixed prompt+seed, 5 warm-up + 20 timed calls, batch 1, fp16, A100-40GB)

| config | median, s | p25–p75, s | min–max, s | std, s | peak mem, GB |
|---|---|---|---|---|---|
| teacher_dpm50 | 1.6105 | 1.5989–1.6133 | 1.5924–1.6307 | 0.0114 | 5.12 |
| teacher_dpm50_rerun | 1.5920 | 1.5790–1.6012 | 1.5696–1.6411 | 0.0197 | 5.12 |
| lcm_official_s1 | 0.0875 | 0.0858–0.0889 | 0.0833–0.0926 | 0.0026 | 5.12 |
| lcm_official_s2 | 0.1186 | 0.1180–0.1224 | 0.1147–0.1247 | 0.0030 | 5.12 |
| lcm_official_s4 | 0.1858 | 0.1832–0.1878 | 0.1797–0.1913 | 0.0035 | 5.12 |
| lcm_official_s8 | 0.3136 | 0.3124–0.3218 | 0.3090–0.3275 | 0.0055 | 5.12 |
| lcm_official_s16 | 0.5712 | 0.5686–0.5744 | 0.5641–0.5847 | 0.0051 | 5.12 |
| dpm_baseline_s4 | 0.1846 | 0.1824–0.1876 | 0.1805–0.1903 | 0.0030 | 5.12 |
| dpm_baseline_s8 | 0.3074 | 0.3038–0.3105 | 0.3012–0.3159 | 0.0042 | 5.12 |
| dpm_baseline_s16 | 0.5500 | 0.5477–0.5559 | 0.5454–0.5687 | 0.0058 | 5.12 |

### Faces (30 portrait prompts)

| config | face detected, share [Wilson 95%] | det. score | ArcFace cos to teacher [boot 95%] | n both detected | identity rank-1 | n rank-1 | LPIPS [boot 95%] | CLIPScore |
|---|---|---|---|---|---|---|---|---|
| teacher_dpm50 | 0.90 [0.74, 0.97] | 0.777 | 1.000 [1.00, 1.00] | 27 | 1.00 | 27 | 0.000 [0.00, 0.00] | 28.75 |
| teacher_dpm50_rerun | 0.90 [0.74, 0.97] | 0.777 | 1.000 [1.00, 1.00] | 27 | 1.00 | 27 | 0.000 [0.00, 0.00] | 28.75 |
| lcm_official_s1 | 0.63 [0.46, 0.78] | 0.725 | 0.156 [0.11, 0.21] | 19 | 0.58 | 19 | 0.556 [0.51, 0.60] | 25.00 |
| lcm_official_s2 | 0.73 [0.56, 0.86] | 0.787 | 0.148 [0.11, 0.19] | 22 | 0.55 | 22 | 0.530 [0.48, 0.57] | 27.30 |
| lcm_official_s4 | 0.87 [0.70, 0.95] | 0.784 | 0.125 [0.09, 0.17] | 26 | 0.42 | 26 | 0.559 [0.52, 0.60] | 27.25 |
| lcm_official_s8 | 0.93 [0.79, 0.98] | 0.781 | 0.083 [0.05, 0.12] | 27 | 0.37 | 27 | 0.611 [0.57, 0.65] | 26.24 |
| lcm_official_s16 | 0.93 [0.79, 0.98] | 0.773 | 0.086 [0.05, 0.12] | 27 | 0.26 | 27 | 0.674 [0.64, 0.71] | 25.74 |
| dpm_baseline_s4 | 0.93 [0.79, 0.98] | 0.740 | 0.242 [0.18, 0.31] | 26 | 0.65 | 26 | 0.506 [0.47, 0.54] | 27.30 |
| dpm_baseline_s8 | 0.87 [0.70, 0.95] | 0.796 | 0.385 [0.30, 0.48] | 26 | 0.85 | 26 | 0.348 [0.31, 0.39] | 28.15 |
| dpm_baseline_s16 | 0.93 [0.79, 0.98] | 0.780 | 0.590 [0.49, 0.69] | 27 | 0.93 | 27 | 0.213 [0.17, 0.26] | 28.74 |

### No-people prompts (30)

| config | LPIPS [boot 95%] | PSNR, dB (finite only) | CLIPScore | face detected (false positives), share |
|---|---|---|---|---|
| teacher_dpm50 | 0.000 [0.00, 0.00] | – | 29.04 | 0.00 |
| teacher_dpm50_rerun | 0.000 [0.00, 0.00] | – | 29.04 | 0.00 |
| lcm_official_s1 | 0.586 [0.55, 0.62] | 13.81 | 26.77 | 0.00 |
| lcm_official_s2 | 0.578 [0.54, 0.61] | 13.01 | 27.97 | 0.00 |
| lcm_official_s4 | 0.602 [0.57, 0.63] | 11.77 | 27.40 | 0.00 |
| lcm_official_s8 | 0.662 [0.64, 0.69] | 10.17 | 26.47 | 0.00 |
| lcm_official_s16 | 0.725 [0.70, 0.75] | 8.88 | 26.18 | 0.00 |
| dpm_baseline_s4 | 0.558 [0.52, 0.60] | 13.96 | 28.78 | 0.00 |
| dpm_baseline_s8 | 0.366 [0.33, 0.40] | 16.11 | 29.30 | 0.00 |
| dpm_baseline_s16 | 0.191 [0.16, 0.22] | 20.28 | 29.26 | 0.00 |

### Reference levels for ArcFace cosine (teacher images, different prompts = different people)

- mean cosine between different people: 0.021 ; 95th percentile: 0.120 (n pairs = 702)
- teacher vs. its own re-run: ArcFace cos 1.000, LPIPS 0.000, identical images (PSNR = inf): 30 of 30 faces, 30 of 30 no-people

### Inter-step comparison (teacher-independent): candidate vs. a reference with more steps, same sampler

| candidate | reference | ArcFace cos, faces (n both detected) | LPIPS faces | LPIPS no-people |
|---|---|---|---|---|
| lcm_official_s1 | lcm_official_s2 | 0.218 (n=19) | 0.322 | 0.361 |
| lcm_official_s1 | lcm_official_s4 | 0.064 (n=19) | 0.465 | 0.514 |
| lcm_official_s1 | lcm_official_s8 | 0.052 (n=19) | 0.557 | 0.617 |
| lcm_official_s1 | lcm_official_s16 | 0.031 (n=19) | 0.650 | 0.709 |
| lcm_official_s2 | lcm_official_s4 | 0.239 (n=22) | 0.333 | 0.392 |
| lcm_official_s2 | lcm_official_s8 | 0.187 (n=22) | 0.478 | 0.557 |
| lcm_official_s2 | lcm_official_s16 | 0.105 (n=22) | 0.591 | 0.670 |
| lcm_official_s4 | lcm_official_s8 | 0.281 (n=26) | 0.363 | 0.462 |
| lcm_official_s4 | lcm_official_s16 | 0.211 (n=26) | 0.527 | 0.621 |
| lcm_official_s8 | lcm_official_s16 | 0.306 (n=28) | 0.403 | 0.510 |
| dpm_baseline_s4 | dpm_baseline_s8 | 0.295 (n=26) | 0.404 | 0.461 |
| dpm_baseline_s4 | dpm_baseline_s16 | 0.238 (n=27) | 0.477 | 0.522 |
| dpm_baseline_s8 | dpm_baseline_s16 | 0.407 (n=26) | 0.298 | 0.321 |
