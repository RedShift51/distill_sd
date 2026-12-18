# Index of all runs (UTC; cost = estimate from results/cost_ledger.csv at an ASSUMED $2.10/h for A100-40GB; the Modal dashboard is the source of truth)

| run | what | outcome | est. cost | main log |
|---|---|---|---|---|
| smoke1 | stage-1 smoke | FAILED: `load_lora_weights` offline needs `weight_name` (my bug, fixed) | $0.02 | (log overwritten) |
| smoke2 | stage-1 smoke | OK, 103 rows | $0.09 | (log overwritten) |
| s1 | stage 1 full: teacher + rerun + LCM 1..16 + DPM baseline | OK, 7539 rows, 635 s | $0.42 | logs/launch_s1.log, logs/run_s1.log |
| s1-pairwise | inter-step comparison (CPU) | OK, +780 rows | $0.16 (GPU-rate upper bound) | logs/launch_s1_pairwise.log |
| s2-prepcheck | CPU read test of FFHQ/COCO | OK | $0.01 | logs/launch_s2_prepcheck.log |
| s2-prep | caches: 12000 FFHQ + 16000 COCO | OK, 850 s | $0.50 | logs/launch_s2_prep.log, logs/prep.log |
| s2-train smoke_portrait (30 st.) | throughput / memory | OK 1.17 s/step, 16.3 GB; checkpoint in WRONG key format | $0.04 | logs/launch_s2_train_smoke.log |
| s2-loadcheck #1 | diffusers loads our LoRA? | FAILED: keys prefixed `base_model.model.` (fixed + regression test) | $0.01 | logs/launch_s2_loadcheck_attempt1_FAILED_keys_prefix.log |
| s2-train smoke2_portrait (30 st.) | retrain after fix | OK | $0.04 | logs/launch_s2_train_smoke2.log |
| s2-loadcheck #2 | load check after fix | OK: 278 LoRA layers (= official), output differs from base | $0.02 | logs/launch_s2_loadcheck2.log, loadcheck/ |
| s2-train portrait (2000 st.) | 75% FFHQ + 25% COCO | OK, 2422 s | $1.42 | logs/launch_s2_train_portrait.log, logs/train_portrait.log |
| s2-train neutral (2000 st.) | 100% COCO | OK, 2414 s | $1.41 | logs/launch_s2_train_neutral.log, logs/train_neutral.log |
| s2-eval attempt 1 | stage-2 eval | client lost network -> app stopped -> container killed after ~22 min (partial shards) | $0.77 | logs/launch_s2_eval_attempt1_FAILED.log |
| s2-eval attempts 2, 3 | stage-2 eval retries | FAILED: client offline (container ran ~2 min, then none); ledger wall clock wrongly showed $12.2 -> corrected by ADJUST rows | ~$0.1 real | logs/launch_s2_eval_attempt{2,3}_FAILED.log |
| s2 (rerun, --detach) | stage-2 eval, latency re-measured in ONE session | OK, 12114 rows, 535 s | $0.32 | logs/launch_s2_eval_rerun_detached.log, logs/run_s2.log |

Cumulative estimate (ledger, after the documented adjustment): $5.39 of $15.

## Data files
- results/raw.csv = raw_s1.csv + raw_s1_pairwise.csv + raw_s2.csv (20433 rows), schema in bench/schema.py
- results/summary.csv (all aggregates), tables.md (stage 1), tables_s2.md (stage 2), curves*.png
- results/logs/s2_partial_latency_two_sessions/ = DISCARDED latency shards from two different hosts (kept for the record)
- results/logs/cost_ledger_BEFORE_adjustment.csv = ledger before the correction rows
- Modal volume `distill-sd-vol`: runs/{s1,s2}/images (all generated PNGs), data/ (caches), ckpt/{portrait,neutral}/final (our LoRAs)
