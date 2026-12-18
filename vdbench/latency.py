"""Latency of one full call (text encoder + denoising + VAE decode), batch 1, bf16.
3 warm-ups (not recorded) + 10 timed reps, `cuda.synchronize` around each."""

import time

from . import config as C


def measure(generate_fn, cfg, prompt, log, warmup=C.LATENCY_WARMUP, reps=C.LATENCY_REPS, clock=time.perf_counter, sync=None) -> list:
    import torch

    sync = sync or torch.cuda.synchronize
    sync()
    torch.cuda.reset_peak_memory_stats()
    for i in range(warmup):
        generate_fn(cfg, prompt)
        sync()
        log.info("latency %s: warmup %d/%d (not recorded)", cfg.name, i + 1, warmup)
    rows = []
    for r in range(1, reps + 1):
        sync()
        t0 = clock()
        generate_fn(cfg, prompt)
        sync()
        dt = clock() - t0
        rows.append({"rep": r, "latency_s": dt, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9})
        log.info("latency %s: rep %d/%d %.3fs", cfg.name, r, reps, dt)
    return rows
