"""End-to-end latency of one pipeline call (text encoder + denoising loop + VAE decode + PIL conversion), batch 1, fp16."""
import subprocess
import time

from . import config as C
from .pipelines import generate


def gpu_state() -> str:
    """Clocks / temperature / power at the moment of the call: a throttled GPU would explain odd latency, so it goes in the log."""
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,power.draw,utilization.gpu", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # noqa: BLE001 - diagnostics only
        return f"nvidia-smi failed: {e!r}"


def measure(pipe, cfg: C.Config, prompt: str, seed: int, log, warmup: int = C.LATENCY_WARMUP, reps: int = C.LATENCY_REPS) -> list:
    """Returns [{'rep': 1..reps, 'latency_s': float, 'peak_mem_gb': float}, ...]. Warm-up calls are run but never recorded."""
    import torch
    log.info("latency %s: gpu before: %s", cfg.name, gpu_state())
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for i in range(warmup):
        t0 = time.perf_counter()
        generate(pipe, cfg, prompt, seed)
        torch.cuda.synchronize()
        log.info("latency %s: warmup %d/%d %.4fs (not recorded)", cfg.name, i + 1, warmup, time.perf_counter() - t0)
    rows = []
    for r in range(1, reps + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        generate(pipe, cfg, prompt, seed)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        rows.append({"rep": r, "latency_s": dt, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9})
        log.info("latency %s: rep %d/%d %.4fs", cfg.name, r, reps, dt)
    log.info("latency %s: gpu after: %s", cfg.name, gpu_state())
    return rows
