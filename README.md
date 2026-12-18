# Where few-step distillation of video diffusion breaks (Wan 2.1 T2V-1.3B)

**Status: preparation. There are no measurements yet**: `results/raw.csv` does not exist, and every number in this README will come from it and nothing else. Plan, candidate students and cost estimate: [PLAN.md](PLAN.md).

The previous experiment (SD 1.5 + LCM-LoRA on faces, both stages done) is archived in [experiments/sd15_faces](experiments/sd15_faces/README.md).

## Tutorial notebooks

Two notebooks walk through the experiments step by step, so that someone new can read them and understand what was done and why. They run **offline, without a GPU**, and are saved with their outputs, so you can also just read them on GitHub.

| notebook | what it covers | numbers |
|---|---|---|
| [`notebooks/01_sd15_lcm_lora_faces.ipynb`](notebooks/01_sd15_lcm_lora_faces.ipynb) | the finished SD 1.5 + LCM-LoRA experiment: teacher/student idea, protocol, how a student is built, metrics and the "same person" reference level, where quality breaks, our own LoRAs on portraits vs neutral data, negative results, how to reproduce | **real**: computed on opening from the committed `experiments/sd15_faces/results/` |
| [`notebooks/02_wan21_video_distillation.ipynb`](notebooks/02_wan21_video_distillation.ipynb) | the Wan 2.1 video experiment: what changes for video, which students exist, protocol, the few-step sampler, each video metric, the resumable runner, the cost guard, Stage 2 | **none for Wan yet**: the metrics are demonstrated on *synthetic* clips and labelled as such; the last cell fills itself in once `results/raw.csv` exists |

To run them: `uv pip install pandas matplotlib numpy torch jupyterlab`, then `jupyter lab notebooks/`. `make test` also executes both notebooks (they are skipped if the Jupyter tooling is missing), so they cannot silently go stale.

```
make test              # offline unit tests of the harness (no GPU, no network)
make smoke CONFIRM=1   # paid; only after the go-ahead, see the Makefile
```

Layout: `vdbench/` (config, schema, metrics, runner, pipeline adapters), `modal_app.py` (image and launcher on an H100), `pins.py` (pinned model revisions), `prompts.json` (40 prompts: 20 people, 20 scenes), `notebooks/` (tutorials), `tests/`.
