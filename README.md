# Where few-step distillation of video diffusion breaks (Wan 2.1 T2V-1.3B)

**Status: preparation. There are no measurements yet**: `results/raw.csv` does not exist, and every number in this README will come from it and nothing else. Plan, candidate students and cost estimate: [PLAN.md](PLAN.md).

The previous experiment (SD 1.5 + LCM-LoRA on faces, both stages done) is archived in [experiments/sd15_faces](experiments/sd15_faces/README.md).

```
make test              # offline unit tests of the harness (no GPU, no network)
make smoke CONFIRM=1   # paid; only after the go-ahead, see the Makefile
```

Layout: `vdbench/` (config, schema, metrics, runner, pipeline adapters), `modal_app.py` (image and launcher on an H100), `prompts.json` (40 prompts: 20 people, 20 scenes), `tests/`.
