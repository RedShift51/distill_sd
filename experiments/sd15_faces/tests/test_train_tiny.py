"""CPU unit tests of the LCM-LoRA training code on a tiny random UNet (needs .venv-torch; skipped if torch is missing)."""
import copy
import logging
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench import train_lcm_lora as T  # noqa: E402
from bench.lcm_math import DDIMSolver, scalings_for_boundary_conditions  # noqa: E402

LOG = logging.getLogger("t")


def tiny_models(seed=0):
    from diffusers import UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel
    torch.manual_seed(seed)
    unet = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4, layers_per_block=1, block_out_channels=(32, 64),
                                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                                cross_attention_dim=32, attention_head_dim=4, norm_num_groups=8)
    te = CLIPTextModel(CLIPTextConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, vocab_size=49408, max_position_embeddings=77))
    betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2
    return unet, te, torch.cumprod(1 - betas, 0).numpy()


class FakeData:
    def __init__(self, n=10):
        g = np.random.default_rng(0)
        self.lp = g.normal(size=(n, 8, 8, 8)).astype(np.float32)
        self.ids = g.integers(0, 49000, size=(n, 77))

    def __len__(self):
        return len(self.lp)

    def get(self, pos, device):
        return torch.from_numpy(self.lp[pos]), torch.from_numpy(self.ids[pos]).long()


def cfg(tmp, steps, **kw):
    return T.TrainConfig(name="t", mix_path="", data_dir="", out_dir=str(tmp), max_steps=steps, micro_bs=2, accum=2, rank=4, alpha=4, amp="none",
                         ckpt_every=3, log_every=1, extra={"uncond_ids": [49406] + [49407] * 76}, **kw)


def test_sample_position_is_permutation_and_deterministic():
    n = 7
    for epoch in range(3):
        got = [T.sample_position(epoch * n + j, n, 5) for j in range(n)]
        assert sorted(got) == list(range(n))
    assert [T.sample_position(i, n, 5) for i in range(20)] == [T.sample_position(i, n, 5) for i in range(20)]
    assert [T.sample_position(i, n, 5) for i in range(n)] != [T.sample_position(i, n, 6) for i in range(n)]


def test_boundary_conditions_and_solver():
    cs, co = scalings_for_boundary_conditions(torch.tensor([0.0]))
    assert cs.item() == pytest.approx(1.0) and co.item() == pytest.approx(0.0)
    _, _, ac = tiny_models()
    s = DDIMSolver(ac, 1000, 50)
    assert s.ddim_timesteps[0].item() == 19 and s.ddim_timesteps[-1].item() == 999 and len(s.ddim_timesteps) == 50
    assert s.ddim_alpha_cumprods_prev[0].item() == pytest.approx(ac[0])


def test_teacher_equals_student_at_init_and_only_lora_trains(tmp_path):
    unet, te, ac = tiny_models()
    base = copy.deepcopy(unet)
    peft_unet, te, _ = T.build_models(cfg(tmp_path, 1), torch.device("cpu"), unet, te, ac)
    z, t, e = torch.randn(2, 4, 8, 8), torch.tensor([10, 500]), torch.randn(2, 77, 32)
    with torch.no_grad():
        student = peft_unet(z, t, encoder_hidden_states=e).sample
        with peft_unet.disable_adapter():
            teacher = peft_unet(z, t, encoder_hidden_states=e).sample
        ref = base(z, t, encoder_hidden_states=e).sample
    assert torch.allclose(student, teacher, atol=1e-5) and torch.allclose(teacher, ref, atol=1e-5)     # LoRA B starts at 0
    trainable = {n for n, p in peft_unet.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in n for n in trainable)
    assert all(p.dtype == torch.float32 for n, p in peft_unet.named_parameters() if p.requires_grad)


def run(tmp, steps, seed_models=0):
    return T.train(cfg(tmp, steps), LOG, models=tiny_models(seed_models), data=FakeData())


def test_train_runs_and_lora_moves(tmp_path):
    final = run(tmp_path, 4)
    from safetensors.torch import load_file
    sd = load_file(Path(final) / "pytorch_lora_weights.safetensors")
    assert sd and all(k.startswith("unet.") for k in sd)
    assert any(v.abs().max() > 0 for k, v in sd.items() if "lora_B" in k)           # B left zero => nothing was learned
    rows = (tmp_path / "train_log.csv").read_text().strip().splitlines()
    assert len(rows) == 1 + 4 and all(np.isfinite(float(r.split(",")[1])) for r in rows[1:])


def test_resume_gives_identical_result(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    run(a, 6)                                                    # uninterrupted
    c = cfg(b, 3)
    T.train(c, LOG, models=tiny_models(), data=FakeData())       # first half, ends at step 3 (final ckpt)
    for p in list(b.glob("final")):
        import shutil
        shutil.rmtree(p)
    T.train(cfg(b, 6), LOG, models=tiny_models(), data=FakeData())   # resumes from step_3
    from safetensors.torch import load_file
    A, B = load_file(a / "final" / "pytorch_lora_weights.safetensors"), load_file(b / "final" / "pytorch_lora_weights.safetensors")
    assert A.keys() == B.keys()
    assert all(torch.allclose(A[k], B[k], atol=1e-6) for k in A)
    log_steps = [int(r.split(",")[0]) for r in (b / "train_log.csv").read_text().strip().splitlines()[1:]]
    assert log_steps == [1, 2, 3, 4, 5, 6]                       # second session continued at 4, did not restart


def test_saved_lora_loads_with_diffusers_loader_and_matches_student(tmp_path):
    """The check that the Modal load test exposed: the file we save must load through diffusers' own loader and reproduce the student."""
    from diffusers import StableDiffusionPipeline
    from peft.utils import set_peft_model_state_dict
    final = run(tmp_path, 4)
    sd, alphas = StableDiffusionPipeline.lora_state_dict(final, weight_name="pytorch_lora_weights.safetensors")
    assert not any(k.startswith("base_model") for k in sd)
    fresh_unet, _, _ = tiny_models()                                       # identical base weights (same seed)
    StableDiffusionPipeline.load_lora_into_unet(sd, alphas, fresh_unet)     # raises if keys do not match the module tree
    n_loaded = sum(1 for _, m in fresh_unet.named_modules() if hasattr(m, "lora_A"))
    assert n_loaded > 0
    # reference student: base + the peft state saved in the checkpoint
    st = torch.load(Path(final) / "trainer_state.pt", map_location="cpu", weights_only=False)
    ref_unet, te, ac = tiny_models()
    peft_unet, _, _ = T.build_models(cfg(tmp_path / "x", 1), torch.device("cpu"), ref_unet, te, ac)
    set_peft_model_state_dict(peft_unet, st["peft_state"])
    z, t, e = torch.randn(2, 4, 8, 8), torch.tensor([10, 500]), torch.randn(2, 77, 32)
    with torch.no_grad():
        a = fresh_unet(z, t, encoder_hidden_states=e).sample
        b = peft_unet(z, t, encoder_hidden_states=e).sample
        base = tiny_models()[0](z, t, encoder_hidden_states=e).sample
    assert torch.allclose(a, b, atol=1e-5), float((a - b).abs().max())
    assert not torch.allclose(a, base, atol=1e-5)                          # the adapter really changes the output
    n_peft = sum(1 for _, m in peft_unet.named_modules() if hasattr(m, "lora_A"))
    assert n_loaded == n_peft


def test_alpha_must_equal_rank(tmp_path):
    c = cfg(tmp_path, 1)
    c.alpha = 8
    with pytest.raises(ValueError):
        T.train(c, LOG, models=tiny_models(), data=FakeData())
