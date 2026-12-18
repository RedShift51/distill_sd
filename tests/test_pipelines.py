import numpy as np
import pytest

from vdbench import config as C
from vdbench import pipelines
from vdbench.pipelines import _to_uint8, fastwan_sigmas


def test_to_uint8_scales_rounds_and_clips_floats():
    out = _to_uint8(np.array([-0.5, 0.0, 0.5, 1.0, 2.0]))
    assert out.dtype == np.uint8 and out.tolist() == [0, 0, 128, 255, 255]


def test_to_uint8_leaves_uint8_untouched():
    a = np.array([0, 7, 255], np.uint8)
    assert _to_uint8(a) is a or (_to_uint8(a) == a).all()


def test_fastwan_sigmas_shifted_matches_the_closed_form():
    sh = fastwan_sigmas("shifted", shift=3.0)
    s = 0.757
    assert sh[1] == pytest.approx(3 * s / (1 + 2 * s))
    assert len(sh) == len(C.FASTWAN_DMD_STEPS) and all(0 < v <= 1 for v in sh)


def test_fastwan_sigmas_shift_one_is_identity():
    assert fastwan_sigmas("shifted", shift=1.0) == pytest.approx(fastwan_sigmas("raw"))


class FakeFamily:
    built = []

    def __init__(self, path):
        FakeFamily.built.append((type(self).__name__, path))

    def generate(self, cfg, prompt):
        return (type(self).__name__, cfg.name, prompt["id"])


def make_family(name):
    return type(name, (FakeFamily,), {})


@pytest.fixture
def router(monkeypatch):
    FakeFamily.built = []
    monkeypatch.setattr(pipelines, "WanBase", make_family("WanBase"))
    monkeypatch.setattr(pipelines, "AnyFlow", make_family("AnyFlow"))
    monkeypatch.setattr(pipelines, "FastWan", make_family("FastWan"))
    return pipelines.Router({"wan_base": "/p/wan", "anyflow": "/p/any", "fastwan": "/p/fast"})


def cfg(name, family):
    return C.Config(name, family, 1, 1.0)


def test_router_loads_a_family_once_and_reuses_it(router):
    for i in range(3):
        out = router.generate(cfg("a", "anyflow"), {"id": f"p{i}"})
    assert out == ("AnyFlow", "a", "p2") and FakeFamily.built == [("AnyFlow", "/p/any")]


def test_router_switches_families_and_gives_each_its_own_path(router):
    router.generate(cfg("t", "wan_base"), {"id": "p"})
    router.generate(cfg("a", "anyflow"), {"id": "p"})
    router.generate(cfg("f", "fastwan"), {"id": "p"})
    router.generate(cfg("t2", "wan_base"), {"id": "p"})
    assert [b[1] for b in FakeFamily.built] == ["/p/wan", "/p/any", "/p/fast", "/p/wan"]


def test_router_unknown_family_fails(router):
    with pytest.raises(KeyError):
        router.generate(cfg("x", "nope"), {"id": "p"})


def test_router_shifted_fastwan_uses_the_fastwan_weights_in_shifted_mode(router, monkeypatch):
    made = []
    monkeypatch.setattr(pipelines, "FastWan", lambda path, mode=None: made.append((path, mode)) or make_family("FastWan")(path))
    router.generate(cfg("fastwan_s3_shifted", "fastwan_shifted"), {"id": "p"})
    assert made[0][0] == "/p/fast"


# ---- the DMD sampler arithmetic ----------------------------------------------------------------------------------
def seeded_noise(shape, seed=0):
    import torch

    g = torch.Generator().manual_seed(seed)
    return lambda: torch.randn(shape, generator=g)


def exact_velocity(x_star):
    """The velocity of a perfect model whose clean sample is x_star: from x_t = (1-s)*x_star + s*eps, v = eps - x_star."""
    return lambda x, s: (x - (1 - s) * x_star) / s - x_star


def test_dmd_sample_recovers_the_clean_sample_for_a_perfect_model_whatever_the_schedule():
    torch = pytest.importorskip("torch")
    x_star = torch.randn(1, 4, 3, 5, 5)
    for sigmas in ([1.0], [1.0, 0.757], [1.0, 0.757, 0.522], [1.0, 0.9, 0.766]):
        out = pipelines.dmd_sample(exact_velocity(x_star), seeded_noise(x_star.shape), sigmas)
        assert torch.allclose(out, x_star, atol=1e-4), sigmas


def test_dmd_sample_draws_fresh_noise_every_step_and_passes_the_sigmas_in_order():
    torch = pytest.importorskip("torch")
    calls, seen = [], []

    def noise():
        calls.append(1)
        return torch.zeros(2)

    def vel(x, s):
        seen.append(s)
        return torch.zeros(2)

    pipelines.dmd_sample(vel, noise, [1.0, 0.7, 0.5])
    assert len(calls) == 3 and seen == [1.0, 0.7, 0.5]  # 1 initial draw + 2 re-noisings, no draw after the last step


def test_dmd_sample_renoising_mixes_x0_and_noise_with_the_next_sigma():
    torch = pytest.importorskip("torch")
    draws = iter([torch.tensor([2.0]), torch.tensor([10.0])])
    seen = []

    def vel(x, s):
        seen.append(float(x))
        return torch.zeros(1)  # v = 0  =>  x0 = x

    pipelines.dmd_sample(vel, lambda: next(draws), [1.0, 0.25])
    assert seen == [2.0, pytest.approx(0.75 * 2.0 + 0.25 * 10.0)]
