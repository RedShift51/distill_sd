import numpy as np
import pytest

from vdbench import config as C
from vdbench import temporal as T

torch = pytest.importorskip("torch")


def texture(h=96, w=256, seed=0):
    """Smooth random RGB texture: has edges at many scales, no periodicity."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(h, w, 3))
    k = np.ones(5) / 5
    for ax in (0, 1):
        x = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), ax, x)
    x = (x - x.min()) / (x.max() - x.min())
    return (x * 255).astype(np.uint8)


def shift_x(img, d):
    return np.roll(img, d, axis=1)


# ---- ghosting -----------------------------------------------------------------------------------------------------
def test_doubled_image_scores_higher_on_both_ghost_metrics():
    clean = texture()
    ghost = ((clean.astype(np.float64) + shift_x(clean, 24)) / 2).astype(np.uint8)
    a_c, s_c = T.ghost_frame(clean, C.GHOST_MIN_SHIFT, C.GHOST_MAX_SHIFT)
    a_g, s_g = T.ghost_frame(ghost, C.GHOST_MIN_SHIFT, C.GHOST_MAX_SHIFT)
    assert a_g > a_c + 0.1 and s_g > s_c


def test_ghost_peak_is_at_the_duplicate_shift():
    clean = texture(seed=3)
    d = 30
    ghost = ((clean.astype(np.float64) + shift_x(clean, d)) / 2).astype(np.uint8)
    hp = T._gray_hp(ghost)
    w = hp.shape[1]
    f = np.fft.rfft(hp, n=2 * w, axis=1)
    ac = np.fft.irfft((f * np.conj(f)).real, axis=1)[:, :80].mean(0)
    assert int(np.argmax(ac[C.GHOST_MIN_SHIFT : 80])) + C.GHOST_MIN_SHIFT == d


def test_ghost_metrics_averages_over_frames_and_is_finite():
    v = np.stack([texture(seed=s) for s in range(4)])
    a, s = T.ghost_metrics(v, 2, C.GHOST_MIN_SHIFT, C.GHOST_MAX_SHIFT)
    assert np.isfinite(a) and np.isfinite(s)


def test_flat_frame_does_not_crash():
    a, s = T.ghost_frame(np.full((32, 128, 3), 128, np.uint8), 6, 40)
    assert np.isfinite(a) and np.isfinite(s)


# ---- warp error ---------------------------------------------------------------------------------------------------
def make_clip(n=5, dx=3):
    base = texture(h=64, w=160, seed=1)
    return np.stack([np.roll(base, dx * t, axis=1) for t in range(n)])


def flow_exact(dx):
    """Oracle flow for a clip whose content moves by dx px/frame: pick the sign (+dx / -dx) under which b(x + s) matches a(x).
    Direction-aware, like a real flow net."""

    def fn(a, b):
        errs = {s: (a - torch.roll(b, -s, dims=3)).abs().mean() for s in (dx, -dx)}
        f = torch.zeros(1, 2, a.shape[2], a.shape[3])
        f[:, 0] = min(errs, key=errs.get)
        return f

    return fn


def test_warp_error_is_small_with_correct_flow_and_larger_with_wrong_flow():
    clip = make_clip(dx=3)
    good = T.warp_error(clip, flow_exact(3), stride=1)

    def zero(a, b):
        return torch.zeros(1, 2, a.shape[2], a.shape[3])

    bad = T.warp_error(clip, zero, stride=1)
    assert good < 0.02 and bad > good * 5


def test_warp_error_detects_flicker():
    clip = make_clip(dx=0).astype(np.float64)
    flick = clip.copy()
    flick[1::2] = np.clip(flick[1::2] * 0.6, 0, 255)
    zero = lambda a, b: torch.zeros(1, 2, a.shape[2], a.shape[3])  # noqa: E731
    still = T.warp_error(clip.astype(np.uint8), zero, 1)
    assert still < 1e-6
    assert T.warp_error(flick.astype(np.uint8), zero, 1) > 0.05


def test_warp_error_all_occluded_gives_nan_not_crash():
    clip = make_clip(n=3)

    def wild(a, b):
        f = torch.zeros(1, 2, a.shape[2], a.shape[3])
        f[:, 0] = 500.0 if a.mean() > b.mean() else -500.0
        return f

    assert np.isnan(T.warp_error(clip, wild, 1))


def test_warp_identity_flow_is_identity():
    img = torch.rand(1, 3, 20, 30)
    assert torch.allclose(T._warp(img, torch.zeros(1, 2, 20, 30)), img, atol=1e-5)


# ---- identity -----------------------------------------------------------------------------------------------------
def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def test_identity_rows_cosines_and_missing_faces():
    frames = np.zeros((40, 4, 4, 3), np.uint8)
    for i in range(40):
        frames[i] = i
    emb = {0: unit([1, 0]), 8: unit([1, 0]), 16: unit([0, 1]), 32: None}
    rows = T.identity_rows(lambda f: emb[int(f[0, 0, 0])], frames, (8, 16, 32))
    assert [r["k"] for r in rows] == [8, 16, 32]
    assert rows[0]["arcface_cos"] == pytest.approx(1.0) and rows[1]["arcface_cos"] == pytest.approx(0.0, abs=1e-12)
    assert rows[2]["arcface_cos"] is None and rows[2]["face_k"] == 0 and rows[2]["face_first"] == 1


def test_identity_rows_no_face_in_first_frame_gives_no_cos_anywhere():
    frames = np.zeros((40, 4, 4, 3), np.uint8)
    rows = T.identity_rows(lambda f: None, frames, (8, 16))
    assert all(r["arcface_cos"] is None and r["face_first"] == 0 for r in rows)


def test_identity_rows_k_beyond_clip_is_a_missing_face_not_an_index_error():
    rows = T.identity_rows(lambda f: unit([1, 0]), np.zeros((10, 4, 4, 3), np.uint8), (8, 32))
    assert rows[0]["arcface_cos"] == pytest.approx(1.0) and rows[1]["arcface_cos"] is None


# ---- alignment / psnr ---------------------------------------------------------------------------------------------
def test_align_truncates_to_shorter_and_rejects_size_mismatch():
    a, b = T.align_frames(np.zeros((5, 8, 8, 3), np.uint8), np.zeros((3, 8, 8, 3), np.uint8))
    assert len(a) == len(b) == 3
    with pytest.raises(ValueError):
        T.align_frames(np.zeros((5, 8, 8, 3), np.uint8), np.zeros((5, 8, 9, 3), np.uint8))


def test_psnr_known_value_and_identical_is_nan():
    a = np.zeros((2, 4, 4, 3), np.uint8)
    b = a + 10
    assert T.psnr_frames(a, b) == pytest.approx(10 * np.log10(255**2 / 100))
    assert np.isnan(T.psnr_frames(a, a))


def test_warp_error_works_at_a_resolution_different_from_the_frames():
    """Regression: the first smoke run crashed because the flow was computed on downscaled frames but applied to full-size ones."""
    clip = make_clip(n=4, dx=0)
    seen = []

    def flow(a, b):
        seen.append(tuple(a.shape[2:]))
        return torch.zeros(1, 2, a.shape[2], a.shape[3])

    err = T.warp_error(clip, flow, stride=1, size=(32, 80))
    assert err < 1e-6 and set(seen) == {(32, 80)}
    assert clip.shape[1:3] == (64, 160)  # the frames themselves were larger


def test_warp_error_flow_of_wrong_size_fails_loudly():
    clip = make_clip(n=3, dx=0)
    with pytest.raises(RuntimeError):
        T.warp_error(clip, lambda a, b: torch.zeros(1, 2, 8, 8), stride=1)
