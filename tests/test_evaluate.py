import numpy as np
import pytest

from vdbench import config as C
from vdbench import evaluate
from vdbench.schema import COLUMNS

torch = pytest.importorskip("torch")


class FakeModels:
    """Duck-typed stand-in for evaluate.Models: records the calls, returns fixed numbers."""

    def __init__(self, embed=None):
        self.calls = []
        self._embed = embed or (lambda f: np.array([1.0, 0.0]))

    def lpips_pair(self, a, b):
        self.calls.append(("lpips_pair", a.shape, b.shape))
        return 0.25

    def lpips_adjacent(self, a):
        self.calls.append(("lpips_adjacent", a.shape))
        return 0.05

    def clip_score(self, frames, prompt):
        self.calls.append(("clip", prompt))
        return 27.5

    def flow_fn(self, a, b):
        self.calls.append(("flow", tuple(a.shape[2:])))
        return torch.zeros(1, 2, a.shape[2], a.shape[3])

    def embed(self, frame):
        return self._embed(frame)


@pytest.fixture(autouse=True)
def no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "FAKE-GPU")


def clip(n=40, seed=0, h=48, w=96):
    return np.random.default_rng(seed).integers(0, 255, (n, h, w, 3), dtype=np.uint8)


HUMAN = {"id": "h01", "group": "human", "prompt": "a face", "seed": 7}
SCENE = {"id": "s01", "group": "scene", "prompt": "a river", "seed": 8}
CFG = C.Config("anyflow_s4", "anyflow", 4, 1.0)


def test_reference_config_has_no_pixel_distance_to_itself():
    rows = evaluate.evaluate_video(FakeModels(), C.Config(C.REFERENCE_CONFIG, "wan_base", 50, 5.0), SCENE, clip(), None)
    q = rows[0]
    assert "psnr" not in q and "lpips" not in q and q["clip_score"] == 27.5  # absent -> empty cell in raw.csv


def test_student_quality_row_carries_config_prompt_and_environment_fields():
    q = evaluate.evaluate_video(FakeModels(), CFG, SCENE, clip(), clip(seed=1))[0]
    assert (q["record_type"], q["config"], q["family"], q["steps"], q["guidance"], q["native"]) == ("quality", "anyflow_s4", "anyflow", 4, 1.0, 1)
    assert (q["prompt_id"], q["group"], q["seed"], q["gpu"]) == ("s01", "scene", 8, "FAKE-GPU")
    assert q["lpips"] == 0.25 and q["lpips_tc"] == 0.05 and q["psnr"] > 0
    assert set(q) <= set(COLUMNS)  # nothing outside the schema


def test_identity_rows_only_for_people_and_one_per_k():
    m = FakeModels()
    scene_rows = evaluate.evaluate_video(m, CFG, SCENE, clip(), clip(seed=1))
    human_rows = evaluate.evaluate_video(m, CFG, HUMAN, clip(), clip(seed=1))
    assert [r["record_type"] for r in scene_rows] == ["quality"]
    ident = [r for r in human_rows if r["record_type"] == "identity"]
    assert [r["k"] for r in ident] == list(C.IDENTITY_KS) and all(r["arcface_cos"] == pytest.approx(1.0) for r in ident)
    assert all(r["prompt_id"] == "h01" and r["config"] == "anyflow_s4" for r in ident)


def test_missing_face_gives_empty_cosine_not_a_crash():
    rows = evaluate.evaluate_video(FakeModels(embed=lambda f: None), CFG, HUMAN, clip(), clip(seed=1))
    ident = [r for r in rows if r["record_type"] == "identity"]
    assert all(r["arcface_cos"] is None and r["face_first"] == 0 for r in ident)


def test_warp_error_runs_at_the_flow_resolution_not_the_frame_resolution():
    m = FakeModels()
    evaluate.evaluate_video(m, CFG, SCENE, clip(h=64, w=128), clip(h=64, w=128, seed=1))
    sizes = {c[1] for c in m.calls if c[0] == "flow"}
    assert sizes == {C.FLOW_SIZE}


def test_video_hash_is_deterministic_and_content_sensitive():
    a = evaluate.evaluate_video(FakeModels(), CFG, SCENE, clip(seed=3), None)[0]["vid_sha256"]
    b = evaluate.evaluate_video(FakeModels(), CFG, SCENE, clip(seed=3), None)[0]["vid_sha256"]
    c = evaluate.evaluate_video(FakeModels(), CFG, SCENE, clip(seed=4), None)[0]["vid_sha256"]
    assert a == b != c


def test_size_mismatch_with_reference_fails_loudly():
    with pytest.raises(ValueError, match="size mismatch"):
        evaluate.evaluate_video(FakeModels(), CFG, SCENE, clip(w=96), clip(w=64))


# ---- the metric helpers of Models, without loading any weights ----------------------------------------------------
def bare_models(**attrs):
    m = object.__new__(evaluate.Models)
    m.torch, m.device = torch, "cpu"
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


def test_frames_are_scaled_to_minus_one_one_channels_first():
    t = bare_models()._t(np.array([[[[0, 127, 255]]]], dtype=np.uint8))
    assert t.shape == (1, 3, 1, 1) and t.flatten().tolist() == pytest.approx([-1.0, -0.0039, 1.0], abs=1e-2)


def test_lpips_pair_batches_and_averages():
    seen = []

    def fake_lpips(x, y):
        seen.append(x.shape[0])
        return torch.full((x.shape[0], 1, 1, 1), 0.5)

    m = bare_models(lpips=fake_lpips)
    assert m.lpips_pair(clip(n=40), clip(n=40, seed=1), bs=16) == pytest.approx(0.5)
    assert seen == [16, 16, 8]


def test_lpips_adjacent_compares_neighbouring_frames():
    shapes = []
    m = bare_models(lpips=lambda x, y: (shapes.append((x.shape[0], y.shape[0])), torch.zeros(x.shape[0]))[1])
    m.lpips_adjacent(clip(n=10))
    assert shapes == [(9, 9)]


def test_embed_picks_the_largest_face_normalises_and_flips_to_bgr():
    class Face:
        def __init__(self, box, emb):
            self.bbox, self.normed_embedding = box, np.array(emb, float)

    got = {}

    class FakeApp:
        def get(self, img):
            got["first_pixel"] = img[0, 0].tolist()
            return [Face((0, 0, 10, 10), [3, 4]), Face((0, 0, 100, 100), [0, 5])]

    m = bare_models(face=FakeApp())
    e = m.embed(np.array([[[10, 20, 30]]], np.uint8))
    assert got["first_pixel"] == [30, 20, 10]  # RGB -> BGR for insightface
    assert e.tolist() == pytest.approx([0.0, 1.0])


def test_embed_returns_none_without_a_face():
    class NoFace:
        def get(self, img):
            return []

    assert bare_models(face=NoFace()).embed(np.zeros((4, 4, 3), np.uint8)) is None


def test_flow_fn_feeds_raft_minus_one_one_and_returns_cpu_flow():
    got = {}

    def raft(a, b):
        got["range"] = (float(a.min()), float(a.max()))
        return [torch.zeros(1, 2, 2, 2), torch.ones(1, 2, 2, 2)]

    f = bare_models(raft=raft).flow_fn(torch.zeros(1, 3, 2, 2), torch.ones(1, 3, 2, 2))
    assert got["range"] == (-1.0, -1.0) and float(f.mean()) == 1.0  # last refinement iteration is used


def test_clip_score_uses_every_stride_th_frame_scales_by_100_and_clamps_negatives():
    seen = {}

    class Out:
        def __init__(self, t, v):
            self.text_embeds, self.image_embeds = t, v

    class Proc(dict):
        def to(self, device):
            return self

    class FakeProc:
        def __call__(self, text, images, **kw):
            seen["n_images"] = len(images)
            return Proc(pixel_values=torch.zeros(len(images), 3, 2, 2))

    class FakeClip:
        def __call__(self, **inp):
            t = torch.tensor([[1.0, 0.0]])
            v = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])  # cos = 1, 0, -1
            return Out(t, v[: inp["pixel_values"].shape[0]])

    m = bare_models(clip=FakeClip(), clip_proc=FakeProc())
    frames = clip(n=17)  # frames 0, 8, 16 -> 3 images
    score = m.clip_score(frames, "x")
    assert seen["n_images"] == len(range(0, 17, C.CLIP_FRAME_STRIDE)) == 3
    assert score == pytest.approx(100 * (1 + 0 + 0) / 3, abs=1e-3)  # -1 is clamped to 0 before averaging
