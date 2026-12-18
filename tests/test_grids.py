import numpy as np
import pytest

from vdbench import grids

imageio = pytest.importorskip("imageio.v2")
pytest.importorskip("matplotlib")
pytest.importorskip("imageio_ffmpeg")


def write_video(path, value, n=12, h=32, w=48):
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [np.full((h, w, 3), min(255, value + 10 * i), np.uint8) for i in range(n)]
    imageio.mimwrite(str(path), frames, fps=8, codec="libx264", quality=9, macro_block_size=None)


@pytest.fixture
def vids(tmp_path):
    for k, c in enumerate(["wan_baseline_s16", "teacher_wan50", "anyflow_s4", "anyflow_s1", "anyflow_s16", "wan_baseline_s4"]):
        for p in ("h01", "s01"):
            write_video(tmp_path / c / f"{p}.mp4", 20 * k)
    return tmp_path


def test_config_order_puts_teacher_first_then_family_then_numeric_steps():
    names = ["wan_baseline_s16", "anyflow_s2", "teacher_wan50_rerun", "anyflow_s16", "teacher_wan50", "anyflow_s4", "wan_baseline_s4", "fastwan_s3"]
    got = sorted(names, key=grids.config_order)
    assert got[:2] == ["teacher_wan50", "teacher_wan50_rerun"] or got[:2] == ["teacher_wan50_rerun", "teacher_wan50"]
    assert got[2:] == ["anyflow_s2", "anyflow_s4", "anyflow_s16", "fastwan_s3", "wan_baseline_s4", "wan_baseline_s16"]


def test_discover_finds_configs_and_prompts(vids):
    configs, prompts = grids.discover(vids)
    assert configs[0] == "teacher_wan50" and prompts == ["h01", "s01"]
    assert configs.index("anyflow_s1") < configs.index("anyflow_s4") < configs.index("anyflow_s16")


def test_read_frames_returns_requested_indices_and_clamps_past_the_end(vids):
    fr = grids.read_frames(vids / "teacher_wan50" / "h01.mp4", [0, 5, 999])
    assert [f.shape for f in fr] == [(32, 48, 3)] * 3
    assert fr[0].mean() < fr[1].mean() and np.array_equal(fr[2], grids.read_frames(vids / "teacher_wan50" / "h01.mp4", [11])[0])


def test_discover_ignores_folders_without_videos(vids):
    (vids / "notes").mkdir()
    (vids / "out").mkdir()
    (vids / "out" / "a.png").write_bytes(b"x")
    assert "notes" not in grids.discover(vids)[0] and "out" not in grids.discover(vids)[0]


def test_by_steps_and_by_time_write_pngs(vids, tmp_path):
    a = grids.by_steps(vids, tmp_path / "out" / "a.png", frame=5)
    b = grids.by_time(vids, tmp_path / "out" / "b.png", "h01", frames=(0, 4, 8))
    assert a.exists() and b.exists() and a.stat().st_size > 1000 and b.stat().st_size > 1000


def test_cli_makes_one_overview_and_one_sheet_per_prompt(vids, tmp_path):
    out = tmp_path / "grids"
    grids.main([str(vids), str(out), "--frames", "0,4,8", "--tag", "t"])
    assert sorted(p.name for p in out.glob("*.png")) == ["t_by_steps_frame4.png", "t_by_time_h01.png", "t_by_time_s01.png"]
