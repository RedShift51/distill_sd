"""Contact sheets of frames, for looking with eyes (the final verdict on quality is by eye, not by the pixel metrics).

  by_steps  rows = prompts, columns = configurations (teacher, students ordered by steps), ONE frame index   <- the layout the brief asks for
  by_time   one sheet per prompt, rows = configurations, columns = frame indices                            <- shows temporal drift and ghosting

CLI:  python -m vdbench.grids RUN_VIDEO_DIR OUT_DIR [--frames 0,20,40,60,80]
RUN_VIDEO_DIR holds <config>/<prompt_id>.mp4 (as downloaded from the volume).
"""

import argparse
import re
from pathlib import Path

import numpy as np


def read_frames(path, indices) -> list:
    """Frames of a video at the given indices (uint8 [H,W,3]). Indices past the end are clamped to the last frame."""
    import imageio.v2 as imageio

    reader = imageio.get_reader(str(path))
    try:
        n = reader.count_frames()
        return [np.asarray(reader.get_data(min(int(i), n - 1))) for i in indices]
    finally:
        reader.close()


def config_order(name: str):
    """teacher first, then by family, then by steps: wan_baseline_s4 < s8 < s16, anyflow_s1 < s2 ..."""
    m = re.search(r"_s(\d+)", name)
    steps = int(m.group(1)) if m else 0
    return (0 if name.startswith("teacher") else 1, re.sub(r"_s\d+.*$", "", name), steps, name)


def compose(tiles, row_labels, col_labels, out_path, title="", tile_width_in=2.6):
    """tiles[r][c] = uint8 image. Draws a labelled grid with matplotlib and saves a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nr, nc = len(tiles), len(tiles[0])
    h, w = tiles[0][0].shape[:2]
    fig, axes = plt.subplots(nr, nc, figsize=(tile_width_in * nc + 1.6, tile_width_in * h / w * nr + 0.9), squeeze=False)
    for r in range(nr):
        for c in range(nc):
            ax = axes[r][c]
            ax.imshow(tiles[r][c])
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(col_labels[c], fontsize=8)
            if c == 0:
                ax.set_ylabel(row_labels[r], fontsize=8, rotation=0, ha="right", va="center", labelpad=6)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return Path(out_path)


def discover(video_dir) -> tuple:
    """(configs sorted for display, prompt ids sorted) found under video_dir/<config>/<prompt>.mp4."""
    video_dir = Path(video_dir)
    configs = sorted((p.name for p in video_dir.iterdir() if p.is_dir() and any(p.glob("*.mp4"))), key=config_order)
    prompts = sorted({v.stem for c in configs for v in (video_dir / c).glob("*.mp4")})
    return configs, prompts


def by_steps(video_dir, out_path, frame=40, prompts=None, title="") -> Path:
    configs, found = discover(video_dir)
    prompts = prompts or found
    tiles = [[read_frames(Path(video_dir) / c / f"{p}.mp4", [frame])[0] for c in configs] for p in prompts]
    return compose(tiles, prompts, configs, out_path, title or f"frame {frame}: rows = prompts, columns = configurations")


def by_time(video_dir, out_path, prompt, frames=(0, 20, 40, 60, 80), title="") -> Path:
    configs, _ = discover(video_dir)
    tiles = [read_frames(Path(video_dir) / c / f"{prompt}.mp4", frames) for c in configs]
    return compose(tiles, configs, [f"frame {f}" for f in frames], out_path, title or f"prompt {prompt}: rows = configurations, columns = time")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--frames", default="0,20,40,60,80")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    frames = [int(x) for x in a.frames.split(",")]
    out = Path(a.out_dir)
    _, prompts = discover(a.video_dir)
    tag = f"{a.tag}_" if a.tag else ""
    made = [by_steps(a.video_dir, out / f"{tag}by_steps_frame{frames[len(frames) // 2]}.png", frame=frames[len(frames) // 2])]
    made += [by_time(a.video_dir, out / f"{tag}by_time_{p}.png", p, frames) for p in prompts]
    for m in made:
        print(m)


if __name__ == "__main__":
    main()
