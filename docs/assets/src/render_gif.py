#!/usr/bin/env python3
"""Render docs/assets/mlxmonitor-live.gif from mlxmonitor-live.html via headless Chrome.

Run with:
    uv run --no-project --with pillow python docs/assets/src/render_gif.py
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

SRC_DIR = Path(__file__).resolve().parent
OUT_GIF = SRC_DIR.parent / "mlxmonitor-live.gif"
HTML_PATH = SRC_DIR / "mlxmonitor-live.html"
CHROME = os.environ.get(
    "CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
)

VIEW_W = 500
VIEW_H = 580
SCALE = 2

# Keep durations in sync with FRAMES in mlxmonitor-live.html
DURATIONS_MS = [
    1100, 900,                  # Scene 1: Idle (2)
    480, 460, 480, 460, 540,    # Scene 2: Cold 7.5k ANE+GPU prefill (5)
    500, 480, 480, 480, 650,    # Scene 3: Live DFlash decode (5)
    1200, 1200,                 # Scene 4: Query snippet drawer (2)
]


def capture_frames(tmp_dir: Path) -> list[Image.Image]:
    frames: list[Image.Image] = []
    for i in range(len(DURATIONS_MS)):
        png_path = tmp_dir / f"frame_{i:02d}.png"
        profile_dir = tmp_dir / f"profile_{i:02d}"
        cmd = [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--force-device-scale-factor={SCALE}",
            f"--user-data-dir={profile_dir}",
            f"--window-size={VIEW_W},{VIEW_H}",
            f"--screenshot={png_path}",
            f"file://{HTML_PATH}#f={i}",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        img = Image.open(png_path).convert("RGB")
        if img.size != (VIEW_W, VIEW_H):
            img = img.resize((VIEW_W, VIEW_H), Image.Resampling.LANCZOS)
        frames.append(img)
    return frames


def build_shared_palette(frames: list[Image.Image], colors: int = 256) -> Image.Image:
    # Include all 4 scenes and accent crops so green/amber/blue stay vivid.
    sample_indices = sorted({0, 2, 4, 6, 7, 9, 11, 13})
    samples = [frames[i] for i in sample_indices if i < len(frames)]
    sheet = Image.new("RGB", (VIEW_W, VIEW_H * len(samples)))
    for row, im in enumerate(samples):
        sheet.paste(im, (0, row * VIEW_H))
    return sheet.quantize(colors=colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)


def main() -> None:
    keep_dir = os.environ.get("KEEP_FRAMES_DIR")
    with tempfile.TemporaryDirectory(prefix="mlxmonitor-gif-") as tmp_str:
        tmp_dir = Path(tmp_str)
        frames = capture_frames(tmp_dir)

        if keep_dir:
            target = Path(keep_dir)
            target.mkdir(parents=True, exist_ok=True)
            for idx in (0, 4, 9, 13):
                if idx < len(frames):
                    frames[idx].save(target / f"frame_{idx:02d}.png")

        palette_img = build_shared_palette(frames, colors=256)
        quantized = [
            im.quantize(palette=palette_img, dither=Image.Dither.NONE) for im in frames
        ]
        quantized[0].save(
            OUT_GIF,
            format="GIF",
            save_all=True,
            append_images=quantized[1:],
            duration=DURATIONS_MS,
            loop=0,
            optimize=True,
            disposal=1,
        )

    size_kb = OUT_GIF.stat().st_size / 1024
    print(f"wrote {OUT_GIF} ({len(DURATIONS_MS)} frames, {VIEW_W}x{VIEW_H}, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
