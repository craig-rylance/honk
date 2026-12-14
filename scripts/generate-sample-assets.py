#!/usr/bin/env python3
"""Generate crisp, small sample assets (demo.png and demo.wav) for Honk quickstart."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "examples" / "assets"


def generate_demo_png(path: Path) -> None:
    width, height = 1280, 720
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded badge centered on a transparent canvas so transparent PNG compositing is demonstrated.
    pad_x, pad_y = 220, 140
    draw.rounded_rectangle(
        [pad_x, pad_y, width - pad_x, height - pad_y],
        radius=48,
        fill=(255, 196, 0, 245),
        outline=(255, 255, 255, 255),
        width=10,
    )
    # Inner dark emblem
    draw.rounded_rectangle(
        [pad_x + 28, pad_y + 28, width - pad_x - 28, height - pad_y - 28],
        radius=32,
        fill=(24, 28, 36, 255),
    )

    # Bold geometric "HONK!" block letters (font-independent so output is identical everywhere)
    stroke = 24
    y0, y1 = 270, 450
    ym = (y0 + y1) // 2
    color = (255, 204, 0, 255)
    accent = (255, 92, 56, 255)

    # H
    x = 310
    draw.rectangle([x, y0, x + stroke, y1], fill=color)
    draw.rectangle([x + 90, y0, x + 90 + stroke, y1], fill=color)
    draw.rectangle([x, ym - stroke // 2, x + 90 + stroke, ym + stroke // 2], fill=color)

    # O
    x = 460
    draw.rounded_rectangle([x, y0, x + 120, y1], radius=28, outline=color, width=stroke)

    # N
    x = 615
    draw.rectangle([x, y0, x + stroke, y1], fill=color)
    draw.rectangle([x + 95, y0, x + 95 + stroke, y1], fill=color)
    draw.line([(x + stroke // 2, y0 + 12), (x + 95 + stroke // 2, y1 - 12)], fill=color, width=stroke)

    # K
    x = 770
    draw.rectangle([x, y0, x + stroke, y1], fill=color)
    draw.line([(x + stroke, ym + 4), (x + 108, y0 + 8)], fill=color, width=stroke)
    draw.line([(x + stroke + 4, ym - 4), (x + 110, y1 - 8)], fill=color, width=stroke)

    # !
    x = 925
    draw.rectangle([x, y0, x + stroke, y1 - 46], fill=accent)
    draw.ellipse([x - 2, y1 - 30, x + stroke + 2, y1 + 2], fill=accent)

    img.save(path, format="PNG", optimize=True)


def generate_demo_wav(path: Path) -> None:
    """Synthesize a crisp 0.45s double-harmonic goose-horn/chime stereo WAV at 48 kHz."""
    sample_rate = 48000
    duration_s = 0.45
    total = int(sample_rate * duration_s)

    frames = bytearray()
    for i in range(total):
        t = i / sample_rate
        # Fast 8 ms attack, smooth decay envelope
        attack = min(1.0, t / 0.008)
        release = max(0.0, 1.0 - max(0.0, (t - 0.30) / 0.15))
        env = attack * release

        # Slight upward pitch bend reminiscent of a friendly horn honk
        f0 = 330.0 + 35.0 * min(1.0, t / 0.06) - 18.0 * max(0.0, (t - 0.15) / 0.30)
        sig = (
            0.55 * math.sin(2.0 * math.pi * f0 * t)
            + 0.30 * math.sin(2.0 * math.pi * (2.0 * f0) * t)
            + 0.15 * math.sin(2.0 * math.pi * (3.0 * f0) * t)
        )
        sample = int(max(-32767, min(32767, round(sig * env * 20000))))
        frames += struct.pack("<hh", sample, sample)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generate_demo_png(OUT_DIR / "demo.png")
    generate_demo_wav(OUT_DIR / "demo.wav")
    print(f"Generated sample assets in {OUT_DIR}")


if __name__ == "__main__":
    main()
