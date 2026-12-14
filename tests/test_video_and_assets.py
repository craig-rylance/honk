"""Unit tests for V4L2 structs, YUYV/RGB24 encoding, FrameCompositor, and AssetCache."""

from __future__ import annotations

import ctypes
import os
import stat
import struct
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from honk.assets import load_asset_cache
from honk.config import parse_config_dict
from honk.video import (
    V4L2_CAP_VIDEO_CAPTURE,
    V4L2Capability,
    V4L2Format,
    V4L2StreamParm,
    VIDIOC_G_FMT,
    VIDIOC_QUERYCAP,
    VIDIOC_S_FMT,
    VIDIOC_S_PARM,
    FrameCompositor,
    inspect_video_device,
    rgb_to_yuyv,
    yuyv_to_rgb,
)


class TestV4L2ABI(unittest.TestCase):
    def test_struct_sizes_and_ioctls_match_linux_kernel_headers(self) -> None:
        self.assertEqual(ctypes.sizeof(V4L2Capability), 104)
        self.assertEqual(ctypes.sizeof(V4L2StreamParm), 204)
        self.assertEqual(VIDIOC_QUERYCAP, 0x80685600)
        self.assertEqual(VIDIOC_S_PARM, 0xC0CC5616)

        if struct.calcsize("P") == 8:
            # 64-bit Linux: struct v4l2_format has 4 bytes padding before fmt union.
            self.assertEqual(ctypes.sizeof(V4L2Format), 208)
            self.assertEqual(V4L2Format.fmt.offset, 8)
            self.assertEqual(VIDIOC_G_FMT, 0xC0D05604)
            self.assertEqual(VIDIOC_S_FMT, 0xC0D05605)
        else:
            self.assertEqual(ctypes.sizeof(V4L2Format), 204)
            self.assertEqual(V4L2Format.fmt.offset, 4)

    def test_inspect_video_device_handles_active_v4l2loopback_exclusive_caps(self) -> None:
        # When honkd holds /dev/video10 open with exclusive_caps=1, v4l2loopback reports
        # V4L2_CAP_VIDEO_CAPTURE (not OUTPUT) to VIDIOC_QUERYCAP; inspect_video_device must report ok=True.
        fake_stat = mock.Mock(st_mode=stat.S_IFCHR | 0o660)

        def fake_ioctl(_fd: int, _req: int, cap: V4L2Capability) -> int:
            cap.driver = b"v4l2 loopback"
            cap.card = b"Honk Virtual Camera"
            cap.device_caps = V4L2_CAP_VIDEO_CAPTURE
            return 0

        with (
            mock.patch("honk.video.Path.exists", return_value=True),
            mock.patch("honk.video.Path.stat", return_value=fake_stat),
            mock.patch("honk.video.os.access", return_value=True),
            mock.patch("honk.video.os.open", return_value=99),
            mock.patch("honk.video.os.close"),
            mock.patch("honk.video.fcntl.ioctl", side_effect=fake_ioctl),
        ):
            info = inspect_video_device("/dev/video10")
        self.assertTrue(info["ok"])
        self.assertEqual(info["driver"], "v4l2 loopback")
        self.assertFalse(info["supports_output"])
        self.assertTrue(info["supports_capture"])


class TestVideoEncodingAndCompositing(unittest.TestCase):
    def test_yuyv_roundtrip_accuracy(self) -> None:
        w, h = 64, 32
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[:16, :32] = (255, 0, 0)
        rgb[:16, 32:] = (0, 255, 0)
        rgb[16:, :32] = (0, 0, 255)
        rgb[16:, 32:] = (240, 240, 240)

        yuyv = rgb_to_yuyv(rgb)
        self.assertEqual(yuyv.shape, (h, w * 2))
        decoded = yuyv_to_rgb(yuyv, w, h)
        # Interior pixels (away from 4:2:2 chroma subsampling edge) should closely match.
        self.assertTrue(np.all(np.abs(decoded[2:14, 2:30].astype(int) - np.array([255, 0, 0])) <= 4))
        self.assertTrue(np.all(np.abs(decoded[2:14, 34:62].astype(int) - np.array([0, 255, 0])) <= 4))
        self.assertTrue(np.all(np.abs(decoded[18:30, 2:30].astype(int) - np.array([0, 0, 255])) <= 4))
        self.assertTrue(np.all(np.abs(decoded[18:30, 34:62].astype(int) - np.array([240, 240, 240])) <= 4))

    def test_compositor_full_range_no_overflow_and_speed(self) -> None:
        # Exercise full +/-255 deltas in RGB24 to prove zero integer overflow.
        bg = np.zeros((8, 8, 3), dtype=np.uint8)
        bg[:, 4:] = 255
        fg = np.full((8, 8, 3), 255, dtype=np.uint8)
        fg[:, 4:] = 0
        delta = fg.astype(np.int16) - bg.astype(np.int16)

        comp = FrameCompositor(bg)
        out_1 = np.frombuffer(comp.compose(fg, delta, 1.0), dtype=np.uint8).reshape(8, 8, 3)
        np.testing.assert_array_equal(out_1, fg)

        out_0 = np.frombuffer(comp.compose(fg, delta, 0.0), dtype=np.uint8).reshape(8, 8, 3)
        np.testing.assert_array_equal(out_0, bg)

        out_half = np.frombuffer(comp.compose(fg, delta, 0.5), dtype=np.uint8).reshape(8, 8, 3)
        self.assertTrue(np.all(np.abs(out_half.astype(int) - 128) <= 1))

        # Benchmark 720p YUYV composition speed (must be comfortably below 33.3 ms @ 30 fps).
        bg720 = np.full((720, 1280 * 2), 16, dtype=np.uint8)
        fg720 = np.full((720, 1280 * 2), 220, dtype=np.uint8)
        delta720 = fg720.astype(np.int16) - bg720.astype(np.int16)
        comp720 = FrameCompositor(bg720)
        t0 = time.perf_counter()
        for i in range(1, 30):
            _ = comp720.compose(fg720, delta720, i / 30.0)
        avg_ms = (time.perf_counter() - t0) / 29.0 * 1000.0
        self.assertLess(avg_ms, 15.0, f"720p blend took {avg_ms:.2f} ms/frame (budget 33.3ms)")


class TestAssetCache(unittest.TestCase):
    def test_explicit_and_convention_discovery_and_alpha_compositing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            assets_dir = Path(tmp) / "assets"
            assets_dir.mkdir()

            # Idle background image (should NOT be auto-discovered as a trigger asset).
            Image.new("RGB", (64, 36), (10, 20, 30)).save(assets_dir / "idle.png")

            # Convention asset: both .png and .jpg exist -> .png wins; .wav wins over .mp3.
            rgba = Image.new("RGBA", (32, 32), (200, 100, 50, 128))
            rgba.save(assets_dir / "conv1.png")
            Image.new("RGB", (32, 32), (0, 0, 0)).save(assets_dir / "conv1.jpg")
            (assets_dir / "conv1.wav").write_bytes(b"RIFF")
            (assets_dir / "conv1.mp3").write_bytes(b"ID3")

            # Visual-only convention asset.
            Image.new("RGB", (64, 36), (255, 255, 0)).save(assets_dir / "visual_only.webp")

            # Explicit asset + broken asset (missing audio).
            Image.new("RGB", (64, 36), (0, 200, 100)).save(assets_dir / "hero.png")
            (assets_dir / "hero_sfx.ogg").write_bytes(b"OggS")

            cfg = parse_config_dict(
                {
                    "daemon": {"assets_dir": str(assets_dir)},
                    "video": {
                        "width": 64,
                        "height": 36,
                        "pixel_format": "RGB24",
                        "idle_image": "idle.png",
                    },
                    "assets": {
                        "hero": {
                            "image": "hero.png",
                            "audio": "hero_sfx.ogg",
                            "fade_duration_ms": 500,
                            "volume": 0.6,
                            "audio_cut_on_fade": True,
                        },
                        "broken": {
                            "image": "hero.png",
                            "audio": "does_not_exist.wav",
                        },
                    },
                }
            )
            cache = load_asset_cache(cfg)

            self.assertNotIn("idle", cache.assets)
            self.assertIn("hero", cache.assets)
            self.assertIn("conv1", cache.assets)
            self.assertIn("visual_only", cache.assets)
            self.assertNotIn("broken", cache.assets)
            self.assertIn("broken", cache.errors)

            self.assertEqual(cache.assets["conv1"].image_path.suffix, ".png")
            self.assertEqual(cache.assets["conv1"].audio_path.suffix, ".wav")
            self.assertIsNone(cache.assets["visual_only"].audio_path)

            # Verify transparent PNG center pixel was alpha-blended onto idle (10, 20, 30).
            center = cache.assets["conv1"].full_frame[18, 32]
            expected = np.array([105, 60, 40])
            self.assertTrue(np.all(np.abs(center.astype(int) - expected) <= 2), f"got {center}")

            # Verify letterbox margin shows idle background (10, 20, 30).
            margin = cache.assets["conv1"].full_frame[18, 0]
            np.testing.assert_array_equal(margin, np.array([10, 20, 30], dtype=np.uint8))

    def test_animated_gif_and_webp_discovery_timing_looping_and_auto_hold(self) -> None:
        from PIL import ImageDraw

        with tempfile.TemporaryDirectory() as tmp:
            assets_dir = Path(tmp) / "assets"
            assets_dir.mkdir()

            # 1. Transparent 3-frame animated GIF (loop=0 infinite, disposal=2)
            gif_frames = []
            for color in ((240, 0, 0, 255), (0, 240, 0, 255), (0, 0, 240, 255)):
                im = Image.new("RGBA", (64, 36), (0, 0, 0, 0))
                ImageDraw.Draw(im).rectangle([16, 8, 48, 28], fill=color)
                gif_frames.append(im)
            gif_frames[0].save(
                assets_dir / "party.gif",
                format="GIF",
                save_all=True,
                append_images=gif_frames[1:],
                duration=[100, 150, 50],  # total = 300 ms
                loop=0,
                disposal=2,
            )
            (assets_dir / "party.wav").write_bytes(b"RIFF")

            # 2. Finite play-once GIF (no loop key) + 0ms delay clamping (0ms -> 100ms)
            once_frames = [
                Image.new("RGB", (64, 36), (220, 20, 20)),
                Image.new("RGB", (64, 36), (20, 20, 220)),
            ]
            once_frames[0].save(
                assets_dir / "once.gif",
                format="GIF",
                save_all=True,
                append_images=once_frames[1:],
                duration=[0, 100],  # 0ms clamps to 100ms -> total = 200 ms
            )

            # 3. Animated WebP
            gif_frames[0].save(
                assets_dir / "spin.webp",
                format="WEBP",
                save_all=True,
                append_images=gif_frames[1:2],
                duration=120,
                loop=0,
            )

            # 4. Static image to verify hold_duration_ms="auto" resolves to 0 for static assets
            Image.new("RGB", (64, 36), (100, 100, 100)).save(assets_dir / "still.png")

            cfg = parse_config_dict(
                {
                    "daemon": {"assets_dir": str(assets_dir)},
                    "video": {"width": 64, "height": 36, "pixel_format": "RGB24"},
                    "fade": {"hold_duration_ms": "auto", "duration_ms": 400},
                }
            )
            cache = load_asset_cache(cfg)

            self.assertEqual(cache.errors, {})
            self.assertIn("party", cache.assets)
            self.assertIn("once", cache.assets)
            self.assertIn("spin", cache.assets)
            self.assertIn("still", cache.assets)

            party = cache.assets["party"]
            self.assertTrue(party.is_animated)
            self.assertEqual(len(party.frames), 3)
            self.assertAlmostEqual(party.animation_duration_s, 0.30, places=3)
            self.assertEqual(party.hold_duration_ms, 300)  # resolved from "auto"
            self.assertEqual(party.audio_path.name, "party.wav")

            # Verify frame timing + infinite wraparound
            self.assertGreater(int(party.frame_at(0.00).fg_frame[18, 32, 0]), 200)  # frame 0 red
            self.assertGreater(int(party.frame_at(0.12).fg_frame[18, 32, 1]), 200)  # frame 1 green
            self.assertGreater(int(party.frame_at(0.27).fg_frame[18, 32, 2]), 200)  # frame 2 blue
            self.assertGreater(int(party.frame_at(0.32).fg_frame[18, 32, 0]), 200)  # looped back to red!

            # Verify transparent GIF border composites over live background via compact uint8 mask
            comp = FrameCompositor(cache.idle_frame)
            live_bg = np.full((36, 64, 3), (30, 80, 180), dtype=np.uint8)
            f1 = party.frame_at(0.12)
            self.assertIsNotNone(f1.alpha_mask)
            self.assertEqual(f1.alpha_mask.dtype, np.uint8)
            out_live = np.frombuffer(
                comp.compose(
                    f1.full_frame,
                    f1.delta_i16,
                    1.0,
                    live_bg=live_bg,
                    fg_frame=f1.fg_frame,
                    alpha_mask_256=f1.alpha_mask,
                ),
                dtype=np.uint8,
            ).reshape(36, 64, 3)
            self.assertGreater(int(out_live[18, 32, 1]), 200)  # green center
            np.testing.assert_array_equal(out_live[2, 2], np.array([30, 80, 180], dtype=np.uint8))

            # Verify compact animated path over static idle (delta_i16 is None)
            self.assertIsNone(f1.delta_i16)
            out_idle_half = np.frombuffer(
                comp.compose(
                    f1.full_frame,
                    f1.delta_i16,
                    0.5,
                    fg_frame=f1.fg_frame,
                    alpha_mask_256=f1.alpha_mask,
                ),
                dtype=np.uint8,
            ).reshape(36, 64, 3)
            self.assertTrue(100 <= int(out_idle_half[18, 32, 1]) <= 140)
            self.assertEqual(int(out_idle_half[2, 2].sum()), 0)

            # Verify finite play-once GIF freezes on final frame after 1 loop + 0ms clamped to 100ms
            once = cache.assets["once"]
            self.assertEqual(once.loop_count, 1)
            self.assertAlmostEqual(once.animation_duration_s, 0.20, places=3)
            self.assertEqual(once.hold_duration_ms, 200)
            self.assertGreater(int(once.frame_at(0.05).fg_frame[18, 32, 0]), 180)
            self.assertGreater(int(once.frame_at(0.50).fg_frame[18, 32, 2]), 180)  # stays blue!

            # Animated WebP loaded as animated; static PNG got hold_duration_ms=0 from "auto"
            self.assertTrue(cache.assets["spin"].is_animated)
            self.assertFalse(cache.assets["still"].is_animated)
            self.assertEqual(cache.assets["still"].hold_duration_ms, 0)


if __name__ == "__main__":
    unittest.main()
