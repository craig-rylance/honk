"""Unit tests for V4L2 structs, YUYV/RGB24 encoding, FrameCompositor, and AssetCache."""

from __future__ import annotations

import ctypes
import os
import stat
import struct
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from honk.assets import (
    CompiledImage,
    ImageStore,
    compile_image,
    load_asset_cache,
    read_image_info,
)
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
    Sprite,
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
        sprite = Sprite(pixels=fg, alpha=None, row=0, col=0)

        comp = FrameCompositor(bg)
        out_1 = np.frombuffer(comp.compose(sprite, 1.0), dtype=np.uint8).reshape(8, 8, 3)
        np.testing.assert_array_equal(out_1, fg)

        out_0 = np.frombuffer(comp.compose(sprite, 0.0), dtype=np.uint8).reshape(8, 8, 3)
        np.testing.assert_array_equal(out_0, bg)

        # 0.9 * 255 does not fit in int16 once scaled by the 0..256 weight.
        out_high = np.frombuffer(comp.compose(sprite, 0.9), dtype=np.uint8).reshape(8, 8, 3)
        self.assertTrue(np.all(np.abs(out_high[:, :4].astype(int) - 230) <= 1))

        out_half = np.frombuffer(comp.compose(sprite, 0.5), dtype=np.uint8).reshape(8, 8, 3)
        self.assertTrue(np.all(np.abs(out_half.astype(int) - 128) <= 1))

        # Benchmark 720p YUYV composition speed (must be comfortably below 33.3 ms @ 30 fps).
        bg720 = np.full((720, 1280 * 2), 16, dtype=np.uint8)
        fg720 = np.full((720, 1280 * 2), 220, dtype=np.uint8)
        sprite720 = Sprite(pixels=fg720, alpha=None, row=0, col=0)
        comp720 = FrameCompositor(bg720)
        t0 = time.perf_counter()
        for i in range(1, 30):
            _ = comp720.compose(sprite720, i / 30.0)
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
            conv1 = compile_image(cache.assets["conv1"].image_key).frame_at(0.0)
            shown = np.asarray(FrameCompositor(cache.idle_frame).compose(conv1, 1.0))
            center = shown[18, 32]
            expected = np.array([105, 60, 40])
            self.assertTrue(np.all(np.abs(center.astype(int) - expected) <= 2), f"got {center}")

            # Verify letterbox margin shows idle background (10, 20, 30).
            margin = shown[18, 0]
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
            self.assertEqual(party.image_info.frame_count, 3)
            self.assertAlmostEqual(party.image_info.duration_s, 0.30, places=3)
            self.assertEqual(party.hold_duration_ms, 300)  # resolved from "auto"
            self.assertEqual(party.audio_path.name, "party.wav")

            # Verify frame timing + infinite wraparound
            comp = FrameCompositor(cache.idle_frame)
            party_image = compile_image(party.image_key)
            self.assertEqual(len(party_image.frames), 3)

            def shown_at(image, elapsed_s, **kwargs):
                return np.array(comp.compose(image.frame_at(elapsed_s), 1.0, **kwargs))

            self.assertGreater(int(shown_at(party_image, 0.00)[18, 32, 0]), 200)  # frame 0 red
            self.assertGreater(int(shown_at(party_image, 0.12)[18, 32, 1]), 200)  # frame 1 green
            self.assertGreater(int(shown_at(party_image, 0.27)[18, 32, 2]), 200)  # frame 2 blue
            self.assertGreater(int(shown_at(party_image, 0.32)[18, 32, 0]), 200)  # looped back to red!

            # Verify transparent GIF border composites over live background
            live_bg = np.full((36, 64, 3), (30, 80, 180), dtype=np.uint8)
            out_live = shown_at(party_image, 0.12, live_bg=live_bg)
            self.assertGreater(int(out_live[18, 32, 1]), 200)  # green center
            np.testing.assert_array_equal(out_live[2, 2], np.array([30, 80, 180], dtype=np.uint8))

            # Verify half-opacity blending over static idle
            out_idle_half = np.asarray(comp.compose(party_image.frame_at(0.12), 0.5))
            self.assertTrue(100 <= int(out_idle_half[18, 32, 1]) <= 140)
            self.assertEqual(int(out_idle_half[2, 2].sum()), 0)

            # Verify finite play-once GIF freezes on final frame after 1 loop + 0ms clamped to 100ms
            once = cache.assets["once"]
            once_image = compile_image(once.image_key)
            self.assertEqual(once_image.loop_count, 1)
            self.assertAlmostEqual(once.image_info.duration_s, 0.20, places=3)
            self.assertEqual(once.hold_duration_ms, 200)
            self.assertGreater(int(shown_at(once_image, 0.05)[18, 32, 0]), 180)
            self.assertGreater(int(shown_at(once_image, 0.50)[18, 32, 2]), 180)  # stays blue!

            # Animated WebP loaded as animated; static PNG got hold_duration_ms=0 from "auto"
            self.assertTrue(cache.assets["spin"].is_animated)
            self.assertAlmostEqual(cache.assets["spin"].image_info.duration_s, 0.24, places=3)
            self.assertFalse(cache.assets["still"].is_animated)
            self.assertEqual(cache.assets["still"].hold_duration_ms, 0)

    def test_sprites_are_cropped_and_keep_yuyv_pixel_pairs_aligned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            badge = Image.new("RGBA", (64, 36), (0, 0, 0, 0))
            badge.paste((240, 240, 240, 255), (11, 5, 20, 9))
            badge.save(Path(tmp) / "badge.png")
            Image.new("RGBA", (64, 36), (0, 0, 0, 0)).save(Path(tmp) / "clear.png")
            cfg = parse_config_dict(
                {"daemon": {"assets_dir": tmp}, "video": {"width": 64, "height": 36}}
            )
            cache = load_asset_cache(cfg)
            comp = FrameCompositor(cache.idle_frame)

            sprite = compile_image(cache.assets["badge"].image_key).frames[0]
            self.assertEqual((sprite.row, sprite.col), (5, 20))  # x=11 widened to pair start x=10
            self.assertEqual(sprite.pixels.shape, (4, 20))
            shown = np.asarray(comp.compose(sprite, 1.0))
            luma = shown[:, 0::2]
            self.assertTrue(np.all(luma[5:9, 11:20] > 200))
            luma = luma.copy()
            luma[5:9, 11:20] = 16
            self.assertTrue(np.all(luma == 16), "pixels outside the badge changed")

            clear = compile_image(cache.assets["clear"].image_key).frames[0]
            self.assertEqual(clear.nbytes, 0)
            np.testing.assert_array_equal(np.asarray(comp.compose(clear, 1.0)), cache.idle_frame)

    def test_animation_over_budget_drops_frames_but_keeps_duration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "long.gif"
            frames = [Image.new("RGB", (64, 36), (i * 20, 0, 0)) for i in range(12)]
            frames[0].save(path, save_all=True, append_images=frames[1:], duration=50, loop=0)
            cfg = parse_config_dict(
                {
                    "daemon": {"assets_dir": tmp},
                    "video": {"width": 64, "height": 36, "pixel_format": "RGB24"},
                }
            )
            key = load_asset_cache(cfg).assets["long"].image_key
            frame_bytes = 64 * 36 * 3
            image = compile_image(replace(key, max_bytes=frame_bytes * 5))

            self.assertLessEqual(image.nbytes, frame_bytes * 5)
            self.assertEqual(len(image.frames), 3)
            self.assertAlmostEqual(image.frame_ends_s[-1], 0.6, places=3)
            # Each kept frame (0, 4, 8) covers the time of the frames dropped after it.
            for elapsed_s, red in ((0.19, 0), (0.21, 80), (0.41, 160)):
                pixel = int(image.frame_at(elapsed_s).pixels[0, 0, 0])
                self.assertLess(abs(pixel - red), 8)

    def test_image_store_evicts_least_recently_used(self) -> None:
        def image(size: int) -> CompiledImage:
            return CompiledImage(frames=(Sprite(np.zeros((1, size), np.uint8), None, 0, 0),))

        store = ImageStore(max_bytes=100)
        store.put("a", image(40))
        store.put("b", image(40))
        self.assertIsNotNone(store.get("a"))
        store.put("c", image(40))
        self.assertIn("a", store)
        self.assertNotIn("b", store)
        self.assertEqual(store.nbytes, 80)

        store.retain({"c"}, max_bytes=100)
        self.assertNotIn("a", store)
        self.assertEqual(store.nbytes, 40)

        # An image larger than the whole budget stays usable on its own.
        store.put("huge", image(500))
        self.assertEqual(len(store), 1)
        self.assertIn("huge", store)

    def test_reload_reuses_metadata_of_unchanged_files_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("same", "edited"):
                Image.new("RGB", (64, 36), (200, 0, 0)).save(Path(tmp) / f"{name}.png")
            cfg = parse_config_dict(
                {"daemon": {"assets_dir": tmp}, "video": {"width": 64, "height": 36}}
            )
            before = load_asset_cache(cfg)
            Image.new("RGB", (32, 36), (0, 200, 0)).save(Path(tmp) / "edited.png")
            with mock.patch("honk.assets.read_image_info", wraps=read_image_info) as read:
                after = load_asset_cache(cfg, previous=before)
            self.assertEqual([c.args[0].name for c in read.call_args_list], ["edited.png"])
            self.assertEqual(after.assets["same"].image_key, before.assets["same"].image_key)
            self.assertNotEqual(after.assets["edited"].image_key, before.assets["edited"].image_key)

    def test_untrusted_images_are_rejected_before_decoding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            Image.new("RGB", (100, 101)).save(Path(tmp) / "large.png")
            Image.new("RGB", (100, 100)).save(Path(tmp) / "allowed.png")
            frames = [Image.new("RGB", (10, 10), (i * 40, 0, 0)) for i in range(5)]
            frames[0].save(Path(tmp) / "long.gif", save_all=True, append_images=frames[1:])
            # Pillow would hand this to Ghostscript based on its content.
            (Path(tmp) / "postscript.png").write_bytes(
                b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 9 9\nshowpage\n%%EOF\n"
            )
            cfg = parse_config_dict(
                {"daemon": {"assets_dir": tmp}, "video": {"width": 64, "height": 36}}
            )
            with (
                mock.patch("honk.assets.MAX_IMAGE_PIXELS", 10_000),
                mock.patch("honk.assets.MAX_SOURCE_FRAMES", 4),
            ):
                cache = load_asset_cache(cfg)
            self.assertEqual(list(cache.assets), ["allowed"])
            self.assertIn("100x101 exceeds the limit", cache.errors["large"])
            self.assertIn("animation is too long", cache.errors["long"])
            self.assertIn("cannot identify image", cache.errors["postscript"])

            with mock.patch("honk.assets.MAX_ANIMATION_PIXELS", 499):
                self.assertIn("animation is too long", load_asset_cache(cfg).errors["long"])


if __name__ == "__main__":
    unittest.main()
