"""Isolated tests for physical camera/mic selection, TOML editing, and live video passthrough."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from honk.assets import load_asset_cache
from honk.cli import _pick_auto_camera, main as cli_main
from honk.config import ConfigError, VideoConfig, load_config, parse_config_dict
from honk.daemon import HonkDaemon
from honk.decoder_client import ImageDecoder
from honk.devices import AudioInputDevice, VideoInputDevice, save_input_selections
from honk.v4l2 import DeviceConsumerWatcher
from honk.video import FFmpegVideoInput, FrameCompositor, encode_rgb_frame, yuyv_to_rgb

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"


class _MemorySink:
    def __init__(self) -> None:
        self.device_label = "memory:sink"
        self._lock = threading.Lock()
        self.frames: list[bytes] = []

    def write_frame(self, frame: memoryview | bytes | bytearray) -> None:
        raw = bytes(frame)
        with self._lock:
            self.frames.append(raw)

    def latest(self) -> bytes | None:
        with self._lock:
            return self.frames[-1] if self.frames else None

    def snapshot(self) -> list[bytes]:
        with self._lock:
            return list(self.frames)

    def clear(self) -> None:
        with self._lock:
            self.frames.clear()

    def close(self) -> None:
        pass


class _NoopAudio:
    def update_config(self, config) -> None:
        pass

    def play(self, audio_path: Path, volume: float | None = None) -> bool:
        return True

    def stop(self) -> None:
        pass

    def poll(self) -> None:
        pass


class _NoopPassthrough:
    def __init__(self) -> None:
        self.configured_source: str | None = None

    def start(self) -> bool:
        return bool(self.configured_source)

    def poll(self) -> None:
        pass

    def reconfigure(self, config) -> None:
        self.configured_source = config.input_source

    def stop(self) -> None:
        self.configured_source = None

    def status(self) -> dict[str, object]:
        return {"input_source": self.configured_source, "active": bool(self.configured_source), "error": None}


class TestPhysicalInputConfigAndSelection(unittest.TestCase):
    def test_loopback_validation_rejects_self_references(self) -> None:
        with self.assertRaises(ConfigError):
            parse_config_dict({"video": {"device": "/dev/video10", "input_device": "/dev/video10"}})
        with self.assertRaises(ConfigError):
            parse_config_dict({"audio": {"input_source": "honk_virtual_mic"}})
        with self.assertRaises(ConfigError):
            parse_config_dict({"audio": {"input_source": "honk_audio_sink.monitor"}})

    def test_save_input_selections_preserves_comments_and_validates_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            original = """# Top comment
[video]
device = "/dev/video10"
# input_device = ""
width = 1280

[audio]
target = "honk_audio_sink"
source = "honk_virtual_mic"

[assets.demo]
image = "demo.png"
fade_duration_ms = 1200
"""
            cfg_path.write_text(original, encoding="utf-8")

            save_input_selections(
                cfg_path,
                camera="/dev/v4l/by-id/usb-fake-cam-index0",
                mic="alsa_input.usb-fake-mic",
            )
            saved_text = cfg_path.read_text(encoding="utf-8")
            self.assertIn("# Top comment", saved_text)
            self.assertIn("[assets.demo]", saved_text)
            cfg = load_config(cfg_path, require_exists=True)
            self.assertEqual(cfg.video.input_device, "/dev/v4l/by-id/usb-fake-cam-index0")
            self.assertEqual(cfg.audio.input_source, "alsa_input.usb-fake-mic")
            self.assertEqual(cfg.assets["demo"].fade_duration_ms, 1200)

            # Invalid loopback selection must fail WITHOUT modifying config.toml.
            with self.assertRaises(ConfigError):
                save_input_selections(cfg_path, mic="honk_virtual_mic")
            self.assertEqual(load_config(cfg_path).audio.input_source, "alsa_input.usb-fake-mic")

            # Clearing to None resets to empty string (parsed as None).
            save_input_selections(cfg_path, camera=None, mic=None)
            cleared = load_config(cfg_path, require_exists=True)
            self.assertIsNone(cleared.video.input_device)
            self.assertIsNone(cleared.audio.input_source)

    def test_save_input_selections_keeps_symlink_and_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "dotfiles" / "honk.toml"
            target.parent.mkdir()
            target.write_text("[video]\nwidth = 640\n", encoding="utf-8")
            target.chmod(0o600)
            link = Path(tmp) / "config.toml"
            link.symlink_to(Path("dotfiles") / "honk.toml")

            save_input_selections(link, camera="/dev/video4")

            self.assertTrue(link.is_symlink())
            self.assertEqual(target.stat().st_mode & 0o777, 0o600)
            self.assertEqual(load_config(link).video.input_device, "/dev/video4")
            self.assertEqual(load_config(target).video.width, 640)
            self.assertEqual([p.name for p in target.parent.iterdir()], ["honk.toml"])

    def test_auto_camera_prefers_color_over_ir_grey_camera(self) -> None:
        cams = [
            VideoInputDevice("/dev/video2", "IR Cam", "uvcvideo", "usb-1", None, ("GREY",)),
            VideoInputDevice(
                "/dev/video4",
                "RGB Webcam",
                "uvcvideo",
                "usb-2",
                "/dev/v4l/by-id/rgb-cam",
                ("MJPG", "YUYV"),
            ),
        ]
        self.assertEqual(_pick_auto_camera(cams, use_by_id=True), "/dev/v4l/by-id/rgb-cam")
        self.assertEqual(_pick_auto_camera(cams, use_by_id=False), "/dev/video4")

    def test_interactive_and_noninteractive_select_cli(self) -> None:
        fake_cams = [
            VideoInputDevice(
                "/dev/video0",
                "Integrated RGB",
                "uvcvideo",
                "usb-0",
                "/dev/v4l/by-id/integrated-rgb",
                ("MJPG", "YUYV"),
            ),
            VideoInputDevice("/dev/video4", "USB Webcam", "uvcvideo", "usb-4", None, ("YUYV",)),
        ]
        fake_mics = [
            AudioInputDevice(
                "alsa_input.usb-mic", "USB Mic", "s16le 1ch 48000Hz", "SUSPENDED", is_default=True
            ),
            AudioInputDevice(
                "alsa_input.internal", "Internal Mic", "s32le 2ch 48000Hz", "SUSPENDED", is_default=False
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            sock_path = str(Path(tmp) / "missing.sock")

            with (
                mock.patch("honk.devices.list_video_input_devices", return_value=fake_cams),
                mock.patch("honk.devices.list_audio_input_devices", return_value=fake_mics),
            ):
                # Interactive choice: pick camera 1 (stable by-id) and mic 2
                with mock.patch("builtins.input", side_effect=["1", "2"]):
                    rc = cli_main(["select", "--config", str(cfg_path), "--socket", sock_path])
                self.assertEqual(rc, 0)
                cfg = load_config(cfg_path, require_exists=True)
                self.assertEqual(cfg.video.input_device, "/dev/v4l/by-id/integrated-rgb")
                self.assertEqual(cfg.audio.input_source, "alsa_input.internal")

                # Non-interactive: pick camera 2 (--no-by-id) and --mic auto (default mic)
                rc2 = cli_main(
                    [
                        "select",
                        "--config",
                        str(cfg_path),
                        "--socket",
                        sock_path,
                        "--camera",
                        "2",
                        "--no-by-id",
                        "--mic",
                        "auto",
                    ]
                )
                self.assertEqual(rc2, 0)
                cfg2 = load_config(cfg_path, require_exists=True)
                self.assertEqual(cfg2.video.input_device, "/dev/video4")
                self.assertEqual(cfg2.audio.input_source, "alsa_input.usb-mic")

                # Clear both with 'none'
                rc3 = cli_main(
                    [
                        "select",
                        "--config",
                        str(cfg_path),
                        "--socket",
                        sock_path,
                        "--camera",
                        "none",
                        "--mic",
                        "none",
                    ]
                )
                self.assertEqual(rc3, 0)
                cfg3 = load_config(cfg_path, require_exists=True)
                self.assertIsNone(cfg3.video.input_device)
                self.assertIsNone(cfg3.audio.input_source)


class TestCameraCaptureRecovery(unittest.TestCase):
    def _capture(self, tmp: str, script: str, **kwargs: float) -> FFmpegVideoInput:
        stub = Path(tmp) / "ffmpeg"
        stub.write_text(f"#!{sys.executable}\nimport os, sys, time\n{script}", encoding="utf-8")
        stub.chmod(0o755)
        config = VideoConfig(input_device="lavfi:stub", width=16, height=8)
        with mock.patch("honk.video.shutil.which", return_value=str(stub)):
            capture = FFmpegVideoInput(config, **kwargs)
            self.addCleanup(capture.close)
            deadline = time.monotonic() + 5.0
            while capture.latest_frame() is None and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertIsNotNone(capture.latest_frame())
        return capture

    def test_noisy_stderr_does_not_block_capture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Each frame comes with 4 KB of errors, so an undrained 64 KB pipe fills after ~16.
            capture = self._capture(
                tmp,
                "while True:\n"
                "    os.write(2, b'e' * 4095 + b'\\n')\n"
                "    os.write(1, bytes(256))\n"
                "    time.sleep(0.005)\n",
            )
            deadline = time.monotonic() + 5.0
            while capture.status()["frames_captured"] < 100 and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertGreaterEqual(capture.status()["frames_captured"], 100)

    def test_stalled_ffmpeg_is_restarted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Stays alive but stops after one and a half frames.
            capture = self._capture(
                tmp,
                "os.write(2, b'device wedged\\n')\nos.write(1, bytes(384))\ntime.sleep(60)\n",
                stale_timeout_s=0.2,
                retry_interval_s=30.0,
            )
            deadline = time.monotonic() + 5.0
            errors = set()
            while capture.status()["frames_captured"] < 3 and time.monotonic() < deadline:
                errors.add(capture.status()["error"])
                time.sleep(0.005)
            self.assertGreaterEqual(capture.status()["frames_captured"], 3)
            self.assertIn("no camera frame received for 0.2s: device wedged", errors)


class TestLiveVideoCompositingAndHotSwap(unittest.TestCase):
    def test_transparent_png_composites_over_live_yuyv_background(self) -> None:
        w, h = 64, 36
        with tempfile.TemporaryDirectory() as tmp:
            assets_dir = Path(tmp) / "assets"
            assets_dir.mkdir()

            # Transparent PNG with a solid red box in the center (16..48, 8..28).
            img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            ImageDraw.Draw(img).rectangle([16, 8, 47, 27], fill=(240, 20, 20, 255))
            img.save(assets_dir / "badge.png")

            cfg = parse_config_dict(
                {
                    "daemon": {"assets_dir": str(assets_dir)},
                    "video": {"width": w, "height": h, "pixel_format": "YUYV"},
                }
            )
            decoder = ImageDecoder()
            self.addCleanup(decoder.close)
            cache = load_asset_cache(cfg, decoder)
            badge = decoder.compile(cache.assets["badge"].image_key).frames[0]

            # Live webcam frame: solid bright green.
            live_rgb = np.zeros((h, w, 3), dtype=np.uint8)
            live_rgb[:, :] = (20, 220, 40)
            live_yuyv = encode_rgb_frame(live_rgb, "YUYV")

            comp = FrameCompositor(cache.idle_frame)

            # At alpha=1.0: center should be red, transparent border should show LIVE GREEN!
            f1 = bytes(
                comp.compose(badge, 1.0, live_bg=live_yuyv)
            )
            rgb1 = yuyv_to_rgb(np.frombuffer(f1, dtype=np.uint8), w, h)
            center_px = rgb1[18, 32]
            border_px = rgb1[2, 4]
            self.assertGreater(int(center_px[0]), 210)
            self.assertLess(int(center_px[1]), 45)
            self.assertGreater(int(border_px[1]), 200)
            self.assertLess(int(border_px[0]), 40)

            # At alpha=0.5: center blends red+green (~130, ~120), border stays full green!
            f_half = bytes(
                comp.compose(badge, 0.5, live_bg=live_yuyv)
            )
            rgb_half = yuyv_to_rgb(np.frombuffer(f_half, dtype=np.uint8), w, h)
            self.assertTrue(95 <= int(rgb_half[18, 32, 0]) <= 165)
            self.assertTrue(95 <= int(rgb_half[18, 32, 1]) <= 165)
            self.assertGreater(int(rgb_half[2, 4, 1]), 200)

    @unittest.skipUnless(shutil.which("ffmpeg") is not None, "ffmpeg required")
    def test_ffmpeg_live_camera_overlay_and_live_hot_switch_via_select(self) -> None:
        w, h = 160, 90
        with tempfile.TemporaryDirectory(prefix="honk-livecam-") as tmp:
            tmp_path = Path(tmp)
            assets_dir = tmp_path / "assets"
            assets_dir.mkdir()
            sock_path = str(tmp_path / "honk.sock")
            cfg_path = tmp_path / "config.toml"

            # Transparent badge: red center over transparent surround.
            badge = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            ImageDraw.Draw(badge).rectangle([40, 20, 120, 70], fill=(240, 0, 0, 255))
            badge.save(assets_dir / "badge.png")

            # Synthetic live camera: solid blue via ffmpeg lavfi (never touches real host webcams).
            cfg_path.write_text(
                f"""
[daemon]
assets_dir = "{assets_dir}"
socket_path = "{sock_path}"

[video]
device = "null"
input_device = "lavfi:color=c=0x0040f0:s={w}x{h}:r=30"
width = {w}
height = {h}
fps = 30
pixel_format = "YUYV"
idle_color = "#000000"

[fade]
duration_ms = 400
""",
                encoding="utf-8",
            )

            cfg = load_config(cfg_path, require_exists=True)
            sink = _MemorySink()
            pt = _NoopPassthrough()
            daemon = HonkDaemon(
                cfg,
                frame_sink=sink,
                audio_engine=_NoopAudio(),
                audio_passthrough=pt,
                config_explicit=True,
            )
            thread = threading.Thread(target=daemon.run, daemon=True)
            thread.start()
            try:
                # Wait until ffmpeg lavfi camera delivers live blue frames.
                deadline = time.monotonic() + 5.0
                got_blue = False
                while time.monotonic() < deadline:
                    raw = sink.latest()
                    if raw is not None:
                        rgb = yuyv_to_rgb(np.frombuffer(raw, dtype=np.uint8), w, h)
                        if float(rgb[:, :, 2].mean()) > 190.0:
                            got_blue = True
                            break
                    time.sleep(0.03)
                self.assertTrue(got_blue, "FFmpegVideoInput did not deliver live blue frames")

                # Trigger transparent red badge over live blue camera via CLI subprocess.
                env = os.environ.copy()
                env["PYTHONPATH"] = str(SRC_DIR)
                sink.clear()
                trig = subprocess.run(
                    [sys.executable, "-m", "honk.cli", "--socket", sock_path, "badge"],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(trig.returncode, 0, trig.stderr)
                time.sleep(0.55)

                frames = sink.snapshot()
                self.assertGreaterEqual(len(frames), 10)
                decoded = [
                    yuyv_to_rgb(np.frombuffer(raw, dtype=np.uint8), w, h) for raw in frames
                ]
                # Find the peak trigger frame (a live blue frame may precede CLI connect).
                peak_rgb = max(decoded, key=lambda arr: int(arr[45, 80, 0]))
                last_rgb = decoded[-1]

                # Peak trigger frame: 100% red center, live blue border!
                self.assertGreater(int(peak_rgb[45, 80, 0]), 200)
                self.assertGreater(int(peak_rgb[5, 5, 2]), 190)
                # After fade: center returned to live blue!
                self.assertLess(int(last_rgb[45, 80, 0]), 30)
                self.assertGreater(int(last_rgb[45, 80, 2]), 190)

                # Live hot-switch camera off via `honk select --camera none --mic fake_mic`!
                sel = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "honk.cli",
                        "select",
                        "--config",
                        str(cfg_path),
                        "--socket",
                        sock_path,
                        "--camera",
                        "none",
                        "--mic",
                        "alsa_input.fake-mic",
                        "--json",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(sel.returncode, 0, sel.stderr)
                sel_data = json.loads(sel.stdout)["data"]
                self.assertTrue(sel_data["reloaded"])
                self.assertIsNone(sel_data["camera"])
                self.assertEqual(sel_data["mic"], "alsa_input.fake-mic")
                self.assertEqual(pt.configured_source, "alsa_input.fake-mic")

                # Output should now immediately fall back to solid black idle frame!
                time.sleep(0.15)
                black_rgb = yuyv_to_rgb(np.frombuffer(sink.latest(), dtype=np.uint8), w, h)
                self.assertLess(float(black_rgb.mean()), 3.0)
            finally:
                daemon.stop()
                thread.join(timeout=4.0)
                self.assertFalse(thread.is_alive())

    @unittest.skipUnless(shutil.which("ffmpeg") is not None, "ffmpeg required")
    def test_on_demand_camera_activates_only_while_consumer_holds_device_open(self) -> None:
        w, h = 160, 90
        with tempfile.TemporaryDirectory(prefix="honk-ondemand-") as tmp:
            tmp_path = Path(tmp)
            assets_dir = tmp_path / "assets"
            assets_dir.mkdir()
            sock_path = str(tmp_path / "honk.sock")
            virt_node = tmp_path / "fake_video10"
            virt_node.write_bytes(b"")
            cfg_path = tmp_path / "config.toml"

            cfg_path.write_text(
                f"""
[daemon]
assets_dir = "{assets_dir}"
socket_path = "{sock_path}"

[video]
device = "file:{virt_node}"
input_device = "lavfi:color=c=0x00d040:s={w}x{h}:r=30"
input_mode = "on-demand"
width = {w}
height = {h}
fps = 30
pixel_format = "YUYV"
idle_color = "#000000"
""",
                encoding="utf-8",
            )

            cfg = load_config(cfg_path, require_exists=True)
            sink = _MemorySink()
            watcher = DeviceConsumerWatcher(
                str(virt_node), open_debounce_s=0.10, close_grace_s=0.25
            )
            daemon = HonkDaemon(
                cfg,
                frame_sink=sink,
                audio_engine=_NoopAudio(),
                audio_passthrough=_NoopPassthrough(),
                consumer_watcher=watcher,
                config_explicit=True,
            )
            thread = threading.Thread(target=daemon.run, daemon=True)
            thread.start()
            consumer_fd: int | None = None
            try:
                # 1. With NO consumer open, physical camera stays in standby (closed -> LED OFF).
                time.sleep(0.20)
                self.assertIsNone(daemon.video_input)
                st_idle = daemon.build_status()
                self.assertEqual(st_idle["video"]["input_state"], "standby")
                self.assertEqual(st_idle["video"]["consumers"], 0)

                # 2. A brief 10ms probe (like v4l2-ctl --list-devices) must NOT wake the camera!
                probe_fd = os.open(str(virt_node), os.O_RDONLY)
                time.sleep(0.01)
                os.close(probe_fd)
                time.sleep(0.20)
                self.assertIsNone(daemon.video_input, "Brief probe unexpectedly woke physical camera")

                # 3. A real consumer opens the virtual camera and keeps it open -> camera activates!
                consumer_fd = os.open(str(virt_node), os.O_RDONLY)
                deadline = time.monotonic() + 4.0
                got_green = False
                while time.monotonic() < deadline:
                    raw = sink.latest()
                    if raw is not None:
                        rgb = yuyv_to_rgb(np.frombuffer(raw, dtype=np.uint8), w, h)
                        if float(rgb[:, :, 1].mean()) > 170.0:
                            got_green = True
                            break
                    time.sleep(0.03)
                self.assertTrue(got_green, "Physical camera did not activate for active consumer")
                st_live = daemon.build_status()
                self.assertEqual(st_live["video"]["input_state"], "live")
                self.assertEqual(st_live["video"]["consumers"], 1)

                # 4. Consumer closes -> after close_grace_s, physical camera closes (LED OFF) & idle resumes!
                os.close(consumer_fd)
                consumer_fd = None
                deadline_off = time.monotonic() + 3.0
                while daemon.video_input is not None and time.monotonic() < deadline_off:
                    time.sleep(0.03)
                self.assertIsNone(daemon.video_input, "Physical camera did not close after consumer exited")
                time.sleep(0.10)
                rgb_after = yuyv_to_rgb(np.frombuffer(sink.latest(), dtype=np.uint8), w, h)
                self.assertLess(float(rgb_after.mean()), 3.0)
                self.assertEqual(daemon.build_status()["video"]["input_state"], "standby")
            finally:
                if consumer_fd is not None:
                    os.close(consumer_fd)
                daemon.stop()
                thread.join(timeout=4.0)
                watcher.close()
                self.assertFalse(thread.is_alive())


if __name__ == "__main__":
    unittest.main()
