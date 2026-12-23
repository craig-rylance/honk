"""End-to-end isolated daemon and CLI tests (fade curve, preemption, reload, <50ms latency)."""

from __future__ import annotations

import errno
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from honk.assets import load_asset_cache
from honk.config import parse_config_dict
from honk.daemon import DaemonError, HonkDaemon
from honk.decoder_client import ImageDecoder
from honk.protocol import MAX_LINE_BYTES, default_socket_path, send_request
from honk.video import yuyv_to_rgb

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"


class RecordingFrameSink:
    """In-memory timestamped frame sink for verifying exact fade timing and pixels."""

    def __init__(self, width: int, height: int) -> None:
        self.device_label = "memory:recording"
        self.width = width
        self.height = height
        self._lock = threading.Lock()
        self.frames: list[tuple[float, bytes]] = []

    def write_frame(self, frame: memoryview | bytes | bytearray) -> None:
        raw = bytes(frame)
        ts = time.monotonic()
        with self._lock:
            self.frames.append((ts, raw))

    def snapshot(self) -> list[tuple[float, bytes]]:
        with self._lock:
            return list(self.frames)

    def clear(self) -> None:
        with self._lock:
            self.frames.clear()

    def close(self) -> None:
        pass


class SpyAudioEngine:
    """Isolated audio engine stub tracking play/stop/preempt events without touching host audio."""

    def __init__(self) -> None:
        self.events: list[tuple[float, str, str | None, float | None]] = []
        self.playing: str | None = None
        self._lock = threading.Lock()

    def update_config(self, config) -> None:
        self.config = config

    def play(self, audio_path: Path, volume: float | None = None) -> bool:
        with self._lock:
            if self.playing is not None:
                self.events.append((time.monotonic(), "preempt_stop", self.playing, None))
            self.playing = audio_path.name
            self.events.append((time.monotonic(), "play", audio_path.name, volume))
        return True

    def stop(self) -> None:
        with self._lock:
            if self.playing is not None:
                self.events.append((time.monotonic(), "stop", self.playing, None))
                self.playing = None

    def poll(self) -> None:
        pass


def _run_cli(socket_path: str, *args: str) -> tuple[int, str, str, float]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)
    env["HONK_SOCKET"] = socket_path
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "honk.cli", *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=5,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return proc.returncode, proc.stdout, proc.stderr, elapsed_ms


class TestDaemonAndCLI(unittest.TestCase):
    def test_cli_does_not_import_heavy_modules(self) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(SRC_DIR)
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, honk.cli; assert 'numpy' not in sys.modules and 'PIL' not in sys.modules",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_end_to_end_fade_preemption_reload_and_latency(self) -> None:
        width, height, fps = 64, 36, 30
        with tempfile.TemporaryDirectory(prefix="honk-e2e-") as tmp:
            tmp_path = Path(tmp)
            assets_dir = tmp_path / "assets"
            assets_dir.mkdir()
            sock_path = str(tmp_path / "honk.sock")
            cfg_path = tmp_path / "config.toml"

            # Solid red image1 (1.0s fade, audio_cut_on_fade=false)
            Image.new("RGB", (width, height), (240, 0, 0)).save(assets_dir / "image1.png")
            (assets_dir / "image1.wav").write_bytes(b"fake-wav-1")

            # Solid blue image2 (0.6s fade, audio_cut_on_fade=true)
            Image.new("RGB", (width, height), (0, 0, 240)).save(assets_dir / "image2.png")
            (assets_dir / "image2.wav").write_bytes(b"fake-wav-2")

            cfg_path.write_text(
                f"""
[daemon]
assets_dir = "{assets_dir}"
socket_path = "{sock_path}"

[video]
device = "null"
width = {width}
height = {height}
fps = {fps}
pixel_format = "YUYV"
idle_color = "#000000"

[fade]
duration_ms = 1000
curve = "linear"
audio_cut_on_fade = false

[assets.image2]
image = "image2.png"
audio = "image2.wav"
fade_duration_ms = 600
audio_cut_on_fade = true
""",
                encoding="utf-8",
            )

            from honk.config import load_config

            cfg = load_config(cfg_path, require_exists=True)
            sink = RecordingFrameSink(width, height)
            audio = SpyAudioEngine()
            daemon = HonkDaemon(cfg, frame_sink=sink, audio_engine=audio, config_explicit=True)
            thread = threading.Thread(target=daemon.run, daemon=True)
            thread.start()

            try:
                # Wait for socket readiness
                deadline = time.monotonic() + 3.0
                while not os.path.exists(sock_path) and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(os.path.exists(sock_path))

                # Duplicate daemon bind must fail cleanly while active daemon is running.
                dup = HonkDaemon(cfg, frame_sink=RecordingFrameSink(width, height), audio_engine=SpyAudioEngine())
                with self.assertRaises(DaemonError):
                    dup.start()
                dup.close()

                # 1. Verify continuous idle frames (~30 fps)
                time.sleep(0.20)
                idle_frames = sink.snapshot()
                self.assertGreaterEqual(len(idle_frames), 4)
                first_rgb = yuyv_to_rgb(np.frombuffer(idle_frames[-1][1], dtype=np.uint8), width, height)
                self.assertLess(int(first_rgb.mean()), 3)

                # 2. Trigger image1 and verify CLI completes well under 50 ms
                sink.clear()
                rc, out, err, cli_ms = _run_cli(sock_path, "image1")
                self.assertEqual(rc, 0, err)
                self.assertLess(cli_ms, 50.0, f"CLI took {cli_ms:.1f} ms (limit: 50 ms)")

                # Wait slightly beyond the 1.0s fade
                time.sleep(1.15)
                frames = sink.snapshot()
                self.assertGreaterEqual(len(frames), 28)

                # Decode average red channel per frame across the fade (anchor at first triggered frame)
                raw_reds = [
                    (
                        ts,
                        float(yuyv_to_rgb(np.frombuffer(raw, dtype=np.uint8), width, height)[:, :, 0].mean()),
                    )
                    for ts, raw in frames
                ]
                first_red_idx = next((i for i, (_, r) in enumerate(raw_reds) if r > 225.0), None)
                self.assertIsNotNone(first_red_idx, f"Did not see 100% red trigger frame: {raw_reds[:10]}")
                t0 = raw_reds[first_red_idx][0]
                reds = [(ts - t0, r) for ts, r in raw_reds[first_red_idx:]]
                # Frame 0 is 100% opacity red (~240)
                self.assertGreater(reds[0][1], 225.0)
                # Mid-fade around 0.5s should be ~120 (±25 for scheduling jitter)
                mid_vals = [r for dt, r in reds if 0.43 <= dt <= 0.57]
                self.assertTrue(mid_vals)
                self.assertTrue(90.0 <= sum(mid_vals) / len(mid_vals) <= 155.0, f"mid_vals={mid_vals}")

                # First idle frame (red < 5) should arrive at 1.0s ± 1 frame (~33ms, allow +67ms scheduling)
                first_idle_dt = next((dt for dt, r in reds if r < 5.0), None)
                self.assertIsNotNone(first_idle_dt)
                self.assertGreaterEqual(first_idle_dt, 0.96)
                self.assertLessEqual(first_idle_dt, 1.08)

                # Because image1 has audio_cut_on_fade=false, audio should NOT have been stopped on fade end.
                self.assertEqual(audio.playing, "image1.wav")

                # 3. Mid-fade preemption: trigger image1, then preempt with image2 at 0.30s
                sink.clear()
                audio.events.clear()
                audio.playing = None
                rc1, _, err1, _ = _run_cli(sock_path, "image1")
                self.assertEqual(rc1, 0, err1)
                time.sleep(0.30)
                rc2, _, err2, cli_ms2 = _run_cli(sock_path, "image2")
                self.assertEqual(rc2, 0, err2)
                self.assertLess(cli_ms2, 50.0, f"Preempt CLI took {cli_ms2:.1f} ms")
                time.sleep(0.75)

                preempt_frames = sink.snapshot()
                # Confirm we see red frames, then an immediate full-opacity blue frame (>220), then fade to black.
                colors = [
                    (
                        float(yuyv_to_rgb(np.frombuffer(raw, dtype=np.uint8), width, height)[:, :, 0].mean()),
                        float(yuyv_to_rgb(np.frombuffer(raw, dtype=np.uint8), width, height)[:, :, 2].mean()),
                    )
                    for _, raw in preempt_frames
                ]
                first_blue_idx = next((i for i, (r, b) in enumerate(colors) if b > 220 and r < 10), None)
                self.assertIsNotNone(first_blue_idx, f"Did not observe 100% blue preemption frame: {colors[:20]}")
                self.assertGreater(first_blue_idx, 3)
                # Confirm audio events: play image1 -> preempt_stop image1 -> play image2 -> stop image2 (audio_cut_on_fade=true!)
                kinds = [(kind, name) for _, kind, name, _ in audio.events]
                self.assertEqual(
                    kinds,
                    [
                        ("play", "image1.wav"),
                        ("preempt_stop", "image1.wav"),
                        ("play", "image2.wav"),
                        ("stop", "image2.wav"),
                    ],
                )
                self.assertIsNone(audio.playing)

                # 4. Unknown asset returns exit code 1
                rc_bad, _, err_bad, _ = _run_cli(sock_path, "does_not_exist")
                self.assertEqual(rc_bad, 1)
                self.assertIn("unknown asset", err_bad)

                # 5. honk list --json
                rc_l, out_l, err_l, _ = _run_cli(sock_path, "list", "--json")
                self.assertEqual(rc_l, 0, err_l)
                listed = json.loads(out_l)
                names = [a["name"] for a in listed["data"]["assets"]]
                self.assertEqual(names, ["image1", "image2"])

                # 6. Dynamic asset addition + honk reload
                Image.new("RGB", (width, height), (0, 240, 0)).save(assets_dir / "image3.png")
                rc_r, out_r, err_r, _ = _run_cli(sock_path, "reload", "--json")
                self.assertEqual(rc_r, 0, err_r)
                reloaded = json.loads(out_r)
                self.assertEqual(reloaded["data"]["assets"], ["image1", "image2", "image3"])

                rc_t3, _, err_t3, _ = _run_cli(sock_path, "trigger", "image3")
                self.assertEqual(rc_t3, 0, err_t3)

                # 7. honk status --json
                rc_s, out_s, _, _ = _run_cli(sock_path, "status", "--json")
                status_data = json.loads(out_s)["data"]
                self.assertEqual(status_data["assets_loaded"], 3)
                self.assertGreaterEqual(status_data["triggers_handled"], 4)
            finally:
                daemon.stop()
                thread.join(timeout=3.0)
                self.assertFalse(thread.is_alive())
                self.assertFalse(os.path.exists(sock_path))

    def test_hold_duration_keeps_full_opacity_before_fading(self) -> None:
        width, height, fps = 64, 36, 30
        with tempfile.TemporaryDirectory(prefix="honk-hold-") as tmp:
            tmp_path = Path(tmp)
            assets_dir = tmp_path / "assets"
            assets_dir.mkdir()
            sock_path = str(tmp_path / "honk.sock")
            cfg_path = tmp_path / "config.toml"

            Image.new("RGB", (width, height), (240, 0, 0)).save(assets_dir / "held.png")
            cfg_path.write_text(
                f"""
[daemon]
assets_dir = "{assets_dir}"
socket_path = "{sock_path}"

[video]
device = "null"
width = {width}
height = {height}
fps = {fps}
pixel_format = "YUYV"

[fade]
hold_duration_ms = 350
duration_ms = 400
curve = "linear"
""",
                encoding="utf-8",
            )

            from honk.config import load_config

            cfg = load_config(cfg_path, require_exists=True)
            sink = RecordingFrameSink(width, height)
            daemon = HonkDaemon(cfg, frame_sink=sink, audio_engine=SpyAudioEngine(), config_explicit=True)
            thread = threading.Thread(target=daemon.run, daemon=True)
            thread.start()
            try:
                deadline = time.monotonic() + 3.0
                while not os.path.exists(sock_path) and time.monotonic() < deadline:
                    time.sleep(0.01)

                # Verify `honk list` surfaces hold duration.
                rc_l, out_l, err_l, _ = _run_cli(sock_path, "list")
                self.assertEqual(rc_l, 0, err_l)
                self.assertIn("hold=350ms", out_l)

                sink.clear()
                rc, out, err, _ = _run_cli(sock_path, "held", "--json")
                self.assertEqual(rc, 0, err)
                self.assertEqual(json.loads(out)["data"]["hold_duration_ms"], 350)

                time.sleep(0.90)
                frames = sink.snapshot()
                decoded = [
                    (
                        ts,
                        float(yuyv_to_rgb(np.frombuffer(raw, dtype=np.uint8), width, height)[:, :, 0].mean()),
                    )
                    for ts, raw in frames
                ]
                # Anchor t0 at first full-red frame (in case an idle frame arrived before CLI connected).
                first_red_idx = next(i for i, (_, r) in enumerate(decoded) if r > 220.0)
                t0 = decoded[first_red_idx][0]
                rel = [(ts - t0, r) for ts, r in decoded[first_red_idx:]]

                # During the 350ms hold window (0.05s..0.30s), every frame stays at full opacity (>225).
                hold_reds = [r for dt, r in rel if 0.05 <= dt <= 0.30]
                self.assertTrue(hold_reds, f"Expected frames during hold window: {rel[:15]}")
                self.assertTrue(all(r > 225.0 for r in hold_reds), f"Premature fade during hold: {hold_reds}")

                # Mid-fade around 0.55s (0.35s hold + 0.20s half-fade) should be ~120.
                mid_reds = [r for dt, r in rel if 0.50 <= dt <= 0.60]
                self.assertTrue(mid_reds)
                self.assertTrue(75.0 <= sum(mid_reds) / len(mid_reds) <= 165.0, f"mid_reds={mid_reds}")

                # Returns to idle around 0.75s (0.35s hold + 0.40s fade).
                first_idle_dt = next((dt for dt, r in rel if r < 5.0), None)
                self.assertIsNotNone(first_idle_dt)
                self.assertGreaterEqual(first_idle_dt, 0.70)
                self.assertLessEqual(first_idle_dt, 0.85)
            finally:
                daemon.stop()
                thread.join(timeout=3.0)
                self.assertFalse(thread.is_alive())

    def test_animated_gif_playback_and_fade_in_daemon(self) -> None:
        width, height, fps = 64, 36, 30
        with tempfile.TemporaryDirectory(prefix="honk-gif-e2e-") as tmp:
            tmp_path = Path(tmp)
            assets_dir = tmp_path / "assets"
            assets_dir.mkdir()
            sock_path = str(tmp_path / "honk.sock")
            cfg_path = tmp_path / "config.toml"

            # 3-frame animated GIF: Red (150ms) -> Green (150ms) -> Blue (150ms), total 450ms
            f_red = Image.new("RGB", (width, height), (240, 0, 0))
            f_green = Image.new("RGB", (width, height), (0, 240, 0))
            f_blue = Image.new("RGB", (width, height), (0, 0, 240))
            f_red.save(
                assets_dir / "rgb.gif",
                format="GIF",
                save_all=True,
                append_images=[f_green, f_blue],
                duration=[150, 150, 150],
                loop=0,
            )

            cfg_path.write_text(
                f"""
[daemon]
assets_dir = "{assets_dir}"
socket_path = "{sock_path}"

[video]
device = "null"
width = {width}
height = {height}
fps = {fps}
pixel_format = "YUYV"

[fade]
hold_duration_ms = "auto"
duration_ms = 300
curve = "linear"
""",
                encoding="utf-8",
            )

            from honk.config import load_config

            cfg = load_config(cfg_path, require_exists=True)
            sink = RecordingFrameSink(width, height)
            daemon = HonkDaemon(cfg, frame_sink=sink, audio_engine=SpyAudioEngine(), config_explicit=True)
            thread = threading.Thread(target=daemon.run, daemon=True)
            thread.start()
            try:
                deadline = time.monotonic() + 3.0
                while not os.path.exists(sock_path) and time.monotonic() < deadline:
                    time.sleep(0.01)

                rc_l, out_l, err_l, _ = _run_cli(sock_path, "list")
                self.assertEqual(rc_l, 0, err_l)
                self.assertIn("animated 3f/450ms", out_l)
                self.assertIn("hold=450ms", out_l)

                sink.clear()
                rc, out, err, _ = _run_cli(sock_path, "rgb", "--json")
                self.assertEqual(rc, 0, err)
                trig_data = json.loads(out)["data"]
                self.assertTrue(trig_data["animated"])
                self.assertEqual(trig_data["frame_count"], 3)
                self.assertEqual(trig_data["hold_duration_ms"], 450)

                time.sleep(0.90)
                frames = sink.snapshot()
                rgb_means = [
                    (
                        ts,
                        tuple(
                            float(v)
                            for v in yuyv_to_rgb(
                                np.frombuffer(raw, dtype=np.uint8), width, height
                            ).mean(axis=(0, 1))
                        ),
                    )
                    for ts, raw in frames
                ]
                # Confirm we observed full-bright Red, then Green, then Blue, then faded to black!
                saw_red = any(r > 200 and g < 30 and b < 30 for _, (r, g, b) in rgb_means)
                saw_green = any(g > 200 and r < 30 and b < 30 for _, (r, g, b) in rgb_means)
                saw_blue = any(b > 200 and r < 30 and g < 30 for _, (r, g, b) in rgb_means)
                self.assertTrue(saw_red, f"Did not see red GIF frame: {rgb_means[:10]}")
                self.assertTrue(saw_green, f"Did not see green GIF frame: {rgb_means[:20]}")
                self.assertTrue(saw_blue, f"Did not see blue GIF frame: {rgb_means[:25]}")
                # Final frame is idle black
                last_r, last_g, last_b = rgb_means[-1][1]
                self.assertLess(max(last_r, last_g, last_b), 5.0)
            finally:
                daemon.stop()
                thread.join(timeout=3.0)
                self.assertFalse(thread.is_alive())


class TestLoopResponsiveness(unittest.TestCase):
    """Slow or failing work must neither stall the frame loop nor end the daemon."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="honk-loop-")
        self.addCleanup(tmp.cleanup)
        self.assets_dir = Path(tmp.name) / "assets"
        self.assets_dir.mkdir()
        self.sock_path = str(Path(tmp.name) / "honk.sock")
        self.save_image("red", (240, 0, 0))
        self.sink = RecordingFrameSink(64, 36)
        self.audio = SpyAudioEngine()

    def save_image(self, name: str, color: tuple[int, int, int]) -> None:
        Image.new("RGB", (64, 36), color).save(self.assets_dir / f"{name}.png")

    def make_daemon(self) -> HonkDaemon:
        config = parse_config_dict(
            {
                "daemon": {"assets_dir": str(self.assets_dir), "socket_path": self.sock_path},
                "video": {"device": "null", "width": 64, "height": 36},
            }
        )
        # No config file, so RELOAD never reads the developer's own ~/.config/honk.
        return HonkDaemon(config, frame_sink=self.sink, audio_engine=self.audio)

    def start_daemon(self) -> HonkDaemon:
        daemon = self.make_daemon()
        thread = threading.Thread(target=daemon.run, daemon=True)
        thread.start()

        def _shutdown() -> None:
            daemon.stop()
            thread.join(timeout=3.0)
            self.assertFalse(thread.is_alive())

        self.addCleanup(_shutdown)
        self.wait_for(lambda: os.path.exists(self.sock_path))
        return daemon

    def wait_for(self, condition) -> None:
        deadline = time.monotonic() + 3.0
        while not condition():
            self.assertLess(time.monotonic(), deadline, "timed out")
            time.sleep(0.01)

    def request(self, *args: str):
        return send_request(self.sock_path, *args, timeout=5.0)

    def request_async(self, *args: str) -> Future:
        pool = ThreadPoolExecutor(1)
        self.addCleanup(pool.shutdown)
        return pool.submit(self.request, *args)

    def assert_no_frame_gap(self, since: float, limit_s: float = 0.2) -> None:
        times = [since] + [ts for ts, _ in self.sink.snapshot() if ts >= since]
        self.assertGreater(len(times), 3)
        self.assertLess(max(b - a for a, b in zip(times, times[1:])), limit_s)

    def test_status_with_hung_pipewire_does_not_stall_frames_and_is_cached(self) -> None:
        def slow_probe(_config):
            time.sleep(0.6)
            return {"ok": True}

        with mock.patch("honk.daemon.check_pipewire_status", side_effect=slow_probe) as probe:
            self.start_daemon()
            t0 = time.monotonic()
            pending = [self.request_async("STATUS") for _ in range(3)]
            for future in pending:
                ok, status = future.result()
                self.assertTrue(ok)
                self.assertTrue(status["audio"]["ok"])
            self.assertTrue(self.request("STATUS")[0])
            self.assertEqual(probe.call_count, 1)
            self.assert_no_frame_gap(t0)

    def test_reload_runs_off_loop_and_overlapping_reload_sees_new_files(self) -> None:
        self.start_daemon()
        self.assertTrue(self.request("LIST")[0])

        def slow_load(*args, **kwargs):
            cache = load_asset_cache(*args, **kwargs)
            time.sleep(0.5)
            return cache

        with mock.patch("honk.daemon.load_asset_cache", side_effect=slow_load) as load:
            t0 = time.monotonic()
            first = self.request_async("RELOAD")
            self.wait_for(lambda: load.call_count == 1)
            time.sleep(0.1)
            self.save_image("late", (0, 240, 0))
            second = self.request_async("RELOAD")
            self.assertTrue(self.request("PING")[0])
            self.assertEqual(first.result()[1]["assets"], ["red"])
            self.assertEqual(second.result()[1]["assets"], ["late", "red"])
            self.assert_no_frame_gap(t0)

    def test_uncached_trigger_waits_off_loop_and_newest_wins(self) -> None:
        self.save_image("blue", (0, 0, 240))
        (self.assets_dir / "red.wav").write_bytes(b"RIFF")
        (self.assets_dir / "blue.wav").write_bytes(b"RIFF")
        release = threading.Event()

        compile_image = ImageDecoder.compile

        def gated_compile(decoder, key):
            release.wait(3.0)
            return compile_image(decoder, key)

        with mock.patch.object(ImageDecoder, "compile", autospec=True, side_effect=gated_compile):
            self.start_daemon()
            t0 = time.monotonic()
            older = self.request_async("TRIGGER", "red")
            time.sleep(0.15)
            newer = self.request_async("TRIGGER", "blue")
            self.assertEqual(older.result(), (True, {"asset": "red", "superseded": True}))
            time.sleep(0.15)
            self.assertEqual(self.audio.events, [])  # audio must wait for the image
            self.assert_no_frame_gap(t0)
            release.set()
            ok, reply = newer.result()
        self.assertTrue(ok)
        self.assertTrue(reply["audio_started"])
        self.assertEqual([event[2] for event in self.audio.events], ["blue.wav"])

    def test_undecodable_image_is_reported_without_affecting_others(self) -> None:
        self.save_image("broken", (1, 2, 3))
        path = self.assets_dir / "broken.png"
        path.write_bytes(path.read_bytes()[:60])  # valid header, truncated pixels
        self.start_daemon()
        self.wait_for(lambda: "broken" in self.request("LIST")[1]["errors"])
        ok, error = self.request("TRIGGER", "broken")
        self.assertFalse(ok)
        self.assertIn("broken", error)
        self.assertTrue(self.request("TRIGGER", "red")[0])

    def test_list_reply_larger_than_request_limit(self) -> None:
        source = self.assets_dir / "red.png"
        names = [f"asset-{i:03}-{'x' * 80}" for i in range(300)]
        for name in names:
            (self.assets_dir / f"{name}.png").hardlink_to(source)
        self.start_daemon()
        rc, out, err, _ = _run_cli(self.sock_path, "list", "--json")
        self.assertEqual(rc, 0, err)
        self.assertGreater(len(out), MAX_LINE_BYTES)
        self.assertEqual([a["name"] for a in json.loads(out)["data"]["assets"]], [*names, "red"])

    def test_unexpected_command_error_is_reported_and_daemon_survives(self) -> None:
        self.start_daemon()
        with (
            mock.patch.object(self.audio, "stop", side_effect=RuntimeError("boom")),
            self.assertLogs("honkd", "ERROR"),
        ):
            self.assertEqual(self.request("TRIGGER", "red"), (False, "internal error"))
        self.assertTrue(self.request("PING")[0])

    def test_lost_video_device_degrades_status_and_recovers(self) -> None:
        lost = OSError(errno.ENODEV, "No such device")
        with (
            mock.patch("honk.daemon.SINK_RETRY_INTERVAL_S", 0.1),
            mock.patch("honk.daemon.check_pipewire_status", return_value={"ok": True}),
        ):
            self.start_daemon()
            with (
                mock.patch.object(self.sink, "write_frame", side_effect=lost),
                self.assertLogs("honkd", "ERROR"),
            ):
                time.sleep(0.3)
                status = self.request("STATUS")[1]
                self.assertFalse(status["video"]["ok"])
                self.assertIn("No such device", status["video"]["error"])
            self.sink.clear()
            self.wait_for(lambda: len(self.sink.snapshot()) >= 3)
            self.assertTrue(self.request("STATUS")[1]["video"]["ok"])

    def test_socket_is_private_regardless_of_umask(self) -> None:
        old_umask = os.umask(0)
        try:
            self.start_daemon()
            self.wait_for(lambda: self.request("PING")[0])
        finally:
            os.umask(old_umask)
        info = os.stat(self.sock_path)
        self.assertTrue(stat.S_ISSOCK(info.st_mode))
        self.assertEqual(stat.S_IMODE(info.st_mode), 0o600)

    def test_only_stale_sockets_are_replaced_and_only_own_socket_is_removed(self) -> None:
        path = Path(self.sock_path)
        path.write_text("precious", encoding="utf-8")
        with self.assertRaisesRegex(DaemonError, "not a socket"):
            self.make_daemon().start()
        self.assertEqual(path.read_text(encoding="utf-8"), "precious")
        path.unlink()

        stale = socket.socket(socket.AF_UNIX)
        stale.bind(self.sock_path)
        stale.close()
        with (
            mock.patch("honk.daemon.Path.unlink", side_effect=PermissionError("not yours")),
            self.assertRaisesRegex(DaemonError, "not yours"),
        ):
            self.make_daemon().start()

        daemon = self.make_daemon()
        daemon.start()
        path.unlink()
        path.write_text("precious", encoding="utf-8")
        daemon.close()
        self.assertEqual(path.read_text(encoding="utf-8"), "precious")


class TestDefaultSocketPath(unittest.TestCase):
    def test_fallback_never_uses_a_shared_directory(self) -> None:
        with mock.patch.dict(os.environ, {"HOME": "/home/someone"}):
            os.environ.pop("HONK_SOCKET", None)
            os.environ.pop("XDG_RUNTIME_DIR", None)
            with mock.patch("honk.protocol.os.path.isdir", return_value=True):
                self.assertEqual(default_socket_path(), f"/run/user/{os.getuid()}/honk.sock")
            with mock.patch("honk.protocol.os.path.isdir", return_value=False):
                self.assertEqual(default_socket_path(), "/home/someone/.cache/honk/honk.sock")


if __name__ == "__main__":
    unittest.main()
