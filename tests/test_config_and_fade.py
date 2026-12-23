"""Unit tests for config loading/validation and FadeStateMachine."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from honk.config import ConfigError, load_config, parse_config_dict, parse_hex_color
from honk.fade import FadeState, FadeStateMachine, compute_alpha


class TestConfig(unittest.TestCase):
    def test_defaults_when_file_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(Path(tmp) / "missing.toml", require_exists=False)
            self.assertEqual(cfg.video.device, "/dev/video10")
            self.assertEqual(cfg.video.width, 1280)
            self.assertEqual(cfg.video.height, 720)
            self.assertEqual(cfg.video.fps, 30)
            self.assertEqual(cfg.video.pixel_format, "YUYV")
            self.assertEqual(cfg.video.idle_rgb, (0, 0, 0))
            self.assertEqual(cfg.audio.target, "honk_audio_sink")
            self.assertEqual(cfg.audio.source, "honk_virtual_mic")
            self.assertTrue(cfg.audio.monitor)
            self.assertIsNone(cfg.audio.monitor_target)
            self.assertIsNone(cfg.audio.monitor_volume)
            self.assertEqual(cfg.fade.hold_duration_ms, 0)
            self.assertEqual(cfg.fade.duration_ms, 1000)
            self.assertEqual(cfg.fade.curve, "linear")

    def test_require_exists_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(Path(tmp) / "missing.toml", require_exists=True)

    def test_full_toml_parsing_and_overrides(self) -> None:
        toml_text = """
[daemon]
assets_dir = "./my_assets"
socket_path = "/tmp/custom-honk.sock"
log_level = "debug"

[video]
device = "/dev/video12"
width = 640
height = 360
fps = 60
pixel_format = "rgb24"
idle_color = "#102030"
fit_mode = "cover"

[audio]
target = "custom_sink"
source = "custom_mic"
latency_ms = 15
default_volume = 0.75
preempt = false

[fade]
hold_duration_ms = 400
duration_ms = 750
curve = "ease-out"
audio_cut_on_fade = true

[assets.boom]
image = "boom.png"
audio = "boom.wav"
hold_duration_ms = 900
fade_duration_ms = 1500
fade_curve = "ease-in-out"
volume = 1.25
audio_cut_on_fade = false
fit_mode = "stretch"
"""
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            cfg_path.write_text(toml_text, encoding="utf-8")
            cfg = load_config(cfg_path, require_exists=True)

            self.assertEqual(cfg.daemon.assets_dir, (Path(tmp) / "my_assets").resolve())
            self.assertEqual(cfg.daemon.socket_path, "/tmp/custom-honk.sock")
            self.assertEqual(cfg.daemon.log_level, "DEBUG")
            self.assertEqual(cfg.video.device, "/dev/video12")
            self.assertEqual((cfg.video.width, cfg.video.height, cfg.video.fps), (640, 360, 60))
            self.assertEqual(cfg.video.pixel_format, "RGB24")
            self.assertEqual(cfg.video.idle_rgb, (0x10, 0x20, 0x30))
            self.assertEqual(cfg.video.fit_mode, "cover")
            self.assertEqual(cfg.audio.target, "custom_sink")
            self.assertEqual(cfg.audio.default_volume, 0.75)
            self.assertFalse(cfg.audio.preempt)
            self.assertEqual(cfg.fade.hold_duration_ms, 400)
            self.assertEqual(cfg.fade.duration_ms, 750)
            self.assertEqual(cfg.fade.curve, "ease-out")
            self.assertTrue(cfg.fade.audio_cut_on_fade)

            boom = cfg.assets["boom"]
            self.assertEqual(boom.image, "boom.png")
            self.assertEqual(boom.audio, "boom.wav")
            self.assertEqual(boom.hold_duration_ms, 900)
            self.assertEqual(boom.fade_duration_ms, 1500)
            self.assertEqual(boom.fade_curve, "ease-in-out")
            self.assertEqual(boom.volume, 1.25)
            self.assertIs(boom.audio_cut_on_fade, False)
            self.assertEqual(boom.fit_mode, "stretch")

    def test_validation_rejects_invalid_values(self) -> None:
        with self.assertRaises(ConfigError):
            parse_config_dict({"video": {"width": 641, "pixel_format": "YUYV"}})
        with self.assertRaises(ConfigError):
            parse_hex_color("not-a-color")
        with self.assertRaises(ConfigError):
            parse_config_dict({"fade": {"curve": "bounce"}})
        with self.assertRaises(ConfigError):
            parse_config_dict({"assets": {"bad name": {"image": "a.png"}}})
        with self.assertRaises(ConfigError):
            parse_config_dict({"assets": {"..": {"image": "a.png"}}})
        with self.assertRaises(ConfigError):
            parse_config_dict({"audio": {"default_volume": -0.1}})
        with self.assertRaises(ConfigError):
            parse_config_dict({"audio": {"target": "honk_audio_sink", "monitor_target": "honk_audio_sink"}})
        with self.assertRaises(ConfigError):
            parse_config_dict({"fade": {"hold_duration_ms": -10}})
        with self.assertRaises(ConfigError):
            parse_config_dict({"fade": {"hold_duration_ms": "forever"}})
        with self.assertRaises(ConfigError):
            parse_config_dict({"assets": {"a": {"image": "a.png", "hold_duration_ms": -1}}})
        auto_cfg = parse_config_dict({"fade": {"hold_duration_ms": "auto"}})
        self.assertEqual(auto_cfg.fade.hold_duration_ms, "auto")

    def test_asset_name_with_trailing_newline_is_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            parse_config_dict({"assets": {"demo\n": {"image": "demo.png"}}})


class TestFadeStateMachine(unittest.TestCase):
    def test_linear_fade_lifecycle(self) -> None:
        sm: FadeStateMachine[str] = FadeStateMachine()
        self.assertEqual(sm.state, FadeState.IDLE)
        s0 = sm.sample(10.0)
        self.assertEqual(s0.state, FadeState.IDLE)
        self.assertEqual(s0.alpha, 0.0)

        preempted = sm.trigger("image1", now=10.0, duration_s=1.0, curve="linear")
        self.assertFalse(preempted)

        s_start = sm.sample(10.0)
        self.assertEqual(s_start.state, FadeState.FADING)
        self.assertEqual(s_start.asset, "image1")
        self.assertAlmostEqual(s_start.alpha, 1.0)

        s_mid = sm.sample(10.5)
        self.assertEqual(s_mid.state, FadeState.FADING)
        self.assertAlmostEqual(s_mid.alpha, 0.5)

        s_end = sm.sample(11.0)
        self.assertEqual(s_end.state, FadeState.IDLE)
        self.assertIsNone(s_end.asset)
        self.assertEqual(s_end.alpha, 0.0)
        self.assertEqual(s_end.finished_asset, "image1")

        # Subsequent idle samples must not re-report finished_asset.
        s_after = sm.sample(11.1)
        self.assertIsNone(s_after.finished_asset)

    def test_preemption_restarts_fade_atomically(self) -> None:
        sm: FadeStateMachine[str] = FadeStateMachine()
        self.assertFalse(sm.trigger("image1", now=100.0, duration_s=1.0))
        self.assertAlmostEqual(sm.sample(100.4).alpha, 0.6)

        self.assertTrue(sm.trigger("image2", now=100.4, duration_s=1.0))
        s = sm.sample(100.4)
        self.assertEqual(s.asset, "image2")
        self.assertAlmostEqual(s.alpha, 1.0)
        self.assertEqual(sm.sample(101.2).asset, "image2")
        self.assertEqual(sm.sample(101.4).finished_asset, "image2")

    def test_curves(self) -> None:
        self.assertAlmostEqual(compute_alpha(0.5, 1.0, "linear"), 0.5)
        self.assertAlmostEqual(compute_alpha(0.5, 1.0, "ease-out"), 0.25)
        self.assertAlmostEqual(compute_alpha(0.5, 1.0, "ease-in-out"), 0.5)
        self.assertGreater(compute_alpha(0.2, 1.0, "ease-in-out"), compute_alpha(0.2, 1.0, "linear"))
        self.assertLess(compute_alpha(0.8, 1.0, "ease-in-out"), compute_alpha(0.8, 1.0, "linear"))

    def test_zero_duration_emits_frame_zero_then_idles(self) -> None:
        sm: FadeStateMachine[str] = FadeStateMachine()
        sm.trigger("flash", now=5.0, duration_s=0.0)
        self.assertAlmostEqual(sm.sample(5.0).alpha, 1.0)
        done = sm.sample(5.033)
        self.assertEqual(done.state, FadeState.IDLE)
        self.assertEqual(done.finished_asset, "flash")

    def test_hold_duration_before_fade_and_preemption_during_hold(self) -> None:
        sm: FadeStateMachine[str] = FadeStateMachine()
        self.assertFalse(sm.trigger("banner", now=10.0, duration_s=1.0, curve="linear", hold_s=0.5))
        self.assertEqual(sm.state, FadeState.HOLDING)

        # Remains at full opacity across the entire hold window.
        for t in (10.0, 10.25, 10.49):
            s = sm.sample(t)
            self.assertEqual(s.state, FadeState.HOLDING)
            self.assertEqual(s.asset, "banner")
            self.assertAlmostEqual(s.alpha, 1.0)

        # At t = 10.5s, fade starts from alpha = 1.0; at t = 11.0s, alpha = 0.5; at t = 11.5s, IDLE.
        s_edge = sm.sample(10.5)
        self.assertEqual(s_edge.state, FadeState.FADING)
        self.assertAlmostEqual(s_edge.alpha, 1.0)

        s_mid = sm.sample(11.0)
        self.assertEqual(s_mid.state, FadeState.FADING)
        self.assertAlmostEqual(s_mid.alpha, 0.5)

        s_done = sm.sample(11.5)
        self.assertEqual(s_done.state, FadeState.IDLE)
        self.assertEqual(s_done.finished_asset, "banner")

        # Preemption mid-HOLDING must report preempted=True and restart cleanly.
        self.assertFalse(sm.trigger("first", now=20.0, duration_s=1.0, hold_s=2.0))
        self.assertEqual(sm.sample(20.5).state, FadeState.HOLDING)
        self.assertTrue(sm.trigger("second", now=20.5, duration_s=0.0, hold_s=0.5))
        # Hold-only (duration_s=0): stays at 1.0 for 0.5s then cuts cleanly to IDLE.
        self.assertEqual(sm.sample(20.99).state, FadeState.HOLDING)
        self.assertAlmostEqual(sm.sample(20.99).alpha, 1.0)
        cut = sm.sample(21.0)
        self.assertEqual(cut.state, FadeState.IDLE)
        self.assertEqual(cut.finished_asset, "second")


if __name__ == "__main__":
    unittest.main()
