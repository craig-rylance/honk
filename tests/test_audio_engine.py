"""Unit tests for AudioEngine argument construction, preemption, and cleanup."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

from honk.audio import AudioEngine
from honk.config import AudioConfig


class TestAudioEngine(unittest.TestCase):
    def test_play_monitors_default_output_by_default_and_preempts_both_streams(self) -> None:
        with tempfile.TemporaryDirectory(prefix="honk-aud-test-") as tmp:
            tmp_path = Path(tmp)
            args_log = tmp_path / "args.log"
            fake_player = tmp_path / "fake-pw-play"
            fake_player.write_text(
                f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >> "{args_log}"
sleep 10
""",
                encoding="utf-8",
            )
            fake_player.chmod(fake_player.stat().st_mode | stat.S_IXUSR)

            wav1 = tmp_path / "one.wav"
            wav2 = tmp_path / "two.wav"
            wav1.write_bytes(b"RIFF")
            wav2.write_bytes(b"RIFF")

            cfg = AudioConfig(
                target="honk_audio_sink",
                source="honk_virtual_mic",
                monitor=True,
                monitor_volume=0.6,
                player=str(fake_player),
                latency_ms=20,
                default_volume=0.8,
                preempt=True,
            )
            engine = AudioEngine(cfg)
            try:
                self.assertTrue(engine.play(wav1))
                self.assertEqual(engine.active_count, 1)
                first_pids = [p.pid for p in engine._active[0].procs]
                self.assertEqual(len(first_pids), 2)

                deadline = time.monotonic() + 2.0
                while (
                    not args_log.exists() or len(args_log.read_text().splitlines()) < 2
                ) and time.monotonic() < deadline:
                    time.sleep(0.01)

                # Preempt with wav2 at custom volume -> BOTH first pids must be terminated.
                self.assertTrue(engine.play(wav2, volume=0.5))
                self.assertEqual(engine.active_count, 1)
                second_pids = [p.pid for p in engine._active[0].procs]
                self.assertEqual(len(second_pids), 2)
                for pid in first_pids:
                    with self.assertRaises(ProcessLookupError):
                        os.kill(pid, 0)

                deadline = time.monotonic() + 2.0
                while len(args_log.read_text().splitlines()) < 4 and time.monotonic() < deadline:
                    time.sleep(0.01)

                lines = args_log.read_text().splitlines()
                self.assertEqual(len(lines), 4)

                # First trigger: one strict virtual-mic route + one default-output monitor route.
                wav1_lines = [l for l in lines[:2]]
                mic_line = next(l for l in wav1_lines if "--target=honk_audio_sink" in l)
                mon_line = next(l for l in wav1_lines if "--target=" not in l)
                self.assertIn("--volume=0.8000", mic_line)
                self.assertIn("node.dont-reconnect = true", mic_line)
                self.assertIn("--volume=0.6000", mon_line)
                self.assertIn(str(wav1), mic_line)
                self.assertIn(str(wav1), mon_line)

                # Second trigger: custom volume on mic route, monitor_volume on monitor route.
                wav2_mic = next(l for l in lines[2:] if "--target=honk_audio_sink" in l)
                self.assertIn("--volume=0.5000", wav2_mic)
                self.assertIn(str(wav2), wav2_mic)
            finally:
                engine.stop()
                self.assertEqual(engine.active_count, 0)

    def test_play_with_monitor_disabled_targets_only_virtual_mic_sink(self) -> None:
        with tempfile.TemporaryDirectory(prefix="honk-aud-nomon-") as tmp:
            tmp_path = Path(tmp)
            args_log = tmp_path / "args.log"
            fake_player = tmp_path / "fake-pw-play"
            fake_player.write_text(
                f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >> "{args_log}"
sleep 10
""",
                encoding="utf-8",
            )
            fake_player.chmod(fake_player.stat().st_mode | stat.S_IXUSR)
            wav = tmp_path / "only.wav"
            wav.write_bytes(b"RIFF")

            cfg = AudioConfig(
                target="honk_audio_sink",
                source="honk_virtual_mic",
                monitor=False,
                player=str(fake_player),
            )
            engine = AudioEngine(cfg)
            try:
                self.assertTrue(engine.play(wav))
                self.assertEqual(len(engine._active[0].procs), 1)
                deadline = time.monotonic() + 2.0
                while not args_log.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                lines = args_log.read_text().splitlines()
                self.assertEqual(len(lines), 1)
                self.assertIn("--target=honk_audio_sink", lines[0])
                self.assertIn("node.dont-reconnect = true", lines[0])
            finally:
                engine.stop()

    def test_ffmpeg_pipeline_player_shares_process_group_and_stops(self) -> None:
        with tempfile.TemporaryDirectory(prefix="honk-aud-ff-") as tmp:
            tmp_path = Path(tmp)
            for name in ("ffmpeg", "player"):
                stub = tmp_path / name
                stub.write_text("#!/bin/sh\nexec sleep 10\n", encoding="utf-8")
                stub.chmod(0o755)
            clip = tmp_path / "clip.m4a"
            clip.write_bytes(b"x")

            engine = AudioEngine(AudioConfig(player=str(tmp_path / "player"), monitor=False))
            with mock.patch.dict(os.environ, {"PATH": f"{tmp}:{os.environ['PATH']}"}):
                self.assertTrue(engine.play(clip))
            try:
                decoder, player = engine._active[0].procs
                self.assertEqual(os.getpgid(player.pid), decoder.pid)
                self.assertNotEqual(os.getpgid(player.pid), os.getpgid(0))
            finally:
                engine.stop()
            self.assertIsNotNone(decoder.poll())
            self.assertIsNotNone(player.poll())

    @unittest.skipUnless(shutil.which("ffmpeg") is not None, "ffmpeg required")
    def test_ffmpeg_fallback_decodes_clip_but_not_files_it_references(self) -> None:
        with tempfile.TemporaryDirectory(prefix="honk-aud-pl-") as tmp:
            tmp_path = Path(tmp)
            played = tmp_path / "played.raw"
            player = tmp_path / "player"
            player.write_text(f"#!/bin/sh\nexec cat > '{played}'\n", encoding="utf-8")
            player.chmod(0o755)
            with wave.open(str(tmp_path / "other.wav"), "wb") as wav:
                wav.setparams((1, 2, 48000, 0, "NONE", ""))
                wav.writeframes(bytes(9600))
            clip = tmp_path / "clip.m4a"
            subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-i", str(tmp_path / "other.wav"), str(clip)],
                check=True,
            )
            playlist = tmp_path / "playlist.m4a"
            playlist.write_text("ffconcat version 1.0\nfile other.wav\n", encoding="utf-8")

            engine = AudioEngine(AudioConfig(player=str(player), monitor=False))
            sizes = {}
            for path in (clip, playlist):
                self.assertTrue(engine.play(path))
                for proc in engine._active[0].procs:
                    proc.wait(timeout=5.0)
                sizes[path] = played.stat().st_size
            self.assertGreater(sizes[clip], 0)
            self.assertEqual(sizes[playlist], 0)


if __name__ == "__main__":
    unittest.main()
