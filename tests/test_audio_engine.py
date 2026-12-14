"""Unit tests for AudioEngine argument construction, preemption, and cleanup."""

from __future__ import annotations

import os
import stat
import tempfile
import time
import unittest
from pathlib import Path

from honk.audio import AudioEngine
from honk.config import AudioConfig


class TestAudioEngine(unittest.TestCase):
    def test_play_passes_strict_target_args_and_preempts_cleanly(self) -> None:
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
                player=str(fake_player),
                latency_ms=20,
                default_volume=0.8,
                preempt=True,
            )
            engine = AudioEngine(cfg)
            try:
                self.assertTrue(engine.play(wav1))
                self.assertEqual(engine.active_count, 1)
                first_pid = engine._active[0].procs[0].pid

                # Wait briefly for fake player to log its args.
                deadline = time.monotonic() + 2.0
                while not args_log.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)

                # Preempt with wav2 at custom volume.
                self.assertTrue(engine.play(wav2, volume=0.5))
                self.assertEqual(engine.active_count, 1)
                second_pid = engine._active[0].procs[0].pid
                self.assertNotEqual(first_pid, second_pid)

                # First process must already be terminated & reaped.
                with self.assertRaises(ProcessLookupError):
                    os.kill(first_pid, 0)

                deadline = time.monotonic() + 2.0
                while len(args_log.read_text().splitlines()) < 2 and time.monotonic() < deadline:
                    time.sleep(0.01)

                lines = args_log.read_text().splitlines()
                self.assertEqual(len(lines), 2)
                self.assertIn("--target=honk_audio_sink", lines[0])
                self.assertIn("--latency=20ms", lines[0])
                self.assertIn("--volume=0.8000", lines[0])
                self.assertIn("node.dont-reconnect = true", lines[0])
                self.assertIn(str(wav1), lines[0])

                self.assertIn("--volume=0.5000", lines[1])
                self.assertIn(str(wav2), lines[1])
            finally:
                engine.stop()
                self.assertEqual(engine.active_count, 0)


if __name__ == "__main__":
    unittest.main()
