"""Isolated PipeWire + WirePlumber + PipeWire-Pulse integration test.

Starts a completely private PipeWire session in a temporary directory with all host
hardware monitors disabled so the host system is never modified or disturbed.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path

import numpy as np

from honk.video import yuyv_to_rgb

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
PW_CONF_SRC = REPO_ROOT / "config" / "pipewire" / "99-honk-virtual-mic.conf"
DEMO_PNG = REPO_ROOT / "examples" / "assets" / "demo.png"
DEMO_WAV = REPO_ROOT / "examples" / "assets" / "demo.wav"

REQUIRED_TOOLS = (
    "dbus-run-session",
    "pipewire",
    "wireplumber",
    "pipewire-pulse",
    "pw-play",
    "pw-loopback",
    "parecord",
    "pactl",
)


def _analyze_s16le(path: Path) -> tuple[int, int, float]:
    if not path.exists():
        return 0, 0, 0.0
    raw = path.read_bytes()
    n = len(raw) // 2
    if n == 0:
        return 0, 0, 0.0
    samples = struct.unpack(f"<{n}h", raw[: n * 2])
    peak = max(abs(s) for s in samples)
    rms = (sum(s * s for s in samples) / n) ** 0.5
    return len(raw), peak, rms


@unittest.skipUnless(
    all(shutil.which(t) is not None for t in REQUIRED_TOOLS),
    "PipeWire / WirePlumber / PulseAudio CLI tools required for isolated PipeWire test",
)
class TestPipeWireIsolated(unittest.TestCase):
    def test_real_pipewire_routing_zero_speaker_bleed_and_missing_target_safety(self) -> None:
        with tempfile.TemporaryDirectory(prefix="honk-pw-test-") as tmp:
            tmp_path = Path(tmp)
            rt = tmp_path / "run"
            cfg_home = tmp_path / "config"
            state_home = tmp_path / "state"
            cache_home = tmp_path / "cache"
            pw_conf_d = cfg_home / "pipewire" / "pipewire.conf.d"
            wp_main = cfg_home / "wireplumber" / "main.lua.d"
            wp_bt = cfg_home / "wireplumber" / "bluetooth.lua.d"
            assets_dir = tmp_path / "assets"
            rt.mkdir(mode=0o700)
            for d in (pw_conf_d, wp_main, wp_bt, state_home, cache_home, assets_dir):
                d.mkdir(parents=True, exist_ok=True)

            # Disable all host hardware monitors inside the isolated session.
            (wp_main / "51-disable-hw.lua").write_text(
                "alsa_monitor.enabled = false\n"
                "v4l2_monitor.enabled = false\n"
                "libcamera_monitor.enabled = false\n",
                encoding="utf-8",
            )
            (wp_bt / "51-disable-bt.lua").write_text("bluez_monitor.enabled = false\n", encoding="utf-8")

            # Add a high-priority fake speaker sink to verify default speakers are untouched
            # and receive zero audio bleed.
            (pw_conf_d / "10-fake-speakers.conf").write_text(
                """
context.objects = [
    { factory = adapter
        args = {
            factory.name     = support.null-audio-sink
            node.name        = "fake_desktop_speakers"
            node.description = "Fake Desktop Speakers"
            media.class      = "Audio/Sink"
            audio.rate       = 48000
            audio.channels   = 2
            audio.position   = [ FL FR ]
            priority.session = 1000
        }
    }
]
""",
                encoding="utf-8",
            )
            # Install the repository's ACTUAL PipeWire virtual mic config.
            shutil.copy2(PW_CONF_SRC, pw_conf_d / "99-honk-virtual-mic.conf")
            shutil.copy2(DEMO_PNG, assets_dir / "demo.png")
            shutil.copy2(DEMO_WAV, assets_dir / "demo.wav")

            frames_file = tmp_path / "frames.yuyv"
            sock_path = rt / "honk.sock"
            honk_cfg = tmp_path / "config.toml"
            honk_cfg.write_text(
                f"""
[daemon]
assets_dir = "{assets_dir}"
socket_path = "{sock_path}"

[video]
device = "file:{frames_file}"
width = 160
height = 90
fps = 30
pixel_format = "YUYV"

[audio]
target = "honk_audio_sink"
source = "honk_virtual_mic"
latency_ms = 20

[fade]
duration_ms = 500
""",
                encoding="utf-8",
            )

            # Second config with monitor=false and missing sink: proves zero speaker bleed when off.
            bad_cfg = tmp_path / "bad_config.toml"
            bad_sock = rt / "honk-bad.sock"
            bad_cfg.write_text(
                f"""
[daemon]
assets_dir = "{assets_dir}"
socket_path = "{bad_sock}"

[video]
device = "null"
width = 160
height = 90
fps = 30

[audio]
target = "nonexistent_honk_sink"
source = "honk_virtual_mic"
monitor = false
""",
                encoding="utf-8",
            )

            env = os.environ.copy()
            env["HOME"] = str(tmp_path)
            env["XDG_RUNTIME_DIR"] = str(rt)
            env["XDG_CONFIG_HOME"] = str(cfg_home)
            env["XDG_STATE_HOME"] = str(state_home)
            env["XDG_CACHE_HOME"] = str(cache_home)
            env["PYTHONPATH"] = str(SRC_DIR)
            env.pop("PULSE_SERVER", None)
            env.pop("PIPEWIRE_REMOTE", None)

            status_out = tmp_path / "status.json"
            default_sink_out = tmp_path / "default_sink.txt"
            mic_raw = tmp_path / "mic.raw"
            spk_raw = tmp_path / "spk.raw"
            spk_bad_raw = tmp_path / "spk_bad.raw"

            py = sys.executable
            script = f"""
set -euo pipefail
pipewire >"{tmp_path}/pw.log" 2>&1 &
PW_PID=$!
sleep 0.4
wireplumber >"{tmp_path}/wp.log" 2>&1 &
WP_PID=$!
sleep 0.4
pipewire-pulse >"{tmp_path}/pwp.log" 2>&1 &
PWP_PID=$!
DAEMON_PID=""
BAD_PID=""
cleanup() {{
    kill $BAD_PID $DAEMON_PID $PWP_PID $WP_PID $PW_PID 2>/dev/null || true
    wait $BAD_PID $DAEMON_PID $PWP_PID $WP_PID $PW_PID 2>/dev/null || true
}}
trap cleanup EXIT
sleep 0.8

pactl get-default-sink > "{default_sink_out}"

"{py}" -m honk.daemon --config "{honk_cfg}" >"{tmp_path}/honkd.log" 2>&1 &
DAEMON_PID=$!
for _ in $(seq 1 50); do
    [[ -S "{sock_path}" ]] && break
    sleep 0.05
done

"{py}" -m honk.cli --socket "{sock_path}" status --json > "{status_out}"

# Record simultaneously from Honk Virtual Mic and Fake Desktop Speakers
parecord --raw --rate=48000 --channels=2 --format=s16le --latency-msec=20 -d honk_virtual_mic "{mic_raw}" &
R1=$!
parecord --raw --rate=48000 --channels=2 --format=s16le --latency-msec=20 -d fake_desktop_speakers.monitor "{spk_raw}" &
R2=$!
sleep 0.25

"{py}" -m honk.cli --socket "{sock_path}" demo
sleep 0.70

kill -TERM $R1 $R2 2>/dev/null || true
wait $R1 $R2 2>/dev/null || true
kill -TERM $DAEMON_PID 2>/dev/null || true
wait $DAEMON_PID 2>/dev/null || true
DAEMON_PID=""

# Verify missing target sink NEVER bleeds to desktop speakers
"{py}" -m honk.daemon --config "{bad_cfg}" >"{tmp_path}/honkd_bad.log" 2>&1 &
BAD_PID=$!
for _ in $(seq 1 50); do
    [[ -S "{bad_sock}" ]] && break
    sleep 0.05
done

parecord --raw --rate=48000 --channels=2 --format=s16le --latency-msec=20 -d fake_desktop_speakers.monitor "{spk_bad_raw}" &
R3=$!
sleep 0.20
"{py}" -m honk.cli --socket "{bad_sock}" demo
sleep 0.50
kill -TERM $R3 2>/dev/null || true
wait $R3 2>/dev/null || true
"""
            proc = subprocess.run(
                ["dbus-run-session", "--", "bash", "-c", script],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")

            # 1. Default sink remained fake_desktop_speakers (not hijacked by honk_audio_sink)
            self.assertEqual(default_sink_out.read_text().strip(), "fake_desktop_speakers")

            # 2. honk status reported healthy PipeWire sink + virtual mic
            status_json = json.loads(status_out.read_text())
            self.assertTrue(status_json["ok"])
            self.assertTrue(status_json["data"]["audio"]["ok"])
            self.assertTrue(status_json["data"]["audio"]["target_sink_present"])
            self.assertTrue(status_json["data"]["audio"]["source_mic_present"])
            self.assertTrue(status_json["data"]["healthy"])

            # 3. With default monitor=true, triggered clip arrived strongly on BOTH honk_virtual_mic
            #    AND fake_desktop_speakers (default sound output) so the user hears it too!
            mic_bytes, mic_peak, mic_rms = _analyze_s16le(mic_raw)
            spk_bytes, spk_peak, spk_rms = _analyze_s16le(spk_raw)
            self.assertGreater(mic_bytes, 48000)
            self.assertGreater(mic_peak, 10000, f"Expected strong signal on virtual mic, got peak={mic_peak}")
            self.assertGreater(mic_rms, 1500.0)
            self.assertGreater(spk_bytes, 48000)
            self.assertGreater(spk_peak, 10000, f"Expected triggered sound on default output, got peak={spk_peak}")
            self.assertGreater(spk_rms, 1500.0)

            # 4. With monitor=false and missing target sink, ZERO audio leaked to desktop speakers
            bad_bytes, bad_peak, _ = _analyze_s16le(spk_bad_raw)
            self.assertGreater(bad_bytes, 20000)
            self.assertEqual(bad_peak, 0, f"Speaker bleed on missing target with monitor=false! peak={bad_peak}")

            # 5. Captured video frames show idle -> bright demo.png -> smooth fade back to idle
            frame_size = 160 * 90 * 2
            raw_video = frames_file.read_bytes()
            n_frames = len(raw_video) // frame_size
            self.assertGreaterEqual(n_frames, 20)
            means = [
                float(
                    yuyv_to_rgb(
                        np.frombuffer(raw_video[i * frame_size : (i + 1) * frame_size], dtype=np.uint8),
                        160,
                        90,
                    ).mean()
                )
                for i in range(n_frames)
            ]
            self.assertLess(means[0], 2.0)  # started idle (black)
            self.assertGreater(max(means), 25.0)  # demo.png popped at 100% (~30 mean luminance)
            self.assertLess(means[-1], 2.0)  # faded cleanly back to idle

    def test_physical_mic_selection_passthrough_and_sfx_mixing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="honk-pw-mic-pt-") as tmp:
            tmp_path = Path(tmp)
            rt = tmp_path / "run"
            cfg_home = tmp_path / "config"
            state_home = tmp_path / "state"
            cache_home = tmp_path / "cache"
            pw_conf_d = cfg_home / "pipewire" / "pipewire.conf.d"
            wp_main = cfg_home / "wireplumber" / "main.lua.d"
            wp_bt = cfg_home / "wireplumber" / "bluetooth.lua.d"
            assets_dir = tmp_path / "assets"
            rt.mkdir(mode=0o700)
            for d in (pw_conf_d, wp_main, wp_bt, state_home, cache_home, assets_dir):
                d.mkdir(parents=True, exist_ok=True)

            (wp_main / "51-disable-hw.lua").write_text(
                "alsa_monitor.enabled = false\n"
                "v4l2_monitor.enabled = false\n"
                "libcamera_monitor.enabled = false\n",
                encoding="utf-8",
            )
            (wp_bt / "51-disable-bt.lua").write_text("bluez_monitor.enabled = false\n", encoding="utf-8")

            # Fake desktop speakers + fake mono physical USB mic + real Honk Virtual Mic config
            (pw_conf_d / "10-fake-hw.conf").write_text(
                """
context.objects = [
    { factory = adapter
        args = {
            factory.name     = support.null-audio-sink
            node.name        = "fake_desktop_speakers"
            node.description = "Fake Desktop Speakers"
            media.class      = "Audio/Sink"
            audio.rate       = 48000
            audio.channels   = 2
            audio.position   = [ FL FR ]
            priority.session = 1000
        }
    }
]
context.modules = [
    { name = libpipewire-module-loopback
        args = {
            node.description = "Fake Physical USB Mic"
            audio.rate       = 48000
            audio.channels   = 1
            audio.position   = [ MONO ]
            capture.props = {
                node.name        = "fake_mic_injector"
                media.class      = "Audio/Sink"
                priority.session = 0
            }
            playback.props = {
                node.name        = "fake_usb_mic"
                node.description = "Fake Physical USB Mic"
                media.class      = "Audio/Source"
                priority.session = 500
            }
        }
    }
]
""",
                encoding="utf-8",
            )
            shutil.copy2(PW_CONF_SRC, pw_conf_d / "99-honk-virtual-mic.conf")
            shutil.copy2(DEMO_PNG, assets_dir / "demo.png")
            shutil.copy2(DEMO_WAV, assets_dir / "demo.wav")

            # Synthesize a mono "voice" tone injected into fake_usb_mic
            voice_wav = tmp_path / "voice.wav"
            with wave.open(str(voice_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(48000)
                wf.writeframes(
                    b"".join(
                        struct.pack("<h", int(9000 * math.sin(2.0 * math.pi * 280.0 * i / 48000)))
                        for i in range(int(48000 * 0.7))
                    )
                )

            sock_path = rt / "honk.sock"
            honk_cfg = tmp_path / "config.toml"
            honk_cfg.write_text(
                f"""
[daemon]
assets_dir = "{assets_dir}"
socket_path = "{sock_path}"

[video]
device = "null"
width = 160
height = 90
fps = 30

[audio]
target = "honk_audio_sink"
source = "honk_virtual_mic"
latency_ms = 20
""",
                encoding="utf-8",
            )

            env = os.environ.copy()
            env["HOME"] = str(tmp_path)
            env["XDG_RUNTIME_DIR"] = str(rt)
            env["XDG_CONFIG_HOME"] = str(cfg_home)
            env["XDG_STATE_HOME"] = str(state_home)
            env["XDG_CACHE_HOME"] = str(cache_home)
            env["PYTHONPATH"] = str(SRC_DIR)
            env.pop("PULSE_SERVER", None)
            env.pop("PIPEWIRE_REMOTE", None)

            devices_json = tmp_path / "devices.json"
            status_json = tmp_path / "status.json"
            voice_only_raw = tmp_path / "voice_only.raw"
            spk_voice_only_raw = tmp_path / "spk_voice_only.raw"
            mixed_raw = tmp_path / "mixed.raw"
            spk_mixed_raw = tmp_path / "spk_mixed.raw"
            after_clear_raw = tmp_path / "after_clear.raw"

            py = sys.executable
            script = f"""
set -euo pipefail
pipewire >"{tmp_path}/pw.log" 2>&1 & PW=$!; sleep 0.4
wireplumber >"{tmp_path}/wp.log" 2>&1 & WP=$!; sleep 0.4
pipewire-pulse >"{tmp_path}/pwp.log" 2>&1 & PWP=$!; sleep 0.8
DAEMON_PID=""
cleanup() {{ kill $DAEMON_PID $PWP $WP $PW 2>/dev/null || true; wait $DAEMON_PID $PWP $WP $PW 2>/dev/null || true; }}
trap cleanup EXIT

"{py}" -m honk.daemon --config "{honk_cfg}" >"{tmp_path}/honkd.log" 2>&1 &
DAEMON_PID=$!
for _ in $(seq 1 50); do
    [[ -S "{sock_path}" ]] && break
    sleep 0.05
done

# 1. Verify `honk devices --json` discovers fake_usb_mic and excludes honk_virtual_mic/monitors
"{py}" -m honk.cli devices --config "{honk_cfg}" --json > "{devices_json}"

# 2. Live-select fake_usb_mic via `honk select --mic fake_usb_mic` (hot-reloads honkd!)
"{py}" -m honk.cli select --config "{honk_cfg}" --socket "{sock_path}" --mic fake_usb_mic
sleep 0.4
"{py}" -m honk.cli --socket "{sock_path}" status --json > "{status_json}"

# 3. Record voice-only passthrough on BOTH honk_virtual_mic and default speakers
#    (voice MUST reach virtual mic and MUST NOT echo on default speakers!)
parecord --raw --rate=48000 --channels=2 --format=s16le --latency-msec=20 -d honk_virtual_mic "{voice_only_raw}" &
R1=$!
parecord --raw --rate=48000 --channels=2 --format=s16le --latency-msec=20 -d fake_desktop_speakers.monitor "{spk_voice_only_raw}" &
R1_SPK=$!
sleep 0.2
pw-play --target=fake_mic_injector "{voice_wav}"
sleep 0.2
kill -TERM $R1 $R1_SPK 2>/dev/null || true; wait $R1 $R1_SPK 2>/dev/null || true

# 4. Record mixed voice + `honk demo` SFX on honk_virtual_mic AND default speakers
#    (triggered SFX MUST play on BOTH virtual mic AND default speakers!)
parecord --raw --rate=48000 --channels=2 --format=s16le --latency-msec=20 -d honk_virtual_mic "{mixed_raw}" &
R2=$!
parecord --raw --rate=48000 --channels=2 --format=s16le --latency-msec=20 -d fake_desktop_speakers.monitor "{spk_mixed_raw}" &
R2_SPK=$!
sleep 0.2
pw-play --target=fake_mic_injector "{voice_wav}" & V=$!
sleep 0.15
"{py}" -m honk.cli --socket "{sock_path}" demo
wait $V
sleep 0.25
kill -TERM $R2 $R2_SPK 2>/dev/null || true; wait $R2 $R2_SPK 2>/dev/null || true

# 5. Disable mic passthrough live via `honk select --mic none` and confirm voice stops passing through
"{py}" -m honk.cli select --config "{honk_cfg}" --socket "{sock_path}" --mic none
sleep 0.3
parecord --raw --rate=48000 --channels=2 --format=s16le --latency-msec=20 -d honk_virtual_mic "{after_clear_raw}" &
R3=$!
sleep 0.2
pw-play --target=fake_mic_injector "{voice_wav}"
sleep 0.2
kill -TERM $R3 2>/dev/null || true; wait $R3 2>/dev/null || true
"""
            proc = subprocess.run(
                ["dbus-run-session", "--", "bash", "-c", script],
                env=env,
                capture_output=True,
                text=True,
                timeout=35,
            )
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")

            # 1. `honk devices` discovered fake_usb_mic and excluded virtual/monitor sources
            devs = json.loads(devices_json.read_text())["data"]
            mic_names = [m["name"] for m in devs["microphones"]]
            self.assertIn("fake_usb_mic", mic_names)
            self.assertNotIn("honk_virtual_mic", mic_names)
            self.assertNotIn("honk_audio_sink.monitor", mic_names)

            # 2. `honk status` reports active physical mic passthrough + local monitor=true
            st = json.loads(status_json.read_text())["data"]
            self.assertTrue(st["healthy"])
            self.assertTrue(st["audio"]["monitor"])
            self.assertEqual(st["audio"]["input_source"], "fake_usb_mic")
            self.assertTrue(st["audio"]["input_source_present"])
            self.assertTrue(st["audio"]["passthrough_active"])

            # 3. Physical mic voice arrived cleanly on honk_virtual_mic and ZERO echoed to speakers
            _, voice_peak, voice_rms = _analyze_s16le(voice_only_raw)
            spk_v_bytes, spk_v_peak, _ = _analyze_s16le(spk_voice_only_raw)
            self.assertGreater(voice_peak, 7000, f"Expected voice passthrough, got peak={voice_peak}")
            self.assertGreater(voice_rms, 2000.0)
            self.assertGreater(spk_v_bytes, 48000)
            self.assertEqual(spk_v_peak, 0, f"Voice echoed to desktop speakers! peak={spk_v_peak}")

            # 4. Triggered demo.wav mixed with voice on virtual mic AND played on default speakers
            _, mixed_peak, _ = _analyze_s16le(mixed_raw)
            _, spk_sfx_peak, _ = _analyze_s16le(spk_mixed_raw)
            self.assertGreater(mixed_peak, 15000, f"Expected mixed voice+sfx peak, got {mixed_peak}")
            self.assertGreater(spk_sfx_peak, 10000, f"Expected SFX on default output, got peak={spk_sfx_peak}")

            # 5. After `honk select --mic none`, voice no longer passes through
            _, cleared_peak, _ = _analyze_s16le(after_clear_raw)
            self.assertEqual(cleared_peak, 0, f"Expected silence after --mic none, got peak={cleared_peak}")


if __name__ == "__main__":
    unittest.main()
