"""Tests for the sandboxed image decoder and honkd's handling of misbehaving decoder processes."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from honk import decoder
from honk.assets import (
    AssetError,
    DecoderUnavailable,
    FileSignature,
    ImageKey,
    build_idle_frame,
    load_asset_cache,
)
from honk.config import parse_config_dict
from honk.decoder_client import ImageDecoder

SRC_DIR = Path(__file__).resolve().parent.parent / "src"

ESCAPE_ATTEMPTS = """
import json, mmap, os, signal, socket, sys
sys.path.insert(0, sys.argv[1])
from honk.sandbox import lock_down

def fork():
    if os.fork() == 0:
        os._exit(0)

attempts = {
    "read file": lambda: open("/etc/passwd").read(),
    "write file": lambda: open(sys.argv[2], "w"),
    "list directory": lambda: os.listdir("/proc"),
    "unix socket": lambda: socket.socket(socket.AF_UNIX),
    "tcp socket": lambda: socket.socket(socket.AF_INET),
    "signal": lambda: os.kill(parent, 0),
    "executable memory": lambda: mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_EXEC),
    "fork": fork,
}
parent = os.getppid()
if sys.argv[3] == "locked":
    lock_down()
allowed = []
for name, attempt in attempts.items():
    try:
        attempt()
        allowed.append(name)
    except OSError:
        pass
os.write(1, json.dumps(allowed).encode())
try:
    os.execv("/bin/echo", ["echo", " exec"])
except OSError:
    os._exit(0)
"""

# Speaks the decoder protocol but misbehaves as told by the "image" it receives.
FAKE_WORKER = """
import json, os, socket, struct, sys, time
channel = socket.socket(fileno=0)
def send(header, payload=b""):
    raw = header if isinstance(header, bytes) else json.dumps(header).encode()
    channel.sendall(struct.pack("!I", len(raw)) + raw + payload)
send({"ready": True})
while True:
    data, fds, _, _ = socket.recv_fds(channel, 65536, 1)
    if not data:
        break
    script = os.read(fds[0], 1 << 20).decode()
    os.close(fds[0])
    exec(script)
"""


class DecoderTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="honk-decoder-")
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.decoder = ImageDecoder(timeout_s=10.0)
        self.addCleanup(self.decoder.close)

    def key(self, path: Path, **overrides) -> ImageKey:
        values = {
            "file": FileSignature(path, 0, 0, 0),
            "width": 64,
            "height": 36,
            "pixel_format": "RGB24",
            "fit_mode": "contain",
            "max_bytes": 1 << 20,
        }
        return ImageKey(**{**values, **overrides})

    def config(self, **video):
        return parse_config_dict(
            {
                "daemon": {"assets_dir": str(self.tmp)},
                "video": {"width": 64, "height": 36, "pixel_format": "RGB24", **video},
            }
        )


class TestSandbox(DecoderTestCase):
    def run_attempts(self, mode: str) -> str:
        proc = subprocess.run(
            [sys.executable, "-c", ESCAPE_ATTEMPTS, str(SRC_DIR), str(self.tmp / "out"), mode],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout.strip()

    def test_locked_down_process_cannot_reach_anything(self) -> None:
        # The control run proves that the attempts would otherwise succeed.
        self.assertEqual(
            self.run_attempts("open"),
            '["read file", "write file", "list directory", "unix socket", "tcp socket", '
            '"signal", "executable memory", "fork"] exec',
        )
        self.assertEqual(self.run_attempts("locked"), "[]")

    def test_honkd_never_loads_pillow(self) -> None:
        subprocess.run(
            [sys.executable, "-c", "import sys, honk.daemon; assert 'PIL' not in sys.modules"],
            env={**os.environ, "PYTHONPATH": str(SRC_DIR)},
            check=True,
        )


class TestRealDecoder(DecoderTestCase):
    def test_all_formats_decode_inside_the_sandbox(self) -> None:
        red = Image.new("RGB", (64, 36), (230, 20, 20))
        blue = Image.new("RGB", (64, 36), (20, 20, 230))
        exif = Image.Exif()
        exif[0x0112] = 6  # stored rotated by 90 degrees
        red.save(self.tmp / "png.png")
        red.convert("P").save(self.tmp / "palette.png")
        red.save(self.tmp / "jpeg.jpg")
        red.save(self.tmp / "progressive.jpg", progressive=True)
        red.convert("CMYK").save(self.tmp / "cmyk.jpg")
        red.resize((36, 64)).save(self.tmp / "exif.jpg", exif=exif)
        red.save(self.tmp / "lossy.webp")
        red.save(self.tmp / "lossless.webp", lossless=True)
        for name in ("animated.gif", "animated.webp", "animated.png"):
            red.save(self.tmp / name, save_all=True, append_images=[blue], duration=50)

        for path in sorted(self.tmp.iterdir()):
            with self.subTest(path.name):
                image = self.decoder.compile(self.key(path))
                self.assertEqual(len(image.frames), 2 if path.stem == "animated" else 1)
                self.assertEqual(image.frames[0].pixels.shape, (36, 64, 3))
                pixel = image.frames[0].pixels[18, 32].astype(int)
                self.assertLess(np.abs(pixel - (230, 20, 20)).max(), 30)

    def test_unsupported_content_and_corrupt_files_are_rejected(self) -> None:
        # Pillow would hand this to Ghostscript based on its content.
        postscript = self.tmp / "postscript.png"
        postscript.write_bytes(
            b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 9 9\nshowpage\n%%EOF\n"
        )
        truncated = self.tmp / "truncated.png"
        Image.effect_noise((64, 36), 50).save(truncated)
        truncated.write_bytes(truncated.read_bytes()[:600])
        with self.assertRaisesRegex(AssetError, "postscript.png: cannot identify image file"):
            self.decoder.compile(self.key(postscript))
        with self.assertRaisesRegex(AssetError, "truncated.png: "):
            self.decoder.compile(self.key(truncated))

    def test_limits_are_enforced_before_decoding(self) -> None:
        def encode(image: Image.Image, fmt: str, **kwargs) -> io.BytesIO:
            buffer = io.BytesIO()
            image.save(buffer, fmt, **kwargs)
            return buffer

        frames = [Image.new("RGB", (10, 10), (i * 40, 0, 0)) for i in range(5)]
        animation = encode(frames[0], "GIF", save_all=True, append_images=frames[1:])
        self.assertEqual(decoder.read_info(animation).frame_count, 5)
        with mock.patch("honk.decoder.MAX_IMAGE_PIXELS", 10_000):
            decoder.read_info(encode(Image.new("RGB", (100, 100)), "PNG"))
            with self.assertRaisesRegex(ValueError, "100x101 exceeds the limit"):
                decoder.read_info(encode(Image.new("RGB", (100, 101)), "PNG"))
        for limit, value in (("MAX_SOURCE_FRAMES", 4), ("MAX_ANIMATION_PIXELS", 499)):
            with (
                mock.patch(f"honk.decoder.{limit}", value),
                self.assertRaisesRegex(ValueError, "animation is too long"),
            ):
                decoder.read_info(animation)

    def test_running_worker_is_locked_down_before_it_reports_ready(self) -> None:
        def seccomp_filters(pid: int | str) -> int:
            status = Path(f"/proc/{pid}/status").read_text(encoding="ascii")
            return int(status.split("Seccomp_filters:")[1].split()[0])

        worker = self.decoder._take_worker()
        self.addCleanup(self.decoder._release_worker, worker)
        worker._wait_ready()
        # Relative, because the test itself may run under a filter (e.g. in a container).
        self.assertEqual(seccomp_filters(worker._proc.pid), seccomp_filters("self") + 1)

    def test_dead_spare_worker_is_replaced(self) -> None:
        path = self.tmp / "red.png"
        Image.new("RGB", (64, 36), (230, 20, 20)).save(path)
        self.decoder.compile(self.key(path))
        self.decoder._spare.stop()
        self.assertEqual(len(self.decoder.compile(self.key(path)).frames), 1)


class TestMisbehavingDecoder(DecoderTestCase):
    def setUp(self) -> None:
        super().setUp()
        patcher = mock.patch("honk.decoder_client._BOOTSTRAP", FAKE_WORKER)
        patcher.start()
        self.addCleanup(patcher.stop)

    def script(self, code: str, name: str = "image.png") -> Path:
        path = self.tmp / name
        path.write_text(code, encoding="utf-8")
        return path

    def test_forged_replies_are_rejected(self) -> None:
        good = {"loop_count": 0, "frame_ends_s": [0.0], "frames": [[0, 0, 2, 2, False]]}
        two = [[0, 0, 2, 2, False]] * 2
        image = self.decoder.compile(self.key(self.script(f"send({good!r}, bytes(12))")))
        self.assertEqual(image.frames[0].pixels.shape, (2, 2, 3))

        forged = {
            "too tall": {"frames": [[35, 0, 2, 2, False]]},
            "too wide": {"frames": [[0, 63, 2, 2, False]]},
            "negative position": {"frames": [[-1, 0, 2, 2, False]]},
            "huge size": {"frames": [[0, 0, 2**40, 2**40, False]]},
            "float size": {"frames": [[0, 0, 2.0, 2, False]]},
            "short frame": {"frames": [[0, 0, 2]]},
            "no frames": {"frames": [], "frame_ends_s": []},
            "too many frames": {"frames": two * 200, "frame_ends_s": [0.0] * 400},
            "missing durations": {"frames": two},
            "backwards time": {"frames": two, "frame_ends_s": [2.0, 1.0]},
            "NaN duration": {"frame_ends_s": [float("nan")]},
            "infinite duration": {"frame_ends_s": [float("inf")]},
            "negative loops": {"loop_count": -1},
            "wrong type": {"frames": "x"},
        }
        for name, change in forged.items():
            with self.subTest(name):
                reply = json.dumps({**good, **change}).encode()
                path = self.script(f"send({reply!r}, bytes(5000))")
                with self.assertRaisesRegex(AssetError, "invalid reply"):
                    self.decoder.compile(self.key(path))
        for name, code in {
            "not JSON": "send(b'{{{{')",
            "not an object": "send([1])",
            "oversized header": "channel.sendall(b'\\xff' * 4)",
        }.items():
            with self.subTest(name), self.assertRaisesRegex(AssetError, "invalid reply"):
                self.decoder.compile(self.key(self.script(code)))

    def test_animation_larger_than_its_budget_is_rejected(self) -> None:
        reply = {
            "loop_count": 0,
            "frame_ends_s": [0.1, 0.2],
            "frames": [[0, 0, 36, 64, False]] * 2,
        }
        path = self.script(f"send({reply!r}, bytes({36 * 64 * 3 * 2}))")
        self.assertEqual(len(self.decoder.compile(self.key(path)).frames), 2)
        with self.assertRaisesRegex(AssetError, "invalid reply"):
            self.decoder.compile(self.key(path, max_bytes=36 * 64 * 3))

    def test_error_text_is_sanitized(self) -> None:
        path = self.script("send({'error': '\\x1b[2Jfake\\nlog line' + 'x' * 5000})")
        with self.assertRaises(AssetError) as caught:
            self.decoder.compile(self.key(path))
        self.assertIn("?[2Jfake?log line", str(caught.exception))
        self.assertLess(len(str(caught.exception)), 500)

    def test_crash_and_hang_only_fail_that_image(self) -> None:
        with self.assertRaisesRegex(AssetError, r"crashed \(SIGABRT\)"):
            self.decoder.compile(self.key(self.script("os.abort()")))
        self.decoder.timeout_s = 0.5
        started = time.monotonic()
        with self.assertRaisesRegex(AssetError, "took too long"):
            self.decoder.compile(self.key(self.script("time.sleep(60)")))
        self.assertLess(time.monotonic() - started, 3.0)

    def test_scan_continues_after_a_file_that_crashes_the_decoder(self) -> None:
        for name in ("a", "c"):
            self.script("send({'frame_count': 1, 'duration_s': 0.0})", f"{name}.png")
        self.script("os.abort()", "b.png")
        self.script("send({'frame_count': 10**9, 'duration_s': 0.0})", "d.png")
        cache = load_asset_cache(self.config(), self.decoder)
        self.assertEqual(sorted(cache.assets), ["a", "c"])
        self.assertIn("crashed", cache.errors["b"])
        self.assertIn("invalid reply", cache.errors["d"])

    def test_close_interrupts_a_running_request(self) -> None:
        path = self.script("time.sleep(60)")
        failures: list[Exception] = []

        def compile_slowly() -> None:
            try:
                self.decoder.compile(self.key(path))
            except AssetError as exc:
                failures.append(exc)

        thread = threading.Thread(target=compile_slowly)
        thread.start()
        time.sleep(0.3)
        self.decoder.close()
        thread.join(timeout=3.0)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(failures), 1)

    def test_images_are_refused_without_a_sandbox(self) -> None:
        self.script("", "idle.png")
        self.script("", "asset.png")
        config = self.config(idle_image="idle.png", idle_color="#102030")
        unsupported = FAKE_WORKER.replace('{"ready": True}', '{"unavailable": "no seccomp"}')
        with mock.patch("honk.decoder_client._BOOTSTRAP", unsupported):
            with self.assertRaisesRegex(DecoderUnavailable, "no seccomp"):
                self.decoder.compile(self.key(self.tmp / "asset.png"))
            self.decoder.close()
            fresh = ImageDecoder()
            self.addCleanup(fresh.close)
            # The feed keeps working on idle_color, and the reason is reported per asset.
            self.assertEqual(build_idle_frame(config, fresh)[0, 0].tolist(), [16, 32, 48])
            cache = load_asset_cache(config, fresh)
        self.assertEqual(cache.assets, {})
        self.assertIn("no seccomp", cache.errors["asset"])


if __name__ == "__main__":
    unittest.main()
