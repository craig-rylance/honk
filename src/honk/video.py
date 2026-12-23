"""V4L2 virtual camera output, physical camera input, pixel encoding, and frame compositing."""

from __future__ import annotations

import errno
import fcntl
import io
import logging
import os
import select
import shutil
import signal
import stat
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Protocol

import numpy as np

from honk.config import VideoConfig
from honk.v4l2 import (
    DeviceConsumerWatcher,
    PIXEL_FORMAT_FOURCC,
    V4L2_BUF_TYPE_VIDEO_CAPTURE,
    V4L2_BUF_TYPE_VIDEO_OUTPUT,
    V4L2_CAP_VIDEO_CAPTURE,
    V4L2_CAP_VIDEO_OUTPUT,
    V4L2_COLORSPACE_SRGB,
    V4L2_FIELD_NONE,
    V4L2_PIX_FMT_MJPEG,
    V4L2_PIX_FMT_RGB24,
    V4L2_PIX_FMT_YUYV,
    V4L2Capability,
    V4L2FmtDesc,
    V4L2Format,
    V4L2Fract,
    V4L2OutputParm,
    V4L2PixFormat,
    V4L2StreamParm,
    VIDIOC_ENUM_FMT,
    VIDIOC_G_FMT,
    VIDIOC_QUERYCAP,
    VIDIOC_S_FMT,
    VIDIOC_S_PARM,
    query_v4l2_device,
    v4l2_fourcc,
)

logger = logging.getLogger(__name__)


class VideoDeviceError(RuntimeError):
    """Raised when the virtual camera device cannot be opened or configured."""


def frame_byte_size(width: int, height: int, pixel_format: str) -> int:
    fmt = pixel_format.upper()
    if fmt == "YUYV":
        return width * height * 2
    if fmt == "RGB24":
        return width * height * 3
    raise ValueError(f"Unsupported pixel format: {pixel_format!r}")


def frame_array_shape(width: int, height: int, pixel_format: str) -> tuple[int, ...]:
    fmt = pixel_format.upper()
    if fmt == "YUYV":
        return (height, width * 2)
    if fmt == "RGB24":
        return (height, width, 3)
    raise ValueError(f"Unsupported pixel format: {pixel_format!r}")


def rgb_to_yuyv(rgb: np.ndarray) -> np.ndarray:
    """Convert an (H, W, 3) uint8 RGB array to packed (H, W*2) uint8 BT.601 YUYV."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {rgb.shape}")
    height, width, _ = rgb.shape
    if width % 2 != 0:
        raise ValueError(f"YUYV requires an even width, got {width}")

    r = rgb[:, :, 0].astype(np.int32)
    g = rgb[:, :, 1].astype(np.int32)
    b = rgb[:, :, 2].astype(np.int32)

    y = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16
    r_pair = (r[:, 0::2] + r[:, 1::2] + 1) >> 1
    g_pair = (g[:, 0::2] + g[:, 1::2] + 1) >> 1
    b_pair = (b[:, 0::2] + b[:, 1::2] + 1) >> 1

    u = ((-38 * r_pair - 74 * g_pair + 112 * b_pair + 128) >> 8) + 128
    v = ((112 * r_pair - 94 * g_pair - 18 * b_pair + 128) >> 8) + 128

    out = np.empty((height, width * 2), dtype=np.uint8)
    out[:, 0::4] = np.clip(y[:, 0::2], 16, 235)
    out[:, 1::4] = np.clip(u, 16, 240)
    out[:, 2::4] = np.clip(y[:, 1::2], 16, 235)
    out[:, 3::4] = np.clip(v, 16, 240)
    return out


def yuyv_to_rgb(yuyv: np.ndarray, width: int, height: int) -> np.ndarray:
    """Decode packed YUYV bytes/array back to (H, W, 3) uint8 RGB."""
    arr = np.asarray(yuyv, dtype=np.uint8).reshape(height, width * 2)
    y0 = arr[:, 0::4].astype(np.int32) - 16
    u = arr[:, 1::4].astype(np.int32) - 128
    y1 = arr[:, 2::4].astype(np.int32) - 16
    v = arr[:, 3::4].astype(np.int32) - 128

    c0 = 298 * y0
    c1 = 298 * y1
    r0 = (c0 + 409 * v + 128) >> 8
    g0 = (c0 - 100 * u - 208 * v + 128) >> 8
    b0 = (c0 + 516 * u + 128) >> 8

    r1 = (c1 + 409 * v + 128) >> 8
    g1 = (c1 - 100 * u - 208 * v + 128) >> 8
    b1 = (c1 + 516 * u + 128) >> 8

    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:, 0::2, 0] = np.clip(r0, 0, 255)
    rgb[:, 0::2, 1] = np.clip(g0, 0, 255)
    rgb[:, 0::2, 2] = np.clip(b0, 0, 255)
    rgb[:, 1::2, 0] = np.clip(r1, 0, 255)
    rgb[:, 1::2, 1] = np.clip(g1, 0, 255)
    rgb[:, 1::2, 2] = np.clip(b1, 0, 255)
    return rgb


def encode_rgb_frame(rgb: np.ndarray, pixel_format: str) -> np.ndarray:
    """Encode an (H, W, 3) uint8 RGB array into a contiguous output frame array."""
    fmt = pixel_format.upper()
    if fmt == "YUYV":
        return np.ascontiguousarray(rgb_to_yuyv(rgb), dtype=np.uint8)
    if fmt == "RGB24":
        return np.ascontiguousarray(rgb, dtype=np.uint8)
    raise ValueError(f"Unsupported pixel format: {pixel_format!r}")


def encode_alpha_mask_u8(alpha_u8: np.ndarray, pixel_format: str) -> np.ndarray | None:
    """Expand an (H, W) uint8 alpha channel to compact uint8 matching the encoded frame shape.

    Returns None when the entire image is opaque (fast path).
    """
    if alpha_u8.ndim != 2:
        raise ValueError(f"Expected (H, W) alpha array, got shape {alpha_u8.shape}")
    if np.all(alpha_u8 == 255):
        return None
    fmt = pixel_format.upper()
    if fmt == "RGB24":
        return np.ascontiguousarray(alpha_u8[:, :, None], dtype=np.uint8)
    if fmt == "YUYV":
        height, width = alpha_u8.shape
        out = np.empty((height, width * 2), dtype=np.uint8)
        a_even = alpha_u8[:, 0::2]
        a_odd = alpha_u8[:, 1::2]
        a_pair = ((a_even.astype(np.uint16) + a_odd.astype(np.uint16) + 1) >> 1).astype(np.uint8)
        out[:, 0::4] = a_even
        out[:, 1::4] = a_pair
        out[:, 2::4] = a_odd
        out[:, 3::4] = a_pair
        return out
    raise ValueError(f"Unsupported pixel format: {pixel_format!r}")


def encode_alpha_mask_256(alpha_u8: np.ndarray, pixel_format: str) -> np.ndarray | None:
    """Expand an (H, W) uint8 alpha channel to [0, 256] int32 matching the encoded frame shape.

    Returns None when the entire image is opaque (fast path).
    """
    mask_u8 = encode_alpha_mask_u8(alpha_u8, pixel_format)
    if mask_u8 is None:
        return None
    a = mask_u8.astype(np.int32)
    return a + (a >> 7)


@dataclass(frozen=True)
class Sprite:
    """Encoded foreground rectangle positioned inside an output frame.

    `row` and `col` index the encoded frame array, so `col` counts bytes for YUYV.
    """

    pixels: np.ndarray
    alpha: np.ndarray | None  # uint8, broadcastable to `pixels` (None if fully opaque)
    row: int
    col: int

    @property
    def nbytes(self) -> int:
        return self.pixels.nbytes + (self.alpha.nbytes if self.alpha is not None else 0)


class FrameCompositor:
    """Pre-allocated, overflow-safe linear alpha compositor for static or live backgrounds."""

    def __init__(self, idle_frame: np.ndarray) -> None:
        self.update_idle(idle_frame)

    @property
    def idle_frame(self) -> np.ndarray:
        return self._idle_u8

    def update_idle(self, idle_frame: np.ndarray) -> None:
        self._idle_u8 = np.ascontiguousarray(idle_frame, dtype=np.uint8)
        self._out_u8 = np.empty_like(self._idle_u8)
        self._diff_i32 = np.empty(self._idle_u8.size, dtype=np.int32)
        self._weight_i32 = np.empty(self._idle_u8.size, dtype=np.int32)

    def compose(
        self,
        sprite: Sprite | None,
        alpha: float,
        *,
        live_bg: np.ndarray | None = None,
    ) -> memoryview:
        """Return a memoryview of the output frame with `sprite` blended at opacity `alpha`."""
        if live_bg is not None and live_bg.shape == self._idle_u8.shape:
            bg = live_bg
        else:
            bg = self._idle_u8

        weight = min(256, int(round(alpha * 256.0))) if alpha > 0.0 else 0
        if sprite is None or weight == 0 or sprite.pixels.size == 0:
            return memoryview(bg)

        pixels, mask = sprite.pixels, sprite.alpha
        opaque = mask is None and weight == 256
        if opaque and pixels.shape == bg.shape:
            return memoryview(pixels)

        np.copyto(self._out_u8, bg)
        height, width = pixels.shape[:2]
        region = self._out_u8[sprite.row : sprite.row + height, sprite.col : sprite.col + width]
        if opaque:
            np.copyto(region, pixels)
            return memoryview(self._out_u8)

        # The blend is convex (weights never exceed 1.0), so the result always fits in uint8.
        diff = self._diff_i32[: pixels.size].reshape(pixels.shape)
        np.copyto(diff, pixels)
        diff -= region
        if mask is None:
            diff *= weight
            diff += 128
            diff >>= 8
        else:
            weights = self._weight_i32[: mask.size].reshape(mask.shape)
            np.copyto(weights, mask)
            weights += mask >> 7  # map 0..255 onto 0..256
            weights *= weight
            diff *= weights
            diff += 32768
            diff >>= 16
        diff += region
        np.copyto(region, diff, casting="unsafe")
        return memoryview(self._out_u8)


class VideoInputSource(Protocol):
    """Live background video source feeding raw frames in the target output format."""

    device_label: str

    @property
    def is_live(self) -> bool: ...

    def latest_frame(self) -> np.ndarray | None: ...

    def status(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


class _CaptureStalled(Exception):
    """Raised when ffmpeg stays alive but stops delivering frames."""


def _read_exact(stream: io.FileIO, size: int, timeout_s: float) -> bytearray | None:
    """Read exactly `size` bytes from an unbuffered pipe, or return None at EOF.

    Raises _CaptureStalled if the full amount does not arrive within `timeout_s`.
    """
    buf = bytearray(size)
    view = memoryview(buf)
    got = 0
    deadline = time.monotonic() + timeout_s
    poller = select.poll()
    poller.register(stream, select.POLLIN)
    while got < size:
        remaining_ms = (deadline - time.monotonic()) * 1000.0
        if remaining_ms <= 0.0 or not poller.poll(remaining_ms):
            raise _CaptureStalled(f"no camera frame received for {timeout_s:.1f}s")
        n = stream.readinto(view[got:])
        if not n:
            return None
        got += n
    return buf


class _StderrTail:
    """Drains a subprocess's stderr so it can never block, remembering the last line."""

    def __init__(self, stream: IO[bytes]) -> None:
        self._last_line = ""
        self._thread = threading.Thread(
            target=self._drain, args=(stream,), name="honkd-ffmpeg-stderr", daemon=True
        )
        self._thread.start()

    def _drain(self, stream: IO[bytes]) -> None:
        with stream:
            while line := stream.readline(4096):
                text = line.decode("utf-8", errors="replace").strip()
                if text:
                    self._last_line = text

    def last_line(self, timeout: float = 0.5) -> str:
        """Return the final non-empty line, waiting briefly for the stream to end."""
        self._thread.join(timeout)
        return self._last_line


class FFmpegVideoInput:
    """Captures a physical V4L2 camera (or test stream) via ffmpeg on a background thread."""

    def __init__(
        self,
        config: VideoConfig,
        *,
        stale_timeout_s: float = 2.0,
        retry_interval_s: float = 2.0,
        startup_timeout_s: float = 10.0,
    ) -> None:
        if not config.input_device:
            raise ValueError("FFmpegVideoInput requires config.input_device")
        self.config = config
        self.device_label = config.input_device
        self._shape = frame_array_shape(config.width, config.height, config.pixel_format)
        self._frame_size = frame_byte_size(config.width, config.height, config.pixel_format)
        self._stale_timeout_s = stale_timeout_s
        self._retry_interval_s = retry_interval_s
        self._startup_timeout_s = startup_timeout_s

        self._lock = threading.Lock()
        self._latest: np.ndarray | None = None
        self._latest_at: float = 0.0
        self._frames_captured: int = 0
        self._last_error: str | None = None

        self._stop_event = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread = threading.Thread(
            target=self._reader_loop,
            name="honkd-video-input",
            daemon=True,
        )
        self._thread.start()

    def _scale_filter(self) -> str:
        w, h = self.config.width, self.config.height
        mode = self.config.input_fit_mode
        if mode == "cover":
            return f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"
        if mode == "contain":
            r, g, b = self.config.idle_rgb
            color = f"0x{r:02x}{g:02x}{b:02x}"
            return f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color={color}"
        return f"scale={w}:{h}"

    def _build_ffmpeg_cmd(self, ffmpeg_bin: str, *, relaxed_v4l2: bool = False) -> list[str]:
        src = self.config.input_device or ""
        out_pix_fmt = "yuyv422" if self.config.pixel_format == "YUYV" else "rgb24"
        cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-loglevel",
            "error",
            "-fflags",
            "nobuffer",
            "-flags",
            "low_delay",
        ]

        if src.startswith("lavfi:"):
            cmd.extend(["-re", "-f", "lavfi", "-i", src[6:]])
        elif src.startswith("file:"):
            cmd.extend(["-re", "-stream_loop", "-1", "-i", src[5:]])
        else:
            cmd.extend(["-f", "v4l2"])
            if not relaxed_v4l2:
                fmt = self.config.input_format
                if fmt == "auto":
                    info = query_v4l2_device(src)
                    if info and "MJPG" in info.get("formats", []):
                        cmd.extend(["-input_format", "mjpeg"])
                elif fmt:
                    cmd.extend(["-input_format", fmt])
                cmd.extend(
                    [
                        "-video_size",
                        f"{self.config.width}x{self.config.height}",
                        "-framerate",
                        str(self.config.fps),
                    ]
                )
            cmd.extend(["-i", src])

        cmd.extend(
            [
                "-vf",
                self._scale_filter(),
                "-pix_fmt",
                out_pix_fmt,
                "-an",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
        )
        return cmd

    def _terminate_proc(self, proc: subprocess.Popen[bytes] | None) -> None:
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            try:
                proc.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                pass

    def _reader_loop(self) -> None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            msg = "ffmpeg not found in PATH (required for physical camera passthrough)"
            logger.error("%s", msg)
            with self._lock:
                self._last_error = msg
            return

        relaxed = False
        while not self._stop_event.is_set():
            cmd = self._build_ffmpeg_cmd(ffmpeg_bin, relaxed_v4l2=relaxed)
            got_frame = False
            stalled = ""
            stderr_text = ""
            stderr_tail: _StderrTail | None = None
            proc: subprocess.Popen[bytes] | None = None
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                    start_new_session=True,
                )
                with self._lock:
                    self._proc = proc
                assert proc.stdout is not None and proc.stderr is not None
                stderr_tail = _StderrTail(io.BufferedReader(proc.stderr))
                logger.info(
                    "Started physical camera capture from %s (%dx%d@%dfps, relaxed=%s)",
                    self.device_label,
                    self.config.width,
                    self.config.height,
                    self.config.fps,
                    relaxed,
                )
                while not self._stop_event.is_set():
                    timeout_s = self._stale_timeout_s if got_frame else self._startup_timeout_s
                    raw = _read_exact(proc.stdout, self._frame_size, timeout_s)
                    if raw is None:
                        break
                    frame = np.frombuffer(raw, dtype=np.uint8).reshape(self._shape)
                    now = time.monotonic()
                    with self._lock:
                        self._latest = frame
                        self._latest_at = now
                        self._frames_captured += 1
                        self._last_error = None
                    got_frame = True
            except _CaptureStalled as exc:
                stalled = str(exc)
                logger.warning("Restarting stalled capture from %s: %s", self.device_label, exc)
            except OSError as exc:
                with self._lock:
                    self._last_error = str(exc)
                logger.warning("Failed to start camera capture for %s: %s", self.device_label, exc)
            finally:
                if proc is not None:
                    self._terminate_proc(proc)
                    if stderr_tail is not None:
                        stderr_text = stderr_tail.last_line()
                    if proc.stdout is not None:
                        proc.stdout.close()
                with self._lock:
                    self._proc = None
                    error = ": ".join(part for part in (stalled, stderr_text) if part)
                    if not self._stop_event.is_set() and error:
                        self._last_error = error

            if self._stop_event.is_set():
                break

            # If explicit size/rate/format negotiation failed immediately on a V4L2 camera,
            # retry immediately once letting V4L2 choose its native mode.
            if not got_frame and not relaxed and not self.device_label.startswith(("lavfi:", "file:")):
                logger.info(
                    "Retrying %s with native V4L2 camera settings (ffmpeg stderr: %s)",
                    self.device_label,
                    stderr_text or "none",
                )
                relaxed = True
                continue

            # A stream that was delivering frames has already been down for the stale timeout.
            if stalled and got_frame:
                continue

            if not got_frame:
                relaxed = False
            self._stop_event.wait(self._retry_interval_s)

    @property
    def is_live(self) -> bool:
        with self._lock:
            return (
                self._latest is not None
                and (time.monotonic() - self._latest_at) <= self._stale_timeout_s
            )

    def latest_frame(self) -> np.ndarray | None:
        with self._lock:
            if self._latest is None:
                return None
            if (time.monotonic() - self._latest_at) > self._stale_timeout_s:
                return None
            return self._latest

    def status(self) -> dict[str, Any]:
        with self._lock:
            live = (
                self._latest is not None
                and (time.monotonic() - self._latest_at) <= self._stale_timeout_s
            )
            return {
                "device": self.device_label,
                "live": live,
                "frames_captured": self._frames_captured,
                "error": self._last_error if not live else None,
            }

    def close(self) -> None:
        self._stop_event.set()
        with self._lock:
            proc = self._proc
        self._terminate_proc(proc)
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def open_video_input(config: VideoConfig) -> VideoInputSource | None:
    """Open a live physical camera input if config.input_device is configured."""
    if not config.input_device:
        return None
    return FFmpegVideoInput(config)


class FrameSink(Protocol):
    """Destination that accepts continuous raw video frames."""

    device_label: str

    def write_frame(self, frame: memoryview | bytes | bytearray) -> None: ...

    def close(self) -> None: ...


def _write_all(fd: int, data: memoryview | bytes | bytearray) -> None:
    view = memoryview(data).cast("B")
    total = len(view)
    written = 0
    while written < total:
        try:
            n = os.write(fd, view[written:])
        except InterruptedError:
            continue
        if n <= 0:
            raise OSError(errno.EIO, "Short write to video device")
        written += n


class V4L2OutputDevice:
    """Writes raw YUYV or RGB24 frames continuously to a v4l2loopback node."""

    def __init__(self, config: VideoConfig) -> None:
        self.config = config
        self.device_label = config.device
        self._fd: int | None = None
        self._open_and_configure()

    def _open_and_configure(self) -> None:
        path = self.config.device
        try:
            fd = os.open(path, os.O_RDWR)
        except FileNotFoundError as exc:
            raise VideoDeviceError(
                f"Virtual camera device {path} not found. "
                "Verify v4l2loopback is loaded (`lsmod | grep v4l2loopback`) "
                "and configured with video_nr=10."
            ) from exc
        except PermissionError as exc:
            raise VideoDeviceError(
                f"Permission denied opening {path}. "
                "Install the honk udev rule (config/udev/99-honk-v4l2.rules), or for headless "
                "use add your user to the 'video' group, then re-login."
            ) from exc
        except OSError as exc:
            raise VideoDeviceError(f"Failed to open {path}: {exc}") from exc

        try:
            fourcc = PIXEL_FORMAT_FOURCC[self.config.pixel_format]
            bpp = 2 if self.config.pixel_format == "YUYV" else 3
            bytes_per_line = self.config.width * bpp
            size_image = bytes_per_line * self.config.height

            fmt = V4L2Format()
            fmt.type = V4L2_BUF_TYPE_VIDEO_OUTPUT
            fmt.fmt.pix.width = self.config.width
            fmt.fmt.pix.height = self.config.height
            fmt.fmt.pix.pixelformat = fourcc
            fmt.fmt.pix.field = V4L2_FIELD_NONE
            fmt.fmt.pix.bytesperline = bytes_per_line
            fmt.fmt.pix.sizeimage = size_image
            fmt.fmt.pix.colorspace = V4L2_COLORSPACE_SRGB

            fcntl.ioctl(fd, VIDIOC_S_FMT, fmt)

            if fmt.fmt.pix.width != self.config.width or fmt.fmt.pix.height != self.config.height:
                raise VideoDeviceError(
                    f"V4L2 device negotiated {fmt.fmt.pix.width}x{fmt.fmt.pix.height}, "
                    f"expected {self.config.width}x{self.config.height}"
                )

            # Best-effort stream framerate advertisement.
            parm = V4L2StreamParm()
            parm.type = V4L2_BUF_TYPE_VIDEO_OUTPUT
            parm.parm.output.timeperframe.numerator = 1
            parm.parm.output.timeperframe.denominator = self.config.fps
            try:
                fcntl.ioctl(fd, VIDIOC_S_PARM, parm)
            except OSError as exc:
                logger.debug("VIDIOC_S_PARM not supported on %s (continuing): %s", path, exc)
        except Exception:
            os.close(fd)
            raise

        self._fd = fd
        logger.info(
            "Configured V4L2 output %s (%dx%d @ %d fps, %s)",
            path,
            self.config.width,
            self.config.height,
            self.config.fps,
            self.config.pixel_format,
        )

    def write_frame(self, frame: memoryview | bytes | bytearray) -> None:
        if self._fd is None:
            raise VideoDeviceError("V4L2 output device is closed")
        _write_all(self._fd, frame)

    def inspect(self) -> dict[str, Any]:
        """Inspect capabilities via the existing open fd (avoids triggering inotify IN_OPEN)."""
        info: dict[str, Any] = {
            "device": self.config.device,
            "exists": True,
            "readable": True,
            "writable": True,
            "is_char_device": True,
            "driver": None,
            "card": None,
            "supports_output": None,
            "supports_capture": None,
            "ok": self._fd is not None,
        }
        if self._fd is None:
            info["error"] = "device closed"
            return info
        try:
            cap = V4L2Capability()
            fcntl.ioctl(self._fd, VIDIOC_QUERYCAP, cap)
            info["driver"] = cap.driver.decode("utf-8", errors="replace").rstrip("\x00")
            info["card"] = cap.card.decode("utf-8", errors="replace").rstrip("\x00")
            caps = cap.device_caps or cap.capabilities
            info["supports_output"] = bool(caps & V4L2_CAP_VIDEO_OUTPUT)
            info["supports_capture"] = bool(caps & V4L2_CAP_VIDEO_CAPTURE)
        except OSError as exc:
            info["error"] = str(exc)
        return info

    def close(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None


class FileFrameSink:
    """Writes raw frames to a regular file or FIFO (useful for isolated testing)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.device_label = str(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd: int | None = os.open(
            str(self.path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644
        )

    def write_frame(self, frame: memoryview | bytes | bytearray) -> None:
        if self._fd is None:
            raise VideoDeviceError("FileFrameSink is closed")
        _write_all(self._fd, frame)

    def close(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None


class NullFrameSink:
    """Discards frames while counting writes (useful for headless testing)."""

    def __init__(self, label: str = "null") -> None:
        self.device_label = label
        self.frames_written = 0
        self.last_frame_size = 0

    def write_frame(self, frame: memoryview | bytes | bytearray) -> None:
        self.frames_written += 1
        self.last_frame_size = len(memoryview(frame).cast("B"))

    def close(self) -> None:
        pass


def open_frame_sink(config: VideoConfig) -> FrameSink:
    """Open the appropriate FrameSink for config.device."""
    dev = config.device
    if dev in ("null", "/dev/null"):
        return NullFrameSink(dev)
    if dev.startswith("file:"):
        return FileFrameSink(dev[5:])

    path = Path(dev)
    if path.exists():
        mode = path.stat().st_mode
        if stat.S_ISCHR(mode):
            return V4L2OutputDevice(config)
        if stat.S_ISREG(mode) or stat.S_ISFIFO(mode):
            return FileFrameSink(path)

    # Non-existent /dev/video* path goes through V4L2OutputDevice for clear diagnostics.
    return V4L2OutputDevice(config)


def inspect_video_device(device_path: str) -> dict[str, Any]:
    """Inspect a V4L2 device path without disturbing an active stream."""
    info: dict[str, Any] = {
        "device": device_path,
        "exists": False,
        "readable": False,
        "writable": False,
        "is_char_device": False,
        "driver": None,
        "card": None,
        "supports_output": None,
        "supports_capture": None,
        "ok": False,
    }
    if device_path in ("null", "/dev/null") or device_path.startswith("file:"):
        info["exists"] = True
        info["writable"] = True
        info["ok"] = True
        info["driver"] = "test-sink"
        return info

    path = Path(device_path)
    if not path.exists():
        return info

    info["exists"] = True
    st = path.stat()
    info["is_char_device"] = stat.S_ISCHR(st.st_mode)
    info["readable"] = os.access(path, os.R_OK)
    info["writable"] = os.access(path, os.W_OK)

    if not info["is_char_device"]:
        info["ok"] = info["writable"]
        return info

    if info["readable"] or info["writable"]:
        flags = os.O_RDWR if (info["readable"] and info["writable"]) else os.O_RDONLY
        try:
            fd = os.open(device_path, flags | os.O_NONBLOCK)
            try:
                cap = V4L2Capability()
                fcntl.ioctl(fd, VIDIOC_QUERYCAP, cap)
                info["driver"] = cap.driver.decode("utf-8", errors="replace").rstrip("\x00")
                info["card"] = cap.card.decode("utf-8", errors="replace").rstrip("\x00")
                caps = cap.device_caps or cap.capabilities
                info["supports_output"] = bool(caps & V4L2_CAP_VIDEO_OUTPUT)
                info["supports_capture"] = bool(caps & V4L2_CAP_VIDEO_CAPTURE)
            finally:
                os.close(fd)
        except OSError as exc:
            info["error"] = str(exc)

    # With exclusive_caps=1, v4l2loopback flips from VIDEO_OUTPUT to VIDEO_CAPTURE
    # as soon as honkd opens the device as a producer so browsers enumerate it.
    is_loopback = (info["driver"] or "").lower() == "v4l2 loopback"
    if is_loopback:
        caps_ok = bool(info["supports_output"] or info["supports_capture"])
    else:
        caps_ok = info["supports_output"] is not False

    info["ok"] = bool(
        info["exists"] and info["is_char_device"] and info["writable"] and caps_ok
    )
    return info
