"""Sandboxed image decoding worker: the only honk process that runs Pillow on asset files.

honkd starts it through `honk.decoder_client`. It locks itself down first, then serves requests on
a Unix socket (stdin). A request is one line of JSON plus the open image file; a reply is a 4-byte
length, JSON, and for compiled images the raw sprite data.
"""

from __future__ import annotations

import itertools
import json
import os
import socket
import struct
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import IO, Any

import numpy as np
from PIL import Image, ImageOps, ImageSequence

# Pillow imports these on demand, which is impossible after lockdown.
from PIL import MpoImagePlugin, WebPImagePlugin  # noqa: F401

from honk.assets import MAX_SOURCE_FRAMES, CompiledImage, ImageInfo
from honk.sandbox import SandboxError, lock_down
from honk.video import Sprite, encode_alpha_mask_u8, encode_rgb_frame

# Browser-standard GIF frame delay clamping: delays < 20 ms default to 100 ms.
MIN_FRAME_DURATION_MS = 20
DEFAULT_FRAME_DURATION_MS = 100

# Pillow picks a decoder by content rather than extension, so only the documented formats are
# allowed (others include EPS, which launches Ghostscript).
IMAGE_FORMATS = ("PNG", "GIF", "JPEG", "WEBP")
MAX_IMAGE_PIXELS = 64_000_000
MAX_ANIMATION_PIXELS = 2_000_000_000  # width * height * frames, e.g. 32 s of 1080p at 30 fps
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

_CHANNEL_FD = 0


@dataclass(frozen=True)
class Target:
    """What to compile an image for."""

    width: int
    height: int
    pixel_format: str
    fit_mode: str
    max_bytes: int
    max_frames: int


def _fit_rgba(rgba: Image.Image, target: Target) -> tuple[Image.Image, int, int]:
    """Resize for the target canvas, returning (image, offset_x, offset_y)."""
    size = (target.width, target.height)
    resample = Image.Resampling.LANCZOS
    if target.fit_mode == "stretch":
        return rgba.resize(size, resample=resample), 0, 0
    if target.fit_mode == "cover":
        return ImageOps.fit(rgba, size, method=resample), 0, 0
    if target.fit_mode == "contain":
        fitted = ImageOps.contain(rgba, size, method=resample)
        return fitted, (target.width - fitted.width) // 2, (target.height - fitted.height) // 2
    raise ValueError(f"unsupported fit_mode: {target.fit_mode!r}")


def _check_dimensions(img: Image.Image) -> None:
    if img.width * img.height > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"{img.width}x{img.height} exceeds the limit of {MAX_IMAGE_PIXELS // 1_000_000} megapixels"
        )


@contextmanager
def _open_image(file: IO[bytes]) -> Iterator[Image.Image]:
    """Open an image, enforcing format and size limits before any pixels are decoded."""
    try:
        img = Image.open(file, formats=IMAGE_FORMATS)
    except Image.UnidentifiedImageError as exc:
        raise ValueError("cannot identify image file (expected PNG, GIF, JPEG, or WebP)") from exc
    with img:
        _check_dimensions(img)
        yield img


def _load_static_rgba(img: Image.Image) -> Image.Image:
    ImageOps.exif_transpose(img, in_place=True)
    return img.convert("RGBA")


def _normalize_frame_duration_s(raw_ms: Any) -> float:
    try:
        ms = float(raw_ms)
    except (TypeError, ValueError):
        ms = float(DEFAULT_FRAME_DURATION_MS)
    if ms < MIN_FRAME_DURATION_MS:
        ms = float(DEFAULT_FRAME_DURATION_MS)
    return ms / 1000.0


def _is_animation(img: Image.Image) -> bool:
    return bool(getattr(img, "is_animated", False))


def _iter_frames(img: Image.Image) -> Iterator[tuple[Image.Image, float]]:
    """Decode animation frames with their durations, enforcing limits before each decode."""
    total_pixels = 0
    for index, frame in enumerate(ImageSequence.Iterator(img)):
        _check_dimensions(frame)  # GIF frames can enlarge the canvas
        total_pixels += frame.width * frame.height
        if index >= MAX_SOURCE_FRAMES or total_pixels > MAX_ANIMATION_PIXELS:
            raise ValueError(
                f"animation is too long: the limit is {MAX_SOURCE_FRAMES} frames and "
                f"{MAX_ANIMATION_PIXELS // 1_000_000} megapixels in total"
            )
        frame.load()  # WebP only reports a frame's duration once it is loaded
        yield frame, _normalize_frame_duration_s(frame.info.get("duration"))


def read_info(file: IO[bytes]) -> ImageInfo:
    """Read playback metadata; animations are walked at native size to sum frame durations."""
    with _open_image(file) as img:
        if not _is_animation(img):
            return ImageInfo()
        durations = [duration_s for _, duration_s in _iter_frames(img)]
        return ImageInfo(frame_count=len(durations), duration_s=sum(durations))


def _read_loop_count(img: Image.Image) -> int:
    raw_loop = img.info.get("loop")
    if raw_loop is None:
        # GIFs without a Netscape loop extension play once.
        return 1
    try:
        return max(0, int(raw_loop))
    except (TypeError, ValueError):
        return 0


def _make_sprite(rgba: Image.Image, target: Target) -> Sprite:
    """Fit an RGBA image to the canvas and encode only its visible bounding box."""
    fitted, offset_x, offset_y = _fit_rgba(rgba, target)
    left, top, right, bottom = fitted.getchannel("A").getbbox() or (0, 0, 0, 0)
    left, right = left + offset_x, right + offset_x
    yuyv = target.pixel_format == "YUYV"
    if yuyv:
        # Chroma is shared by even/odd pixel pairs, so sprites must cover whole pairs.
        left -= left % 2
        right += right % 2
    region = np.asarray(
        fitted.crop((left - offset_x, top, right - offset_x, bottom)), dtype=np.uint8
    )
    return Sprite(
        pixels=encode_rgb_frame(region[:, :, :3], target.pixel_format),
        alpha=encode_alpha_mask_u8(region[:, :, 3], target.pixel_format),
        row=top + offset_y,
        col=left * 2 if yuyv else left,
    )


class _AnimationBuilder:
    """Collects distinct frames, halving the frame rate whenever they exceed the byte limit."""

    def __init__(self, target: Target) -> None:
        self._target = target
        self._sprites: list[Sprite] = []
        self._durations: list[float] = []
        self._nbytes = 0
        self._stride = 1
        self._distinct_seen = 0
        self._previous: np.ndarray | None = None

    def add(self, rgba: Image.Image, duration_s: float) -> None:
        source = np.asarray(rgba)
        if self._previous is not None and np.array_equal(self._previous, source):
            self.extend(duration_s)
            return
        self._previous = source
        index = self._distinct_seen
        self._distinct_seen += 1
        if index % self._stride:
            self.extend(duration_s)
            return
        sprite = _make_sprite(rgba, self._target)
        self._sprites.append(sprite)
        self._durations.append(duration_s)
        self._nbytes += sprite.nbytes
        while self._nbytes > self._target.max_bytes and len(self._sprites) > 1:
            self._halve()

    def extend(self, duration_s: float) -> None:
        """Show the most recent frame for longer."""
        self._durations[-1] += duration_s

    def _halve(self) -> None:
        self._sprites = self._sprites[::2]
        self._durations = [
            sum(self._durations[i : i + 2]) for i in range(0, len(self._durations), 2)
        ]
        self._nbytes = sum(sprite.nbytes for sprite in self._sprites)
        self._stride *= 2

    def build(self, loop_count: int, warnings: list[str]) -> CompiledImage:
        if self._stride > 1:
            warnings.append(
                f"exceeds its {self._target.max_bytes >> 20} MB cache share; keeping "
                f"{len(self._sprites)} of {self._distinct_seen} frames "
                "(raise daemon.asset_cache_mb for smoother playback)"
            )
        return CompiledImage(
            frames=tuple(self._sprites),
            frame_ends_s=tuple(itertools.accumulate(self._durations)),
            loop_count=loop_count,
        )


def _compile_animation(img: Image.Image, target: Target, warnings: list[str]) -> CompiledImage:
    n_frames = int(getattr(img, "n_frames", 1))
    max_frames = target.max_frames
    keep_indices: set[int] | None = None
    if n_frames > max_frames:
        # Uniformly subsample extremely long animations while preserving total duration.
        warnings.append(f"has {n_frames} frames; subsampling to {max_frames}")
        keep_indices = {
            int(round(i * (n_frames - 1) / (max_frames - 1))) for i in range(max_frames)
        }

    loop_count = _read_loop_count(img)
    builder = _AnimationBuilder(target)
    for idx, (frame, duration_s) in enumerate(_iter_frames(img)):
        if keep_indices is not None and idx not in keep_indices:
            builder.extend(duration_s)
        else:
            builder.add(frame.convert("RGBA"), duration_s)
    return builder.build(loop_count, warnings)


def compile_image(file: IO[bytes], target: Target) -> tuple[CompiledImage, list[str]]:
    """Decode, fit, and encode an image, returning it with any warnings for the log."""
    warnings: list[str] = []
    with _open_image(file) as img:
        if target.max_frames > 1 and _is_animation(img):
            return _compile_animation(img, target, warnings), warnings
        return CompiledImage(frames=(_make_sprite(_load_static_rgba(img), target),)), warnings


def _handle(request: dict[str, Any], file: IO[bytes]) -> tuple[dict[str, Any], list[np.ndarray]]:
    if request["op"] == "info":
        info = read_info(file)
        return {"frame_count": info.frame_count, "duration_s": info.duration_s}, []
    image, warnings = compile_image(file, Target(**request["target"]))
    header = {
        "warnings": warnings,
        "loop_count": image.loop_count,
        "frame_ends_s": image.frame_ends_s,
        "frames": [
            [s.row, s.col, s.pixels.shape[0], s.pixels.shape[1], s.alpha is not None]
            for s in image.frames
        ],
    }
    payload = [a for s in image.frames for a in (s.pixels, s.alpha) if a is not None and a.size]
    return header, payload


def _send(header: dict[str, Any], payload: list[np.ndarray]) -> None:
    raw = json.dumps(header).encode("utf-8")
    for data in (struct.pack("!I", len(raw)), raw, *payload):
        view = memoryview(data).cast("B")
        while view:
            view = view[os.write(_CHANNEL_FD, view) :]


def _serve(channel: socket.socket) -> None:
    while True:
        data, fds, _flags, _address = socket.recv_fds(channel, 65536, 1)
        if not data:
            return
        with open(fds[0], "rb") as file:
            try:
                header, payload = _handle(json.loads(data), file)
            except Exception as exc:
                header, payload = {"error": str(exc) or type(exc).__name__}, []
        _send(header, payload)


def main() -> None:
    channel = socket.socket(fileno=_CHANNEL_FD)
    Image.preinit()
    try:
        # If memory runs out, the kernel should pick this process rather than honkd.
        with open("/proc/self/oom_score_adj", "w", encoding="ascii") as fh:
            fh.write("1000")
    except OSError:
        pass
    try:
        lock_down()
    except (SandboxError, OSError, ValueError) as exc:
        _send({"unavailable": f"the decoder sandbox could not be set up: {exc}"}, [])
        return
    _send({"ready": True}, [])
    _serve(channel)
