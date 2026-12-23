"""honkd's side of image decoding: runs `honk.decoder` workers and validates what they return.

A worker that has read a malicious image may be under an attacker's control, so its replies are
untrusted. Each image is compiled by a fresh worker, which cannot affect any other image.
"""

from __future__ import annotations

import json
import logging
import os
import resource
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from honk.assets import (
    MAX_ANIMATION_FRAMES,
    MAX_SOURCE_FRAMES,
    AssetError,
    CompiledImage,
    DecoderUnavailable,
    ImageInfo,
    ImageKey,
)
from honk.video import Sprite

logger = logging.getLogger(__name__)

STARTUP_TIMEOUT_S = 20.0
REQUEST_TIMEOUT_S = 60.0
# Address space for one maximum-size image plus libraries; compiled frames come on top.
WORKER_BASE_MEMORY = 2 * 1024**3
MAX_HEADER_BYTES = 1024 * 1024
MAX_DURATION_S = 1e7
MAX_LOOP_COUNT = 2**31

_BOOTSTRAP = """
import json, sys
sys.path[:] = json.loads(sys.argv[1])
from honk.decoder import main
main()
"""


def _clean_text(value: Any) -> str:
    """Make worker-supplied text safe to log and display."""
    return "".join(c if c.isprintable() else "?" for c in str(value)[:300])


def _checked_int(value: Any, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise AssetError("decoder returned an invalid reply")
    return value


def _checked_duration(value: Any) -> float:
    if type(value) not in (int, float) or not 0 <= value <= MAX_DURATION_S:
        raise AssetError("decoder returned an invalid reply")
    return float(value)


class _Worker:
    """One sandboxed decoder process."""

    def __init__(self) -> None:
        self._sock, theirs = socket.socketpair()
        self._ready = False
        # No inherited secrets, and a single thread: more could not be started after lockdown.
        env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        if "LD_LIBRARY_PATH" in os.environ:
            env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
        try:
            with theirs:
                self._proc = subprocess.Popen(
                    [sys.executable, "-I", "-c", _BOOTSTRAP, json.dumps([p for p in sys.path if p])],
                    stdin=theirs,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=env,
                    process_group=0,
                )
        except OSError as exc:
            self._sock.close()
            raise DecoderUnavailable(f"cannot start the image decoder: {exc}") from exc

    @property
    def exited(self) -> bool:
        return self._proc.poll() is not None

    def stop(self) -> None:
        """Kill the process. Safe to call from another thread to interrupt a request."""
        self._proc.kill()
        self._proc.wait()

    def dispose(self) -> None:
        self.stop()
        self._sock.close()

    def _wait_ready(self) -> None:
        if self._ready:
            return
        try:
            reply = self._receive_header(time.monotonic() + STARTUP_TIMEOUT_S)
        except AssetError as exc:
            raise DecoderUnavailable(f"the image decoder failed to start: {exc}") from exc
        if reply.get("ready") is not True:
            raise DecoderUnavailable(_clean_text(reply.get("unavailable", "unknown error")))
        self._ready = True

    def request(
        self, path: Path, message: dict[str, Any], *, max_image_bytes: int, deadline: float
    ) -> dict[str, Any]:
        """Send an image file to the worker and return its (unvalidated) reply header."""
        self._wait_ready()
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        try:
            limit = WORKER_BASE_MEMORY + max_image_bytes
            resource.prlimit(self._proc.pid, resource.RLIMIT_AS, (limit, limit))
            socket.send_fds(self._sock, [json.dumps(message).encode("utf-8")], [fd])
        except (BrokenPipeError, ConnectionResetError, ProcessLookupError) as exc:
            raise AssetError(self._describe_exit()) from exc
        finally:
            os.close(fd)
        reply = self._receive_header(deadline)
        if "error" in reply:
            raise AssetError(_clean_text(reply["error"]))
        return reply

    def _receive_header(self, deadline: float) -> dict[str, Any]:
        prefix = bytearray(4)
        self.receive_into(memoryview(prefix), deadline)
        raw = bytearray(_checked_int(struct.unpack("!I", prefix)[0], 2, MAX_HEADER_BYTES))
        self.receive_into(memoryview(raw), deadline)
        try:
            reply = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            raise AssetError("decoder returned an invalid reply") from exc
        if not isinstance(reply, dict):
            raise AssetError("decoder returned an invalid reply")
        return reply

    def receive_into(self, view: memoryview, deadline: float) -> None:
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssetError("decoding took too long and was stopped")
            self._sock.settimeout(remaining)
            try:
                received = self._sock.recv_into(view)
            except TimeoutError:
                continue
            except ConnectionResetError:
                received = 0
            if not received:
                raise AssetError(self._describe_exit())
            view = view[received:]

    def _describe_exit(self) -> str:
        try:
            status = self._proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            return "decoder closed its connection"
        if status < 0:
            return f"decoder crashed ({signal.Signals(-status).name})"
        return f"decoder exited unexpectedly (status {status})"


def _receive_image(
    worker: _Worker, reply: dict[str, Any], key: ImageKey, max_frames: int, deadline: float
) -> CompiledImage:
    """Validate a compile reply and read the sprites it announces."""
    channels = 3 if key.pixel_format == "RGB24" else None
    canvas_cols = key.width if channels else key.width * 2
    raw_frames, raw_ends = reply.get("frames"), reply.get("frame_ends_s")
    if (
        not isinstance(raw_frames, list)
        or not isinstance(raw_ends, list)
        or not 1 <= len(raw_frames) <= max_frames
        or len(raw_ends) != len(raw_frames)
    ):
        raise AssetError("decoder returned an invalid reply")
    frame_ends_s = tuple(_checked_duration(value) for value in raw_ends)
    if list(frame_ends_s) != sorted(frame_ends_s):
        raise AssetError("decoder returned an invalid reply")
    loop_count = _checked_int(reply.get("loop_count"), 0, MAX_LOOP_COUNT)

    def receive_array(*shape: int) -> np.ndarray:
        array = np.empty(shape, dtype=np.uint8)
        if array.size:
            worker.receive_into(memoryview(array).cast("B"), deadline)
        return array

    sprites: list[Sprite] = []
    nbytes = 0
    for raw_frame in raw_frames:
        if not isinstance(raw_frame, list) or len(raw_frame) != 5:
            raise AssetError("decoder returned an invalid reply")
        row = _checked_int(raw_frame[0], 0, key.height)
        col = _checked_int(raw_frame[1], 0, canvas_cols)
        height = _checked_int(raw_frame[2], 0, key.height - row)
        width = _checked_int(raw_frame[3], 0, canvas_cols - col)
        has_alpha = raw_frame[4] is True
        nbytes += height * width * ((channels or 1) + has_alpha)
        if len(raw_frames) > 1 and nbytes > key.max_bytes:
            raise AssetError("decoder returned an invalid reply")
        pixels = receive_array(height, width, channels) if channels else receive_array(height, width)
        alpha = None
        if has_alpha:
            alpha = receive_array(height, width, 1) if channels else receive_array(height, width)
        sprites.append(Sprite(pixels=pixels, alpha=alpha, row=row, col=col))
    return CompiledImage(frames=tuple(sprites), frame_ends_s=frame_ends_s, loop_count=loop_count)


class ScanSession:
    """Reads metadata of many files with one worker, replacing it if a file crashes it."""

    def __init__(self, decoder: ImageDecoder) -> None:
        self._decoder = decoder
        self._worker: _Worker | None = None
        self._unavailable: DecoderUnavailable | None = None

    def read_info(self, path: Path) -> ImageInfo:
        if self._unavailable is not None:
            raise self._unavailable
        try:
            if self._worker is None:
                self._worker = self._decoder._take_worker()
            reply = self._worker.request(
                path,
                {"op": "info"},
                max_image_bytes=0,
                deadline=time.monotonic() + self._decoder.timeout_s,
            )
            return ImageInfo(
                frame_count=_checked_int(reply.get("frame_count"), 1, MAX_SOURCE_FRAMES),
                duration_s=_checked_duration(reply.get("duration_s")),
            )
        except DecoderUnavailable as exc:
            self._unavailable = exc
            raise
        except (AssetError, OSError) as exc:
            # The worker may be unusable or out of step; ordinary bad files cost one restart.
            self.close()
            raise AssetError(f"Failed to load image {path}: {exc}") from exc

    def close(self) -> None:
        if self._worker is not None:
            self._decoder._release_worker(self._worker)
            self._worker = None


class ImageDecoder:
    """Starts decoder workers, keeping one ready so that decoding begins without delay."""

    def __init__(self, *, timeout_s: float = REQUEST_TIMEOUT_S) -> None:
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._spare: _Worker | None = None
        self._busy: set[_Worker] = set()
        self._closed = False

    def compile(self, key: ImageKey, *, max_frames: int = MAX_ANIMATION_FRAMES) -> CompiledImage:
        """Decode, fit, and encode an image. Slow: honkd calls this on a worker thread."""
        path = key.file.path
        worker = self._take_worker()
        try:
            deadline = time.monotonic() + self.timeout_s
            target = {
                "width": key.width,
                "height": key.height,
                "pixel_format": key.pixel_format,
                "fit_mode": key.fit_mode,
                "max_bytes": key.max_bytes,
                "max_frames": max_frames,
            }
            reply = worker.request(
                path,
                {"op": "compile", "target": target},
                max_image_bytes=key.max_bytes,
                deadline=deadline,
            )
            image = _receive_image(worker, reply, key, max_frames, deadline)
        except DecoderUnavailable:
            raise
        except (AssetError, OSError) as exc:
            raise AssetError(f"Failed to load image {path}: {exc}") from exc
        finally:
            self._release_worker(worker)
        warnings = reply.get("warnings")
        for warning in warnings[:2] if isinstance(warnings, list) else ():
            logger.warning("Image %s %s", path.name, _clean_text(warning))
        return image

    @contextmanager
    def scan(self) -> Iterator[ScanSession]:
        session = ScanSession(self)
        try:
            yield session
        finally:
            session.close()

    def _take_worker(self) -> _Worker:
        with self._lock:
            if self._closed:
                raise AssetError("the image decoder is shut down")
            worker, self._spare = self._spare, None
            if worker is not None and worker.exited:
                worker.dispose()
                worker = None
            if worker is None:
                worker = _Worker()
            self._busy.add(worker)
            try:
                self._spare = _Worker()
            except DecoderUnavailable as exc:
                logger.warning("%s", exc)
            return worker

    def _release_worker(self, worker: _Worker) -> None:
        with self._lock:
            self._busy.discard(worker)
        worker.dispose()

    def close(self) -> None:
        """Stop all workers; requests in progress on other threads fail."""
        with self._lock:
            self._closed = True
            spare, self._spare = self._spare, None
            busy = list(self._busy)
        if spare is not None:
            spare.dispose()
        for worker in busy:
            worker.stop()
