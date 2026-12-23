"""Persistent single-process honkd daemon service."""

from __future__ import annotations

import argparse
import errno
import logging
import os
import select
import selectors
import signal
import socket
import stat
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Callable

from honk import __version__
from honk.assets import (
    AssetCache,
    AssetError,
    CachedAsset,
    CompiledImage,
    ImageKey,
    ImageStore,
    build_idle_frame,
    load_asset_cache,
)
from honk.audio import AudioEngine, AudioPassthrough, check_pipewire_status
from honk.config import AudioConfig, ConfigError, HonkConfig, load_config
from honk.decoder_client import ImageDecoder
from honk.fade import FadeState, FadeStateMachine
from honk.protocol import (
    MAX_LINE_BYTES,
    encode_err,
    encode_ok,
    parse_request,
)
from honk.video import (
    DeviceConsumerWatcher,
    FrameCompositor,
    FrameSink,
    VideoDeviceError,
    VideoInputSource,
    inspect_video_device,
    open_frame_sink,
    open_video_input,
)

logger = logging.getLogger("honkd")

_DoneCallback = Callable[[Any, Exception | None], None]

CLIENT_TIMEOUT_S = 1.0
PARKED_CLIENT_TIMEOUT_S = 120.0
AUDIO_STATUS_TTL_S = 3.0
SINK_RETRY_INTERVAL_S = 2.0
MAX_CONCURRENT_LOADS = 2  # one pre-load plus one trigger; bounds peak decoding memory


class DaemonError(RuntimeError):
    """Raised on fatal daemon initialization errors."""


@dataclass
class _ClientConn:
    sock: socket.socket
    accepted_at: float
    buf: bytearray = field(default_factory=bytearray)
    parked: bool = False  # waiting for a worker thread before the reply can be sent


@dataclass(frozen=True)
class _Display:
    """An asset on screen; holding its pixels keeps them alive across cache eviction."""

    asset: CachedAsset
    image: CompiledImage


@dataclass(frozen=True)
class _PendingTrigger:
    asset_name: str
    client: _ClientConn


@dataclass(frozen=True)
class _PreparedReload:
    config: HonkConfig
    cache: AssetCache
    restart_required: bool


class HonkDaemon:
    """Single-process event loop driving virtual camera frames, audio triggers, and IPC.

    All state is owned by the loop thread. Slow work (asset decoding, config reloads, `pactl`)
    runs through `_run_in_thread`, which hands its result back to a callback on the loop; clients
    waiting for such work are parked and answered later.
    """

    def __init__(
        self,
        config: HonkConfig,
        *,
        frame_sink: FrameSink | None = None,
        video_input: VideoInputSource | None = None,
        audio_engine: AudioEngine | None = None,
        audio_passthrough: AudioPassthrough | None = None,
        consumer_watcher: DeviceConsumerWatcher | None = None,
        clock: Callable[[], float] = time.monotonic,
        config_explicit: bool = False,
        cli_overrides: dict[str, Any] | None = None,
    ) -> None:
        self.config = config
        self._config_explicit = config_explicit
        self._cli_overrides = dict(cli_overrides or {})
        self._clock = clock
        self._started_at = clock()

        self.decoder = ImageDecoder()
        self.cache = AssetCache(idle_frame=build_idle_frame(config, self.decoder))
        self.images = ImageStore(config.daemon.asset_cache_mb * 1024 * 1024)
        self.compositor = FrameCompositor(self.cache.idle_frame)
        self.fade: FadeStateMachine[_Display] = FadeStateMachine()
        self.audio = audio_engine if audio_engine is not None else AudioEngine(config.audio)
        self._owns_audio_passthrough = audio_passthrough is None
        self.audio_passthrough: AudioPassthrough = (
            audio_passthrough
            if audio_passthrough is not None
            else AudioPassthrough(config.audio)
        )
        self._owns_sink = frame_sink is None
        self.sink: FrameSink = (
            frame_sink if frame_sink is not None else open_frame_sink(config.video)
        )
        self._owns_video_input = video_input is None
        self.video_input: VideoInputSource | None = video_input
        self._owns_consumer_watcher = consumer_watcher is None
        self._consumer_watcher: DeviceConsumerWatcher | None = consumer_watcher
        self._watcher_registered = False

        self._selector = selectors.DefaultSelector()
        self._server_sock: socket.socket | None = None
        self._bound_socket_id: tuple[int, int] | None = None
        self._clients: dict[int, _ClientConn] = {}
        self._sig_r: int | None = None
        self._sig_w: int | None = None
        self._wake_lock = threading.Lock()
        self._running = False

        self._completed: deque[tuple[_DoneCallback, Any, Exception | None]] = deque()
        # Requests that need the asset list, held until the first scan finishes.
        self._assets_ready = False
        self._awaiting_assets: list[tuple[_ClientConn, str]] = []
        # Clients waiting on the running / next reload (None = no such reload).
        self._reload_waiters: list[_ClientConn] | None = None
        self._next_reload_waiters: list[_ClientConn] | None = None
        self._audio_status: tuple[float, AudioConfig, dict[str, Any]] | None = None
        self._status_waiters: list[_ClientConn] = []
        self._status_probe_running = False
        self._loading: set[ImageKey] = set()
        self._pending_trigger: _PendingTrigger | None = None
        self._warm_queue: deque[CachedAsset] = deque()
        self._warming = False

        self._sink_error: str | None = None
        self._sink_retry_at = 0.0

        self.frames_written = 0
        self.triggers_handled = 0
        self._frame_period = 1.0 / float(config.video.fps)
        self._next_frame_at = self._clock()
        self._reload_required_restart = False

    def _setup_signal_pipe(self) -> None:
        r_fd, w_fd = os.pipe()
        os.set_blocking(r_fd, False)
        os.set_blocking(w_fd, False)
        self._sig_r = r_fd
        self._sig_w = w_fd
        self._selector.register(r_fd, selectors.EVENT_READ, data="signal")

    def _notify_signal(self, sig_byte: bytes) -> None:
        if self._sig_w is not None:
            try:
                os.write(self._sig_w, sig_byte)
            except OSError:
                pass

    def _run_in_thread(
        self,
        name: str,
        work: Callable[[], Any],
        done: _DoneCallback,
    ) -> None:
        """Run `work` on a daemon thread, then call `done(result, error)` on the loop thread."""

        def _target() -> None:
            result: Any = None
            error: Exception | None = None
            try:
                result = work()
            except Exception as exc:
                error = exc
            self._completed.append((done, result, error))
            # The lock stops close() from recycling the pipe's fd number under this write.
            with self._wake_lock:
                self._notify_signal(b"W")

        threading.Thread(target=_target, name=f"honkd-{name}", daemon=True).start()

    def _run_completions(self) -> None:
        while self._completed:
            done, result, error = self._completed.popleft()
            try:
                done(result, error)
            except Exception:
                logger.exception("Unhandled error while completing background work")

    def install_signal_handlers(self) -> None:
        """Install SIGTERM, SIGINT, and SIGHUP handlers (call from main thread)."""

        def _on_stop(_signum: int, _frame: Any) -> None:
            self._notify_signal(b"S")

        def _on_reload(_signum: int, _frame: Any) -> None:
            self._notify_signal(b"R")

        signal.signal(signal.SIGTERM, _on_stop)
        signal.signal(signal.SIGINT, _on_stop)
        signal.signal(signal.SIGHUP, _on_reload)

    def _bind_socket(self) -> None:
        sock_path = self.config.daemon.socket_path
        try:
            Path(sock_path).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            existing = _lstat_or_none(sock_path)
        except OSError as exc:
            raise DaemonError(f"Cannot access socket path {sock_path}: {exc}") from exc

        if existing is not None:
            if not stat.S_ISSOCK(existing.st_mode):
                raise DaemonError(f"Refusing to replace {sock_path}: it is not a socket")
            # Refuse to overwrite an active daemon socket.
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.settimeout(0.3)
                probe.connect(sock_path)
            except OSError as exc:
                if exc.errno not in (errno.ECONNREFUSED, errno.ENOENT):
                    raise DaemonError(f"Cannot replace existing socket {sock_path}: {exc}") from exc
                try:
                    Path(sock_path).unlink(missing_ok=True)
                except OSError as unlink_exc:
                    raise DaemonError(
                        f"Cannot replace existing socket {sock_path}: {unlink_exc}"
                    ) from unlink_exc
            else:
                raise DaemonError(f"Another honkd instance is already listening on {sock_path}")
            finally:
                probe.close()

        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            old_umask = os.umask(0o177)
            try:
                server.bind(sock_path)
            finally:
                os.umask(old_umask)
            os.chmod(sock_path, 0o600)
            bound = os.lstat(sock_path)
            self._bound_socket_id = (bound.st_dev, bound.st_ino)
            server.listen(32)
            server.setblocking(False)
        except OSError as exc:
            server.close()
            raise DaemonError(f"Failed to bind Unix socket {sock_path}: {exc}") from exc

        self._server_sock = server
        self._selector.register(server, selectors.EVENT_READ, data="server")
        logger.info("Listening on Unix socket %s", sock_path)

    def _setup_consumer_watcher(self) -> None:
        if self._owns_consumer_watcher and self._consumer_watcher is None:
            self._consumer_watcher = DeviceConsumerWatcher(self.config.video.device)
        if (
            self._consumer_watcher is not None
            and self._consumer_watcher.enabled
            and not self._watcher_registered
        ):
            self._selector.register(
                self._consumer_watcher.fileno(), selectors.EVENT_READ, data="video_watch"
            )
            self._watcher_registered = True

    def _close_consumer_watcher(self) -> None:
        if self._consumer_watcher is None:
            return
        if self._watcher_registered and self._consumer_watcher.enabled:
            try:
                self._selector.unregister(self._consumer_watcher.fileno())
            except Exception:
                pass
            self._watcher_registered = False
        if self._owns_consumer_watcher:
            self._consumer_watcher.close()
            self._consumer_watcher = None

    def _should_capture_video_input(self, now: float) -> bool:
        if not self.config.video.input_device:
            return False
        if self.config.video.input_mode == "always":
            return True
        if self._consumer_watcher is None or not self._consumer_watcher.enabled:
            return True
        return self._consumer_watcher.evaluate(now)

    def _sync_video_input(self, now: float, *, force_reopen: bool = False) -> None:
        if not self._owns_video_input:
            return
        want = self._should_capture_video_input(now)
        if not want:
            if self.video_input is not None:
                logger.info(
                    "No virtual camera consumers active; closing physical camera %s (standby)",
                    self.video_input.device_label,
                )
                self.video_input.close()
                self.video_input = None
            return

        if force_reopen and self.video_input is not None:
            self.video_input.close()
            self.video_input = None

        if self.video_input is None:
            logger.info(
                "Activating physical camera input %s (mode=%s)",
                self.config.video.input_device,
                self.config.video.input_mode,
            )
            self.video_input = open_video_input(self.config.video)

    def start(self) -> None:
        """Initialize socket, consumer watcher, passthrough streams, and signal wakeup pipe."""
        if self._sig_r is None:
            self._setup_signal_pipe()
        if self._server_sock is None:
            self._bind_socket()
        self._setup_consumer_watcher()
        self._sync_video_input(self._clock())
        if self.config.audio.input_source:
            self.audio_passthrough.start()
        self._running = True
        self._next_frame_at = self._clock()
        # Emit an initial frame immediately so consumers see a live stream right away.
        self._write_idle_frame()
        self._run_in_thread(
            "asset-scan", partial(load_asset_cache, self.config, self.decoder), self._on_initial_scan_done
        )
        # Reloads requested meanwhile must queue behind the scan, or it could undo them.
        self._reload_waiters = []

    def _on_initial_scan_done(self, cache: AssetCache | None, error: Exception | None) -> None:
        if cache is not None:
            self.cache = cache
        else:
            logger.error("Initial asset scan failed: %s", error, exc_info=error)
        self._assets_ready = True
        self._warm_images()
        waiting, self._awaiting_assets = self._awaiting_assets, []
        for client, line in waiting:
            self._answer(client, line)
        self._finish_reload()

    def stop(self) -> None:
        """Request graceful termination of the run loop."""
        self._running = False
        self._notify_signal(b"S")

    def close(self) -> None:
        """Release audio processes, physical inputs, watcher, socket, selector, and frame sink."""
        self.decoder.close()
        self.audio.stop()
        if self._owns_audio_passthrough:
            self.audio_passthrough.stop()
        if self._owns_video_input and self.video_input is not None:
            self.video_input.close()
            self.video_input = None
        self._close_consumer_watcher()
        # Write a final idle frame so the virtual camera does not freeze mid-fade.
        try:
            self.sink.write_frame(memoryview(self.compositor.idle_frame))
        except Exception:
            pass

        for fd in list(self._clients):
            self._close_client(fd)

        if self._server_sock is not None:
            try:
                self._selector.unregister(self._server_sock)
            except Exception:
                pass
            self._server_sock.close()
            self._server_sock = None
            sock_path = self.config.daemon.socket_path
            try:
                # Only remove our own socket, not something that has since taken its place.
                current = _lstat_or_none(sock_path)
                if (
                    current is not None
                    and stat.S_ISSOCK(current.st_mode)
                    and (current.st_dev, current.st_ino) == self._bound_socket_id
                ):
                    os.unlink(sock_path)
            except OSError:
                pass

        if self._sig_r is not None:
            try:
                self._selector.unregister(self._sig_r)
            except Exception:
                pass
            os.close(self._sig_r)
            self._sig_r = None
        with self._wake_lock:
            sig_w, self._sig_w = self._sig_w, None
            if sig_w is not None:
                os.close(sig_w)

        self._selector.close()
        if self._owns_sink:
            self.sink.close()

    def run(self) -> None:
        """Run the persistent single-process event loop until stopped."""
        self.start()
        try:
            while self._running:
                self.step()
        finally:
            self.close()

    def step(self) -> None:
        """Run one iteration of the event loop (wait for IPC/signals up to next frame tick)."""
        now = self._clock()
        timeout = max(0.0, self._next_frame_at - now)
        events = self._selector.select(timeout=timeout)

        for key, _mask in events:
            if key.data == "signal":
                self._drain_signals()
            elif key.data == "video_watch":
                if self._consumer_watcher is not None:
                    self._consumer_watcher.drain(self._clock())
            elif key.data == "server":
                self._accept_clients()
            elif key.data == "client":
                self._read_client(key.fd)

        self._run_completions()
        self._reap_stale_clients()
        self.audio.poll()
        self.audio_passthrough.poll()

        now = self._clock()
        if self._running:
            self._sync_video_input(now)
        if self._running and now >= self._next_frame_at:
            self._emit_tick_frame(now)
            # Advance monotonic schedule without drift or burst catch-up.
            self._next_frame_at += self._frame_period
            if self._next_frame_at < now - self._frame_period:
                self._next_frame_at = now + self._frame_period

    def _drain_signals(self) -> None:
        if self._sig_r is None:
            return
        reload_requested = False
        while True:
            try:
                chunk = os.read(self._sig_r, 64)
            except BlockingIOError:
                break
            if not chunk:
                break
            if b"S" in chunk:
                logger.info("Shutdown signal received")
                self._running = False
            if b"R" in chunk:
                reload_requested = True
        if reload_requested and self._running:
            self._request_reload(None)

    def _accept_clients(self) -> None:
        if self._server_sock is None:
            return
        while True:
            try:
                conn, _ = self._server_sock.accept()
            except BlockingIOError:
                break
            except OSError as exc:
                logger.warning("Socket accept error: %s", exc)
                break
            conn.setblocking(False)
            fd = conn.fileno()
            self._clients[fd] = _ClientConn(sock=conn, accepted_at=self._clock())
            self._selector.register(conn, selectors.EVENT_READ, data="client")

    def _read_client(self, fd: int) -> None:
        client = self._clients.get(fd)
        if client is None:
            return
        try:
            chunk = client.sock.recv(4096)
        except BlockingIOError:
            return
        except OSError:
            self._close_client(fd)
            return

        if chunk:
            client.buf.extend(chunk)
            if len(client.buf) > MAX_LINE_BYTES:
                self._send_and_close(fd, encode_err("request too large"))
                return

        nl = client.buf.find(b"\n")
        if nl == -1 and chunk:
            return
        # A peer may close its write side without sending a trailing newline.
        raw = bytes(client.buf) if nl == -1 else bytes(client.buf[:nl])
        if raw or nl != -1:
            self._answer(client, raw.decode("utf-8", errors="replace"))
        else:
            self._close_client(fd)

    def _answer(self, client: _ClientConn, line: str) -> None:
        response = self.handle_command(line, client)
        if response is not None:
            self._reply(client, response)

    def _park(self, client: _ClientConn) -> None:
        """Keep a client connected until a worker thread allows `_reply` to answer it."""
        if client.parked:
            return
        client.parked = True
        # Clients half-close after sending, so a parked socket would always poll readable.
        self._selector.unregister(client.sock)

    def _reply(self, client: _ClientConn, data: bytes) -> None:
        fd = client.sock.fileno()
        if self._clients.get(fd) is client:
            self._send_and_close(fd, data)

    def _send_and_close(self, fd: int, data: bytes) -> None:
        client = self._clients.get(fd)
        if client is not None:
            try:
                client.sock.setblocking(True)
                client.sock.settimeout(0.5)
                client.sock.sendall(data)
            except OSError:
                pass
        self._close_client(fd)

    def _close_client(self, fd: int) -> None:
        client = self._clients.pop(fd, None)
        if client is None:
            return
        try:
            self._selector.unregister(client.sock)
        except Exception:
            pass
        try:
            client.sock.close()
        except OSError:
            pass

    def _reap_stale_clients(self) -> None:
        if not self._clients:
            return
        now = self._clock()
        stale = [
            fd
            for fd, c in self._clients.items()
            if now - c.accepted_at > (PARKED_CLIENT_TIMEOUT_S if c.parked else CLIENT_TIMEOUT_S)
        ]
        for fd in stale:
            self._close_client(fd)

    def handle_command(self, line: str, client: _ClientConn) -> bytes | None:
        """Process a single IPC command line and return encoded response bytes.

        Returns None when `client` was parked and will be answered once background work is done.
        """
        try:
            return self._dispatch_command(line, client)
        except Exception:
            logger.exception("Unhandled error while processing command %r", line[:200])
            return encode_err("internal error")

    def _dispatch_command(self, line: str, client: _ClientConn) -> bytes | None:
        try:
            cmd, arg = parse_request(line)
        except ValueError as exc:
            return encode_err(str(exc))

        if cmd in ("TRIGGER", "LIST") and not self._assets_ready:
            self._park(client)
            self._awaiting_assets.append((client, line))
            return None
        if cmd == "TRIGGER":
            if not arg:
                return encode_err("missing asset name")
            return self._handle_trigger(_PendingTrigger(arg, client))
        if cmd == "LIST":
            return encode_ok(
                {
                    "assets": self.cache.list_metadata(),
                    "errors": self.cache.errors,
                    "assets_dir": str(self.config.daemon.assets_dir),
                }
            )
        if cmd == "RELOAD":
            self._park(client)
            self._request_reload(client)
            return None
        if cmd == "STATUS":
            return self._handle_status(client)
        if cmd == "PING":
            return encode_ok({"pong": True})
        return encode_err(f"unknown command: {cmd}")

    def _handle_trigger(self, request: _PendingTrigger) -> bytes | None:
        """Show an asset now, or park the request until its image has been decoded."""
        previous, self._pending_trigger = self._pending_trigger, None
        if previous is not None and previous is not request:
            self._reply(
                previous.client, encode_ok({"asset": previous.asset_name, "superseded": True})
            )

        asset = self.cache.get(request.asset_name)
        if asset is None:
            return encode_err(f"unknown asset: {request.asset_name}")
        image = self.images.get(asset.image_key)
        if image is not None:
            return self._show_asset(asset, image)

        self._park(request.client)
        self._pending_trigger = request
        if asset.image_key not in self._loading and len(self._loading) < MAX_CONCURRENT_LOADS:
            self._load_image(asset.image_key, warm=False)
        return None

    def _resume_pending_trigger(self) -> None:
        request = self._pending_trigger
        if request is None:
            return
        waited_s = self._clock() - request.client.accepted_at
        if waited_s > CLIENT_TIMEOUT_S and _peer_closed(request.client):
            # The client gave up; a sound and image appearing much later would be a surprise.
            logger.warning("Dropping trigger '%s': client disconnected", request.asset_name)
            self._pending_trigger = None
            self._close_client(request.client.sock.fileno())
            return
        try:
            response = self._handle_trigger(request)
        except Exception:
            logger.exception("Unhandled error while triggering '%s'", request.asset_name)
            response = encode_err("internal error")
        if response is not None:
            self._reply(request.client, response)

    def _load_image(self, key: ImageKey, *, warm: bool) -> None:
        self._run_in_thread(
            "asset-load", partial(self.decoder.compile, key), partial(self._on_image_loaded, key, warm)
        )
        self._loading.add(key)

    def _on_image_loaded(
        self, key: ImageKey, warm: bool, image: CompiledImage | None, error: Exception | None
    ) -> None:
        self._loading.discard(key)
        if warm:
            self._warming = False
        pending = self._pending_trigger
        pending_asset = self.cache.get(pending.asset_name) if pending is not None else None
        pending_waits = pending_asset is not None and pending_asset.image_key == key

        if image is None:
            logger.error("%s", error)
            self.cache.mark_failed(key, str(error))
            if pending is not None and pending_waits:
                self._pending_trigger = None
                self._reply(pending.client, encode_err(str(error)))
        elif key in self.cache.image_keys():
            if not warm or pending_waits or self.images.fits(image):
                self.images.put(key, image)
            else:
                # Pre-loading must not evict images; smaller ones of the other kind may still fit.
                animated = len(image.frames) > 1
                self._warm_queue = deque(
                    a for a in self._warm_queue if a.is_animated != animated
                )
        self._resume_pending_trigger()
        self._warm_next()

    def _warm_images(self) -> None:
        """Pre-load images in the background until the cache is full (slowest to decode first)."""
        self._warm_queue = deque(
            sorted(self.cache.assets.values(), key=lambda a: not a.is_animated)
        )
        self._warm_next()

    def _warm_next(self) -> None:
        while self._warm_queue and not self._warming:
            key = self._warm_queue.popleft().image_key
            if key not in self.images and key not in self._loading:
                self._load_image(key, warm=True)
                self._warming = True

    def _show_asset(self, asset: CachedAsset, image: CompiledImage) -> bytes:
        # Start/preempt audio and transition fade state atomically so frame 0 aligns with audio.
        audio_started = False
        if asset.audio_path is not None:
            audio_started = self.audio.play(asset.audio_path, asset.volume)
        elif self.config.audio.preempt:
            self.audio.stop()

        now = self._clock()
        preempted = self.fade.trigger(
            _Display(asset, image),
            now,
            duration_s=asset.fade_duration_ms / 1000.0,
            curve=asset.fade_curve,
            hold_s=asset.hold_duration_ms / 1000.0,
        )
        self.triggers_handled += 1

        # Emit frame 0 (alpha=1.0) immediately and anchor subsequent ticks to t0.
        live_bg = self.video_input.latest_frame() if self.video_input is not None else None
        self._write_frame(self.compositor.compose(image.frame_at(0.0), 1.0, live_bg=live_bg))
        self._next_frame_at = now + self._frame_period

        logger.info(
            "Triggered asset '%s' (frames=%d, hold=%dms, fade=%dms, curve=%s, audio=%s, preempted=%s)",
            asset.name,
            len(image.frames),
            asset.hold_duration_ms,
            asset.fade_duration_ms,
            asset.fade_curve,
            asset.audio_path.name if asset.audio_path else "none",
            preempted,
        )
        return encode_ok(
            {
                "asset": asset.name,
                "animated": asset.is_animated,
                "frame_count": asset.image_info.frame_count,
                "hold_duration_ms": asset.hold_duration_ms,
                "fade_duration_ms": asset.fade_duration_ms,
                "preempted": preempted,
                "audio_started": audio_started,
            }
        )

    def _request_reload(self, client: _ClientConn | None) -> None:
        """Rebuild config and assets on a worker thread, answering `client` when applied."""
        waiters = [client] if client is not None else []
        if self._reload_waiters is None:
            self._run_in_thread("reload", self._prepare_reload, self._on_reload_prepared)
            self._reload_waiters = waiters
        elif self._next_reload_waiters is None:
            # Files may have changed since the running reload read them, so run once more.
            self._next_reload_waiters = waiters
        else:
            self._next_reload_waiters.extend(waiters)

    def _on_reload_prepared(
        self, prepared: _PreparedReload | None, error: Exception | None
    ) -> None:
        try:
            if prepared is None:
                raise error or RuntimeError("reload produced no result")
            info = self._apply_reload(prepared)
        except (ConfigError, AssetError) as exc:
            logger.error("Reload failed: %s", exc)
            response = encode_err(str(exc))
        except Exception:
            logger.exception("Unhandled error during reload")
            response = encode_err("internal error")
        else:
            logger.info("Reloaded config/assets: %s", info)
            response = encode_ok(info)
        for client in self._reload_waiters or []:
            self._reply(client, response)
        self._finish_reload()

    def _finish_reload(self) -> None:
        self._reload_waiters = None
        queued, self._next_reload_waiters = self._next_reload_waiters, None
        if queued is not None:
            self._request_reload(None)
            self._reload_waiters = queued

    def _prepare_reload(self) -> _PreparedReload:
        """Load config.toml (if present) and scan assets. Runs on a worker thread.

        Only one reload runs at a time and only `_apply_reload` replaces the state read here.
        """
        if self.config.config_path is not None:
            new_config = load_config(self.config.config_path, require_exists=self._config_explicit)
        else:
            new_config = self.config

        # Re-apply explicit CLI overrides and keep the bound socket path stable.
        v = new_config.video
        a = new_config.audio
        d = new_config.daemon
        if "device" in self._cli_overrides:
            v = v.__class__(**{**v.__dict__, "device": self._cli_overrides["device"]})
        if "input_device" in self._cli_overrides:
            v = v.__class__(
                **{**v.__dict__, "input_device": self._cli_overrides["input_device"]}
            )
        if "input_source" in self._cli_overrides:
            a = a.__class__(
                **{**a.__dict__, "input_source": self._cli_overrides["input_source"]}
            )
        d = d.__class__(
            socket_path=self.config.daemon.socket_path,
            assets_dir=self._cli_overrides.get("assets_dir", d.assets_dir),
            log_level=self._cli_overrides.get("log_level", d.log_level),
            asset_cache_mb=d.asset_cache_mb,
        )

        restart_required = (
            v.device != self.config.video.device
            or v.width != self.config.video.width
            or v.height != self.config.video.height
            or v.pixel_format != self.config.video.pixel_format
        )
        if restart_required:
            # Keep active geometry so frame sizes remain valid for the open V4L2 fd.
            v = self.config.video.__class__(
                device=self.config.video.device,
                input_device=v.input_device,
                input_mode=v.input_mode,
                input_format=v.input_format,
                input_fit_mode=v.input_fit_mode,
                width=self.config.video.width,
                height=self.config.video.height,
                fps=v.fps,
                pixel_format=self.config.video.pixel_format,
                idle_color=v.idle_color,
                idle_image=v.idle_image,
                fit_mode=v.fit_mode,
            )
        new_config = HonkConfig(
            video=v,
            audio=a,
            fade=new_config.fade,
            daemon=d,
            assets=new_config.assets,
            config_path=new_config.config_path,
        )
        return _PreparedReload(
            config=new_config,
            cache=load_asset_cache(new_config, self.decoder, previous=self.cache),
            restart_required=restart_required,
        )

    def _apply_reload(self, prepared: _PreparedReload) -> dict[str, Any]:
        """Swap in a prepared reload on the loop thread."""
        new_config, new_cache = prepared.config, prepared.cache
        prev_video = self.config.video
        self.config = new_config
        self.cache = new_cache
        self.images.retain(new_cache.image_keys(), new_config.daemon.asset_cache_mb * 1024 * 1024)
        self.compositor.update_idle(new_cache.idle_frame)
        self.audio.update_config(new_config.audio)
        self.audio_passthrough.reconfigure(new_config.audio)
        self._frame_period = 1.0 / float(new_config.video.fps)
        self._reload_required_restart = prepared.restart_required

        if self._owns_video_input:
            input_changed = (
                new_config.video.input_device != prev_video.input_device
                or new_config.video.input_mode != prev_video.input_mode
                or new_config.video.input_format != prev_video.input_format
                or new_config.video.input_fit_mode != prev_video.input_fit_mode
                or new_config.video.fps != prev_video.fps
                or new_config.video.idle_color != prev_video.idle_color
            )
            self._sync_video_input(self._clock(), force_reopen=input_changed)

        if self.fade.active_asset is not None:
            if new_cache.get(self.fade.active_asset.asset.name) is None:
                self.fade.reset()

        self._warm_images()
        return {
            "loaded": len(new_cache.assets),
            "assets": sorted(new_cache.assets),
            "errors": new_cache.errors,
            "input_device": new_config.video.input_device,
            "input_source": new_config.audio.input_source,
            "restart_required": prepared.restart_required,
        }

    def _handle_status(self, client: _ClientConn) -> bytes | None:
        """Answer from a recent PipeWire probe, or park the client until a new one finishes."""
        if self._audio_status is not None:
            probed_at, probed_config, audio_info = self._audio_status
            if (
                probed_config == self.config.audio
                and self._clock() - probed_at < AUDIO_STATUS_TTL_S
            ):
                return encode_ok(self.build_status(audio_info))
        self._park(client)
        self._start_status_probe()
        self._status_waiters.append(client)
        return None

    def _start_status_probe(self) -> None:
        if self._status_probe_running:
            return
        audio_config = self.config.audio
        self._run_in_thread(
            "status",
            partial(check_pipewire_status, audio_config),
            partial(self._on_status_probed, audio_config),
        )
        self._status_probe_running = True

    def _on_status_probed(
        self, audio_config: AudioConfig, info: dict[str, Any] | None, error: Exception | None
    ) -> None:
        self._status_probe_running = False
        if info is not None and audio_config != self.config.audio:
            # A reload changed the audio config while the probe was running.
            if self._status_waiters:
                self._start_status_probe()
            return
        waiters, self._status_waiters = self._status_waiters, []
        if info is None:
            logger.error("PipeWire status probe failed", exc_info=error)
            response = encode_err("internal error")
        else:
            self._audio_status = (self._clock(), audio_config, info)
            try:
                response = encode_ok(self.build_status(info))
            except Exception:
                logger.exception("Unhandled error while building status")
                response = encode_err("internal error")
        for client in waiters:
            self._reply(client, response)

    def build_status(self, audio_info: dict[str, Any] | None = None) -> dict[str, Any]:
        """Collect live daemon, video device, and PipeWire health status.

        Probes PipeWire synchronously if `audio_info` is omitted; never do that on the loop.
        """
        if hasattr(self.sink, "inspect"):
            video_info = self.sink.inspect()
        else:
            video_info = inspect_video_device(self.config.video.device)
        if self._sink_error is not None:
            video_info = {**video_info, "ok": False, "error": self._sink_error}
        if audio_info is None:
            audio_info = check_pipewire_status(self.config.audio)
        video_in_status = self.video_input.status() if self.video_input is not None else None
        audio_pt_status = self.audio_passthrough.status()
        consumers = (
            self._consumer_watcher.consumer_count
            if self._consumer_watcher is not None and self._consumer_watcher.enabled
            else None
        )
        if not self.config.video.input_device:
            input_state = None
        elif video_in_status is None:
            input_state = "standby"
        elif video_in_status["live"]:
            input_state = "live"
        else:
            input_state = "starting"
        return {
            "version": __version__,
            "pid": os.getpid(),
            "uptime_s": round(max(0.0, self._clock() - self._started_at), 2),
            "state": self.fade.state.value,
            "active_asset": self.fade.active_asset.asset.name if self.fade.active_asset else None,
            "frames_written": self.frames_written,
            "triggers_handled": self.triggers_handled,
            "socket_path": self.config.daemon.socket_path,
            "config_path": str(self.config.config_path) if self.config.config_path else None,
            "assets_dir": str(self.config.daemon.assets_dir),
            "assets_loaded": len(self.cache.assets),
            "images_cached": len(self.images),
            "image_cache_bytes": self.images.nbytes,
            "asset_errors": self.cache.errors,
            "restart_required": self._reload_required_restart,
            "video": {
                **video_info,
                "width": self.config.video.width,
                "height": self.config.video.height,
                "fps": self.config.video.fps,
                "pixel_format": self.config.video.pixel_format,
                "input_device": self.config.video.input_device,
                "input_mode": self.config.video.input_mode,
                "input_state": input_state,
                "input_live": bool(video_in_status["live"]) if video_in_status else False,
                "input_error": video_in_status["error"] if video_in_status else None,
                "consumers": consumers,
            },
            "audio": {
                **audio_info,
                "passthrough_active": audio_pt_status["active"],
                "passthrough_error": audio_pt_status["error"],
            },
            "healthy": bool(video_info["ok"] and audio_info["ok"]),
        }

    def _emit_tick_frame(self, now: float) -> None:
        sample = self.fade.sample(now)
        if sample.finished_asset is not None and sample.finished_asset.asset.audio_cut_on_fade:
            self.audio.stop()
        live_bg = self.video_input.latest_frame() if self.video_input is not None else None
        if sample.state != FadeState.IDLE and sample.asset is not None:
            frame = self.compositor.compose(
                sample.asset.image.frame_at(sample.elapsed_s), sample.alpha, live_bg=live_bg
            )
        else:
            frame = memoryview(live_bg) if live_bg is not None else memoryview(self.compositor.idle_frame)
        self._write_frame(frame)

    def _write_idle_frame(self) -> None:
        live_bg = self.video_input.latest_frame() if self.video_input is not None else None
        frame = memoryview(live_bg) if live_bg is not None else memoryview(self.compositor.idle_frame)
        self._write_frame(frame)

    def _write_frame(self, frame: memoryview) -> None:
        if self._sink_error is not None and not self._recover_sink():
            return
        try:
            self.sink.write_frame(frame)
        except (OSError, VideoDeviceError) as exc:
            # e.g. ENODEV after the v4l2loopback module was reloaded
            logger.error(
                "Writing to %s failed: %s; retrying every %.0fs",
                self.sink.device_label,
                exc,
                SINK_RETRY_INTERVAL_S,
            )
            self._sink_error = str(exc)
            self._sink_retry_at = self._clock() + SINK_RETRY_INTERVAL_S
            if self._owns_sink:
                try:
                    self.sink.close()
                except OSError:
                    pass
            return
        self.frames_written += 1

    def _recover_sink(self) -> bool:
        """Periodically reopen a failed output device; returns True once it can be written."""
        now = self._clock()
        if now < self._sink_retry_at:
            return False
        self._sink_retry_at = now + SINK_RETRY_INTERVAL_S
        if self._owns_sink:
            try:
                self.sink = open_frame_sink(self.config.video)
            except (OSError, VideoDeviceError) as exc:
                self._sink_error = str(exc)
                return False
            # A recreated device node has a new inode, which the old inotify watch cannot see.
            if self._owns_consumer_watcher:
                self._close_consumer_watcher()
                self._setup_consumer_watcher()
        logger.info("Reopened video output %s", self.sink.device_label)
        self._sink_error = None
        return True


def _lstat_or_none(path: str) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


def _peer_closed(client: _ClientConn) -> bool:
    """Return True if the peer fully closed its socket (not just its write side)."""
    if client.sock.fileno() < 0:
        return True
    poller = select.poll()
    poller.register(client.sock, 0)
    return bool(poller.poll(0))


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="honkd",
        description="Honk virtual camera and microphone trigger daemon.",
    )
    parser.add_argument("-c", "--config", help="Path to config.toml")
    parser.add_argument("-s", "--socket", help="Override Unix domain socket path")
    parser.add_argument("-d", "--device", help="Override V4L2 video output device path (or 'null' / 'file:<path>')")
    parser.add_argument("--input-device", help="Override physical V4L2 camera input path")
    parser.add_argument("--input-source", help="Override physical PipeWire microphone source name")
    parser.add_argument("--assets-dir", help="Override assets directory")
    parser.add_argument("--log-level", help="Override log level (DEBUG, INFO, WARNING, ERROR)")
    parser.add_argument("-V", "--version", action="version", version=f"honkd {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config, require_exists=args.config is not None)
    except ConfigError as exc:
        print(f"honkd: configuration error: {exc}", file=sys.stderr)
        return 1

    # Apply CLI overrides cleanly.
    video_cfg = config.video
    audio_cfg = config.audio
    daemon_cfg = config.daemon
    cli_overrides: dict[str, Any] = {}
    if args.device:
        cli_overrides["device"] = args.device
        video_cfg = video_cfg.__class__(**{**video_cfg.__dict__, "device": args.device})
    if args.input_device is not None:
        in_dev = None if args.input_device.lower() in ("", "none") else args.input_device
        cli_overrides["input_device"] = in_dev
        video_cfg = video_cfg.__class__(**{**video_cfg.__dict__, "input_device": in_dev})
    if args.input_source is not None:
        in_src = None if args.input_source.lower() in ("", "none") else args.input_source
        cli_overrides["input_source"] = in_src
        audio_cfg = audio_cfg.__class__(**{**audio_cfg.__dict__, "input_source": in_src})
    if args.socket:
        cli_overrides["socket_path"] = args.socket
        daemon_cfg = daemon_cfg.__class__(**{**daemon_cfg.__dict__, "socket_path": args.socket})
    if args.assets_dir:
        resolved_dir = Path(os.path.expanduser(args.assets_dir))
        cli_overrides["assets_dir"] = resolved_dir
        daemon_cfg = daemon_cfg.__class__(**{**daemon_cfg.__dict__, "assets_dir": resolved_dir})
    if args.log_level:
        lvl = args.log_level.upper()
        cli_overrides["log_level"] = lvl
        daemon_cfg = daemon_cfg.__class__(**{**daemon_cfg.__dict__, "log_level": lvl})

    config = HonkConfig(
        video=video_cfg,
        audio=audio_cfg,
        fade=config.fade,
        daemon=daemon_cfg,
        assets=config.assets,
        config_path=config.config_path,
    )

    logging.basicConfig(
        level=getattr(logging, config.daemon.log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        daemon = HonkDaemon(
            config,
            config_explicit=args.config is not None,
            cli_overrides=cli_overrides,
        )
        daemon.install_signal_handlers()
        daemon.run()
    except (VideoDeviceError, AssetError, DaemonError, ConfigError) as exc:
        logger.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
