"""Persistent single-process honkd daemon service."""

from __future__ import annotations

import argparse
import errno
import logging
import os
import selectors
import signal
import socket
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from honk import __version__
from honk.assets import AssetCache, AssetError, CachedAsset, load_asset_cache
from honk.audio import AudioEngine, AudioPassthrough, check_pipewire_status
from honk.config import ConfigError, HonkConfig, load_config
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

CLIENT_TIMEOUT_S = 1.0


class DaemonError(RuntimeError):
    """Raised on fatal daemon initialization errors."""


@dataclass
class _ClientConn:
    sock: socket.socket
    accepted_at: float
    buf: bytearray = field(default_factory=bytearray)


class HonkDaemon:
    """Single-process event loop driving virtual camera frames, audio triggers, and IPC."""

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

        self.cache: AssetCache = load_asset_cache(config)
        self.compositor = FrameCompositor(self.cache.idle_frame)
        self.fade: FadeStateMachine[CachedAsset] = FadeStateMachine()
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
        self._clients: dict[int, _ClientConn] = {}
        self._sig_r: int | None = None
        self._sig_w: int | None = None
        self._running = False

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
        parent = Path(sock_path).parent
        parent.mkdir(parents=True, exist_ok=True)

        if os.path.exists(sock_path):
            # Refuse to overwrite an active daemon socket.
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.settimeout(0.3)
                probe.connect(sock_path)
            except OSError as exc:
                if exc.errno in (errno.ECONNREFUSED, errno.ENOENT):
                    os.unlink(sock_path)
                else:
                    raise DaemonError(f"Cannot replace existing socket {sock_path}: {exc}") from exc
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

    def stop(self) -> None:
        """Request graceful termination of the run loop."""
        self._running = False
        self._notify_signal(b"S")

    def close(self) -> None:
        """Release audio processes, physical inputs, watcher, socket, selector, and frame sink."""
        self.audio.stop()
        if self._owns_audio_passthrough:
            self.audio_passthrough.stop()
        if self._owns_video_input and self.video_input is not None:
            self.video_input.close()
            self.video_input = None
        if self._consumer_watcher is not None:
            if self._watcher_registered and self._consumer_watcher.enabled:
                try:
                    self._selector.unregister(self._consumer_watcher.fileno())
                except Exception:
                    pass
                self._watcher_registered = False
            if self._owns_consumer_watcher:
                self._consumer_watcher.close()
                self._consumer_watcher = None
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
                if os.path.exists(sock_path):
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
        if self._sig_w is not None:
            os.close(self._sig_w)
            self._sig_w = None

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
            ok, info = self.reload_assets()
            if ok:
                logger.info("Reloaded config/assets via SIGHUP: %s", info)
            else:
                logger.error("SIGHUP reload failed: %s", info)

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
        if nl != -1:
            line = bytes(client.buf[:nl]).decode("utf-8", errors="replace")
            response = self.handle_command(line)
            self._send_and_close(fd, response)
        elif not chunk:
            # Peer closed write side without trailing newline; process if non-empty.
            if client.buf:
                line = bytes(client.buf).decode("utf-8", errors="replace")
                response = self.handle_command(line)
                self._send_and_close(fd, response)
            else:
                self._close_client(fd)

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
        stale = [fd for fd, c in self._clients.items() if now - c.accepted_at > CLIENT_TIMEOUT_S]
        for fd in stale:
            self._close_client(fd)

    def handle_command(self, line: str) -> bytes:
        """Process a single IPC command line and return encoded response bytes."""
        try:
            cmd, arg = parse_request(line)
        except ValueError as exc:
            return encode_err(str(exc))

        if cmd == "TRIGGER":
            if not arg:
                return encode_err("missing asset name")
            return self._handle_trigger(arg)
        if cmd == "LIST":
            return encode_ok(
                {
                    "assets": self.cache.list_metadata(),
                    "errors": self.cache.errors,
                    "assets_dir": str(self.config.daemon.assets_dir),
                }
            )
        if cmd == "RELOAD":
            ok, payload = self.reload_assets()
            return encode_ok(payload) if ok else encode_err(str(payload))
        if cmd == "STATUS":
            return encode_ok(self.build_status())
        if cmd == "PING":
            return encode_ok({"pong": True})
        return encode_err(f"unknown command: {cmd}")

    def _handle_trigger(self, asset_name: str) -> bytes:
        asset = self.cache.get(asset_name)
        if asset is None:
            return encode_err(f"unknown asset: {asset_name}")

        # Start/preempt audio and transition fade state atomically so frame 0 aligns with audio.
        audio_started = False
        if asset.audio_path is not None:
            audio_started = self.audio.play(asset.audio_path, asset.volume)
        elif self.config.audio.preempt:
            self.audio.stop()

        now = self._clock()
        preempted = self.fade.trigger(
            asset,
            now,
            duration_s=asset.fade_duration_ms / 1000.0,
            curve=asset.fade_curve,
            hold_s=asset.hold_duration_ms / 1000.0,
        )
        self.triggers_handled += 1

        # Emit frame 0 (alpha=1.0) immediately and anchor subsequent ticks to t0.
        live_bg = self.video_input.latest_frame() if self.video_input is not None else None
        first_frame = asset.frame_at(0.0)
        self._write_frame(
            self.compositor.compose(
                first_frame.full_frame,
                first_frame.delta_i16,
                1.0,
                live_bg=live_bg,
                fg_frame=first_frame.fg_frame,
                alpha_mask_256=first_frame.alpha_mask,
            )
        )
        self._next_frame_at = now + self._frame_period

        logger.info(
            "Triggered asset '%s' (frames=%d, hold=%dms, fade=%dms, curve=%s, audio=%s, preempted=%s)",
            asset.name,
            len(asset.frames) or 1,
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
                "frame_count": len(asset.frames) or 1,
                "hold_duration_ms": asset.hold_duration_ms,
                "fade_duration_ms": asset.fade_duration_ms,
                "preempted": preempted,
                "audio_started": audio_started,
            }
        )

    def reload_assets(self) -> tuple[bool, Any]:
        """Reload config.toml (if present) and rebuild the pre-cached asset store atomically."""
        try:
            if self.config.config_path is not None:
                new_config = load_config(
                    self.config.config_path, require_exists=self._config_explicit
                )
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
            new_cache = load_asset_cache(new_config)
        except (ConfigError, AssetError) as exc:
            return False, str(exc)

        prev_video = self.config.video
        self.config = new_config
        self.cache = new_cache
        self.compositor.update_idle(new_cache.idle_frame)
        self.audio.update_config(new_config.audio)
        self.audio_passthrough.reconfigure(new_config.audio)
        self._frame_period = 1.0 / float(new_config.video.fps)
        self._reload_required_restart = restart_required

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
            refreshed = new_cache.get(self.fade.active_asset.name)
            if refreshed is None:
                self.fade.reset()

        return True, {
            "loaded": len(new_cache.assets),
            "assets": sorted(new_cache.assets),
            "errors": new_cache.errors,
            "input_device": new_config.video.input_device,
            "input_source": new_config.audio.input_source,
            "restart_required": restart_required,
        }

    def build_status(self) -> dict[str, Any]:
        """Collect live daemon, video device, and PipeWire health status."""
        if hasattr(self.sink, "inspect"):
            video_info = self.sink.inspect()
        else:
            video_info = inspect_video_device(self.config.video.device)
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
            "active_asset": self.fade.active_asset.name if self.fade.active_asset else None,
            "frames_written": self.frames_written,
            "triggers_handled": self.triggers_handled,
            "socket_path": self.config.daemon.socket_path,
            "config_path": str(self.config.config_path) if self.config.config_path else None,
            "assets_dir": str(self.config.daemon.assets_dir),
            "assets_loaded": len(self.cache.assets),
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
        if sample.finished_asset is not None and sample.finished_asset.audio_cut_on_fade:
            self.audio.stop()
        live_bg = self.video_input.latest_frame() if self.video_input is not None else None
        if sample.state != FadeState.IDLE and sample.asset is not None:
            cf = sample.asset.frame_at(sample.elapsed_s)
            frame = self.compositor.compose(
                cf.full_frame,
                cf.delta_i16,
                sample.alpha,
                live_bg=live_bg,
                fg_frame=cf.fg_frame,
                alpha_mask_256=cf.alpha_mask,
            )
        else:
            frame = memoryview(live_bg) if live_bg is not None else memoryview(self.compositor.idle_frame)
        self._write_frame(frame)

    def _write_idle_frame(self) -> None:
        live_bg = self.video_input.latest_frame() if self.video_input is not None else None
        frame = memoryview(live_bg) if live_bg is not None else memoryview(self.compositor.idle_frame)
        self._write_frame(frame)

    def _write_frame(self, frame: memoryview) -> None:
        self.sink.write_frame(frame)
        self.frames_written += 1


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
