"""PipeWire one-shot audio playback engine with preemption and zero speaker bleed."""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from honk.config import AudioConfig

logger = logging.getLogger(__name__)

# Formats natively supported by pw-play via libsndfile1 on Ubuntu 24.04.
NATIVE_PW_PLAY_EXTENSIONS = frozenset(
    {".wav", ".flac", ".ogg", ".oga", ".mp3", ".opus", ".aif", ".aiff", ".au", ".caf"}
)


@dataclass
class _ActivePlayback:
    procs: list[subprocess.Popen[bytes]]
    pgids: list[int]
    audio_path: Path

    def is_running(self) -> bool:
        return any(p.poll() is None for p in self.procs)

    def terminate(self, timeout: float = 0.15) -> None:
        for pgid in self.pgids:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except PermissionError:
                pass
        for p in self.procs:
            if p.poll() is None:
                try:
                    p.terminate()
                except OSError:
                    pass

        for p in self.procs:
            if p.poll() is None:
                try:
                    p.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    pass

        if self.is_running():
            for pgid in self.pgids:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    pass
            for p in self.procs:
                if p.poll() is None:
                    try:
                        p.kill()
                    except OSError:
                        pass
                    try:
                        p.wait(timeout=0.1)
                    except subprocess.TimeoutExpired:
                        pass


class AudioEngine:
    """Dispatches triggered clips to Honk's virtual mic sink and (optionally) default speakers."""

    def __init__(self, config: AudioConfig) -> None:
        self.config = config
        self._active: list[_ActivePlayback] = []

    def update_config(self, config: AudioConfig) -> None:
        self.config = config

    def _build_pw_play_args(
        self,
        volume: float,
        *,
        target: str | None,
        strict_target: bool = True,
        raw: bool = False,
    ) -> list[str]:
        args = [
            self.config.player,
            f"--latency={self.config.latency_ms}ms",
            f"--volume={volume:.4f}",
        ]
        if target:
            args.append(f"--target={target}")
            if strict_target:
                # node.dont-reconnect = true prevents WirePlumber from silently falling back
                # to default desktop speakers if the explicit target node is unavailable.
                args.extend(["-P", "{ node.dont-reconnect = true }"])
        if raw:
            args.extend(["--rate=48000", "--channels=2", "--format=s16", "-"])
        return args

    def _playback_routes(self, volume: float) -> list[tuple[str | None, bool, float]]:
        routes: list[tuple[str | None, bool, float]] = [
            (self.config.target, True, volume),
        ]
        if self.config.monitor:
            mon_vol = volume if self.config.monitor_volume is None else self.config.monitor_volume
            mon_target = self.config.monitor_target
            routes.append((mon_target, bool(mon_target), mon_vol))
        return routes

    def play(self, audio_path: Path, volume: float | None = None) -> bool:
        """Start playing `audio_path` to the virtual mic sink (and default output if monitor=True)."""
        self.poll()
        if self.config.preempt:
            self.stop()

        vol = self.config.default_volume if volume is None else volume
        player_bin = shutil.which(self.config.player)
        if player_bin is None:
            logger.error("Audio player %r not found in PATH", self.config.player)
            return False

        suffix = audio_path.suffix.lower()
        use_native = suffix in NATIVE_PW_PLAY_EXTENSIONS
        ffmpeg_bin: str | None = None

        if not use_native and self.config.allow_ffmpeg_fallback:
            ffmpeg_bin = shutil.which("ffmpeg")
            if ffmpeg_bin is None:
                logger.warning(
                    "ffmpeg not available for %s; attempting direct %s playback",
                    audio_path.name,
                    self.config.player,
                )

        procs: list[subprocess.Popen[bytes]] = []
        pgids: list[int] = []
        for target, strict, route_vol in self._playback_routes(vol):
            if ffmpeg_bin is not None:
                spawned = self._spawn_single_ffmpeg_pipeline(
                    ffmpeg_bin, audio_path, route_vol, target=target, strict_target=strict
                )
            else:
                spawned = self._spawn_single_native(
                    audio_path, route_vol, target=target, strict_target=strict
                )
            if spawned is not None:
                s_procs, s_pgid = spawned
                procs.extend(s_procs)
                pgids.append(s_pgid)

        if not procs:
            return False

        self._active.append(_ActivePlayback(procs=procs, pgids=pgids, audio_path=audio_path))
        return True

    def _spawn_single_native(
        self,
        audio_path: Path,
        volume: float,
        *,
        target: str | None,
        strict_target: bool,
    ) -> tuple[list[subprocess.Popen[bytes]], int] | None:
        cmd = self._build_pw_play_args(
            volume, target=target, strict_target=strict_target, raw=False
        ) + [str(audio_path)]
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as exc:
            logger.error(
                "Failed to spawn %s (target=%s) for %s: %s",
                self.config.player,
                target or "default",
                audio_path,
                exc,
            )
            return None
        return [proc], proc.pid

    def _spawn_single_ffmpeg_pipeline(
        self,
        ffmpeg_bin: str,
        audio_path: Path,
        volume: float,
        *,
        target: str | None,
        strict_target: bool,
    ) -> tuple[list[subprocess.Popen[bytes]], int] | None:
        # ffmpeg detects playlists by content, and those can name other files or URLs. Allowing
        # only an already open descriptor (which, unlike a pipe, can seek) keeps it to this file.
        ffmpeg_cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "fd",
            "-i",
            "fd:",
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            "pipe:1",
        ]
        play_cmd = self._build_pw_play_args(
            volume, target=target, strict_target=strict_target, raw=True
        )
        try:
            with audio_path.open("rb") as audio_file:
                ff_proc = subprocess.Popen(
                    ffmpeg_cmd,
                    stdin=audio_file,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    # A new group rather than a new session: the player can only join a process
                    # group that belongs to its own session.
                    process_group=0,
                )
            pgid = ff_proc.pid
            assert ff_proc.stdout is not None
            with ff_proc.stdout:
                try:
                    play_proc = subprocess.Popen(
                        play_cmd,
                        stdin=ff_proc.stdout,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        process_group=pgid,
                    )
                except OSError:
                    ff_proc.kill()
                    ff_proc.wait()
                    raise
        except OSError as exc:
            logger.error(
                "Failed to start ffmpeg->%s (target=%s): %s",
                self.config.player,
                target or "default",
                exc,
            )
            return None
        return [ff_proc, play_proc], pgid

    def stop(self) -> None:
        """Immediately terminate all active audio playback processes."""
        if not self._active:
            return
        remaining = list(self._active)
        self._active.clear()
        for playback in remaining:
            playback.terminate()

    def poll(self) -> None:
        """Reap any finished audio playback subprocesses."""
        if not self._active:
            return
        still_running: list[_ActivePlayback] = []
        for playback in self._active:
            if playback.is_running():
                still_running.append(playback)
        self._active = still_running

    @property
    def active_count(self) -> int:
        self.poll()
        return len(self._active)


class AudioPassthrough:
    """Supervises a pw-loopback bridge routing a chosen physical mic into Honk's audio sink."""

    def __init__(self, config: AudioConfig, *, retry_interval_s: float = 2.0) -> None:
        self.config = config
        self._retry_interval_s = retry_interval_s
        self._proc: subprocess.Popen[bytes] | None = None
        self._next_retry_at: float = 0.0
        self._last_error: str | None = None

    def _build_cmd(self, loopback_bin: str) -> list[str]:
        assert self.config.input_source is not None
        return [
            loopback_bin,
            "--name=honk-mic-passthrough",
            f"--latency={self.config.latency_ms}",
            "--channels=2",
            f"--capture={self.config.input_source}",
            '--capture-props=node.description="Honk Mic Input" node.dont-reconnect=true',
            f"--playback={self.config.target}",
            '--playback-props=node.description="Honk Mic Output" node.dont-reconnect=true',
        ]

    def start(self) -> bool:
        """Start the pw-loopback bridge if audio.input_source is configured."""
        if not self.config.input_source:
            self.stop()
            return False
        if self._proc is not None and self._proc.poll() is None:
            return True

        loopback_bin = shutil.which(self.config.loopback_bin)
        if loopback_bin is None:
            self._last_error = f"{self.config.loopback_bin!r} not found in PATH"
            logger.error("Physical mic passthrough disabled: %s", self._last_error)
            self._next_retry_at = time.monotonic() + self._retry_interval_s
            return False

        cmd = self._build_cmd(loopback_bin)
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as exc:
            self._last_error = str(exc)
            self._next_retry_at = time.monotonic() + self._retry_interval_s
            logger.error("Failed to start mic passthrough (%s): %s", self.config.input_source, exc)
            return False

        self._last_error = None
        logger.info(
            "Started physical mic passthrough: %s -> %s",
            self.config.input_source,
            self.config.target,
        )
        return True

    def poll(self) -> None:
        """Reap exited loopback process and reconnect automatically after backoff."""
        if not self.config.input_source:
            return
        if self._proc is not None:
            rc = self._proc.poll()
            if rc is None:
                return
            logger.warning(
                "Physical mic passthrough (%s -> %s) exited with code %s; retrying in %.1fs",
                self.config.input_source,
                self.config.target,
                rc,
                self._retry_interval_s,
            )
            self._proc = None
            self._last_error = f"pw-loopback exited (code {rc})"
            self._next_retry_at = time.monotonic() + self._retry_interval_s
            return

        if time.monotonic() >= self._next_retry_at:
            self.start()

    def reconfigure(self, new_config: AudioConfig) -> None:
        """Hot-switch physical mic passthrough if routing settings changed."""
        changed = (
            new_config.input_source != self.config.input_source
            or new_config.target != self.config.target
            or new_config.latency_ms != self.config.latency_ms
            or new_config.loopback_bin != self.config.loopback_bin
        )
        self.config = new_config
        if not changed:
            return
        self.stop()
        if new_config.input_source:
            self._next_retry_at = 0.0
            self.start()

    def stop(self) -> None:
        """Terminate the pw-loopback bridge if running."""
        proc = self._proc
        self._proc = None
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()
        try:
            proc.wait(timeout=0.3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            try:
                proc.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                pass

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def status(self) -> dict[str, Any]:
        return {
            "input_source": self.config.input_source,
            "active": self.is_running,
            "error": self._last_error if not self.is_running else None,
        }


def check_pipewire_status(config: AudioConfig) -> dict[str, Any]:
    """Check PipeWire availability and the configured virtual sink/mic nodes."""
    info: dict[str, Any] = {
        "player": config.player,
        "player_found": shutil.which(config.player) is not None,
        "loopback_bin": config.loopback_bin,
        "loopback_found": shutil.which(config.loopback_bin) is not None,
        "target_sink": config.target,
        "target_sink_present": False,
        "source_mic": config.source,
        "source_mic_present": False,
        "monitor": config.monitor,
        "monitor_target": config.monitor_target or "default",
        "input_source": config.input_source,
        "input_source_present": None,
        "pipewire_reachable": False,
        "ok": False,
    }

    pactl = shutil.which("pactl")
    if pactl is None:
        info["error"] = "pactl not found in PATH"
        return info

    # Both calls share one deadline so the reply beats the CLI's default 2 s timeout.
    deadline = time.monotonic() + 1.5

    def _list_short(kind: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [pactl, "list", kind, "short"],
            capture_output=True,
            text=True,
            timeout=max(0.0, deadline - time.monotonic()),
            check=False,
        )

    try:
        sinks = _list_short("sinks")
        sources = _list_short("sources")
    except (OSError, subprocess.TimeoutExpired) as exc:
        info["error"] = str(exc)
        return info

    if sinks.returncode != 0 or sources.returncode != 0:
        err = (sinks.stderr or sources.stderr).strip()
        info["error"] = err or "pactl failed"
        return info

    info["pipewire_reachable"] = True
    sink_names = {
        line.split("\t")[1] for line in sinks.stdout.splitlines() if len(line.split("\t")) >= 2
    }
    source_names = {
        line.split("\t")[1] for line in sources.stdout.splitlines() if len(line.split("\t")) >= 2
    }

    info["target_sink_present"] = config.target in sink_names
    info["source_mic_present"] = config.source in source_names
    input_ok = True
    if config.input_source:
        present = config.input_source in source_names
        info["input_source_present"] = present
        input_ok = present and info["loopback_found"]

    info["ok"] = bool(
        info["player_found"]
        and info["pipewire_reachable"]
        and info["target_sink_present"]
        and info["source_mic_present"]
        and input_ok
    )
    return info
