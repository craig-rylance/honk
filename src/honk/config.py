"""Configuration schema, defaults, TOML loading, and validation for honk."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from honk.protocol import default_socket_path

VALID_PIXEL_FORMATS = ("YUYV", "RGB24")
VALID_FIT_MODES = ("contain", "cover", "stretch")
VALID_INPUT_MODES = ("on-demand", "always")
VALID_FADE_CURVES = ("linear", "ease-out", "ease-in-out")
ASSET_NAME_RE = re.compile(r"[A-Za-z0-9._-]+")
HEX_COLOR_RE = re.compile(r"^#?([0-9A-Fa-f]{6})$")


class ConfigError(ValueError):
    """Raised when config.toml is malformed or contains invalid values."""


def default_config_path() -> Path:
    """Resolve the default config.toml path."""
    override = os.environ.get("HONK_CONFIG")
    if override:
        return Path(os.path.expanduser(override))
    xdg_config = os.environ.get("XDG_CONFIG_HOME")
    base = Path(os.path.expanduser(xdg_config)) if xdg_config else Path.home() / ".config"
    return base / "honk" / "config.toml"


def default_assets_dir() -> Path:
    """Resolve the default assets directory."""
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(os.path.expanduser(xdg_data)) if xdg_data else Path.home() / ".local" / "share"
    return base / "honk" / "assets"


def validate_asset_name(name: str) -> str:
    """Validate an asset identifier."""
    if not name or name in (".", "..") or not ASSET_NAME_RE.fullmatch(name):
        raise ConfigError(
            f"Invalid asset name {name!r}: must match {ASSET_NAME_RE.pattern} and not be '.' or '..'"
        )
    return name


def parse_hex_color(value: str) -> tuple[int, int, int]:
    """Parse '#RRGGBB' (or 'RRGGBB') into an (R, G, B) tuple."""
    if not isinstance(value, str):
        raise ConfigError(f"idle_color must be a hex string, got {type(value).__name__}")
    match = HEX_COLOR_RE.match(value.strip())
    if not match:
        raise ConfigError(f"Invalid hex color {value!r}: expected '#RRGGBB'")
    hex_str = match.group(1)
    return int(hex_str[0:2], 16), int(hex_str[2:4], 16), int(hex_str[4:6], 16)


@dataclass(frozen=True)
class VideoConfig:
    device: str = "/dev/video10"
    input_device: str | None = None
    input_mode: str = "on-demand"
    input_format: str = "auto"
    input_fit_mode: str = "cover"
    width: int = 1280
    height: int = 720
    fps: int = 30
    pixel_format: str = "YUYV"
    idle_color: str = "#000000"
    idle_image: str | None = None
    fit_mode: str = "contain"

    @property
    def idle_rgb(self) -> tuple[int, int, int]:
        return parse_hex_color(self.idle_color)


@dataclass(frozen=True)
class AudioConfig:
    target: str = "honk_audio_sink"
    source: str = "honk_virtual_mic"
    input_source: str | None = None
    monitor: bool = True
    monitor_target: str | None = None
    monitor_volume: float | None = None
    player: str = "pw-play"
    loopback_bin: str = "pw-loopback"
    latency_ms: int = 20
    default_volume: float = 1.0
    preempt: bool = True
    allow_ffmpeg_fallback: bool = True


@dataclass(frozen=True)
class FadeConfig:
    hold_duration_ms: int | str = 0
    duration_ms: int = 1000
    curve: str = "linear"
    audio_cut_on_fade: bool = False


@dataclass(frozen=True)
class DaemonConfig:
    socket_path: str = field(default_factory=default_socket_path)
    assets_dir: Path = field(default_factory=default_assets_dir)
    log_level: str = "INFO"
    asset_cache_mb: int = 512


@dataclass(frozen=True)
class AssetSpec:
    name: str
    image: str | None = None
    audio: str | None = None
    hold_duration_ms: int | str | None = None
    fade_duration_ms: int | None = None
    fade_curve: str | None = None
    volume: float | None = None
    audio_cut_on_fade: bool | None = None
    fit_mode: str | None = None


@dataclass(frozen=True)
class HonkConfig:
    video: VideoConfig = field(default_factory=VideoConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    fade: FadeConfig = field(default_factory=FadeConfig)
    daemon: DaemonConfig = field(default_factory=DaemonConfig)
    assets: dict[str, AssetSpec] = field(default_factory=dict)
    config_path: Path | None = None


def _expand_path(raw: str, base_dir: Path | None = None) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(raw)))
    if not expanded.is_absolute() and base_dir is not None:
        return (base_dir / expanded).resolve()
    return expanded


def _expect_int(value: Any, name: str, minimum: int | None = None, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{name} must be <= {maximum}, got {value}")
    return value


def _expect_float(
    value: Any, name: str, minimum: float | None = None, maximum: float | None = None
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a number, got {value!r}")
    result = float(value)
    if minimum is not None and result < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {result}")
    if maximum is not None and result > maximum:
        raise ConfigError(f"{name} must be <= {maximum}, got {result}")
    return result


def _expect_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{name} must be a boolean, got {value!r}")
    return value


def _expect_str(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{name} must be a string, got {value!r}")
    return value


def _expect_choice(value: Any, name: str, choices: tuple[str, ...], upper: bool = False) -> str:
    text = _expect_str(value, name).strip()
    normalized = text.upper() if upper else text.lower()
    if normalized not in choices:
        raise ConfigError(f"{name} must be one of {', '.join(choices)}; got {value!r}")
    return normalized


def _expect_hold_duration(value: Any, name: str) -> int | str:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "auto":
            return "auto"
        raise ConfigError(f"{name} must be an integer (0..60000) or 'auto', got {value!r}")
    return _expect_int(value, name, minimum=0, maximum=60000)


def parse_config_dict(data: dict[str, Any], config_path: Path | None = None) -> HonkConfig:
    """Validate and build a HonkConfig from a parsed TOML dictionary."""
    if not isinstance(data, dict):
        raise ConfigError("Top-level configuration must be a TOML table")

    config_dir = config_path.parent if config_path is not None else None

    # [daemon]
    raw_daemon = data.get("daemon", {})
    if not isinstance(raw_daemon, dict):
        raise ConfigError("[daemon] must be a table")
    raw_socket = raw_daemon.get("socket_path", "")
    socket_path = (
        os.path.expandvars(os.path.expanduser(_expect_str(raw_socket, "daemon.socket_path")))
        if raw_socket
        else default_socket_path()
    )
    raw_assets_dir = raw_daemon.get("assets_dir")
    assets_dir = (
        _expand_path(_expect_str(raw_assets_dir, "daemon.assets_dir"), config_dir)
        if raw_assets_dir
        else default_assets_dir()
    )
    log_level = _expect_str(raw_daemon.get("log_level", "INFO"), "daemon.log_level").upper()
    if log_level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        raise ConfigError(f"daemon.log_level invalid: {log_level!r}")
    daemon_cfg = DaemonConfig(
        socket_path=socket_path,
        assets_dir=assets_dir,
        log_level=log_level,
        asset_cache_mb=_expect_int(
            raw_daemon.get("asset_cache_mb", 512),
            "daemon.asset_cache_mb",
            minimum=16,
            maximum=65536,
        ),
    )

    # [video]
    raw_video = data.get("video", {})
    if not isinstance(raw_video, dict):
        raise ConfigError("[video] must be a table")
    device = os.path.expandvars(
        os.path.expanduser(_expect_str(raw_video.get("device", "/dev/video10"), "video.device"))
    )
    raw_input_device = raw_video.get("input_device")
    input_device: str | None = None
    if raw_input_device is not None:
        expanded_in = os.path.expandvars(
            os.path.expanduser(_expect_str(raw_input_device, "video.input_device").strip())
        )
        if expanded_in and expanded_in.lower() != "none":
            input_device = expanded_in
    if input_device is not None and not input_device.startswith(("lavfi:", "file:")):
        try:
            in_resolved = str(Path(input_device).resolve())
            out_resolved = str(Path(device).resolve())
        except OSError:
            in_resolved, out_resolved = input_device, device
        if in_resolved == out_resolved:
            raise ConfigError(
                f"video.input_device ({input_device}) cannot be the same device as video.device ({device})"
            )
    input_mode = _expect_choice(
        raw_video.get("input_mode", "on-demand"), "video.input_mode", VALID_INPUT_MODES
    )
    input_format = (
        _expect_str(raw_video.get("input_format", "auto"), "video.input_format").strip().lower()
        or "auto"
    )
    input_fit_mode = _expect_choice(
        raw_video.get("input_fit_mode", "cover"), "video.input_fit_mode", VALID_FIT_MODES
    )
    width = _expect_int(raw_video.get("width", 1280), "video.width", minimum=2, maximum=7680)
    height = _expect_int(raw_video.get("height", 720), "video.height", minimum=2, maximum=4320)
    fps = _expect_int(raw_video.get("fps", 30), "video.fps", minimum=1, maximum=120)
    pixel_format = _expect_choice(
        raw_video.get("pixel_format", "YUYV"), "video.pixel_format", VALID_PIXEL_FORMATS, upper=True
    )
    if pixel_format == "YUYV" and width % 2 != 0:
        raise ConfigError(f"video.width must be even when pixel_format='YUYV' (got {width})")
    idle_color = _expect_str(raw_video.get("idle_color", "#000000"), "video.idle_color")
    parse_hex_color(idle_color)
    raw_idle_image = raw_video.get("idle_image")
    idle_image: str | None = None
    if raw_idle_image is not None and raw_idle_image != "":
        idle_image = str(_expand_path(_expect_str(raw_idle_image, "video.idle_image"), assets_dir))
    fit_mode = _expect_choice(
        raw_video.get("fit_mode", "contain"), "video.fit_mode", VALID_FIT_MODES
    )
    video_cfg = VideoConfig(
        device=device,
        input_device=input_device,
        input_mode=input_mode,
        input_format=input_format,
        input_fit_mode=input_fit_mode,
        width=width,
        height=height,
        fps=fps,
        pixel_format=pixel_format,
        idle_color=idle_color,
        idle_image=idle_image,
        fit_mode=fit_mode,
    )

    # [audio]
    raw_audio = data.get("audio", {})
    if not isinstance(raw_audio, dict):
        raise ConfigError("[audio] must be a table")
    audio_target = _expect_str(raw_audio.get("target", "honk_audio_sink"), "audio.target").strip()
    audio_source = _expect_str(raw_audio.get("source", "honk_virtual_mic"), "audio.source").strip()
    raw_input_source = raw_audio.get("input_source")
    input_source: str | None = None
    if raw_input_source is not None:
        cleaned_src = _expect_str(raw_input_source, "audio.input_source").strip()
        if cleaned_src and cleaned_src.lower() != "none":
            input_source = cleaned_src
    if input_source is not None and input_source in (audio_source, f"{audio_target}.monitor"):
        raise ConfigError(
            f"audio.input_source ({input_source!r}) cannot point to Honk's own virtual mic or sink monitor"
        )
    monitor = _expect_bool(raw_audio.get("monitor", True), "audio.monitor")
    raw_monitor_target = raw_audio.get("monitor_target")
    monitor_target: str | None = None
    if raw_monitor_target is not None:
        cleaned_mon = _expect_str(raw_monitor_target, "audio.monitor_target").strip()
        if cleaned_mon and cleaned_mon.lower() not in ("default", "auto", "none"):
            monitor_target = cleaned_mon
    if monitor_target is not None and monitor_target == audio_target:
        raise ConfigError(
            f"audio.monitor_target ({monitor_target!r}) cannot be the same as audio.target ({audio_target!r})"
        )
    raw_monitor_volume = raw_audio.get("monitor_volume")
    monitor_volume: float | None = None
    if raw_monitor_volume is not None:
        monitor_volume = _expect_float(
            raw_monitor_volume, "audio.monitor_volume", minimum=0.0, maximum=2.0
        )
    audio_cfg = AudioConfig(
        target=audio_target,
        source=audio_source,
        input_source=input_source,
        monitor=monitor,
        monitor_target=monitor_target,
        monitor_volume=monitor_volume,
        player=_expect_str(raw_audio.get("player", "pw-play"), "audio.player").strip(),
        loopback_bin=_expect_str(
            raw_audio.get("loopback_bin", "pw-loopback"), "audio.loopback_bin"
        ).strip(),
        latency_ms=_expect_int(raw_audio.get("latency_ms", 20), "audio.latency_ms", minimum=1, maximum=1000),
        default_volume=_expect_float(
            raw_audio.get("default_volume", 1.0), "audio.default_volume", minimum=0.0, maximum=2.0
        ),
        preempt=_expect_bool(raw_audio.get("preempt", True), "audio.preempt"),
        allow_ffmpeg_fallback=_expect_bool(
            raw_audio.get("allow_ffmpeg_fallback", True), "audio.allow_ffmpeg_fallback"
        ),
    )
    if not audio_cfg.target:
        raise ConfigError("audio.target cannot be empty")
    if not audio_cfg.player:
        raise ConfigError("audio.player cannot be empty")
    if not audio_cfg.loopback_bin:
        raise ConfigError("audio.loopback_bin cannot be empty")

    # [fade]
    raw_fade = data.get("fade", {})
    if not isinstance(raw_fade, dict):
        raise ConfigError("[fade] must be a table")
    fade_cfg = FadeConfig(
        hold_duration_ms=_expect_hold_duration(
            raw_fade.get("hold_duration_ms", 0), "fade.hold_duration_ms"
        ),
        duration_ms=_expect_int(
            raw_fade.get("duration_ms", 1000), "fade.duration_ms", minimum=0, maximum=60000
        ),
        curve=_expect_choice(raw_fade.get("curve", "linear"), "fade.curve", VALID_FADE_CURVES),
        audio_cut_on_fade=_expect_bool(
            raw_fade.get("audio_cut_on_fade", False), "fade.audio_cut_on_fade"
        ),
    )

    # [assets.<name>]
    raw_assets = data.get("assets", {})
    if not isinstance(raw_assets, dict):
        raise ConfigError("[assets] must be a table")
    assets: dict[str, AssetSpec] = {}
    for asset_name, entry in raw_assets.items():
        validate_asset_name(asset_name)
        if not isinstance(entry, dict):
            raise ConfigError(f"[assets.{asset_name}] must be a table")
        img = entry.get("image")
        aud = entry.get("audio")
        hold_ms = entry.get("hold_duration_ms")
        fade_ms = entry.get("fade_duration_ms")
        fade_curve = entry.get("fade_curve")
        volume = entry.get("volume")
        cut = entry.get("audio_cut_on_fade")
        a_fit = entry.get("fit_mode")

        assets[asset_name] = AssetSpec(
            name=asset_name,
            image=_expect_str(img, f"assets.{asset_name}.image") if img is not None else None,
            audio=_expect_str(aud, f"assets.{asset_name}.audio") if aud is not None else None,
            hold_duration_ms=(
                _expect_hold_duration(hold_ms, f"assets.{asset_name}.hold_duration_ms")
                if hold_ms is not None
                else None
            ),
            fade_duration_ms=(
                _expect_int(fade_ms, f"assets.{asset_name}.fade_duration_ms", minimum=0, maximum=60000)
                if fade_ms is not None
                else None
            ),
            fade_curve=(
                _expect_choice(fade_curve, f"assets.{asset_name}.fade_curve", VALID_FADE_CURVES)
                if fade_curve is not None
                else None
            ),
            volume=(
                _expect_float(volume, f"assets.{asset_name}.volume", minimum=0.0, maximum=2.0)
                if volume is not None
                else None
            ),
            audio_cut_on_fade=(
                _expect_bool(cut, f"assets.{asset_name}.audio_cut_on_fade")
                if cut is not None
                else None
            ),
            fit_mode=(
                _expect_choice(a_fit, f"assets.{asset_name}.fit_mode", VALID_FIT_MODES)
                if a_fit is not None
                else None
            ),
        )

    return HonkConfig(
        video=video_cfg,
        audio=audio_cfg,
        fade=fade_cfg,
        daemon=daemon_cfg,
        assets=assets,
        config_path=config_path,
    )


def load_config(path: str | Path | None = None, *, require_exists: bool = False) -> HonkConfig:
    """Load HonkConfig from TOML, falling back to defaults if the default file does not exist."""
    resolved = Path(os.path.expanduser(str(path))) if path is not None else default_config_path()
    if not resolved.exists():
        if require_exists:
            raise ConfigError(f"Configuration file not found: {resolved}")
        return parse_config_dict({}, config_path=resolved)
    try:
        with resolved.open("rb") as fh:
            data = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Failed to parse {resolved}: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"Failed to read {resolved}: {exc}") from exc
    return parse_config_dict(data, config_path=resolved)
