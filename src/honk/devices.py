"""Physical camera and microphone discovery and safe TOML config selection."""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import stat
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from honk.v4l2 import query_v4l2_device

_VIDEO_NUM_RE = re.compile(r"(\d+)$")
_SECTION_RE = re.compile(r"^\s*\[([^\]]+)\]\s*(?:#.*)?$")
_UNSET = object()


@dataclass(frozen=True)
class VideoInputDevice:
    device: str
    card: str
    driver: str
    bus_info: str
    by_id: str | None = None
    formats: tuple[str, ...] = ()
    is_virtual: bool = False

    @property
    def preferred_path(self) -> str:
        """Return the reboot-stable /dev/v4l/by-id path when available."""
        return self.by_id or self.device

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "by_id": self.by_id,
            "preferred_path": self.preferred_path,
            "card": self.card,
            "driver": self.driver,
            "bus_info": self.bus_info,
            "formats": list(self.formats),
            "is_virtual": self.is_virtual,
        }


@dataclass(frozen=True)
class AudioInputDevice:
    name: str
    description: str
    sample_spec: str
    state: str
    is_default: bool = False
    is_monitor: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "sample_spec": self.sample_spec,
            "state": self.state,
            "is_default": self.is_default,
            "is_monitor": self.is_monitor,
        }


def _video_sort_key(path: str) -> tuple[int, str]:
    match = _VIDEO_NUM_RE.search(path)
    return (int(match.group(1)) if match else 999999, path)


def _index_v4l_by_id(by_id_dir: str = "/dev/v4l/by-id") -> dict[str, str]:
    mapping: dict[str, str] = {}
    base = Path(by_id_dir)
    if not base.is_dir():
        return mapping
    for entry in sorted(base.iterdir()):
        try:
            target = str(entry.resolve())
        except OSError:
            continue
        mapping.setdefault(target, str(entry))
    return mapping


def _safe_resolve(path_str: str | None) -> str | None:
    if not path_str:
        return None
    try:
        return str(Path(os.path.expandvars(os.path.expanduser(path_str))).resolve())
    except OSError:
        return path_str


def list_video_input_devices(
    *,
    exclude_device: str | None = "/dev/video10",
    include_virtual: bool = False,
    dev_glob: str = "/dev/video*",
    by_id_dir: str = "/dev/v4l/by-id",
) -> list[VideoInputDevice]:
    """Discover V4L2 capture cameras suitable as physical inputs for Honk Virtual Camera."""
    excluded_resolved = _safe_resolve(exclude_device)
    by_id_map = _index_v4l_by_id(by_id_dir)

    devices: list[VideoInputDevice] = []
    for dev in sorted(glob.glob(dev_glob), key=_video_sort_key):
        resolved = _safe_resolve(dev)
        if excluded_resolved and resolved == excluded_resolved:
            continue
        info = query_v4l2_device(dev)
        if info is None or not info["supports_capture"]:
            continue
        is_virtual = info["driver"].lower() == "v4l2 loopback"
        if is_virtual and not include_virtual:
            continue
        devices.append(
            VideoInputDevice(
                device=dev,
                card=info["card"] or Path(dev).name,
                driver=info["driver"],
                bus_info=info["bus_info"],
                by_id=by_id_map.get(resolved or dev),
                formats=tuple(info["formats"]),
                is_virtual=is_virtual,
            )
        )
    return devices


def _parse_pactl_sample_spec(entry: dict[str, Any]) -> str:
    spec = entry.get("sample_specification")
    if isinstance(spec, str) and spec:
        return spec
    if isinstance(spec, dict):
        fmt = spec.get("format", "")
        ch = spec.get("channels", "")
        rate = spec.get("rate", "")
        return f"{fmt} {ch}ch {rate}Hz".strip()
    return ""


def _list_audio_via_pactl_short(
    pactl: str,
    default_source: str,
    excluded: set[str],
    include_monitors: bool,
) -> list[AudioInputDevice]:
    proc = subprocess.run(
        [pactl, "list", "sources", "short"],
        capture_output=True,
        text=True,
        timeout=2.0,
        check=False,
    )
    if proc.returncode != 0:
        return []
    devices: list[AudioInputDevice] = []
    for line in proc.stdout.splitlines():
        cols = line.split("\t")
        if len(cols) < 2:
            continue
        name = cols[1].strip()
        if not name or name in excluded:
            continue
        is_monitor = name.endswith(".monitor")
        if is_monitor and not include_monitors:
            continue
        spec = cols[3].strip() if len(cols) > 3 else ""
        state = cols[4].strip() if len(cols) > 4 else ""
        devices.append(
            AudioInputDevice(
                name=name,
                description=name,
                sample_spec=spec,
                state=state,
                is_default=(name == default_source),
                is_monitor=is_monitor,
            )
        )
    return devices


def list_audio_input_devices(
    *,
    exclude_sources: set[str] | None = None,
    include_monitors: bool = False,
) -> list[AudioInputDevice]:
    """Discover PipeWire/PulseAudio microphone sources suitable as Honk Virtual Mic inputs."""
    pactl = shutil.which("pactl")
    if pactl is None:
        return []

    excluded = set(exclude_sources or ())
    excluded.add("honk_virtual_mic")
    excluded.add("honk_audio_sink.monitor")

    default_source = ""
    try:
        def_proc = subprocess.run(
            [pactl, "get-default-source"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if def_proc.returncode == 0:
            default_source = def_proc.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass

    try:
        proc = subprocess.run(
            [pactl, "--format=json", "list", "sources"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []

    if proc.returncode != 0:
        return _list_audio_via_pactl_short(pactl, default_source, excluded, include_monitors)

    try:
        raw_sources = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return _list_audio_via_pactl_short(pactl, default_source, excluded, include_monitors)

    if not isinstance(raw_sources, list):
        return []

    devices: list[AudioInputDevice] = []
    for entry in raw_sources:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "")).strip()
        if not name or name in excluded:
            continue
        monitor_of = entry.get("monitor_source") or entry.get("monitor_of_sink") or ""
        props = entry.get("properties") if isinstance(entry.get("properties"), dict) else {}
        media_class = str(props.get("media.class", ""))
        is_monitor = bool(monitor_of) or name.endswith(".monitor") or media_class == "Audio/Sink"
        if is_monitor and not include_monitors:
            continue
        description = str(entry.get("description") or props.get("node.description") or name).strip()
        devices.append(
            AudioInputDevice(
                name=name,
                description=description,
                sample_spec=_parse_pactl_sample_spec(entry),
                state=str(entry.get("state", "")).strip(),
                is_default=(name == default_source),
                is_monitor=is_monitor,
            )
        )

    # Put default physical mic first, then preserve stable ordering by description.
    devices.sort(key=lambda d: (not d.is_default, d.description.lower(), d.name))
    return devices


def _toml_quote(value: str) -> str:
    return json.dumps(value)


def _upsert_toml_key(lines: list[str], section: str, key: str, value: str) -> list[str]:
    """Update or insert `key = "value"` inside `[section]`, preserving comments and formatting."""
    new_line = f"{key} = {_toml_quote(value)}\n"
    active_key_re = re.compile(rf"^\s*{re.escape(key)}\s*=")
    commented_key_re = re.compile(rf"^\s*#\s*{re.escape(key)}\s*=")

    sec_start: int | None = None
    sec_end: int = len(lines)

    for idx, line in enumerate(lines):
        m = _SECTION_RE.match(line)
        if m:
            sec_name = m.group(1).strip()
            if sec_start is None:
                if sec_name == section:
                    sec_start = idx
            else:
                sec_end = idx
                break

    if sec_start is None:
        out = list(lines)
        if out and not out[-1].endswith("\n"):
            out[-1] = out[-1] + "\n"
        if out and out[-1].strip() != "":
            out.append("\n")
        out.append(f"[{section}]\n")
        out.append(new_line)
        return out

    # Replace active key if present inside [section].
    for idx in range(sec_start + 1, sec_end):
        if active_key_re.match(lines[idx]):
            out = list(lines)
            out[idx] = new_line
            return out

    # Otherwise replace a commented placeholder (e.g. `# input_device = ...`) in place.
    for idx in range(sec_start + 1, sec_end):
        if commented_key_re.match(lines[idx]):
            out = list(lines)
            out[idx] = new_line
            return out

    # Otherwise insert just before trailing blank lines at the end of [section].
    insert_at = sec_end
    while insert_at > sec_start + 1 and lines[insert_at - 1].strip() == "":
        insert_at -= 1
    out = list(lines)
    if insert_at > 0 and not out[insert_at - 1].endswith("\n"):
        out[insert_at - 1] = out[insert_at - 1] + "\n"
    out.insert(insert_at, new_line)
    return out


def save_input_selections(
    config_path: Path,
    *,
    camera: str | None | object = _UNSET,
    mic: str | None | object = _UNSET,
) -> Path:
    """Persist selected physical camera and/or microphone into config.toml atomically.

    A symlinked config is updated at its target, and existing file permissions are kept.

    Pass `None` to clear a selection (disable passthrough), or omit to leave unchanged.
    """
    from honk.config import ConfigError, parse_config_dict
    import tomllib

    if config_path.exists():
        raw_text = config_path.read_text(encoding="utf-8")
        lines = raw_text.splitlines(keepends=True)
    else:
        lines = ["# Honk configuration file\n"]

    if camera is not _UNSET:
        cam_val = "" if camera is None else str(camera).strip()
        lines = _upsert_toml_key(lines, "video", "input_device", cam_val)

    if mic is not _UNSET:
        mic_val = "" if mic is None else str(mic).strip()
        lines = _upsert_toml_key(lines, "audio", "input_source", mic_val)

    updated_text = "".join(lines)

    # Validate before touching disk so config.toml is never left invalid.
    try:
        parsed = tomllib.loads(updated_text)
        parse_config_dict(parsed, config_path=config_path)
    except (tomllib.TOMLDecodeError, ConfigError) as exc:
        raise ConfigError(f"Refusing to write invalid config to {config_path}: {exc}") from exc

    target = config_path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else None
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        fd = os.open(
            tmp_path,
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
            0o666 if mode is None else 0o600,
        )
        with open(fd, "w", encoding="utf-8") as fh:
            if mode is not None:
                os.fchmod(fd, mode)
            fh.write(updated_text)
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return config_path


def matches_video_device(configured: str | None, dev: VideoInputDevice) -> bool:
    """Return True if `configured` refers to the same physical camera node as `dev`."""
    if not configured:
        return False
    if configured in (dev.device, dev.by_id):
        return True
    cfg_res = _safe_resolve(configured)
    dev_res = _safe_resolve(dev.device)
    return bool(cfg_res and dev_res and cfg_res == dev_res)
