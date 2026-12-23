"""Fast stdlib-only CLI client for honkd.

Intentionally avoids importing numpy or Pillow so `honk <asset>` completes well under 50 ms.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from honk import __version__
from honk.protocol import default_socket_path, send_request

USAGE = """\
Usage:
  honk [options] <asset_name>          Trigger an asset (image fade + audio)
  honk [options] trigger <asset_name>  Explicitly trigger an asset
  honk [options] list [--json]         List configured and discovered assets
  honk [options] reload [--json]       Reload config.toml and re-cache assets
  honk [options] status [--json]       Show daemon, video, and PipeWire status
  honk [options] devices [--all]       List available physical cameras and microphones
  honk [options] select [select-opts]  Choose physical camera and mic inputs for Honk

Options:
  -s, --socket <path>   Unix socket path (default: $HONK_SOCKET or $XDG_RUNTIME_DIR/honk.sock)
  -c, --config <path>   Path to config.toml (for `devices` and `select`)
  -t, --timeout <sec>   IPC timeout in seconds (default: 2.0)
      --json            Emit machine-readable JSON output
  -V, --version         Show version and exit
  -h, --help            Show this help message and exit

Select options (`honk select`):
      --camera <val>    Camera path (/dev/video0), index from `honk devices`, 'auto', or 'none'
      --mic <val>       PipeWire source name, index from `honk devices`, 'auto', or 'none'
      --no-by-id        Store /dev/videoN instead of /dev/v4l/by-id/... when selecting by index/interactive
      --no-reload       Save config.toml without signalling a running honkd to reload
"""


def _format_list(payload: Any) -> str:
    if not isinstance(payload, dict):
        return str(payload)
    assets = payload.get("assets", [])
    errors = payload.get("errors", {})
    lines: list[str] = []
    if not assets:
        lines.append(f"No assets loaded (assets_dir: {payload.get('assets_dir', '?')})")
    else:
        for item in assets:
            name = item.get("name", "?")
            audio = "audio" if item.get("audio") else "visual-only"
            hold_ms = item.get("hold_duration_ms", 0)
            fade_ms = item.get("fade_duration_ms", 1000)
            src = item.get("source", "?")
            parts = [audio]
            if item.get("animated"):
                parts.append(
                    f"animated {item.get('frame_count', '?')}f/{item.get('animation_duration_ms', 0)}ms"
                )
            if hold_ms:
                parts.append(f"hold={hold_ms}ms")
            parts.append(f"fade={fade_ms}ms")
            parts.append(src)
            lines.append(f"{name}\t({', '.join(parts)})")
    if errors:
        lines.append("")
        lines.append("Asset errors:")
        for name, reason in sorted(errors.items()):
            lines.append(f"  {name}: {reason}")
    return "\n".join(lines)


def _format_status(payload: Any) -> str:
    if not isinstance(payload, dict):
        return str(payload)
    video = payload.get("video", {})
    audio = payload.get("audio", {})
    v_state = "OK" if video.get("ok") else "ERROR"
    a_state = "OK" if audio.get("ok") else "ERROR"
    overall = "HEALTHY" if payload.get("healthy") else "DEGRADED"

    video_line = (
        f"Video:   {v_state} {video.get('device')} "
        f"({video.get('width')}x{video.get('height')}@{video.get('fps')}fps {video.get('pixel_format')})"
        + (f" [{video.get('card')}]" if video.get("card") else "")
    )
    if video.get("input_device"):
        v_in_state = video.get("input_state") or ("live" if video.get("input_live") else "waiting")
        consumers = video.get("consumers")
        if consumers is not None:
            noun = "consumer" if consumers == 1 else "consumers"
            video_line += f" <- input={video.get('input_device')} ({v_in_state}, {consumers} {noun})"
        else:
            video_line += f" <- input={video.get('input_device')} ({v_in_state})"

    mon_label = (
        f"on({audio.get('monitor_target', 'default')})" if audio.get("monitor") else "off"
    )
    audio_line = (
        f"Audio:   {a_state} sink={audio.get('target_sink')}"
        f"({'ok' if audio.get('target_sink_present') else 'MISSING'}) "
        f"mic={audio.get('source_mic')}"
        f"({'ok' if audio.get('source_mic_present') else 'MISSING'}) "
        f"monitor={mon_label} "
        f"player={audio.get('player')}({'ok' if audio.get('player_found') else 'MISSING'})"
    )
    if audio.get("input_source"):
        pt_state = "active" if audio.get("passthrough_active") else "inactive"
        src_state = "ok" if audio.get("input_source_present") else "MISSING"
        audio_line += f" <- input={audio.get('input_source')} ({src_state}, {pt_state})"

    lines = [
        f"Daemon:  RUNNING ({overall}) pid={payload.get('pid')} uptime={payload.get('uptime_s')}s state={payload.get('state')}",
        f"Socket:  {payload.get('socket_path')}",
        f"Assets:  {payload.get('assets_loaded')} loaded (dir: {payload.get('assets_dir')})",
        f"Frames:  {payload.get('frames_written')} written, {payload.get('triggers_handled')} trigger(s)",
        video_line,
        audio_line,
    ]
    if payload.get("restart_required"):
        lines.append("Notice:  Video geometry/device changed in config; restart honkd to apply.")
    errors = payload.get("asset_errors") or {}
    if errors:
        lines.append(f"Errors:  {len(errors)} asset load error(s) (run `honk list` for details)")
    return "\n".join(lines)


def _format_reload(payload: Any) -> str:
    if not isinstance(payload, dict):
        return "Reloaded"
    count = payload.get("loaded", 0)
    errors = payload.get("errors") or {}
    msg = f"Reloaded {count} asset(s)"
    if errors:
        msg += f" with {len(errors)} error(s)"
    if payload.get("restart_required"):
        msg += " (restart honkd to apply video device/resolution/format changes)"
    return msg


def _run_devices(
    config_arg: str | None,
    *,
    include_all: bool,
    as_json: bool,
) -> int:
    from honk.config import ConfigError, default_config_path, load_config
    from honk.devices import (
        list_audio_input_devices,
        list_video_input_devices,
        matches_video_device,
    )

    cfg_path = default_config_path() if config_arg is None else None
    try:
        cfg = load_config(config_arg, require_exists=False)
    except ConfigError as exc:
        print(f"honk: configuration error: {exc}", file=sys.stderr)
        return 1

    cameras = list_video_input_devices(
        exclude_device=cfg.video.device,
        include_virtual=include_all,
    )
    mics = list_audio_input_devices(
        exclude_sources={cfg.audio.source, f"{cfg.audio.target}.monitor"},
        include_monitors=include_all,
    )

    if as_json:
        payload = {
            "config_path": str(cfg.config_path or cfg_path),
            "selected": {
                "camera": cfg.video.input_device,
                "mic": cfg.audio.input_source,
            },
            "cameras": [
                {**c.to_dict(), "selected": matches_video_device(cfg.video.input_device, c)}
                for c in cameras
            ],
            "microphones": [
                {**m.to_dict(), "selected": m.name == cfg.audio.input_source}
                for m in mics
            ],
        }
        print(json.dumps({"ok": True, "data": payload}, indent=2, sort_keys=True))
        return 0

    print("Physical Video Inputs (for Honk Virtual Camera):")
    if not cameras:
        print("  (no physical V4L2 capture cameras detected)")
    else:
        for idx, cam in enumerate(cameras, start=1):
            marker = "*" if matches_video_device(cfg.video.input_device, cam) else " "
            fmts = f" [{', '.join(cam.formats)}]" if cam.formats else ""
            print(f" {marker} {idx}) {cam.card}  ({cam.device}){fmts}")
            if cam.by_id:
                print(f"      stable id: {cam.by_id}")
    if cfg.video.input_device:
        print(f"  Current camera input: {cfg.video.input_device}")
    else:
        print("  Current camera input: none (solid color / static idle image)")

    print("")
    print("Physical Audio Inputs (for Honk Virtual Mic):")
    if not mics:
        print("  (no physical PipeWire microphones detected)")
    else:
        for idx, mic in enumerate(mics, start=1):
            marker = "*" if mic.name == cfg.audio.input_source else " "
            default_tag = " [default]" if mic.is_default else ""
            spec = f" ({mic.sample_spec})" if mic.sample_spec else ""
            print(f" {marker} {idx}) {mic.description}{default_tag}{spec}")
            print(f"      node: {mic.name}")
    if cfg.audio.input_source:
        print(f"  Current mic input:    {cfg.audio.input_source}")
    else:
        print("  Current mic input:    none (sound effects only)")
    print("")
    print("Run `honk select` to interactively choose inputs, or `honk select --camera <...> --mic <...>`.")
    return 0


def _pick_auto_camera(cameras: list[Any], *, use_by_id: bool) -> str | None:
    if not cameras:
        return None
    # Prefer a color RGB camera over greyscale-only IR cameras (e.g. [GREY]).
    color_cams = [c for c in cameras if not c.formats or any(f not in ("GREY", "Y16", "Y10", "Y12") for f in c.formats)]
    chosen = color_cams[0] if color_cams else cameras[0]
    return chosen.preferred_path if use_by_id else chosen.device


def _resolve_camera_choice(raw: str, cameras: list[Any], *, use_by_id: bool) -> str | None:
    cleaned = raw.strip()
    lower = cleaned.lower()
    if lower in ("none", "off", "clear", ""):
        return None
    if lower == "auto":
        chosen = _pick_auto_camera(cameras, use_by_id=use_by_id)
        if chosen is None:
            raise ValueError("no physical cameras detected for --camera auto")
        return chosen
    if cleaned.isdigit():
        idx = int(cleaned)
        if idx == 0:
            return None
        if 1 <= idx <= len(cameras):
            cam = cameras[idx - 1]
            return cam.preferred_path if use_by_id else cam.device
        raise ValueError(f"camera index {idx} out of range (0..{len(cameras)})")
    return cleaned


def _resolve_mic_choice(raw: str, mics: list[Any]) -> str | None:
    cleaned = raw.strip()
    lower = cleaned.lower()
    if lower in ("none", "off", "clear", ""):
        return None
    if lower == "auto":
        if not mics:
            raise ValueError("no physical microphones detected for --mic auto")
        for m in mics:
            if m.is_default:
                return m.name
        return mics[0].name
    if cleaned.isdigit():
        idx = int(cleaned)
        if idx == 0:
            return None
        if 1 <= idx <= len(mics):
            return mics[idx - 1].name
        raise ValueError(f"microphone index {idx} out of range (0..{len(mics)})")
    return cleaned


def _prompt_selection(prompt: str, max_idx: int) -> int | None:
    """Prompt user for 0..max_idx, returning None when user presses Enter to keep current."""
    while True:
        try:
            answer = input(prompt).strip()
        except EOFError:
            return None
        if answer == "":
            return None
        if answer.lower() in ("none", "off"):
            return 0
        if answer.isdigit():
            val = int(answer)
            if 0 <= val <= max_idx:
                return val
        print(f"Please enter a number from 0 to {max_idx}, or press Enter to keep current.")


def _run_select(
    *,
    config_arg: str | None,
    socket_path: str,
    timeout: float,
    camera_arg: str | None,
    mic_arg: str | None,
    use_by_id: bool,
    no_reload: bool,
    include_all: bool,
    as_json: bool,
) -> int:
    from honk.config import ConfigError, default_config_path, load_config
    from honk.devices import (
        _UNSET,
        list_audio_input_devices,
        list_video_input_devices,
        matches_video_device,
        save_input_selections,
    )

    try:
        cfg = load_config(config_arg, require_exists=False)
    except ConfigError as exc:
        print(f"honk: configuration error: {exc}", file=sys.stderr)
        return 1

    cfg_path = cfg.config_path or default_config_path()
    cameras = list_video_input_devices(
        exclude_device=cfg.video.device,
        include_virtual=include_all,
    )
    mics = list_audio_input_devices(
        exclude_sources={cfg.audio.source, f"{cfg.audio.target}.monitor"},
        include_monitors=include_all,
    )

    new_camera: str | None | object = _UNSET
    new_mic: str | None | object = _UNSET

    interactive = camera_arg is None and mic_arg is None
    if interactive:
        if as_json:
            print("honk: `honk select --json` requires --camera and/or --mic", file=sys.stderr)
            return 2

        print("Select Physical Camera (background feed for Honk Virtual Camera):")
        cur_cam_marker = "*" if not cfg.video.input_device else " "
        print(f" {cur_cam_marker} 0) None — solid color / static idle image")
        for idx, cam in enumerate(cameras, start=1):
            marker = "*" if matches_video_device(cfg.video.input_device, cam) else " "
            fmts = f" [{', '.join(cam.formats)}]" if cam.formats else ""
            print(f" {marker} {idx}) {cam.card} ({cam.device}){fmts}")
        cam_choice = _prompt_selection(
            f"Camera [0-{len(cameras)}, Enter to keep current]: ", len(cameras)
        )
        if cam_choice is not None:
            if cam_choice == 0:
                new_camera = None
            else:
                cam = cameras[cam_choice - 1]
                new_camera = cam.preferred_path if use_by_id else cam.device

        print("")
        print("Select Physical Microphone (mixed into Honk Virtual Mic):")
        cur_mic_marker = "*" if not cfg.audio.input_source else " "
        print(f" {cur_mic_marker} 0) None — sound effects only")
        for idx, mic in enumerate(mics, start=1):
            marker = "*" if mic.name == cfg.audio.input_source else " "
            default_tag = " [default]" if mic.is_default else ""
            print(f" {marker} {idx}) {mic.description}{default_tag} ({mic.name})")
        mic_choice = _prompt_selection(
            f"Microphone [0-{len(mics)}, Enter to keep current]: ", len(mics)
        )
        if mic_choice is not None:
            new_mic = None if mic_choice == 0 else mics[mic_choice - 1].name
    else:
        try:
            if camera_arg is not None:
                new_camera = _resolve_camera_choice(camera_arg, cameras, use_by_id=use_by_id)
            if mic_arg is not None:
                new_mic = _resolve_mic_choice(mic_arg, mics)
        except ValueError as exc:
            print(f"honk: {exc}", file=sys.stderr)
            return 2

    if new_camera is _UNSET and new_mic is _UNSET:
        if not as_json:
            print("No changes made.")
        return 0

    try:
        save_input_selections(cfg_path, camera=new_camera, mic=new_mic)
    except ConfigError as exc:
        print(f"honk: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"honk: cannot save {cfg_path}: {exc}", file=sys.stderr)
        return 1

    final_camera = cfg.video.input_device if new_camera is _UNSET else new_camera
    final_mic = cfg.audio.input_source if new_mic is _UNSET else new_mic

    reloaded = False
    reload_error: str | None = None
    if not no_reload:
        try:
            ok, payload = send_request(socket_path, "RELOAD", None, timeout=timeout)
            if ok:
                reloaded = True
            else:
                reload_error = str(payload)
        except (FileNotFoundError, ConnectionRefusedError, ConnectionResetError, BrokenPipeError):
            reloaded = False
        except OSError as exc:
            reload_error = str(exc)

    if as_json:
        print(
            json.dumps(
                {
                    "ok": reload_error is None,
                    "data": {
                        "config_path": str(cfg_path),
                        "camera": final_camera,
                        "mic": final_mic,
                        "reloaded": reloaded,
                        "reload_error": reload_error,
                    },
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0 if reload_error is None else 1

    print(f"Saved selections to {cfg_path}:")
    print(f"  Camera input: {final_camera or 'none (static idle)'}")
    print(f"  Mic input:    {final_mic or 'none (sound effects only)'}")
    if reloaded:
        print("Reloaded running honkd — new physical inputs are active immediately.")
    elif reload_error is not None:
        print(f"Warning: saved config, but honkd reload failed: {reload_error}", file=sys.stderr)
        return 1
    elif not no_reload:
        print("honkd is not currently running. Start it with: systemctl --user start honkd")
    return 0


def _parse_args(argv: list[str]) -> dict[str, Any]:
    """Parse CLI arguments quickly without heavy parser overhead."""
    opts: dict[str, Any] = {
        "socket_path": default_socket_path(),
        "config_path": None,
        "timeout": 2.0,
        "as_json": False,
        "include_all": False,
        "camera": None,
        "mic": None,
        "use_by_id": True,
        "no_reload": False,
    }
    positional: list[str] = []

    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok in ("-h", "--help"):
            print(USAGE, end="")
            raise SystemExit(0)
        if tok in ("-V", "--version"):
            print(f"honk {__version__}")
            raise SystemExit(0)
        if tok == "--json":
            opts["as_json"] = True
            i += 1
            continue
        if tok == "--all":
            opts["include_all"] = True
            i += 1
            continue
        if tok == "--no-by-id":
            opts["use_by_id"] = False
            i += 1
            continue
        if tok == "--by-id":
            opts["use_by_id"] = True
            i += 1
            continue
        if tok == "--no-reload":
            opts["no_reload"] = True
            i += 1
            continue
        if tok in ("-s", "--socket"):
            if i + 1 >= n:
                raise ValueError(f"{tok} requires a path argument")
            opts["socket_path"] = argv[i + 1]
            i += 2
            continue
        if tok.startswith("--socket="):
            opts["socket_path"] = tok.split("=", 1)[1]
            i += 1
            continue
        if tok in ("-c", "--config"):
            if i + 1 >= n:
                raise ValueError(f"{tok} requires a path argument")
            opts["config_path"] = argv[i + 1]
            i += 2
            continue
        if tok.startswith("--config="):
            opts["config_path"] = tok.split("=", 1)[1]
            i += 1
            continue
        if tok in ("-t", "--timeout"):
            if i + 1 >= n:
                raise ValueError(f"{tok} requires a numeric argument")
            opts["timeout"] = float(argv[i + 1])
            i += 2
            continue
        if tok.startswith("--timeout="):
            opts["timeout"] = float(tok.split("=", 1)[1])
            i += 1
            continue
        if tok == "--camera":
            if i + 1 >= n:
                raise ValueError("--camera requires a value")
            opts["camera"] = argv[i + 1]
            i += 2
            continue
        if tok.startswith("--camera="):
            opts["camera"] = tok.split("=", 1)[1]
            i += 1
            continue
        if tok == "--mic":
            if i + 1 >= n:
                raise ValueError("--mic requires a value")
            opts["mic"] = argv[i + 1]
            i += 2
            continue
        if tok.startswith("--mic="):
            opts["mic"] = tok.split("=", 1)[1]
            i += 1
            continue
        if tok == "--":
            positional.extend(argv[i + 1 :])
            break
        if tok.startswith("-"):
            raise ValueError(f"unknown option: {tok}")
        positional.append(tok)
        i += 1

    if not positional:
        raise ValueError("missing command or asset name (run `honk --help`)")

    head = positional[0]
    if head == "trigger":
        if len(positional) != 2:
            raise ValueError("`honk trigger` requires exactly one <asset_name>")
        opts["cmd"] = "TRIGGER"
        opts["arg"] = positional[1]
        return opts
    if head in ("list", "reload", "status", "devices", "select"):
        if len(positional) != 1:
            raise ValueError(f"`honk {head}` takes no extra positional arguments")
        opts["cmd"] = head.upper()
        opts["arg"] = None
        return opts
    if len(positional) != 1:
        raise ValueError(f"unexpected extra arguments: {' '.join(positional[1:])}")
    opts["cmd"] = "TRIGGER"
    opts["arg"] = head
    return opts


def main(argv: list[str] | None = None) -> int:
    try:
        opts = _parse_args(sys.argv[1:] if argv is None else argv)
    except ValueError as exc:
        print(f"honk: {exc}", file=sys.stderr)
        return 2

    cmd = opts["cmd"]
    if cmd == "DEVICES":
        return _run_devices(
            opts["config_path"],
            include_all=opts["include_all"],
            as_json=opts["as_json"],
        )
    if cmd == "SELECT":
        return _run_select(
            config_arg=opts["config_path"],
            socket_path=opts["socket_path"],
            timeout=opts["timeout"],
            camera_arg=opts["camera"],
            mic_arg=opts["mic"],
            use_by_id=opts["use_by_id"],
            no_reload=opts["no_reload"],
            include_all=opts["include_all"],
            as_json=opts["as_json"],
        )

    arg = opts["arg"]
    socket_path = opts["socket_path"]
    timeout = opts["timeout"]
    as_json = opts["as_json"]

    try:
        ok, payload = send_request(socket_path, cmd, arg, timeout=timeout)
    except FileNotFoundError:
        print(
            f"honk: honkd is not running (socket not found: {socket_path}). "
            "Start it with: systemctl --user start honkd",
            file=sys.stderr,
        )
        return 1
    except (ConnectionRefusedError, ConnectionResetError, BrokenPipeError):
        print(
            f"honk: cannot connect to honkd at {socket_path}. "
            "Check status with: systemctl --user status honkd",
            file=sys.stderr,
        )
        return 1
    except TimeoutError:
        print(f"honk: timed out waiting for honkd at {socket_path}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"honk: IPC error on {socket_path}: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"honk: {exc}", file=sys.stderr)
        return 1

    if not ok:
        if as_json:
            print(json.dumps({"ok": False, "error": payload}))
        else:
            print(f"honk: {payload}", file=sys.stderr)
        return 1

    if as_json:
        print(json.dumps({"ok": True, "data": payload}, indent=2, sort_keys=True))
    elif cmd == "LIST":
        print(_format_list(payload))
    elif cmd == "STATUS":
        print(_format_status(payload))
    elif cmd == "RELOAD":
        print(_format_reload(payload))

    if cmd == "STATUS" and isinstance(payload, dict) and not payload.get("healthy", True):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
