"""Asset resolution, convention scanning, image pre-processing, and memory caching."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from honk.config import (
    ASSET_NAME_RE,
    AssetSpec,
    ConfigError,
    HonkConfig,
    validate_asset_name,
)
from honk.video import encode_alpha_mask_256, encode_rgb_frame

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
AUDIO_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3")


class AssetError(RuntimeError):
    """Raised when an asset or idle background cannot be loaded."""


@dataclass(frozen=True)
class CachedAsset:
    name: str
    image_path: Path
    audio_path: Path | None
    full_frame: np.ndarray  # contiguous uint8 frame at alpha=1.0 over static idle
    delta_i16: np.ndarray  # int16 (full_frame - idle_frame) for fast static linear blend
    fg_frame: np.ndarray  # straight foreground RGB encoded in output format for live bg blend
    alpha_mask_256: np.ndarray | None  # per-pixel alpha in [0, 256] (None if fully opaque)
    hold_duration_ms: int
    fade_duration_ms: int
    fade_curve: str
    volume: float
    audio_cut_on_fade: bool
    source: str  # "config" or "convention"

    def to_metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "image": str(self.image_path),
            "audio": str(self.audio_path) if self.audio_path else None,
            "hold_duration_ms": self.hold_duration_ms,
            "fade_duration_ms": self.fade_duration_ms,
            "fade_curve": self.fade_curve,
            "volume": self.volume,
            "audio_cut_on_fade": self.audio_cut_on_fade,
            "source": self.source,
        }


@dataclass
class AssetCache:
    idle_rgb: np.ndarray
    idle_frame: np.ndarray
    assets: dict[str, CachedAsset] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)

    def get(self, name: str) -> CachedAsset | None:
        return self.assets.get(name)

    def list_metadata(self) -> list[dict[str, Any]]:
        return [self.assets[k].to_metadata() for k in sorted(self.assets)]


def _resolve_asset_path(raw: str, assets_dir: Path) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(raw)))
    if not expanded.is_absolute():
        return (assets_dir / expanded).resolve()
    return expanded


def _load_fitted_rgba(path: Path, width: int, height: int, fit_mode: str) -> Image.Image:
    try:
        with Image.open(path) as img:
            transposed = ImageOps.exif_transpose(img)
            rgba = transposed.convert("RGBA")
    except Exception as exc:
        raise AssetError(f"Failed to load image {path}: {exc}") from exc

    resample = Image.Resampling.LANCZOS
    if fit_mode == "stretch":
        return rgba.resize((width, height), resample=resample)
    if fit_mode == "cover":
        return ImageOps.fit(rgba, (width, height), method=resample)
    if fit_mode == "contain":
        fitted = ImageOps.contain(rgba, (width, height), method=resample)
        canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        offset_x = (width - fitted.width) // 2
        offset_y = (height - fitted.height) // 2
        canvas.paste(fitted, (offset_x, offset_y))
        return canvas
    raise AssetError(f"Unsupported fit_mode: {fit_mode!r}")


def _composite_rgba_over_rgb(fg_rgba: Image.Image, bg_rgb: np.ndarray) -> np.ndarray:
    fg = np.asarray(fg_rgba, dtype=np.uint8)
    alpha = fg[:, :, 3:4].astype(np.uint16)
    if np.all(alpha == 255):
        return np.ascontiguousarray(fg[:, :, :3])
    if np.all(alpha == 0):
        return bg_rgb.copy()
    fg_rgb = fg[:, :, :3].astype(np.uint16)
    bg = bg_rgb.astype(np.uint16)
    blended = (fg_rgb * alpha + bg * (255 - alpha) + 127) // 255
    return np.ascontiguousarray(blended.astype(np.uint8))


def build_idle_rgb(config: HonkConfig) -> np.ndarray:
    """Create the (H, W, 3) uint8 idle background image."""
    v = config.video
    idle = np.empty((v.height, v.width, 3), dtype=np.uint8)
    idle[:, :] = v.idle_rgb
    if v.idle_image:
        idle_path = Path(v.idle_image)
        if not idle_path.is_file():
            raise AssetError(f"Configured idle_image does not exist: {idle_path}")
        rgba = _load_fitted_rgba(idle_path, v.width, v.height, v.fit_mode)
        idle = _composite_rgba_over_rgb(rgba, idle)
    return idle


def _find_convention_file(assets_dir: Path, stem: str, extensions: tuple[str, ...]) -> Path | None:
    if not assets_dir.is_dir():
        return None
    for ext in extensions:
        candidate = assets_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
        # Case-insensitive suffix match (e.g. .PNG, .WAV)
        upper_candidate = assets_dir / f"{stem}{ext.upper()}"
        if upper_candidate.is_file():
            return upper_candidate
    return None


def _discover_convention_specs(config: HonkConfig, exclude_paths: set[Path]) -> list[AssetSpec]:
    assets_dir = config.daemon.assets_dir
    if not assets_dir.is_dir():
        return []

    image_by_stem: dict[str, tuple[int, Path]] = {}
    audio_by_stem: dict[str, tuple[int, Path]] = {}

    for entry in sorted(assets_dir.iterdir()):
        if entry.name.startswith(".") or not entry.is_file():
            continue
        resolved = entry.resolve()
        if resolved in exclude_paths:
            continue
        stem = entry.stem
        if stem in config.assets:
            continue
        if not stem or stem in (".", "..") or not ASSET_NAME_RE.match(stem):
            logger.debug("Skipping file with non-asset stem: %s", entry.name)
            continue

        suffix = entry.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            prio = IMAGE_EXTENSIONS.index(suffix)
            prev = image_by_stem.get(stem)
            if prev is None or prio < prev[0]:
                image_by_stem[stem] = (prio, resolved)
        elif suffix in AUDIO_EXTENSIONS:
            prio = AUDIO_EXTENSIONS.index(suffix)
            prev = audio_by_stem.get(stem)
            if prev is None or prio < prev[0]:
                audio_by_stem[stem] = (prio, resolved)

    specs: list[AssetSpec] = []
    for stem in sorted(image_by_stem):
        _, img_path = image_by_stem[stem]
        aud_entry = audio_by_stem.get(stem)
        specs.append(
            AssetSpec(
                name=stem,
                image=str(img_path),
                audio=str(aud_entry[1]) if aud_entry else None,
            )
        )
    return specs


def load_asset_cache(config: HonkConfig) -> AssetCache:
    """Pre-load, resize, encode, and validate all configured and discovered assets."""
    idle_rgb = build_idle_rgb(config)
    idle_frame = encode_rgb_frame(idle_rgb, config.video.pixel_format)
    idle_i16 = idle_frame.astype(np.int16)

    assets: dict[str, CachedAsset] = {}
    errors: dict[str, str] = {}

    exclude_paths: set[Path] = set()
    if config.video.idle_image:
        exclude_paths.add(Path(config.video.idle_image).resolve())

    def _compile_spec(spec: AssetSpec, source: str) -> None:
        try:
            validate_asset_name(spec.name)
        except ConfigError as exc:
            errors[spec.name] = str(exc)
            return

        # Resolve image (explicit or convention fallback for same name)
        image_path: Path | None
        if spec.image:
            image_path = _resolve_asset_path(spec.image, config.daemon.assets_dir)
        else:
            image_path = _find_convention_file(
                config.daemon.assets_dir, spec.name, IMAGE_EXTENSIONS
            )

        if image_path is None or not image_path.is_file():
            msg = f"Image file not found for asset '{spec.name}': {spec.image or '(convention)'}"
            logger.error("%s", msg)
            errors[spec.name] = msg
            return

        # Resolve audio (optional; if explicitly declared, missing file is an error)
        audio_path: Path | None = None
        if spec.audio:
            candidate = _resolve_asset_path(spec.audio, config.daemon.assets_dir)
            if not candidate.is_file():
                msg = f"Audio file not found for asset '{spec.name}': {candidate}"
                logger.error("%s", msg)
                errors[spec.name] = msg
                return
            audio_path = candidate
        elif source == "config":
            # Explicit entry without audio key: check convention fallback silently
            audio_path = _find_convention_file(
                config.daemon.assets_dir, spec.name, AUDIO_EXTENSIONS
            )

        fit_mode = spec.fit_mode or config.video.fit_mode
        try:
            rgba = _load_fitted_rgba(
                image_path, config.video.width, config.video.height, fit_mode
            )
            rgba_arr = np.asarray(rgba, dtype=np.uint8)
            full_rgb = _composite_rgba_over_rgb(rgba, idle_rgb)
            full_frame = encode_rgb_frame(full_rgb, config.video.pixel_format)
            alpha_mask_256 = encode_alpha_mask_256(rgba_arr[:, :, 3], config.video.pixel_format)
            if alpha_mask_256 is None:
                fg_frame = full_frame
            else:
                fg_frame = encode_rgb_frame(
                    np.ascontiguousarray(rgba_arr[:, :, :3]), config.video.pixel_format
                )
        except AssetError as exc:
            logger.error("Failed to pre-cache asset '%s': %s", spec.name, exc)
            errors[spec.name] = str(exc)
            return

        delta_i16 = np.ascontiguousarray(full_frame.astype(np.int16) - idle_i16)
        assets[spec.name] = CachedAsset(
            name=spec.name,
            image_path=image_path,
            audio_path=audio_path,
            full_frame=full_frame,
            delta_i16=delta_i16,
            fg_frame=fg_frame,
            alpha_mask_256=alpha_mask_256,
            hold_duration_ms=(
                spec.hold_duration_ms
                if spec.hold_duration_ms is not None
                else config.fade.hold_duration_ms
            ),
            fade_duration_ms=(
                spec.fade_duration_ms
                if spec.fade_duration_ms is not None
                else config.fade.duration_ms
            ),
            fade_curve=spec.fade_curve or config.fade.curve,
            volume=(
                spec.volume if spec.volume is not None else config.audio.default_volume
            ),
            audio_cut_on_fade=(
                spec.audio_cut_on_fade
                if spec.audio_cut_on_fade is not None
                else config.fade.audio_cut_on_fade
            ),
            source=source,
        )

    for spec in config.assets.values():
        _compile_spec(spec, "config")

    for spec in _discover_convention_specs(config, exclude_paths):
        _compile_spec(spec, "convention")

    logger.info(
        "Cached %d asset(s) (%d error(s)) from %s",
        len(assets),
        len(errors),
        config.daemon.assets_dir,
    )
    return AssetCache(idle_rgb=idle_rgb, idle_frame=idle_frame, assets=assets, errors=errors)
