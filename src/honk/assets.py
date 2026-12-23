"""Asset resolution, convention scanning, and memory caching.

Scanning only reads metadata. Pixels are compiled separately (off the event loop) into sprites
held by a byte-bounded LRU `ImageStore`. Image files are never parsed in this process: that is
left to the sandboxed workers of `honk.decoder_client`.
"""

from __future__ import annotations

import bisect
import logging
import os
from collections import OrderedDict
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from honk.config import (
    ASSET_NAME_RE,
    AssetSpec,
    ConfigError,
    HonkConfig,
    validate_asset_name,
)
from honk.video import FrameCompositor, Sprite, encode_rgb_frame

if TYPE_CHECKING:
    from honk.decoder_client import ImageDecoder

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = (".png", ".gif", ".jpg", ".jpeg", ".webp")
AUDIO_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3")

MAX_ANIMATION_FRAMES = 300  # kept in memory
MAX_SOURCE_FRAMES = 10_000  # accepted in a file


class AssetError(RuntimeError):
    """Raised when an asset or idle background cannot be loaded."""


class DecoderUnavailable(AssetError):
    """Raised when no image can be decoded, e.g. because the sandbox is not supported."""


@dataclass(frozen=True)
class FileSignature:
    """Identifies one version of a file so unchanged files are not processed twice."""

    path: Path
    mtime_ns: int
    size: int
    inode: int


@dataclass(frozen=True)
class ImageKey:
    """Everything that determines the compiled pixels of an image."""

    file: FileSignature
    width: int
    height: int
    pixel_format: str
    fit_mode: str
    max_bytes: int  # animations are thinned to stay within this


@dataclass(frozen=True)
class ImageInfo:
    """Playback metadata available without compiling pixels."""

    frame_count: int = 1
    duration_s: float = 0.0


@dataclass(frozen=True)
class CompiledImage:
    """Sprites and playback timeline of a static (one frame) or animated image."""

    frames: tuple[Sprite, ...]
    frame_ends_s: tuple[float, ...] = (0.0,)
    loop_count: int = 0  # 0 = infinite loop while visible; N > 0 = N total plays

    @property
    def nbytes(self) -> int:
        return sum(frame.nbytes for frame in self.frames)

    def frame_at(self, elapsed_s: float) -> Sprite:
        """Return the sprite to render at `elapsed_s` seconds after trigger."""
        duration_s = self.frame_ends_s[-1]
        if len(self.frames) == 1 or duration_s <= 0.0 or elapsed_s <= 0.0:
            return self.frames[0]
        if self.loop_count > 0 and elapsed_s >= duration_s * self.loop_count:
            return self.frames[-1]
        idx = bisect.bisect_right(self.frame_ends_s, elapsed_s % duration_s)
        return self.frames[min(idx, len(self.frames) - 1)]


@dataclass(frozen=True)
class CachedAsset:
    name: str
    image_path: Path
    audio_path: Path | None
    image_key: ImageKey
    image_info: ImageInfo
    hold_duration_ms: int
    fade_duration_ms: int
    fade_curve: str
    volume: float
    audio_cut_on_fade: bool
    source: str  # "config" or "convention"

    @property
    def is_animated(self) -> bool:
        return self.image_info.frame_count > 1

    def to_metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "image": str(self.image_path),
            "audio": str(self.audio_path) if self.audio_path else None,
            "animated": self.is_animated,
            "frame_count": self.image_info.frame_count,
            "animation_duration_ms": int(round(self.image_info.duration_s * 1000.0)),
            "hold_duration_ms": self.hold_duration_ms,
            "fade_duration_ms": self.fade_duration_ms,
            "fade_curve": self.fade_curve,
            "volume": self.volume,
            "audio_cut_on_fade": self.audio_cut_on_fade,
            "source": self.source,
        }


@dataclass
class AssetCache:
    idle_frame: np.ndarray
    assets: dict[str, CachedAsset] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    image_infos: dict[FileSignature, ImageInfo] = field(default_factory=dict)

    def get(self, name: str) -> CachedAsset | None:
        return self.assets.get(name)

    def list_metadata(self) -> list[dict[str, Any]]:
        return [self.assets[k].to_metadata() for k in sorted(self.assets)]

    def image_keys(self) -> set[ImageKey]:
        return {asset.image_key for asset in self.assets.values()}

    def mark_failed(self, key: ImageKey, reason: str) -> None:
        """Move every asset using `key` from the loaded assets to the error list."""
        for name in [n for n, asset in self.assets.items() if asset.image_key == key]:
            del self.assets[name]
            self.errors[name] = reason


class ImageStore:
    """Least-recently-used cache of compiled images bounded by total bytes (not thread-safe)."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self.nbytes = 0
        self._images: OrderedDict[ImageKey, CompiledImage] = OrderedDict()

    def __len__(self) -> int:
        return len(self._images)

    def __contains__(self, key: ImageKey) -> bool:
        return key in self._images

    def get(self, key: ImageKey) -> CompiledImage | None:
        image = self._images.get(key)
        if image is not None:
            self._images.move_to_end(key)
        return image

    def fits(self, image: CompiledImage) -> bool:
        return self.nbytes + image.nbytes <= self.max_bytes

    def put(self, key: ImageKey, image: CompiledImage) -> None:
        """Insert `image` as most recently used, evicting older images to stay within budget."""
        self._remove(key)
        self._images[key] = image
        self.nbytes += image.nbytes
        self._evict()

    def retain(self, keys: Collection[ImageKey], max_bytes: int) -> None:
        """Drop images not in `keys` and apply a new budget."""
        for key in [k for k in self._images if k not in keys]:
            self._remove(key)
        self.max_bytes = max_bytes
        self._evict()

    def _remove(self, key: ImageKey) -> None:
        image = self._images.pop(key, None)
        if image is not None:
            self.nbytes -= image.nbytes

    def _evict(self) -> None:
        while self.nbytes > self.max_bytes and len(self._images) > 1:
            self._remove(next(iter(self._images)))


def _resolve_asset_path(raw: str, assets_dir: Path) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(raw)))
    if not expanded.is_absolute():
        return (assets_dir / expanded).resolve()
    return expanded


def _file_signature(path: Path) -> FileSignature:
    st = path.stat()
    return FileSignature(path=path, mtime_ns=st.st_mtime_ns, size=st.st_size, inode=st.st_ino)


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
        if not stem or stem in (".", "..") or not ASSET_NAME_RE.fullmatch(stem):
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


def build_idle_frame(config: HonkConfig, decoder: ImageDecoder) -> np.ndarray:
    """Create the encoded idle background from idle_color and the optional idle_image."""
    v = config.video
    idle_rgb = np.empty((v.height, v.width, 3), dtype=np.uint8)
    idle_rgb[:, :] = v.idle_rgb
    idle_frame = encode_rgb_frame(idle_rgb, v.pixel_format)
    if not v.idle_image:
        return idle_frame

    idle_path = Path(v.idle_image)
    if not idle_path.is_file():
        raise AssetError(f"Configured idle_image does not exist: {idle_path}")
    key = ImageKey(
        file=_file_signature(idle_path),
        width=v.width,
        height=v.height,
        pixel_format=v.pixel_format,
        fit_mode=v.fit_mode,
        max_bytes=0,
    )
    try:
        image = decoder.compile(key, max_frames=1)
    except DecoderUnavailable as exc:
        # Camera and microphone passthrough do not depend on the decoder.
        logger.error("Using idle_color instead of idle_image: %s", exc)
        return idle_frame
    return np.array(FrameCompositor(idle_frame).compose(image.frames[0], 1.0))


def load_asset_cache(
    config: HonkConfig, decoder: ImageDecoder, previous: AssetCache | None = None
) -> AssetCache:
    """Resolve and validate all configured and discovered assets without compiling pixels.

    Metadata of files unchanged since `previous` is reused.
    """
    idle_frame = build_idle_frame(config, decoder)
    assets: dict[str, CachedAsset] = {}
    errors: dict[str, str] = {}
    known_infos = previous.image_infos if previous is not None else {}
    image_infos: dict[FileSignature, ImageInfo] = {}
    # Leave room for other assets next to a single large animation.
    max_image_bytes = config.daemon.asset_cache_mb * 1024 * 1024 // 2

    exclude_paths: set[Path] = set()
    if config.video.idle_image:
        exclude_paths.add(Path(config.video.idle_image).resolve())

    def _resolve_spec(spec: AssetSpec, source: str) -> None:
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

        try:
            signature = _file_signature(image_path)
            info = known_infos.get(signature) or scan.read_info(image_path)
        except (AssetError, OSError) as exc:
            logger.error("Failed to read asset '%s': %s", spec.name, exc)
            errors[spec.name] = str(exc)
            return
        image_infos[signature] = info

        raw_hold = (
            spec.hold_duration_ms
            if spec.hold_duration_ms is not None
            else config.fade.hold_duration_ms
        )
        if raw_hold == "auto":
            resolved_hold_ms = min(60000, int(round(info.duration_s * 1000.0)))
        else:
            resolved_hold_ms = int(raw_hold)

        assets[spec.name] = CachedAsset(
            name=spec.name,
            image_path=image_path,
            audio_path=audio_path,
            image_key=ImageKey(
                file=signature,
                width=config.video.width,
                height=config.video.height,
                pixel_format=config.video.pixel_format,
                fit_mode=spec.fit_mode or config.video.fit_mode,
                max_bytes=max_image_bytes,
            ),
            image_info=info,
            hold_duration_ms=resolved_hold_ms,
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

    with decoder.scan() as scan:
        for spec in config.assets.values():
            _resolve_spec(spec, "config")

        for spec in _discover_convention_specs(config, exclude_paths):
            _resolve_spec(spec, "convention")

    logger.info(
        "Found %d asset(s) (%d error(s)) in %s",
        len(assets),
        len(errors),
        config.daemon.assets_dir,
    )
    return AssetCache(
        idle_frame=idle_frame,
        assets=assets,
        errors=errors,
        image_infos=image_infos,
    )
