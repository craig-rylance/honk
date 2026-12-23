"""Asset resolution, convention scanning, image pre-processing, and memory caching.

Scanning only reads metadata. Pixels are compiled separately (off the event loop) into sprites
held by a byte-bounded LRU `ImageStore`.
"""

from __future__ import annotations

import bisect
import itertools
import logging
import os
from collections import OrderedDict
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, ImageSequence

from honk.config import (
    ASSET_NAME_RE,
    AssetSpec,
    ConfigError,
    HonkConfig,
    validate_asset_name,
)
from honk.video import Sprite, encode_alpha_mask_u8, encode_rgb_frame

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = (".png", ".gif", ".jpg", ".jpeg", ".webp")
AUDIO_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3")

# Browser-standard GIF frame delay clamping: delays < 20 ms default to 100 ms.
MIN_FRAME_DURATION_MS = 20
DEFAULT_FRAME_DURATION_MS = 100
MAX_ANIMATION_FRAMES = 300

# Assets may be untrusted downloads. Pillow picks a decoder by content rather than extension, so
# only the documented formats are allowed (others include EPS, which launches Ghostscript).
IMAGE_FORMATS = ("PNG", "GIF", "JPEG", "WEBP")
MAX_IMAGE_PIXELS = 64_000_000
MAX_SOURCE_FRAMES = 10_000
MAX_ANIMATION_PIXELS = 2_000_000_000  # width * height * frames, e.g. 32 s of 1080p at 30 fps
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


class AssetError(RuntimeError):
    """Raised when an asset or idle background cannot be loaded."""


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


def _fit_rgba(
    rgba: Image.Image, width: int, height: int, fit_mode: str
) -> tuple[Image.Image, int, int]:
    """Resize for the target canvas, returning (image, offset_x, offset_y)."""
    resample = Image.Resampling.LANCZOS
    if fit_mode == "stretch":
        return rgba.resize((width, height), resample=resample), 0, 0
    if fit_mode == "cover":
        return ImageOps.fit(rgba, (width, height), method=resample), 0, 0
    if fit_mode == "contain":
        fitted = ImageOps.contain(rgba, (width, height), method=resample)
        return fitted, (width - fitted.width) // 2, (height - fitted.height) // 2
    raise AssetError(f"Unsupported fit_mode: {fit_mode!r}")


def _check_dimensions(img: Image.Image) -> None:
    if img.width * img.height > MAX_IMAGE_PIXELS:
        raise AssetError(
            f"{img.width}x{img.height} exceeds the limit of {MAX_IMAGE_PIXELS // 1_000_000} megapixels"
        )


@contextmanager
def _open_image(path: Path) -> Iterator[Image.Image]:
    """Open an image, enforcing format and size limits before any pixels are decoded."""
    with Image.open(path, formats=IMAGE_FORMATS) as img:
        _check_dimensions(img)
        yield img


def _load_static_rgba(img: Image.Image) -> Image.Image:
    ImageOps.exif_transpose(img, in_place=True)
    return img.convert("RGBA")


def _load_fitted_rgba(path: Path, width: int, height: int, fit_mode: str) -> Image.Image:
    try:
        with _open_image(path) as img:
            rgba = _load_static_rgba(img)
    except Exception as exc:
        raise AssetError(f"Failed to load image {path}: {exc}") from exc
    fitted, offset_x, offset_y = _fit_rgba(rgba, width, height, fit_mode)
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    canvas.paste(fitted, (offset_x, offset_y))
    return canvas


def _normalize_frame_duration_s(raw_ms: Any) -> float:
    try:
        ms = float(raw_ms)
    except (TypeError, ValueError):
        ms = float(DEFAULT_FRAME_DURATION_MS)
    if ms < MIN_FRAME_DURATION_MS:
        ms = float(DEFAULT_FRAME_DURATION_MS)
    return ms / 1000.0


def _file_signature(path: Path) -> FileSignature:
    st = path.stat()
    return FileSignature(path=path, mtime_ns=st.st_mtime_ns, size=st.st_size, inode=st.st_ino)


def _is_animation(img: Image.Image) -> bool:
    return bool(getattr(img, "is_animated", False))


def _iter_frames(img: Image.Image) -> Iterator[tuple[Image.Image, float]]:
    """Decode animation frames with their durations, enforcing limits before each decode."""
    total_pixels = 0
    for index, frame in enumerate(ImageSequence.Iterator(img)):
        _check_dimensions(frame)  # GIF frames can enlarge the canvas
        total_pixels += frame.width * frame.height
        if index >= MAX_SOURCE_FRAMES or total_pixels > MAX_ANIMATION_PIXELS:
            raise AssetError(
                f"animation is too long: the limit is {MAX_SOURCE_FRAMES} frames and "
                f"{MAX_ANIMATION_PIXELS // 1_000_000} megapixels in total"
            )
        frame.load()  # WebP only reports a frame's duration once it is loaded
        yield frame, _normalize_frame_duration_s(frame.info.get("duration"))


def read_image_info(path: Path) -> ImageInfo:
    """Read playback metadata; animations are walked at native size to sum frame durations."""
    try:
        with _open_image(path) as img:
            if not _is_animation(img):
                return ImageInfo()
            durations = [duration_s for _, duration_s in _iter_frames(img)]
            return ImageInfo(frame_count=len(durations), duration_s=sum(durations))
    except Exception as exc:
        raise AssetError(f"Failed to load image {path}: {exc}") from exc


def _read_loop_count(img: Image.Image) -> int:
    raw_loop = img.info.get("loop")
    if raw_loop is None:
        # GIFs without a Netscape loop extension play once.
        return 1
    try:
        return max(0, int(raw_loop))
    except (TypeError, ValueError):
        return 0


def _make_sprite(rgba: Image.Image, key: ImageKey) -> Sprite:
    """Fit an RGBA image to the canvas and encode only its visible bounding box."""
    fitted, offset_x, offset_y = _fit_rgba(rgba, key.width, key.height, key.fit_mode)
    left, top, right, bottom = fitted.getchannel("A").getbbox() or (0, 0, 0, 0)
    left, right = left + offset_x, right + offset_x
    yuyv = key.pixel_format == "YUYV"
    if yuyv:
        # Chroma is shared by even/odd pixel pairs, so sprites must cover whole pairs.
        left -= left % 2
        right += right % 2
    region = np.asarray(
        fitted.crop((left - offset_x, top, right - offset_x, bottom)), dtype=np.uint8
    )
    return Sprite(
        pixels=encode_rgb_frame(region[:, :, :3], key.pixel_format),
        alpha=encode_alpha_mask_u8(region[:, :, 3], key.pixel_format),
        row=top + offset_y,
        col=left * 2 if yuyv else left,
    )


class _AnimationBuilder:
    """Collects distinct frames, halving the frame rate whenever they exceed the byte limit."""

    def __init__(self, key: ImageKey) -> None:
        self._key = key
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
        sprite = _make_sprite(rgba, self._key)
        self._sprites.append(sprite)
        self._durations.append(duration_s)
        self._nbytes += sprite.nbytes
        while self._nbytes > self._key.max_bytes and len(self._sprites) > 1:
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

    def build(self, loop_count: int) -> CompiledImage:
        if self._stride > 1:
            logger.warning(
                "Animated image %s exceeds its %d MB cache share; keeping %d of %d frames "
                "(raise daemon.asset_cache_mb for smoother playback)",
                self._key.file.path.name,
                self._key.max_bytes >> 20,
                len(self._sprites),
                self._distinct_seen,
            )
        return CompiledImage(
            frames=tuple(self._sprites),
            frame_ends_s=tuple(itertools.accumulate(self._durations)),
            loop_count=loop_count,
        )


def _compile_animation(img: Image.Image, key: ImageKey, max_frames: int) -> CompiledImage:
    n_frames = int(getattr(img, "n_frames", 1))
    keep_indices: set[int] | None = None
    if n_frames > max_frames:
        # Uniformly subsample extremely long animations while preserving total duration.
        logger.warning(
            "Animated image %s has %d frames; subsampling to %d frames",
            key.file.path.name,
            n_frames,
            max_frames,
        )
        keep_indices = {
            int(round(i * (n_frames - 1) / (max_frames - 1))) for i in range(max_frames)
        }

    loop_count = _read_loop_count(img)
    builder = _AnimationBuilder(key)
    for idx, (frame, duration_s) in enumerate(_iter_frames(img)):
        if keep_indices is not None and idx not in keep_indices:
            builder.extend(duration_s)
        else:
            builder.add(frame.convert("RGBA"), duration_s)
    return builder.build(loop_count)


def compile_image(key: ImageKey, *, max_frames: int = MAX_ANIMATION_FRAMES) -> CompiledImage:
    """Decode, fit, and encode an image. Slow: the daemon runs this on a worker thread."""
    path = key.file.path
    try:
        with _open_image(path) as img:
            if _is_animation(img):
                return _compile_animation(img, key, max_frames)
            return CompiledImage(frames=(_make_sprite(_load_static_rgba(img), key),))
    except Exception as exc:
        raise AssetError(f"Failed to load image {path}: {exc}") from exc


def _composite_rgba_over_rgb(fg_rgba: Image.Image | np.ndarray, bg_rgb: np.ndarray) -> np.ndarray:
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


def build_idle_frame(config: HonkConfig) -> np.ndarray:
    return encode_rgb_frame(build_idle_rgb(config), config.video.pixel_format)


def load_asset_cache(config: HonkConfig, previous: AssetCache | None = None) -> AssetCache:
    """Resolve and validate all configured and discovered assets without compiling pixels.

    Metadata of files unchanged since `previous` is reused.
    """
    idle_frame = build_idle_frame(config)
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
            info = known_infos.get(signature) or read_image_info(image_path)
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
