"""Pure-stdlib Linux V4L2 ctypes structures, ioctls, and read-only device probing."""

from __future__ import annotations

import ctypes
import fcntl
import glob
import os
import stat
import struct
from pathlib import Path
from typing import Any

# Linux generic ioctl encoding (<asm-generic/ioctl.h>)
_IOC_NRBITS = 8
_IOC_TYPEBITS = 8
_IOC_SIZEBITS = 14
_IOC_NRSHIFT = 0
_IOC_TYPESHIFT = _IOC_NRSHIFT + _IOC_NRBITS
_IOC_SIZESHIFT = _IOC_TYPESHIFT + _IOC_TYPEBITS
_IOC_DIRSHIFT = _IOC_SIZESHIFT + _IOC_SIZEBITS

_IOC_WRITE = 1
_IOC_READ = 2


def _ioc(direction: int, ioc_type: str, nr: int, size: int) -> int:
    return (
        (direction << _IOC_DIRSHIFT)
        | (ord(ioc_type) << _IOC_TYPESHIFT)
        | (nr << _IOC_NRSHIFT)
        | (size << _IOC_SIZESHIFT)
    )


def _ior(ioc_type: str, nr: int, struct_type: type[ctypes.Structure]) -> int:
    return _ioc(_IOC_READ, ioc_type, nr, ctypes.sizeof(struct_type))


def _iowr(ioc_type: str, nr: int, struct_type: type[ctypes.Structure]) -> int:
    return _ioc(_IOC_READ | _IOC_WRITE, ioc_type, nr, ctypes.sizeof(struct_type))


def v4l2_fourcc(a: str, b: str, c: str, d: str) -> int:
    return ord(a) | (ord(b) << 8) | (ord(c) << 16) | (ord(d) << 24)


def fourcc_to_str(code: int) -> str:
    return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip()


V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
V4L2_BUF_TYPE_VIDEO_OUTPUT = 2
V4L2_FIELD_NONE = 1
V4L2_COLORSPACE_SRGB = 8

V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_CAP_VIDEO_OUTPUT = 0x00000002

V4L2_PIX_FMT_RGB24 = v4l2_fourcc("R", "G", "B", "3")
V4L2_PIX_FMT_YUYV = v4l2_fourcc("Y", "U", "Y", "V")
V4L2_PIX_FMT_MJPEG = v4l2_fourcc("M", "J", "P", "G")

PIXEL_FORMAT_FOURCC = {
    "YUYV": V4L2_PIX_FMT_YUYV,
    "RGB24": V4L2_PIX_FMT_RGB24,
}


class V4L2Capability(ctypes.Structure):
    _fields_ = [
        ("driver", ctypes.c_char * 16),
        ("card", ctypes.c_char * 32),
        ("bus_info", ctypes.c_char * 32),
        ("version", ctypes.c_uint32),
        ("capabilities", ctypes.c_uint32),
        ("device_caps", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 3),
    ]


class V4L2FmtDesc(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_uint32),
        ("type", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("description", ctypes.c_char * 32),
        ("pixelformat", ctypes.c_uint32),
        ("mbus_code", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 3),
    ]


class V4L2PixFormat(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("pixelformat", ctypes.c_uint32),
        ("field", ctypes.c_uint32),
        ("bytesperline", ctypes.c_uint32),
        ("sizeimage", ctypes.c_uint32),
        ("colorspace", ctypes.c_uint32),
        ("priv", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("ycbcr_enc", ctypes.c_uint32),
        ("quantization", ctypes.c_uint32),
        ("xfer_func", ctypes.c_uint32),
    ]


class _V4L2FormatUnion(ctypes.Union):
    # Including c_void_p matches struct v4l2_window pointer alignment on 64-bit Linux (sizeof == 208).
    _fields_ = [
        ("pix", V4L2PixFormat),
        ("_align", ctypes.c_void_p),
        ("raw_data", ctypes.c_uint8 * 200),
    ]


class V4L2Format(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("fmt", _V4L2FormatUnion),
    ]


class V4L2Fract(ctypes.Structure):
    _fields_ = [
        ("numerator", ctypes.c_uint32),
        ("denominator", ctypes.c_uint32),
    ]


class V4L2OutputParm(ctypes.Structure):
    _fields_ = [
        ("capability", ctypes.c_uint32),
        ("outputmode", ctypes.c_uint32),
        ("timeperframe", V4L2Fract),
        ("extendedmode", ctypes.c_uint32),
        ("writebuffers", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 4),
    ]


class _V4L2StreamParmUnion(ctypes.Union):
    _fields_ = [
        ("output", V4L2OutputParm),
        ("raw_data", ctypes.c_uint8 * 200),
    ]


class V4L2StreamParm(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("parm", _V4L2StreamParmUnion),
    ]


VIDIOC_QUERYCAP = _ior("V", 0, V4L2Capability)
VIDIOC_ENUM_FMT = _iowr("V", 2, V4L2FmtDesc)
VIDIOC_G_FMT = _iowr("V", 4, V4L2Format)
VIDIOC_S_FMT = _iowr("V", 5, V4L2Format)
VIDIOC_S_PARM = _iowr("V", 22, V4L2StreamParm)


def query_v4l2_device(device_path: str) -> dict[str, Any] | None:
    """Query V4L2 capabilities and capture pixel formats without starting a stream."""
    path = Path(device_path)
    try:
        st = path.stat()
    except OSError:
        return None
    if not stat.S_ISCHR(st.st_mode):
        return None

    try:
        fd = os.open(device_path, os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return None

    try:
        cap = V4L2Capability()
        fcntl.ioctl(fd, VIDIOC_QUERYCAP, cap)
        caps = cap.device_caps or cap.capabilities
        supports_capture = bool(caps & V4L2_CAP_VIDEO_CAPTURE)
        supports_output = bool(caps & V4L2_CAP_VIDEO_OUTPUT)

        formats: list[str] = []
        if supports_capture:
            idx = 0
            while idx < 64:
                desc = V4L2FmtDesc(index=idx, type=V4L2_BUF_TYPE_VIDEO_CAPTURE)
                try:
                    fcntl.ioctl(fd, VIDIOC_ENUM_FMT, desc)
                except OSError:
                    break
                code = fourcc_to_str(desc.pixelformat)
                if code and code not in formats:
                    formats.append(code)
                idx += 1

        return {
            "device": device_path,
            "driver": cap.driver.decode("utf-8", errors="replace").rstrip("\x00"),
            "card": cap.card.decode("utf-8", errors="replace").rstrip("\x00"),
            "bus_info": cap.bus_info.decode("utf-8", errors="replace").rstrip("\x00"),
            "supports_capture": supports_capture,
            "supports_output": supports_output,
            "formats": formats,
        }
    except OSError:
        return None
    finally:
        os.close(fd)


# Linux inotify constants (<sys/inotify.h>)
_IN_NONBLOCK = 0o0004000
_IN_CLOEXEC = 0o2000000
_IN_CLOSE_WRITE = 0x00000008
_IN_CLOSE_NOWRITE = 0x00000010
_IN_OPEN = 0x00000020
_IN_Q_OVERFLOW = 0x00004000
_IN_CLOSE = _IN_CLOSE_WRITE | _IN_CLOSE_NOWRITE
_INOTIFY_EVENT_STRUCT = struct.Struct("iIII")


def count_external_openers(device_path: str) -> int:
    """Count distinct non-self processes currently holding `device_path` open (best effort)."""
    try:
        target = str(Path(device_path).resolve())
    except OSError:
        target = device_path
    my_pid = os.getpid()
    my_uid = os.getuid()
    count = 0
    for pid_dir in glob.glob("/proc/[0-9]*"):
        try:
            pid = int(os.path.basename(pid_dir))
        except ValueError:
            continue
        if pid == my_pid:
            continue
        try:
            if os.stat(pid_dir).st_uid != my_uid:
                continue
            fd_dir = f"{pid_dir}/fd"
            for fd_name in os.listdir(fd_dir):
                try:
                    if os.readlink(f"{fd_dir}/{fd_name}") == target:
                        count += 1
                        break
                except OSError:
                    pass
        except OSError:
            pass
    return count


class DeviceConsumerWatcher:
    """Watches a V4L2 device node via Linux inotify to detect active external consumers.

    Linux VFS fires IN_OPEN once per open() and IN_CLOSE_* once when the final fd for
    that open file description closes (including across dup/fork/fd-passing and SIGKILL),
    and works across confined Snap/Flatpak/AppArmor browser processes.
    """

    def __init__(
        self,
        device_path: str,
        *,
        open_debounce_s: float = 0.12,
        close_grace_s: float = 1.0,
    ) -> None:
        self.device_path = device_path
        self._open_debounce_s = max(0.0, open_debounce_s)
        self._close_grace_s = max(0.0, close_grace_s)
        self._ifd: int | None = None
        self._wd: int = -1
        self._open_count: int = 0
        self._opened_since: float | None = None
        self._closed_since: float | None = None
        self._active: bool = False

        self._setup_watch()

    def _setup_watch(self) -> None:
        raw_path = self.device_path
        if raw_path in ("null", "/dev/null"):
            return
        if raw_path.startswith("file:"):
            raw_path = raw_path[5:]
        if not os.path.exists(raw_path):
            return

        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            ifd = int(libc.inotify_init1(_IN_NONBLOCK | _IN_CLOEXEC))
            if ifd < 0:
                return
            wd = int(
                libc.inotify_add_watch(
                    ifd,
                    os.fsencode(raw_path),
                    _IN_OPEN | _IN_CLOSE,
                )
            )
            if wd < 0:
                os.close(ifd)
                return
        except OSError:
            return

        self._ifd = ifd
        self._wd = wd
        # Seed count if a browser/app already had the virtual camera open before honkd started.
        existing = count_external_openers(raw_path)
        if existing > 0:
            self._open_count = existing
            self._active = True

    @property
    def enabled(self) -> bool:
        return self._ifd is not None

    @property
    def consumer_count(self) -> int:
        return self._open_count

    @property
    def is_active(self) -> bool:
        return self._active

    def fileno(self) -> int:
        if self._ifd is None:
            raise ValueError("DeviceConsumerWatcher is not active")
        return self._ifd

    def drain(self, now: float) -> None:
        """Consume all queued inotify open/close events without blocking."""
        if self._ifd is None:
            return
        overflow = False
        while True:
            try:
                data = os.read(self._ifd, 4096)
            except BlockingIOError:
                break
            except OSError:
                break
            if not data:
                break
            offset = 0
            total = len(data)
            while offset + _INOTIFY_EVENT_STRUCT.size <= total:
                _wd, mask, _cookie, name_len = _INOTIFY_EVENT_STRUCT.unpack_from(data, offset)
                offset += _INOTIFY_EVENT_STRUCT.size + name_len
                if mask & _IN_Q_OVERFLOW:
                    overflow = True
                    continue
                if mask & _IN_OPEN:
                    if self._open_count == 0:
                        self._opened_since = now
                    self._open_count += 1
                    self._closed_since = None
                if mask & _IN_CLOSE:
                    self._open_count = max(0, self._open_count - 1)
                    if self._open_count == 0:
                        self._opened_since = None
                        if self._active:
                            self._closed_since = now

        if overflow:
            raw_path = (
                self.device_path[5:] if self.device_path.startswith("file:") else self.device_path
            )
            self._open_count = count_external_openers(raw_path)
            if self._open_count > 0:
                self._closed_since = None
                if not self._active and self._opened_since is None:
                    self._opened_since = now
            else:
                self._opened_since = None
                if self._active and self._closed_since is None:
                    self._closed_since = now

    def evaluate(self, now: float) -> bool:
        """Return True if the physical camera should currently be active."""
        if not self.enabled:
            return True

        if self._open_count > 0:
            if self._active:
                return True
            if self._opened_since is None:
                self._opened_since = now
            if (now - self._opened_since) >= self._open_debounce_s:
                self._active = True
                return True
            return False

        # No external consumers currently hold the virtual device open.
        if not self._active:
            return False
        if self._closed_since is None:
            self._closed_since = now
            return True
        if (now - self._closed_since) >= self._close_grace_s:
            self._active = False
            self._closed_since = None
            return False
        return True

    def close(self) -> None:
        if self._ifd is not None:
            try:
                os.close(self._ifd)
            finally:
                self._ifd = None
                self._wd = -1

