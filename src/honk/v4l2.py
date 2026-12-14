"""Pure-stdlib Linux V4L2 ctypes structures, ioctls, and read-only device probing."""

from __future__ import annotations

import ctypes
import fcntl
import os
import stat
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
