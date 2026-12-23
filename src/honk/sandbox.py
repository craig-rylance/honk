"""Irrevocable lockdown of the current process for handling untrusted data (stdlib only).

Uses two kernel features that need no privileges or namespaces: a seccomp system call allowlist,
and Landlock as a second layer for file and network access.
"""

from __future__ import annotations

import ctypes
import os
import platform
import resource
import struct

# The complete set of system calls available after lockdown (x86-64 numbers). Nothing here can
# open a file, create a socket or process, or affect another process.
_ALLOWED_SYSCALLS = {
    "read": 0,
    "write": 1,
    "close": 3,
    "fstat": 5,
    "lseek": 8,
    "mmap": 9,
    "mprotect": 10,
    "munmap": 11,
    "brk": 12,
    "rt_sigaction": 13,
    "rt_sigprocmask": 14,
    "rt_sigreturn": 15,
    "pread64": 17,
    "readv": 19,
    "writev": 20,
    "mremap": 25,
    "madvise": 28,
    "recvmsg": 47,
    "exit": 60,
    "sigaltstack": 131,
    "futex": 202,
    "clock_gettime": 228,
    "exit_group": 231,
    "getrandom": 318,
    "rseq": 334,
}
_NO_EXEC_SYSCALLS = ("mmap", "mprotect")  # allowed unless they request executable memory

_AUDIT_ARCH_X86_64 = 0xC000003E
_SYS_SECCOMP = 317
_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_RESTRICT_SELF = 446

_PR_SET_NO_NEW_PRIVS = 38
_SECCOMP_SET_MODE_FILTER = 1
_SECCOMP_FILTER_FLAG_TSYNC = 1
_SECCOMP_RET_KILL_PROCESS = 0x80000000
_SECCOMP_RET_EPERM = 0x00050001
_SECCOMP_RET_ALLOW = 0x7FFF0000

_BPF_LOAD_WORD = 0x20
_BPF_JUMP_EQUAL = 0x15
_BPF_JUMP_ANY_BIT = 0x45
_BPF_RETURN = 0x06
# Offsets into struct seccomp_data
_DATA_NR = 0
_DATA_ARCH = 4
_DATA_ARG2_LOW = 32

_PROT_EXEC = 4
_CPU_LIMIT_S = 600


class SandboxError(RuntimeError):
    """Raised when the process cannot be locked down."""


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]


def _build_filter() -> bytes:
    def instruction(code: int, k: int, if_true: int = 0, if_false: int = 0) -> bytes:
        return struct.pack("HBBI", code, if_true, if_false, k)

    program = [
        instruction(_BPF_LOAD_WORD, _DATA_ARCH),
        instruction(_BPF_JUMP_EQUAL, _AUDIT_ARCH_X86_64, if_true=1),
        instruction(_BPF_RETURN, _SECCOMP_RET_KILL_PROCESS),
        instruction(_BPF_LOAD_WORD, _DATA_NR),
    ]
    for name, number in _ALLOWED_SYSCALLS.items():
        if name in _NO_EXEC_SYSCALLS:
            program += [
                instruction(_BPF_JUMP_EQUAL, number, if_false=4),
                instruction(_BPF_LOAD_WORD, _DATA_ARG2_LOW),
                instruction(_BPF_JUMP_ANY_BIT, _PROT_EXEC, if_false=1),
                instruction(_BPF_RETURN, _SECCOMP_RET_EPERM),
                instruction(_BPF_RETURN, _SECCOMP_RET_ALLOW),
            ]
        else:
            program += [
                instruction(_BPF_JUMP_EQUAL, number, if_false=1),
                instruction(_BPF_RETURN, _SECCOMP_RET_ALLOW),
            ]
    # Denied calls fail instead of killing the process, so that a harmless call made by some
    # other library version surfaces as an ordinary error.
    program.append(instruction(_BPF_RETURN, _SECCOMP_RET_EPERM))
    return b"".join(program)


def _install_landlock(libc: ctypes.CDLL) -> None:
    """Deny all file and TCP access; does nothing on kernels without Landlock."""
    abi = libc.syscall(_SYS_LANDLOCK_CREATE_RULESET, None, 0, 1)
    if abi < 1:
        return
    fs_access = (1 << 13) - 1
    for minimum_abi, right in ((2, 13), (3, 14), (5, 15)):  # refer, truncate, ioctl on devices
        if abi >= minimum_abi:
            fs_access |= 1 << right
    ruleset = struct.pack("Q", fs_access)
    if abi >= 4:
        ruleset += struct.pack("Q", 0b11)  # bind and connect TCP
    fd = libc.syscall(_SYS_LANDLOCK_CREATE_RULESET, ruleset, len(ruleset), 0)
    if fd < 0:
        raise SandboxError(f"Landlock ruleset failed: {os.strerror(ctypes.get_errno())}")
    try:
        if libc.syscall(_SYS_LANDLOCK_RESTRICT_SELF, fd, 0) != 0:
            raise SandboxError(f"Landlock failed: {os.strerror(ctypes.get_errno())}")
    finally:
        os.close(fd)


def lock_down() -> None:
    """Restrict this process to computing and using its open file descriptors.

    Everything the process needs (including Python modules) must be loaded beforehand.
    """
    if platform.machine() != "x86_64" or struct.calcsize("P") != 8:
        raise SandboxError(f"unsupported CPU architecture {platform.machine()!r}")

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (_CPU_LIMIT_S, _CPU_LIMIT_S))

    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise SandboxError(f"no_new_privs failed: {os.strerror(ctypes.get_errno())}")
    _install_landlock(libc)

    program = _build_filter()
    buffer = ctypes.create_string_buffer(program, len(program))
    fprog = _SockFprog(len(program) // 8, ctypes.addressof(buffer))
    if libc.syscall(
        _SYS_SECCOMP, _SECCOMP_SET_MODE_FILTER, _SECCOMP_FILTER_FLAG_TSYNC, ctypes.byref(fprog)
    ):
        raise SandboxError(f"seccomp failed: {os.strerror(ctypes.get_errno())}")
