#!/usr/bin/env bash
# Read-only environment diagnostic tool for Honk on Ubuntu 24.04 LTS.
set -uo pipefail

PASS=0
WARN=0
FAIL=0

ok()   { PASS=$((PASS + 1)); printf '[ OK ] %s\n' "$*"; }
warn() { WARN=$((WARN + 1)); printf '[WARN] %s\n' "$*"; }
fail() { FAIL=$((FAIL + 1)); printf '[FAIL] %s\n' "$*"; }

VIDEO_DEV="${HONK_VIDEO_DEVICE:-/dev/video10}"
AUDIO_SINK="${HONK_AUDIO_SINK:-honk_audio_sink}"
AUDIO_MIC="${HONK_AUDIO_SOURCE:-honk_virtual_mic}"
XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-$HOME/.config}"

printf '=== Honk Environment Doctor ===\n\n'

# 1. Python & libraries
if command -v python3 >/dev/null 2>&1; then
    py_ver="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
    if python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)'; then
        ok "Python $py_ver (>= 3.12)"
    else
        fail "Python $py_ver found, but >= 3.12 is required"
    fi
else
    fail "python3 not found"
fi

if python3 -c 'import numpy, PIL' 2>/dev/null; then
    ok "Python dependencies available (numpy, Pillow)"
else
    fail "Missing Python dependencies (install: sudo apt install python3-numpy python3-pil)"
fi

# 2. v4l2loopback & /dev/video10
if lsmod | grep -q '^v4l2loopback\b'; then
    ok "Kernel module v4l2loopback is loaded"
else
    fail "Kernel module v4l2loopback is NOT loaded"
    if command -v mokutil >/dev/null 2>&1 && mokutil --sb-state 2>/dev/null | grep -qi "SecureBoot enabled"; then
        warn "UEFI Secure Boot is enabled — ensure v4l2loopback DKMS module is signed/enrolled via MOK"
    fi
fi

if [[ -c "$VIDEO_DEV" ]]; then
    if [[ -r "$VIDEO_DEV" && -w "$VIDEO_DEV" ]]; then
        ok "Virtual camera node $VIDEO_DEV exists and is readable/writable"
    else
        fail "$VIDEO_DEV exists but lacks RW permissions for $USER (install config/udev/99-honk-v4l2.rules, or for headless use add your user to the 'video' group)"
    fi
else
    fail "Virtual camera node $VIDEO_DEV does not exist"
fi

if command -v v4l2-ctl >/dev/null 2>&1; then
    if v4l2-ctl --list-devices 2>/dev/null | grep -q "Honk Virtual Camera"; then
        ok "v4l2-ctl sees 'Honk Virtual Camera'"
    else
        warn "v4l2-ctl did not report 'Honk Virtual Camera' label (check /etc/modprobe.d/honk-v4l2.conf)"
    fi
else
    warn "v4l2-ctl not installed (install: sudo apt install v4l-utils)"
fi

# 3. PipeWire & Virtual Mic
if command -v pw-play >/dev/null 2>&1; then
    ok "pw-play available ($(command -v pw-play))"
else
    fail "pw-play not found (install: sudo apt install pipewire-bin)"
fi

if command -v pw-loopback >/dev/null 2>&1; then
    ok "pw-loopback available ($(command -v pw-loopback)) for physical mic passthrough"
else
    warn "pw-loopback not found (install: sudo apt install pipewire-bin for physical mic passthrough)"
fi

if command -v pactl >/dev/null 2>&1; then
    if pactl list sinks short 2>/dev/null | awk '{print $2}' | grep -qx "$AUDIO_SINK"; then
        ok "PipeWire target sink '$AUDIO_SINK' is active"
    else
        fail "PipeWire target sink '$AUDIO_SINK' not found (check $XDG_CONFIG_HOME/pipewire/pipewire.conf.d/99-honk-virtual-mic.conf)"
    fi
    if pactl list sources short 2>/dev/null | awk '{print $2}' | grep -qx "$AUDIO_MIC"; then
        ok "PipeWire virtual mic source '$AUDIO_MIC' is active"
    else
        fail "PipeWire virtual mic source '$AUDIO_MIC' not found"
    fi
else
    warn "pactl not installed (install: sudo apt install pulseaudio-utils)"
fi

if command -v ffmpeg >/dev/null 2>&1; then
    ok "ffmpeg available (physical camera passthrough & extra audio format fallback)"
else
    warn "ffmpeg not installed (required for physical camera passthrough; install: sudo apt install ffmpeg)"
fi

# 4. honk/honkd binaries & daemon
if [[ -x "$HOME/.local/bin/honk" && -x "$HOME/.local/bin/honkd" ]]; then
    ok "Launchers installed at $HOME/.local/bin/{honk,honkd}"
else
    fail "Launchers missing in $HOME/.local/bin (run scripts/install.sh)"
fi

if command -v honk >/dev/null 2>&1; then
    ok "honk is on PATH ($(command -v honk))"
else
    warn "honk is not on PATH (add \$HOME/.local/bin to PATH)"
fi

if [[ -f "$XDG_CONFIG_HOME/systemd/user/honkd.service" ]]; then
    ok "systemd user unit installed at $XDG_CONFIG_HOME/systemd/user/honkd.service"
else
    warn "systemd user unit not installed"
fi

if command -v systemctl >/dev/null 2>&1; then
    if systemctl --user is-active --quiet honkd.service 2>/dev/null; then
        ok "honkd.service is active"
    else
        warn "honkd.service is not active (start with: systemctl --user enable --now honkd.service)"
    fi
fi

if [[ -x "$HOME/.local/bin/honk" ]]; then
    if "$HOME/.local/bin/honk" status >/dev/null 2>&1; then
        ok "honk status reports HEALTHY"
    else
        warn "honk status reported not running or degraded (run 'honk status' for details)"
    fi
fi

printf '\nSummary: %d passed, %d warnings, %d failed\n' "$PASS" "$WARN" "$FAIL"
[[ "$FAIL" -eq 0 ]]
