#!/usr/bin/env bash
# Uninstaller for Honk (Virtual Camera & Microphone Trigger System).
set -euo pipefail

REMOVE_SYSTEM=0
NO_SYSTEMD=0
PURGE_DATA=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: scripts/uninstall.sh [options]

Removes user-level honk binaries, PipeWire drop-in, and systemd user service.
Your ~/.config/honk/config.toml and ~/.local/share/honk/assets/ are preserved
unless --purge-data is specified.

Options:
  --system       Also remove /etc/modules-load.d, /etc/modprobe.d, and /etc/udev rules (uses sudo)
  --user-only    Remove only user-level files (default)
  --no-systemd   Skip systemctl --user stop/disable/restart calls
  --purge-data   Also delete ~/.config/honk and ~/.local/share/honk/assets
  --dry-run      Print actions without deleting anything
  -h, --help     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --system) REMOVE_SYSTEM=1; shift ;;
        --user-only) REMOVE_SYSTEM=0; shift ;;
        --no-systemd) NO_SYSTEMD=1; shift ;;
        --purge-data) PURGE_DATA=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-$HOME/.config}"
XDG_DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
BIN_DIR="$HOME/.local/bin"
PKG_DIR="$XDG_DATA_HOME/honk/pkg"
ASSETS_DIR="$XDG_DATA_HOME/honk/assets"
HONK_CONF_DIR="$XDG_CONFIG_HOME/honk"
PW_CONF="$XDG_CONFIG_HOME/pipewire/pipewire.conf.d/99-honk-virtual-mic.conf"
UNIT_FILE="$XDG_CONFIG_HOME/systemd/user/honkd.service"

run() {
    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run] %s\n' "$*"
    else
        "$@"
    fi
}

info() {
    printf '==> %s\n' "$*"
}

if [[ "$NO_SYSTEMD" -eq 0 ]]; then
    info "Stopping and disabling honkd.service..."
    run systemctl --user disable --now honkd.service 2>/dev/null || true
fi

info "Removing user binaries, package files, systemd unit, and PipeWire drop-in..."
run rm -f "$BIN_DIR/honk" "$BIN_DIR/honkd" "$UNIT_FILE" "$PW_CONF"
run rm -rf "$PKG_DIR"

if [[ "$PURGE_DATA" -eq 1 ]]; then
    info "Purging $HONK_CONF_DIR and $ASSETS_DIR..."
    run rm -rf "$HONK_CONF_DIR" "$ASSETS_DIR"
    run rmdir "$XDG_DATA_HOME/honk" 2>/dev/null || true
else
    info "Preserved $HONK_CONF_DIR and $ASSETS_DIR (use --purge-data to remove)."
fi

if [[ "$NO_SYSTEMD" -eq 0 ]]; then
    run systemctl --user daemon-reload || true
    info "Restarting PipeWire/WirePlumber user units to remove virtual mic node..."
    run systemctl --user restart pipewire.service pipewire-pulse.service wireplumber.service || true
fi

if [[ "$REMOVE_SYSTEM" -eq 1 ]]; then
    info "Removing /etc v4l2loopback configuration..."
    run sudo rm -f /etc/modules-load.d/honk-v4l2.conf \
                   /etc/modprobe.d/honk-v4l2.conf \
                   /etc/udev/rules.d/99-honk-v4l2.rules
    run sudo udevadm control --reload-rules || true
    run sudo modprobe -r v4l2loopback 2>/dev/null || true
fi

info "Uninstall complete."
