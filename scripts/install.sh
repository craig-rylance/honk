#!/usr/bin/env bash
# Installer for Honk (Virtual Camera & Microphone Trigger System) on Ubuntu 24.04 LTS.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

USER_ONLY=0
SKIP_APT=0
NO_ENABLE=0
WITH_SAMPLE_ASSETS=0
FORCE_CONFIG=0
VIDEO_GROUP=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: scripts/install.sh [options]

Installs honk, honkd, PipeWire virtual mic config, systemd user unit, and
(unless --user-only) v4l2loopback kernel/udev configuration on Ubuntu 24.04 LTS.

Options:
  --user-only           Install only user-level files (no sudo, no apt, no /etc changes)
  --skip-apt            Skip apt package installation check during system install
  --no-enable           Do not restart PipeWire or enable/start systemd user units
  --with-sample-assets  Copy example demo.png and demo.wav into the assets directory
  --force-config        Overwrite existing ~/.config/honk/config.toml with example config
  --video-group         Add your user to the 'video' group, for headless use only (e.g. over SSH).
                        This gives all of your processes access to every camera at any time;
                        desktop sessions already get access through the udev rule.
  --dry-run             Print actions without modifying any files or services
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --user-only) USER_ONLY=1; shift ;;
        --skip-apt) SKIP_APT=1; shift ;;
        --no-enable) NO_ENABLE=1; shift ;;
        --with-sample-assets) WITH_SAMPLE_ASSETS=1; shift ;;
        --force-config) FORCE_CONFIG=1; shift ;;
        --video-group) VIDEO_GROUP=1; shift ;;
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
PW_CONF_DIR="$XDG_CONFIG_HOME/pipewire/pipewire.conf.d"
SYSTEMD_USER_DIR="$XDG_CONFIG_HOME/systemd/user"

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

warn() {
    printf 'WARNING: %s\n' "$*" >&2
}

install_system_packages() {
    local pkgs=(
        v4l2loopback-dkms
        v4l-utils
        pipewire
        pipewire-pulse
        pipewire-bin
        wireplumber
        pulseaudio-utils
        python3
        python3-numpy
        python3-pil
        ffmpeg
    )
    local missing=()
    for p in "${pkgs[@]}"; do
        if ! dpkg -s "$p" >/dev/null 2>&1; then
            missing+=("$p")
        fi
    done

    if [[ "${#missing[@]}" -eq 0 ]]; then
        info "All required Ubuntu system packages are already installed."
        return
    fi

    info "Installing missing system packages: ${missing[*]}"
    run sudo apt-get update
    run sudo apt-get install -y "${missing[@]}"
}

install_kernel_and_udev() {
    info "Installing v4l2loopback boot/modprobe/udev configuration into /etc..."
    run sudo install -Dm644 "$REPO_ROOT/config/modules-load.d/honk-v4l2.conf" /etc/modules-load.d/honk-v4l2.conf
    run sudo install -Dm644 "$REPO_ROOT/config/modprobe.d/honk-v4l2.conf" /etc/modprobe.d/honk-v4l2.conf
    run sudo install -Dm644 "$REPO_ROOT/config/udev/99-honk-v4l2.rules" /etc/udev/rules.d/99-honk-v4l2.rules

    run sudo udevadm control --reload-rules
    run sudo udevadm trigger --subsystem-match=video4linux || true

    if [[ "$VIDEO_GROUP" -eq 1 ]] && ! id -nG "$USER" | tr ' ' '\n' | grep -qx "video"; then
        info "Adding $USER to the 'video' group..."
        run sudo usermod -aG video "$USER"
        warn "Group membership change takes effect after logging out and back in."
    fi

    info "Loading v4l2loopback kernel module (/dev/video10)..."
    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run] sudo modprobe -r v4l2loopback || true; sudo modprobe v4l2loopback\n'
    else
        # Reload if already loaded without our options and not busy.
        if lsmod | grep -q '^v4l2loopback\b' && [[ ! -e /dev/video10 ]]; then
            sudo modprobe -r v4l2loopback || true
        fi
        if ! sudo modprobe v4l2loopback; then
            warn "Failed to load v4l2loopback. If UEFI Secure Boot is enabled, sign/enroll the DKMS MOK key (see README.md 'Secure Boot & MOK Enrollment')."
            return 1
        fi
    fi
}

install_python_package_and_launchers() {
    info "Installing honk Python package to $PKG_DIR and launchers to $BIN_DIR..."
    run mkdir -p "$PKG_DIR" "$BIN_DIR" "$ASSETS_DIR" "$HONK_CONF_DIR" "$PW_CONF_DIR" "$SYSTEMD_USER_DIR"

    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run] copy %s/src/honk -> %s/honk\n' "$REPO_ROOT" "$PKG_DIR"
        printf '[dry-run] write %s/honk and %s/honkd\n' "$BIN_DIR" "$BIN_DIR"
        return
    fi

    rm -rf "$PKG_DIR/honk"
    cp -R "$REPO_ROOT/src/honk" "$PKG_DIR/honk"
    find "$PKG_DIR/honk" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true

    cat > "$BIN_DIR/honk" <<EOF
#!/usr/bin/env python3
import sys
sys.path.insert(0, $(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$PKG_DIR"))
from honk.cli import main
raise SystemExit(main())
EOF
    chmod 0755 "$BIN_DIR/honk"

    cat > "$BIN_DIR/honkd" <<EOF
#!/usr/bin/env python3
import sys
sys.path.insert(0, $(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$PKG_DIR"))
from honk.daemon import main
raise SystemExit(main())
EOF
    chmod 0755 "$BIN_DIR/honkd"
}

PW_CONFIG_CHANGED=0

install_user_configs() {
    local pw_src="$REPO_ROOT/config/pipewire/99-honk-virtual-mic.conf"
    local pw_dst="$PW_CONF_DIR/99-honk-virtual-mic.conf"
    if [[ ! -f "$pw_dst" ]] || ! cmp -s "$pw_src" "$pw_dst"; then
        PW_CONFIG_CHANGED=1
        info "Installing PipeWire virtual mic config to $pw_dst..."
        run install -Dm644 "$pw_src" "$pw_dst"
    else
        info "PipeWire virtual mic config unchanged ($pw_dst)."
    fi

    info "Installing systemd user unit to $SYSTEMD_USER_DIR/honkd.service..."
    run install -Dm644 "$REPO_ROOT/systemd/honkd.service" "$SYSTEMD_USER_DIR/honkd.service"

    if [[ ! -f "$HONK_CONF_DIR/config.toml" || "$FORCE_CONFIG" -eq 1 ]]; then
        info "Installing example config to $HONK_CONF_DIR/config.toml..."
        run install -Dm644 "$REPO_ROOT/config/honk/config.example.toml" "$HONK_CONF_DIR/config.toml"
    else
        info "Keeping existing $HONK_CONF_DIR/config.toml (pass --force-config to overwrite)."
    fi

    if [[ "$WITH_SAMPLE_ASSETS" -eq 1 ]]; then
        info "Copying sample demo assets to $ASSETS_DIR..."
        if [[ -f "$REPO_ROOT/examples/assets/demo.png" ]]; then
            run install -Dm644 "$REPO_ROOT/examples/assets/demo.png" "$ASSETS_DIR/demo.png"
        fi
        if [[ -f "$REPO_ROOT/examples/assets/demo.wav" ]]; then
            run install -Dm644 "$REPO_ROOT/examples/assets/demo.wav" "$ASSETS_DIR/demo.wav"
        fi
    fi
}

pipewire_virtual_mic_ready() {
    command -v pactl >/dev/null 2>&1 \
        && pactl list sinks short 2>/dev/null | awk '{print $2}' | grep -qx "honk_audio_sink" \
        && pactl list sources short 2>/dev/null | awk '{print $2}' | grep -qx "honk_virtual_mic"
}

enable_user_services() {
    if [[ "$PW_CONFIG_CHANGED" -eq 1 ]] || ! pipewire_virtual_mic_ready; then
        info "Restarting PipeWire/WirePlumber user units to activate Honk Virtual Mic..."
        run systemctl --user restart pipewire.service pipewire-pulse.service wireplumber.service
        warn "PipeWire was restarted — if a browser is already open, restart it so it reconnects to audio devices."
    else
        info "Honk Virtual Mic is already active in PipeWire (skipping PipeWire restart to keep open browsers connected)."
    fi

    info "Reloading systemd user units and enabling/restarting honkd.service..."
    run systemctl --user daemon-reload
    run systemctl --user enable honkd.service
    run systemctl --user restart honkd.service
}

main() {
    if [[ "$USER_ONLY" -eq 0 ]]; then
        if [[ "$SKIP_APT" -eq 0 ]]; then
            install_system_packages
        fi
        install_kernel_and_udev
    else
        info "Running in --user-only mode (skipping apt and /etc v4l2loopback setup)."
    fi

    install_python_package_and_launchers
    install_user_configs

    if [[ "$NO_ENABLE" -eq 0 ]]; then
        enable_user_services
    else
        info "Skipping PipeWire restart and systemd --user enable (--no-enable)."
    fi

    case ":$PATH:" in
        *":$BIN_DIR:"*) ;;
        *)
            warn "$BIN_DIR is not currently in your PATH."
            printf 'Add this line to ~/.bashrc or ~/.profile:\n  export PATH="$HOME/.local/bin:$PATH"\n'
            ;;
    esac

    info "Installation complete! Run 'scripts/doctor.sh' or 'honk status' to verify your setup."
    info "To pass through your physical webcam & microphone, run 'honk select' (or 'honk devices')."
}

main
