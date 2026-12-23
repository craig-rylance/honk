# honk — Virtual Camera & Microphone Trigger System (Ubuntu 24.04)

`honk` is a persistent user-session daemon (`honkd`) and fast CLI client (`honk`) for **Ubuntu 24.04 LTS** that exposes a virtual webcam (**Honk Virtual Camera**, `/dev/video10`) and a virtual microphone (**Honk Virtual Mic**, PipeWire) to desktop and browser applications.

When triggered via the CLI (`honk <asset_name>`) or a mapped keyboard shortcut / macro pad button, `honkd`:

1. Continuously passes through your chosen **physical webcam** (or a static `idle_color` / `idle_image` when none is selected) to `/dev/video10`, and on trigger immediately overlays the asset's image at **100% opacity** and smoothly alpha-fades it back to the live camera (or idle frame) over **1.0 second**.
2. Continuously mixes your chosen **physical microphone** (optional) into **Honk Virtual Mic** (with zero voice echo to your speakers) and simultaneously plays the paired sound effect on **both** **Honk Virtual Mic** and your **default sound output** so you hear it too (configurable via `audio.monitor`).
3. Immediately preempts any in-progress fade and sound effect if you trigger another asset mid-fade.

---

## Architecture

```text
+-----------------------+       Unix Domain Socket        +------------------------------------+
|  Trigger Layer        |   ($XDG_RUNTIME_DIR/honk.sock)  |  Daemon (systemd --user: honkd)    |
|  - `honk image1`      | ------------------------------> |  - Command Parser & Asset Resolver |
|  - `honk select`      |                                 |  - Preemption & Fade State Machine |
|  - Desktop Hotkey     |                                 +-----------------+------------------+
+-----------------------+                                                   |
                                                           Simultaneous Trigger (t = 0.0s)
                                                   +------------------------+------------------------+
                                                   |                                                 |
                                                   v                                                 v
+---------------------------------+  (optional)   +---------------------------------+   +---------------------------------+
| Physical Webcam (/dev/video0)   | ------------> |  Video Engine (Continuous 30fps)|   |  Audio Engine + Mic Passthrough |
| via ffmpeg low-latency capture  |               |  - Live camera or idle frame    |   |  - pw-play (sound effects)      |
+---------------------------------+               |  - t=0.0s: 100% opacity overlay |   |  - pw-loopback (physical mic)   |
                                                  |  - t=0.0->1.0s: alpha fade-out  |   |  - pw-play -> honk_audio_sink   |
                                                  +----------------+----------------+   |             + default output    |
                                                                   |                    |  - pw-loopback -> honk_audio_sink|
                                                                   |                    +----------------+----------------+
                                                                   |                                     |
                                                                   v                                     v
                                                  +---------------------------------+   +---------------------------------+
                                                  |  /dev/video10 (v4l2loopback)    |   |  PipeWire Loopback Virtual Mic  |
                                                  |  "Honk Virtual Camera"          |   |  - Sink:   honk_audio_sink      |
                                                  +---------------------------------+   |  - Source: honk_virtual_mic     |
                                                                                        |            ("Honk Virtual Mic") |
                                                                                        +---------------------------------+
```

---

## Requirements

- **OS:** Ubuntu 24.04 LTS (kernel 6.8+, PipeWire + WirePlumber default audio stack)
- **Python:** 3.12+ (Ubuntu 24.04 default)
- **System packages:**
  - `v4l2loopback-dkms`, `v4l-utils`
  - `pipewire`, `pipewire-pulse`, `pipewire-bin`, `wireplumber`, `pulseaudio-utils`
  - `python3`, `python3-numpy`, `python3-pil`
  - `ffmpeg` *(required for physical webcam passthrough and non-native audio formats like `.m4a`/`.aac`)*

---

## Quick Start (Automated Install)

Clone the repository and run the installer (it installs missing Ubuntu packages, configures `/dev/video10` + PipeWire virtual mic + `honkd.service`, copies the demo asset, and starts the service):

```bash
git clone https://github.com/craig-rylance/honk.git
cd honk

# Preview every step first (optional):
./scripts/install.sh --with-sample-assets --dry-run

# Run full installation:
./scripts/install.sh --with-sample-assets
```

Ensure `~/.local/bin` is on your `PATH` (Ubuntu adds it automatically on login if `~/.local/bin` existed; for the current shell run `export PATH="$HOME/.local/bin:$PATH"`), choose your physical webcam and microphone, then verify and trigger:

```bash
honk select             # interactively pick your physical webcam & mic (optional)
./scripts/doctor.sh
honk status
honk list
honk demo
```

> **Secure Boot note:** If your machine has UEFI Secure Boot enabled and `modprobe v4l2loopback` fails with `Key was rejected by service`, see [Secure Boot & MOK Enrollment](#secure-boot--mok-enrollment) below.

---

## Step-by-Step Manual Setup (Ubuntu 24.04 LTS)

If you prefer to install and inspect each component manually instead of running `scripts/install.sh`, follow these steps in order.

### 1. Install System Dependencies

```bash
sudo apt-get update
sudo apt-get install -y \
  v4l2loopback-dkms \
  v4l-utils \
  pipewire \
  pipewire-pulse \
  pipewire-bin \
  wireplumber \
  pulseaudio-utils \
  python3 \
  python3-numpy \
  python3-pil \
  ffmpeg
```

### 2. Configure the Virtual Camera (`v4l2loopback` → `/dev/video10`)

Install the persistent kernel module loader, module options, and udev permission rule from [config/](./config):

```bash
sudo install -Dm644 config/modules-load.d/honk-v4l2.conf /etc/modules-load.d/honk-v4l2.conf
sudo install -Dm644 config/modprobe.d/honk-v4l2.conf /etc/modprobe.d/honk-v4l2.conf
sudo install -Dm644 config/udev/99-honk-v4l2.rules /etc/udev/rules.d/99-honk-v4l2.rules
```

Reload udev so the rule gives your desktop session access to the virtual camera:

```bash
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=video4linux
```

> **Headless use only:** without an active desktop session (e.g. over SSH), also run `sudo usermod -aG video "$USER"` and log in again (or pass `--video-group` to `install.sh`). This gives every process you run access to all cameras at any time, so skip it on a normal desktop. To undo it, run `sudo gpasswd -d "$USER" video`.

Load the kernel module now and verify `/dev/video10`:

```bash
sudo modprobe v4l2loopback
v4l2-ctl --list-devices
ls -l /dev/video10
```

Expected output includes:

```text
Honk Virtual Camera (platform:v4l2loopback-000):
	/dev/video10
```

> **Why `exclusive_caps=1`?** Chromium, Chrome, Firefox, Electron apps (Discord, Slack, Teams), and OBS only enumerate a `v4l2loopback` node as a capture camera when `exclusive_caps=1` is set and a producer (`honkd`) actively holds the output stream open.

#### Secure Boot & MOK Enrollment

If UEFI Secure Boot is enabled (`mokutil --sb-state`), Ubuntu's kernel requires third-party DKMS modules to be signed by an enrolled Machine Owner Key (MOK):

1. Check if a signed distro package exists for your exact running kernel:
   ```bash
   apt-cache pkgnames | grep "v4l2loopback-$(uname -r)"
   ```
   If available, installing it avoids manual MOK enrollment.
2. Otherwise, enroll the DKMS MOK generated by Ubuntu's `dkms` package:
   ```bash
   sudo mokutil --import /var/lib/shim-signed/mok/MOK.der
   ```
   Set a one-time enrollment password, reboot, choose **Enroll MOK → Continue → Yes** in the blue MOK Manager screen, and boot back into Ubuntu. `v4l2loopback` will then load cleanly at boot via `/etc/modules-load.d/honk-v4l2.conf`.

### 3. Configure the PipeWire Virtual Microphone

Install the PipeWire user drop-in ([config/pipewire/99-honk-virtual-mic.conf](./config/pipewire/99-honk-virtual-mic.conf)):

```bash
install -Dm644 config/pipewire/99-honk-virtual-mic.conf \
  ~/.config/pipewire/pipewire.conf.d/99-honk-virtual-mic.conf
```

This uses PipeWire's `libpipewire-module-loopback` to create:
- Playback sink **`honk_audio_sink`** (target for `honkd` audio playback)
- Virtual microphone source **`honk_virtual_mic`** (displayed as **Honk Virtual Mic** in apps/browsers)
- Both configured with `priority.session = 0` and `priority.driver = 0` so WirePlumber never switches your default desktop speakers or physical microphone.

Restart your user PipeWire/WirePlumber services and verify:

```bash
systemctl --user restart pipewire.service pipewire-pulse.service wireplumber.service
pactl list sinks short | grep honk_audio_sink
pactl list sources short | grep honk_virtual_mic
```

### 4. Install `honk` and `honkd`

**Option A — Fast zero-venv user install (recommended, matches `systemd/honkd.service`):**

```bash
./scripts/install.sh --user-only --no-enable --with-sample-assets
```

This installs the package to `~/.local/share/honk/pkg/honk`, places lightweight executable launchers in `~/.local/bin/honk` and `~/.local/bin/honkd`, and copies the example configuration to `~/.config/honk/config.toml` (without overwriting an existing config).

**Option B — Isolated virtual environment / `pipx`:**

```bash
python3 -m venv --system-site-packages ~/.local/share/honk/venv
~/.local/share/honk/venv/bin/pip install --no-deps --no-build-isolation .
mkdir -p ~/.local/bin
ln -sf ~/.local/share/honk/venv/bin/honk ~/.local/bin/honk
ln -sf ~/.local/share/honk/venv/bin/honkd ~/.local/bin/honkd
```

Make sure `~/.local/bin` is on your `PATH`:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

### 5. Configure Assets & `~/.config/honk/config.toml`

Copy [config/honk/config.example.toml](./config/honk/config.example.toml) to `~/.config/honk/config.toml` (already done if you used `install.sh`) and place your assets in `~/.local/share/honk/assets/`.

#### Convention-Based Discovery (Zero Config Needed)

Drop matching image and audio files into `~/.local/share/honk/assets/`:

```text
~/.local/share/honk/assets/
├── demo.png
├── demo.wav
├── party.gif
├── party.mp3
└── reaction.jpg   # visual-only assets work too
```

- Supported image extensions (priority order): `.png`, `.gif`, `.jpg`, `.jpeg`, `.webp`.
  - **Animated `.gif` and animated `.webp`:** Frames, per-frame timings, disposal modes, transparency, and loop counts are pre-decoded and animate smoothly at 30 fps over your live webcam or idle background—including during the fade-out. Set `hold_duration_ms = "auto"` (globally or per asset) to automatically hold an animated GIF for one full loop before fading out, or set an explicit millisecond value (e.g. `hold_duration_ms = 2000`).
  - PNG/GIF/WebP alpha transparency is composited cleanly over your live webcam or idle background; EXIF orientation is respected for static images.
- Supported native audio extensions: `.wav`, `.flac`, `.ogg`, `.mp3` (plus `.opus`, `.aiff`; other formats like `.m4a`/`.aac` automatically decode via `ffmpeg` when installed).

#### Explicit Mapping & Per-Asset Overrides (`config.toml`)

```toml
[daemon]
asset_cache_mb = 512        # memory budget for decoded images (see below)

[video]
device = "/dev/video10"
input_device = ""           # optional physical camera (e.g. "/dev/v4l/by-id/..." or "/dev/video0")
input_mode = "on-demand"    # "on-demand" (LED off when unused) or "always"
input_format = "auto"       # "auto", "mjpeg", or "yuyv422"
input_fit_mode = "cover"    # "cover", "contain", or "stretch"
width = 1280
height = 720
fps = 30
pixel_format = "YUYV"       # "YUYV" or "RGB24"
idle_color = "#000000"      # fallback background when no physical camera is active
# idle_image = "idle.png"   # optional static idle background image
fit_mode = "contain"        # "contain" (letterbox), "cover" (crop), "stretch"

[audio]
target = "honk_audio_sink"
source = "honk_virtual_mic"
input_source = ""           # optional physical PipeWire mic mixed into Honk Virtual Mic
monitor = true              # also play triggered sounds on your default sound output
# monitor_target = ""       # optional explicit sink for local monitoring (default = system default)
# monitor_volume = 0.8      # optional separate volume for local speakers
latency_ms = 20
default_volume = 1.0
preempt = true

[fade]
hold_duration_ms = 0        # time at 100% opacity before fading out (ms, or "auto" = 1 GIF loop)
duration_ms = 1000          # fade-out duration (ms)
curve = "linear"            # "linear", "ease-out", or "ease-in-out"
audio_cut_on_fade = false

[assets.image1]
image = "image1.png"
audio = "image1.wav"
hold_duration_ms = 500      # optional per-asset hold time before fade (ms or "auto")
fade_duration_ms = 1000
fade_curve = "linear"
volume = 1.0
audio_cut_on_fade = false
```

Images are resized and converted to YUYV/RGB24 in the background after startup and `honk reload` (or `SIGHUP`), without interrupting the camera feed. This keeps trigger latency near zero and idle CPU near 0%.

- Decoded images share a memory budget (`daemon.asset_cache_mb`, default 512). Once it is full, remaining images are decoded on first use and replace the least recently used ones. Such a trigger starts its image and sound together as soon as decoding finishes (typically about 100 ms for a photo, up to several seconds for a large animation).
- A single animation may use up to half of the budget. Longer or larger ones play at a reduced frame rate with their total duration unchanged (a warning is logged).
- Reloading only re-reads files that changed. An image that turns out to be corrupt while decoding is moved to the errors shown by `honk list`.

### 6. Enable & Start the `systemd --user` Service

Install [systemd/honkd.service](./systemd/honkd.service):

```bash
install -Dm644 systemd/honkd.service ~/.config/systemd/user/honkd.service
systemctl --user daemon-reload
systemctl --user enable --now honkd.service
```

Check service health and logs:

```bash
systemctl --user status honkd.service
honk status
journalctl --user -u honkd.service -f
```

---

## Choosing Your Physical Camera & Microphone

By default, `honk` outputs a solid black idle frame on **Honk Virtual Camera** and sound effects only on **Honk Virtual Mic**. To use your real webcam and real microphone as the live base inputs (so triggered PNGs overlay and fade back onto your live webcam, and your voice mixes cleanly with sound effects on calls):

### List Available Physical Devices

```bash
honk devices
```

This lists all physical V4L2 capture cameras (showing pixel formats like `[MJPG, YUYV]` vs greyscale IR sensors `[GREY]`, plus reboot-stable `/dev/v4l/by-id/...` paths) and all physical PipeWire microphone sources (marking your `[default]` mic), while automatically filtering out UVC metadata nodes, PipeWire sink monitors, and Honk's own virtual devices.

### Interactive Selection (Recommended)

```bash
honk select
```

Pick your camera and microphone by number (or `0` to disable passthrough, or press `Enter` to keep your current choice). `honk select`:
- Saves `video.input_device` (preferring the reboot-stable `/dev/v4l/by-id/...` symlink so USB renumbering never breaks your selection) and `audio.input_source` into `~/.config/honk/config.toml` (a symlinked config is updated at its target, and file permissions are kept).
- Automatically reloads a running `honkd` so the new physical camera and microphone switch **live without dropping `/dev/video10` or restarting your video call**.

### Non-Interactive Selection

```bash
# Select by device index from `honk devices`:
honk select --camera 1 --mic 1

# Select by explicit device path / PipeWire node name:
honk select \
  --camera /dev/v4l/by-id/usb-Wistron_Tech._Inc._Dell_Webcam_WB3023_...-video-index0 \
  --mic alsa_input.usb-0c76_USB_PnP_Audio_Device-00.mono-fallback

# Automatically pick the first RGB camera and default physical mic:
honk select --camera auto --mic auto

# Disable passthrough (return to static idle frame / sound effects only):
honk select --camera none --mic none
```

- **On-demand camera privacy (LED off when idle):** By default (`video.input_mode = "on-demand"`), `honkd` watches `/dev/video10` via Linux `inotify` and **only opens your physical webcam while a browser or app is actively using Honk Virtual Camera**. Once you close the browser/call, `honkd` closes the physical camera ~1 second later so your webcam indicator light turns off while keeping `/dev/video10` ready for the next call. (Set `input_mode = "always"` in `config.toml` if you prefer keeping the webcam warm continuously.)
- **Transparent PNG overlays:** Images with transparency (such as `demo.png`) composite directly over your live webcam feed, keeping your live video visible around the graphic while it fades out.
- **Unplug/reconnect resilience:** If a USB webcam or mic is temporarily busy or unplugged, `honkd` falls back cleanly to `idle_color`/`idle_image` without dropping `/dev/video10` and reconnects automatically. A camera that stays connected but stops delivering frames is restarted after 2 seconds.
- **Loopback & echo safety:** `honk` prevents selecting `/dev/video10`, `honk_virtual_mic`, or `honk_audio_sink.monitor` as inputs, and runs `pw-loopback` with `node.dont-reconnect=true` so your physical microphone never echoes to your desktop speakers (only triggered sound effects are monitored locally when `audio.monitor = true`).

---

## CLI Usage

```bash
honk <asset_name>           # Trigger an asset (exits < 50 ms)
honk trigger <asset_name>   # Explicit form (works even if an asset is named 'list' or 'status')
honk list                   # List all loaded configured and discovered assets
honk list --json            # Machine-readable asset list
honk devices                # List available physical cameras and microphones
honk devices --json         # Machine-readable device list
honk select                 # Interactively pick physical camera & microphone inputs
honk select --camera ... --mic ...  # Non-interactive physical input selection
honk reload                 # Reload config.toml, assets, and physical inputs live
honk status                 # Check daemon, /dev/video10, PipeWire, and passthrough health
honk status --json          # Machine-readable health output
```

`honk status` is safe to poll from a status bar: PipeWire health is checked in the background and reused for 3 seconds.

Exit codes:
- `0`: Success (and healthy for `honk status`)
- `1`: Unknown asset, daemon not running, IPC error, or degraded health on `honk status`
- `2`: Invalid CLI arguments

---

## Keyboard Shortcuts & Macro Pad / Stream Deck Integration

### GNOME Desktop Custom Keyboard Shortcuts

1. Open **Settings → Keyboard → View and Customize Shortcuts → Custom Shortcuts**.
2. Click **+** to add a shortcut:
   - **Name:** `Honk Demo`
   - **Command:** `/home/<your-username>/.local/bin/honk demo` *(use the full absolute path because GNOME desktop launchers may not include `~/.local/bin` in `PATH`)*
   - **Shortcut:** Press your desired hotkey (e.g., `Ctrl+Alt+H` or a dedicated macro key).

### Physical Macro Pads / Stream Decks

Configure each physical button to execute:

```text
/home/<your-username>/.local/bin/honk <asset_name>
```

Because `honk` only imports Python's standard library and sends a single line over `$XDG_RUNTIME_DIR/honk.sock`, rapid repeated presses complete in well under 50 ms and preempt cleanly.

---

## Browser & Conferencing App Validation

1. Start a local static server from the repository root (browsers require `localhost` or HTTPS for `getUserMedia`):
   ```bash
   python3 -m http.server 8765 --bind 127.0.0.1
   ```
2. Open **http://127.0.0.1:8765/examples/webrtc-test.html** in Chrome or Firefox.
3. Click **Start Preview** and grant camera/microphone permissions. The page automatically selects **Honk Virtual Camera** and **Honk Virtual Mic**.
4. In a terminal, run:
   ```bash
   honk demo
   ```
5. Verify:
   - **Video:** `HONK!` appears immediately at 100% opacity and fades smoothly to black over 1.0 second.
   - **Audio:** The Virtual Mic VU meter deflects immediately in sync with frame 0, and you hear `demo.wav` on your default speakers/headphones (unless you set `monitor = false` in `config.toml`), while your own voice from a selected physical mic is **not** echoed back to your speakers.
   - **Preemption:** Running `honk demo` twice within 0.3 seconds immediately restarts both the fade and audio cleanly.
6. In **Google Meet, Discord, Slack, Zoom, Teams, or OBS**, select:
   - Camera: **Honk Virtual Camera**
   - Microphone: **Honk Virtual Mic**

---

## Reboot Persistence Verification

After rebooting Ubuntu 24.04 and logging into your desktop session, all three layers should initialize automatically with no manual commands:

```bash
./scripts/doctor.sh
honk status
```

Verify:
1. `/dev/video10` exists (`Honk Virtual Camera`) via `/etc/modules-load.d/honk-v4l2.conf` and `/etc/modprobe.d/honk-v4l2.conf`.
2. `honk_audio_sink` and `honk_virtual_mic` exist via `~/.config/pipewire/pipewire.conf.d/99-honk-virtual-mic.conf`.
3. `honkd.service` is active via `systemctl --user is-active honkd.service`.

---

## Troubleshooting

| Symptom | Cause & Fix |
|---|---|
| `modprobe v4l2loopback` fails (`Key was rejected by service`) | UEFI Secure Boot is enabled and the DKMS module is unsigned. Follow [Secure Boot & MOK Enrollment](#secure-boot--mok-enrollment). |
| `Permission denied opening /dev/video10` | Install [config/udev/99-honk-v4l2.rules](./config/udev/99-honk-v4l2.rules) and reload udev. If you changed `card_label` in `/etc/modprobe.d/honk-v4l2.conf`, change the name in the rule too. For headless use, see [step 2](#2-configure-the-virtual-camera-v4l2loopback--devvideo10). |
| `honkd` is killed for running out of memory, or `honk list` shows `decoder crashed (SIGKILL)` | The service exceeded `MemoryMax=3G` in `honkd.service`. If you raised `daemon.asset_cache_mb`, raise the limit as well with `systemctl --user edit honkd`. |
| `honk list` shows `the decoder sandbox could not be set up` | Images are only decoded inside a sandbox, which needs an x86-64 CPU and a kernel with seccomp. See [Security](#security). |
| Image reported as `exceeds the limit` or `cannot identify image file` | See the limits under [Security](#security). Resize the image, or convert it to PNG, GIF, JPEG, or WebP. |
| Browser does not list `Honk Virtual Camera` | Confirm `exclusive_caps=1` in `/etc/modprobe.d/honk-v4l2.conf` and confirm `honkd.service` is running (browsers hide `exclusive_caps=1` nodes until a writer opens them). |
| Browser microphone list is empty / `Requested device not found` | If `pipewire` / `pipewire-pulse` was restarted while the browser was already open, Chromium/Firefox can lose its PulseAudio audio connection until restarted. Quit and reopen your browser (and verify `honk status` shows `Audio: OK`). |
| `honk status` reports `sink=honk_audio_sink(MISSING)` or `mic=honk_virtual_mic(MISSING)` | Confirm `~/.config/pipewire/pipewire.conf.d/99-honk-virtual-mic.conf` is installed and run `systemctl --user restart pipewire pipewire-pulse wireplumber`. |
| Audio fails silently on virtual mic | `honkd` launches the virtual-mic `pw-play` stream with `-P '{ node.dont-reconnect = true }'` so missing virtual nodes fail cleanly instead of double-playing on speakers. Check `honk status` and `journalctl --user -u honkd`. |
| `honk: command not found` | Add `export PATH="$HOME/.local/bin:$PATH"` to `~/.bashrc` or invoke `~/.local/bin/honk` directly. |
| Changed video resolution/format in `config.toml` | Run `systemctl --user restart honkd.service` (`honk reload` hot-reloads assets, fade settings, idle image, and audio settings without breaking active camera consumers). |

---

## Security

- **`config.toml` is trusted.** Settings such as `audio.player`, `audio.loopback_bin`, and `video.input_device` can run programs, so keep the file writable only by you.
- **Images and audio may be untrusted, within limits.** Images must be PNG, GIF, JPEG, or WebP by content (not just by extension), at most 64 megapixels, and animations at most 10,000 frames and 2,000 megapixels in total. Audio decoded through `ffmpeg` cannot reference other files or URLs. Keep Pillow and `ffmpeg` up to date (`sudo apt upgrade`).
- **Images are decoded in separate sandboxed processes.** Each image gets a fresh process that cannot open files, devices, or sockets, start programs, or affect other processes (seccomp, plus Landlock where the kernel supports it). A malicious image can at worst control how it looks itself. If a decoder crashes, hangs for 60 seconds, or runs out of memory, only that image fails, with the reason shown by `honk list`. Without a working sandbox (currently on any CPU other than x86-64), images are refused, while camera and microphone passthrough keep working.
- **Audio files are not sandboxed this way.** `ffmpeg` and `pw-play` have no network access but can read your files, so be careful with sound files from untrusted sources.
- **The systemd unit is sandboxed.** `honkd` and its child processes have no network access, cannot gain privileges, and are limited to 3 GB of memory. A remote PipeWire/PulseAudio server (`PULSE_SERVER=tcp:...`) therefore does not work under the unit. Inspect it with `systemd-analyze --user security honkd.service`.
- **The control socket is private** (mode `0600`). It lives in `$XDG_RUNTIME_DIR`, or in `~/.cache/honk` if there is no runtime directory.

---

## Running the Isolated Test Suite

All tests run in isolated temporary directories (and an isolated private PipeWire session with host hardware monitors disabled) without modifying your system:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

---

## Uninstallation

Remove user-level binaries, PipeWire virtual mic drop-in, and systemd unit (preserving your `config.toml` and assets):

```bash
./scripts/uninstall.sh
```

To also remove `/etc` v4l2loopback configuration and purge your config/assets:

```bash
./scripts/uninstall.sh --system --purge-data
```

