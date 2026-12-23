"""Isolated installation and uninstallation tests in a temporary HOME."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INSTALL_SH = REPO_ROOT / "scripts" / "install.sh"
UNINSTALL_SH = REPO_ROOT / "scripts" / "uninstall.sh"


class TestInstallUninstallIsolated(unittest.TestCase):
    def test_user_install_execution_preserve_config_and_uninstall(self) -> None:
        with tempfile.TemporaryDirectory(prefix="honk-inst-test-") as tmp:
            home = Path(tmp) / "home"
            rt = Path(tmp) / "run"
            home.mkdir()
            rt.mkdir(mode=0o700)

            env = os.environ.copy()
            env["HOME"] = str(home)
            env["XDG_CONFIG_HOME"] = str(home / ".config")
            env["XDG_DATA_HOME"] = str(home / ".local" / "share")
            env["XDG_RUNTIME_DIR"] = str(rt)
            env.pop("PYTHONPATH", None)
            env.pop("HONK_SOCKET", None)
            env.pop("HONK_CONFIG", None)

            # 1. Dry-run makes zero filesystem changes.
            dry = subprocess.run(
                [str(INSTALL_SH), "--user-only", "--no-enable", "--with-sample-assets", "--dry-run"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(dry.returncode, 0, dry.stderr)
            self.assertFalse((home / ".local" / "bin" / "honk").exists())

            # 2. Real user-only install into isolated HOME.
            inst = subprocess.run(
                [str(INSTALL_SH), "--user-only", "--no-enable", "--with-sample-assets"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(inst.returncode, 0, f"{inst.stdout}\n{inst.stderr}")

            honk_bin = home / ".local" / "bin" / "honk"
            honkd_bin = home / ".local" / "bin" / "honkd"
            conf_file = home / ".config" / "honk" / "config.toml"
            pw_file = home / ".config" / "pipewire" / "pipewire.conf.d" / "99-honk-virtual-mic.conf"
            unit_file = home / ".config" / "systemd" / "user" / "honkd.service"
            demo_png = home / ".local" / "share" / "honk" / "assets" / "demo.png"
            demo_wav = home / ".local" / "share" / "honk" / "assets" / "demo.wav"

            for p in (honk_bin, honkd_bin, conf_file, pw_file, unit_file, demo_png, demo_wav):
                self.assertTrue(p.exists(), f"Missing installed file: {p}")

            # 3. Re-running install preserves user edits to config.toml.
            sentinel = "\n# user-custom-sentinel\n"
            conf_file.write_text(conf_file.read_text(encoding="utf-8") + sentinel, encoding="utf-8")
            inst2 = subprocess.run(
                [str(INSTALL_SH), "--user-only", "--no-enable"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(inst2.returncode, 0, inst2.stderr)
            self.assertIn("user-custom-sentinel", conf_file.read_text(encoding="utf-8"))

            # 4. Run the ACTUAL installed honkd and honk launchers from ~/.local/bin.
            #    Point audio player to /bin/true so host PipeWire is untouched.
            sock = rt / "honk.sock"
            custom_cfg = home / ".config" / "honk" / "test_run.toml"
            custom_cfg.write_text(
                f"""
[video]
device = "null"
width = 160
height = 90
fps = 30

[audio]
player = "true"
""",
                encoding="utf-8",
            )
            daemon_proc = subprocess.Popen(
                [str(honkd_bin), "--config", str(custom_cfg)],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                deadline = time.monotonic() + 4.0
                while not sock.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(sock.exists(), f"Installed honkd did not bind {sock}")

                lst = subprocess.run(
                    [str(honk_bin), "list"], env=env, capture_output=True, text=True, check=False
                )
                self.assertEqual(lst.returncode, 0, lst.stderr)
                self.assertIn("demo", lst.stdout)

                # Verify SIGHUP hot-reloads newly added assets cleanly.
                import signal
                from PIL import Image

                Image.new("RGB", (64, 36), (0, 255, 0)).save(
                    home / ".local" / "share" / "honk" / "assets" / "added_via_hup.png"
                )
                daemon_proc.send_signal(signal.SIGHUP)
                deadline_hup = time.monotonic() + 2.0
                found_hup = False
                while time.monotonic() < deadline_hup:
                    lst2 = subprocess.run(
                        [str(honk_bin), "list"], env=env, capture_output=True, text=True, check=False
                    )
                    if "added_via_hup" in lst2.stdout:
                        found_hup = True
                        break
                    time.sleep(0.05)
                self.assertTrue(found_hup, "SIGHUP did not hot-reload new asset")

                # Verify installed launcher exits in < 50 ms on trigger.
                t0 = time.perf_counter()
                trig = subprocess.run(
                    [str(honk_bin), "demo"], env=env, capture_output=True, text=True, check=False
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(trig.returncode, 0, trig.stderr)
                self.assertLess(elapsed_ms, 50.0, f"Installed honk took {elapsed_ms:.1f} ms")
            finally:
                daemon_proc.terminate()
                daemon_proc.wait(timeout=3.0)

            # 5. Uninstall without --purge-data removes binaries/unit/PipeWire config, keeps config/assets.
            uninst = subprocess.run(
                [str(UNINSTALL_SH), "--user-only", "--no-systemd"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(uninst.returncode, 0, uninst.stderr)
            self.assertFalse(honk_bin.exists())
            self.assertFalse(honkd_bin.exists())
            self.assertFalse(pw_file.exists())
            self.assertFalse(unit_file.exists())
            self.assertTrue(conf_file.exists())
            self.assertTrue(demo_png.exists())

            # 6. Uninstall with --purge-data removes config & assets cleanly.
            uninst_purge = subprocess.run(
                [str(UNINSTALL_SH), "--user-only", "--no-systemd", "--purge-data"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(uninst_purge.returncode, 0, uninst_purge.stderr)
            self.assertFalse(conf_file.exists())
            self.assertFalse(demo_png.exists())

    def test_video_group_membership_is_opt_in(self) -> None:
        for args, expected in (([], False), (["--video-group"], True)):
            dry = subprocess.run(
                [str(INSTALL_SH), "--dry-run", "--skip-apt", "--no-enable", *args],
                env={**os.environ, "USER": "nobody"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(dry.returncode, 0, dry.stderr)
            self.assertEqual("usermod" in dry.stdout, expected)


if __name__ == "__main__":
    unittest.main()
