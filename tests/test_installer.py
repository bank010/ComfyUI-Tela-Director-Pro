"""Exercise both sides of the Tela 0.5.20 library rename without CUDA or a network."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from subprocess import CompletedProcess
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime import installer as rt  # noqa: E402


class TestInstaller(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for mock in (
            patch.dict(os.environ, TELA_EXECUTABLE="", TELA_CUDA=""),
            patch.object(rt.platform, "machine", return_value="x86_64"),
            patch.object(rt.sys, "platform", "linux"),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def make_linux_package(self, name, library):
        path = self.root / name
        with tarfile.open(path, "w:gz") as tf:
            for entry in ("bin/tela", f"lib/{library}", *rt.REQUIRED_COMMON_FILES):
                tf.addfile(tarfile.TarInfo(entry))
        return path

    def test_windows_new_and_legacy_archives(self):
        with patch.object(rt.sys, "platform", "win32"):
            for dll, cuda in (("h3.dll", "cu128"), ("tela.dll", "cu134")):
                path = self.root / f"tela-windows-x86_64-{cuda}.zip"
                with zipfile.ZipFile(path, "w") as zf:
                    for entry in ("bin/tela.exe", f"bin/{dll}", *rt.REQUIRED_COMMON_FILES):
                        zf.writestr(f"wrapped/{entry}", "")
                dest = rt.install_runtime(self.root, cuda_variant=cuda, offline_only=True)
                self.assertTrue(rt.is_runtime_complete(dest))
                self.assertEqual(rt.find_h3_library(rt.find_executable(self.root)), dest / "bin" / dll)

    def test_windows_legacy_alias_and_ffmpeg_path(self):
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        for name in ("tela.exe", "h3.dll", "tela.dll"):
            (bin_dir / name).touch()
        exe = bin_dir / "tela.exe"
        shim = str(self.root / "ffmpeg shim")
        with patch.object(rt.sys, "platform", "win32"):
            self.assertEqual(rt.find_h3_library(exe), bin_dir / "tela.dll")
            env = rt.subprocess_env(exe, extra_bin_dirs=(shim,))
            self.assertEqual(env["PATH"].split(os.pathsep)[:2], [str(bin_dir), shim])

    def test_probe_uses_shared_abi_binding_when_cli_version_is_missing(self):
        self.make_linux_package("tela-linux-x86_64.tar.gz", "libtela.so")
        dest = rt.install_runtime(self.root, cuda_variant="cu128", offline_only=True)
        with patch.object(rt.subprocess, "run", return_value=CompletedProcess([], 0, "", "")), \
             patch("runtime.c_abi.load_h3_library", return_value=(object(), 5, None, None, None)) as load:
            self.assertEqual(rt.probe_abi_and_version(dest / "bin/tela"), ("unknown", 5))
            load.assert_called_once_with(dest / "lib/libtela.so")

    def test_cuda_driver_and_offline_archive_selection(self):
        old = self.make_linux_package("tela-linux-x86_64.tar.gz", "libh3.so")
        self.make_linux_package("tela-linux-x86_64-cu134.tar.gz", "libtela.so")
        for smi, expected in (("CUDA Version: 12.8", "libh3.so"), ("CUDA UMD Version: 13.0", "libtela.so")):
            with patch.object(rt.subprocess, "check_output", return_value=smi):
                rt.install_runtime(self.root, cuda_variant=rt.choose_cuda_variant("auto"))
                exe = rt.find_executable(self.root)
                self.assertEqual(rt.find_h3_library(exe).name, expected)
        old.unlink()
        self.assertIsNone(rt.install_runtime(self.root, cuda_variant="cu128", offline_only=True))
        with patch.dict(os.environ, TELA_CUDA="cu134"):
            self.assertEqual(rt.choose_cuda_variant(), "cu134")
            self.assertEqual(rt.choose_cuda_variant("cu128"), "cu128")

    def test_online_upgrade_and_import_afterwards(self):
        stale = self.make_linux_package("tela-linux-x86_64.tar.gz", "libh3.so")
        # A copied archive can be newer than the activation marker.
        future = stale.stat().st_mtime + 86400
        os.utime(stale, (future, future))
        previous = rt.install_runtime(self.root, cuda_variant="cu128", offline_only=True)
        data = self.make_linux_package("test.tar.gz", "libtela.so").read_bytes()
        asset = "tela-linux-x86_64-cu128.tar.gz"

        def download(url, path):
            self.assertTrue(url.endswith(f"/v0.5.24/{path.name}"))
            if path.name == "SHA256SUMS.txt":
                path.write_text(f"{hashlib.sha256(data).hexdigest()}  {asset}\n", encoding="utf-8")
            else:
                self.assertEqual(path.name, asset)
                path.write_bytes(data)

        with patch.object(rt, "_latest_release_tag", return_value="v0.5.24"), \
             patch.object(rt, "_download_file", side_effect=download) as fetch:
            dest = rt.install_runtime(self.root, upgrade=True, cuda_variant="cu128")
            self.assertEqual(rt.find_executable(self.root), dest / "bin/tela")
            self.assertTrue(previous.is_dir())
            self.assertEqual(rt.install_runtime(self.root, version="0.5.24", cuda_variant="cu128"), dest)
            self.assertEqual(rt.install_runtime(self.root, offline_only=True, cuda_variant="cu128"), dest)
            self.assertEqual(fetch.call_count, 2)
            # A replacement archive with an older timestamp must still be noticed.
            os.utime(stale, (1, 1))
            replacement = rt.install_runtime(self.root, offline_only=True, cuda_variant="cu128")
            self.assertNotEqual(replacement, dest)
            self.assertEqual(rt.find_h3_library(rt.find_executable(self.root)).name, "libh3.so")

    def test_bad_checksum_and_version_keep_existing_installation(self):
        self.make_linux_package("tela-linux-x86_64.tar.gz", "libh3.so")
        previous = rt.install_runtime(self.root, cuda_variant="cu128", offline_only=True)
        with patch.object(rt, "_download_file", side_effect=lambda _, path: path.write_text(
            "0" * 64 + "  tela-linux-x86_64-cu128.tar.gz\n", encoding="utf-8"
        )):
            with self.assertRaisesRegex(RuntimeError, "SHA256"):
                rt.install_runtime(self.root, version="v0.5.24", cuda_variant="cu128", upgrade=True)
            with self.assertRaises(ValueError):
                rt.install_runtime(self.root, version="v0.5.24/../../elsewhere", cuda_variant="cu128")
        self.assertEqual(rt.find_executable(self.root), previous / "bin/tela")

    def test_unsafe_links_and_paths(self):
        archive = self.root / "bad.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            link = tarfile.TarInfo("lib/escape")
            link.type = tarfile.SYMTYPE
            link.linkname = "../../elsewhere"
            tf.addfile(link)
        with self.assertRaises(RuntimeError):
            rt._safe_extract_tar(archive, self.root)
        archive = self.root / "bad.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr(r"bin\..\..\escape", "")
        with self.assertRaises(RuntimeError):
            rt._safe_extract_zip(archive, self.root)

    def test_doctor_distinguishes_kernel_support_from_cuda_detection(self):
        self.make_linux_package("tela-linux-x86_64-cu128.tar.gz", "libtela.so")
        rt.install_runtime(self.root, cuda_variant="cu128", offline_only=True)
        for abi, kernel, support, ready in (
            (5, True, "supported", True),
            (5, False, "no_kernel_image", False),
            (4, True, "unsupported", False),
            (6, True, "supported", False),
        ):
            report = {
                "ok": False, "version": "0.5.24", "abi_version": abi,
                "gpu": {"ok": True, "kernel_image_ok": kernel, "support": support},
                "build": {"cuda_toolkit": "12.8"},
            }
            with patch.object(rt.subprocess, "run", return_value=CompletedProcess([], 1, json.dumps(report))) as run:
                status = rt.check_runtime_status(self.root)
                self.assertEqual(status["runtime_ready"], ready)
                self.assertIn("libtela.so", status["status"])
                self.assertIn("CUDA 12.8", status["status"])
                run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
