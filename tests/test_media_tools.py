"""Keep the runtime check and worker on the same media tools, including on older Tela."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

pkg = types.ModuleType("tela_media_test")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg
from tela_media_test.io_lib import media_tools as media
from tela_media_test.nodes import runtime_nodes as nodes


class TestMediaTools(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "tools with spaces"
        self.root.mkdir()
        self.ffmpeg = self.tool("ffmpeg")
        self.ffprobe = self.tool("ffprobe")
        env = patch.dict(os.environ, PATH=str(self.root), TELA_FFMPEG="", TELA_FFPROBE="", TELA_EXECUTABLE="")
        env.start()
        self.addCleanup(env.stop)

    def tool(self, name):
        exe = self.root / (name + (".exe" if os.name == "nt" else ""))
        exe.write_text(name)
        exe.chmod(0o755)
        return str(exe)

    @staticmethod
    def probe(argv, **kwargs):
        tool = Path(argv[0]).read_text()
        return subprocess.CompletedProcess(argv, 0, stdout=f"{tool} version 7.1 test build\n")

    def test_override_and_independent_path_lookup(self):
        explicit = self.tool("custom")
        Path(explicit).write_text("ffmpeg")
        with patch.dict(os.environ, TELA_FFMPEG=explicit), patch.object(subprocess, "run", side_effect=self.probe) as run:
            status = media.media_tool_status()
        self.assertEqual([c.args[0] for c in run.call_args_list],
                         [[explicit, "-version"], [self.ffprobe, "-version"]])
        self.assertIn(f"FFmpeg 7.1 可用 · {explicit}", status)
        self.assertIn(f"FFprobe 7.1 可用 · {self.ffprobe}", status)

    def test_imageio_and_sibling(self):
        imageio = types.SimpleNamespace(get_ffmpeg_exe=lambda: self.ffmpeg)
        with patch.dict(os.environ, PATH=""), patch.dict(sys.modules, imageio_ffmpeg=imageio):
            self.assertEqual(media.find_ffmpeg(), self.ffmpeg)
            self.assertEqual(media.find_ffprobe(), self.ffprobe)

    def test_invalid_override_does_not_hide_probe_or_force_install(self):
        engine = dict(runtime_ready=True, status="Tela OK")
        with patch.dict(os.environ, TELA_FFMPEG="relative/invalid"), \
             patch.object(subprocess, "run", side_effect=self.probe), \
             patch.object(nodes, "check_runtime_status", return_value=engine), \
             patch.object(nodes, "install_runtime") as install:
            result = nodes.TelaProCheckRuntime().check()
            install.assert_not_called()
        ready, message = result["result"]
        self.assertTrue(ready)
        self.assertEqual(result["ui"]["text"], [message])
        self.assertIn("TELA_FFMPEG", message)
        self.assertIn("relative/invalid", message)
        self.assertIn("FFprobe 7.1 可用", message)

    def test_missing_probe_shows_fallback_and_repair_guidance(self):
        Path(self.ffprobe).unlink()
        with patch.object(subprocess, "run", side_effect=self.probe):
            status = media.media_tool_status()
        self.assertIn("FFmpeg 7.1 可用", status)
        self.assertIn("FFprobe 未找到", status)
        self.assertIn("TELA_FFPROBE", status)
        self.assertEqual("Python" in status, os.name != "nt")

    def test_broken_binaries_and_install_failure_reported_together(self):
        probes = [subprocess.TimeoutExpired("ffmpeg", 4),
                  subprocess.CompletedProcess([], 0, stdout="ffmpeg version 8.0")]
        with patch.object(subprocess, "run", side_effect=probes), \
             patch.object(nodes, "check_runtime_status", return_value=dict(runtime_ready=False, status="missing")), \
             patch.object(nodes, "install_runtime", side_effect=RuntimeError("offline")):
            ready, message = nodes.TelaProCheckRuntime().check()["result"]
        self.assertFalse(ready)
        for detail in ("offline", "检测超时", "未返回 ffprobe 版本", self.ffmpeg, self.ffprobe):
            self.assertIn(detail, message)

    def test_custom_tools_on_legacy_worker_path(self):
        try:
            from tela_media_test.io_lib.media_io import ensure_ffmpeg_shim_dir
        except ModuleNotFoundError as exc:
            if exc.name == "torch":
                self.skipTest("requires ComfyUI torch")
            raise
        shim = self.root / "_bin"
        self.assertIsNone(ensure_ffmpeg_shim_dir(shim))
        custom = self.tool("custom")
        with patch.dict(os.environ, TELA_FFPROBE=custom):
            self.assertEqual(ensure_ffmpeg_shim_dir(shim), str(shim))
        self.assertEqual((shim / Path(self.ffprobe).name).read_text(), "custom")
