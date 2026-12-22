"""CPU regression tests for the real worker callback and preview transport."""
import ctypes as c
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import preview, worker
from runtime import c_abi


class TestPreview(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.progress = Path(temp.name) / "progress.json"
        self.writer = preview.PreviewWriter(self.progress)
        self.state = {}

    def test_x0_rgb_is_owned_throttled_and_refreshed_across_segments(self):
        pixels = np.full((32, 1024, 3), 222, np.uint8)
        ev = c_abi.ProgressEvent(stage=4, decoded_rgb=pixels.ctypes.data_as(c_abi.RGB),
                                 decoded_h=32, decoded_w=1024, is_device=1)
        with self.writer.lock:
            self.writer.capture(ev, 1)
            self.assertFalse(self.writer.path.exists())
        with patch.object(preview.time, "monotonic", return_value=1.0):
            self.writer.capture(ev, 1)
            pixels.fill(11)
            self.writer.capture(ev, 1)
            kind, image, limit = preview.read_preview(self.progress, self.state)
            self.assertEqual((kind, image.size, limit), ("JPEG", (512, 16), 512))
            self.assertEqual(image.getpixel((0, 0)), (222, 222, 222))
            self.assertIsNone(preview.read_preview(self.progress, self.state))
            self.writer.capture(ev, 2)
            image = preview.read_preview(self.progress, self.state)[1]
            self.assertEqual(image.getpixel((0, 0)), (11, 11, 11))

    def test_middle_latent_on_host_and_device(self):
        latent = np.arange(24 * 3 * 2 * 4, dtype=np.float32).reshape(24, 3, 2, 4)
        ev = c_abi.ProgressEvent(stage=4, latent_channels=24, video_t=3, video_h=2, video_w=4,
                                 denoised=latent.ctypes.data_as(c.POINTER(c.c_float)), cuda_stream=123)
        np.testing.assert_array_equal(preview._middle_frame(ev), latent[:, 1])
        driver = Mock()
        driver.cuStreamSynchronize.return_value = 0

        def copy_plane(dest, src, n):
            c.memmove(dest, src, n)
            return 0

        driver.cuMemcpyDtoH_v2.side_effect = copy_plane
        ev.is_device = 1
        with patch.object(preview, "_cuda_driver", return_value=driver):
            self.writer.capture(ev, 1)
            driver.cuStreamSynchronize.assert_called_once_with(123)
            np.testing.assert_array_equal(np.load(self.writer.path), latent[:, 1])
        factors = np.zeros((24, 3), np.float32)
        factors[0, 0] = .125
        fmt = SimpleNamespace(latent_rgb_factors=factors, latent_rgb_factors_bias=[0, 0, -1])
        module = SimpleNamespace(MiniMaxH3Video=fmt)
        with patch.dict(sys.modules, {"comfy.latent_formats": module}):
            image = preview.read_preview(self.progress, self.state)[1]
            self.assertEqual(image.size, (4, 2))
            self.assertEqual(image.getpixel((0, 0)), (255, 127, 0))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires ComfyUI torch")
    def test_new_preview_sent_even_if_integer_progress_has_not_changed(self):
        pkg = ModuleType("tela_preview_test")
        pkg.__path__ = [str(ROOT)]
        events = []
        bar = SimpleNamespace(update_absolute=lambda value, total, preview=None: events.append((value, total, preview)))
        modules = {pkg.__name__: pkg, "comfy.utils": SimpleNamespace(ProgressBar=lambda total: bar)}
        with patch.dict(sys.modules, modules):
            from tela_preview_test.core import runner
            self.progress.write_text(json.dumps(dict(segment=2, segments=3, percent=50)))
            runner._update_progress(self.progress, self.state)
            pixels = np.full((2, 3, 3), 42, np.uint8)
            ev = c_abi.ProgressEvent(stage=4, decoded_rgb=pixels.ctypes.data_as(c_abi.RGB),
                                     decoded_h=2, decoded_w=3)
            self.writer.capture(ev, 2)
            runner._update_progress(self.progress, self.state)
            runner._update_progress(self.progress, self.state)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0], (150, 300, None))
        self.assertEqual(events[1][:2], (150, 300))
        self.assertEqual(events[1][2][1].getpixel((0, 0)), (42, 42, 42))

    def test_skip_invalid_events_and_recover_from_cuda_error(self):
        ev = c_abi.ProgressEvent(stage=4, latent_channels=24, video_t=1, video_h=1, video_w=1,
                                 denoised=c.cast(1, c.POINTER(c.c_float)), is_device=1)
        driver = Mock()
        driver.cuStreamSynchronize.return_value = 1
        with patch.object(preview, "_cuda_driver", return_value=driver), patch("sys.stderr"):
            self.writer.capture(ev, 1)
            driver.cuMemcpyDtoH_v2.assert_not_called()
            ev.stage = 3
            self.writer.capture(ev, 2)
            ev.stage, ev.latent_channels = 4, 32
            self.writer.capture(ev, 3)
            driver.cuStreamSynchronize.assert_called_once()
            self.assertIsNone(preview.read_preview(self.progress, self.state))
            self.writer.path.write_bytes(b"truncated")
            self.assertIsNone(preview.read_preview(self.progress, self.state))

    def test_worker_propagates_preview_option_and_degrades_on_old_library(self):
        for mode, modern in (("linear", True), ("on", True), ("off", True), ("linear", False)):
            with self.subTest(mode=mode, modern=modern):
                lib = SimpleNamespace(h3_open_ex=Mock(return_value=1), h3_close=Mock(), h3_set_progress=Mock())
                if modern:
                    lib.tela_get_preview_frames = Mock()
                pixels = np.full((2, 2, 3), 42, np.uint8)

                def render(*args):
                    cb = lib.h3_open_ex.call_args.args[2]
                    ev = c_abi.ProgressEvent(stage=4, decoded_rgb=pixels.ctypes.data_as(c_abi.RGB),
                                             decoded_h=2, decoded_w=2)
                    cb(None, c.byref(ev))
                    return 0

                lib.h3_render = render
                seg = dict(prompt="test", width=32, height=32, frames=5, seed=1, output_npz="unused")
                cfg = dict(checkpoint="model", text_encoder="text", tokenizer="tok", vram_budget="auto",
                           sampler="euler", steps=12, step_cache_thresh=0.25, preview=mode)
                job = dict(library="mock", engine=cfg, progress_file=str(self.progress), segments=[seg])
                manifest = self.progress.with_name("job.json")
                manifest.write_text(json.dumps(job))
                ci = (lib, 5, c_abi.InputsV5, c_abi.PictureV5, c_abi.GuideVideoV5)
                with patch.object(worker, "load_h3_library", return_value=ci), patch.object(worker, "_save_output"):
                    worker._run_job(manifest)
                expected = "off" if not modern else ("on:fps=6" if mode == "on" else mode)
                self.assertIn(f"preview={expected}".encode(), lib.h3_open_ex.call_args.args[0])
                self.assertTrue(self.progress.exists())
                self.assertEqual(self.writer.path.exists(), expected != "off")
                self.writer.path.unlink(missing_ok=True)
