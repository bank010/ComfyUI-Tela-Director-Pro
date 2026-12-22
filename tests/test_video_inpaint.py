"""Check native H3 inpaint media and worker settings without loading a model."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

pkg = types.ModuleType("tela_inpaint_test")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from tela_inpaint_test.core import runner
    from tela_inpaint_test.core.worker import _build_options
    from tela_inpaint_test.nodes.video_inpaint import TelaProVideoInpaint


@unittest.skipIf(torch is None, "requires ComfyUI torch")
class TestVideoInpaint(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        tok = root / "assets/qwen2-tokenizer"
        tok.mkdir(parents=True)
        (tok / "vocab.json").touch()
        for mock in (
            patch.object(runner, "_choose_work_root", return_value=root),
            patch.object(runner, "find_executable", return_value=root / "bin/tela"),
            patch.object(runner, "find_h3_library", return_value=root / "lib/libtela.so"),
            patch.object(runner, "resolve_from_comfy_objects", return_value=("m", "t", "v", "a", [])),
            patch.object(runner, "probe_abi_and_version", return_value=("0.5.26", 5)),
            patch.object(runner, "_run_worker", self.render),
        ):
            mock.start()
            self.addCleanup(mock.stop)
        self.images = torch.randint(0, 256, (6, 63, 94, 3)).float() / 255
        self.mask = torch.zeros(16, 16)
        self.mask[:8] = 1

    def paint(self, **changes):
        params = dict(model=1, clip=2, video_vae=3, audio_vae=4, images=self.images,
                      mask=self.mask, prompt="a paper boat", frame_rate=30)
        params.update(changes)
        return TelaProVideoInpaint().run(**params)

    def render(self, exe, manifest, path):
        # Simulate identity inference, using the actual files the worker would read.
        engine, segments = manifest["engine"], manifest["segments"]
        notes = runner._prepare_features(exe, engine, segments)
        seg, = segments
        self.options = _build_options(engine, seg)
        self.seg = seg
        h, w = seg["height"], seg["width"]

        def decode(filename):
            data = subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-i", filename,
                                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            return np.frombuffer(data, dtype=np.uint8).reshape(-1, h, w, 3)

        self.canvas = decode(seg["canvas"])
        self.mask_rgb = decode(seg["mask"].split(":grow=")[0])
        np.savez(seg["output_npz"], frames=self.canvas, latent=np.ones((24, 1, h // 16, w // 16)),
                 audio=np.empty((0, 2), dtype=np.float32), audio_rate=32000, sample_ms=1, decode_ms=1, peak_bytes=0)
        return notes

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs FFmpeg")
    def test_static_mask_and_audio_passthrough(self):
        audio = {"waveform": torch.randn(1, 2, 9600), "sample_rate": 48000}
        out, sound, latent, fps, count, report = self.paint(
            grow_px=4, feather_px=9, audio=audio, cfg=2, negative_prompt="blur",
            video_options={"preview": "linear", "negative_prompt": "other"})
        self.assertEqual((fps, count), (30, 6))
        torch.testing.assert_close(out, self.images)
        self.assertIs(sound, audio)
        self.assertTrue(latent["samples"].all())
        self.assertIn("94×63", report)
        self.assertEqual(self.canvas.shape, (22, 64, 96, 3))
        np.testing.assert_array_equal(self.canvas[-1, -1, -1], self.canvas[5, 62, 93])
        self.assertEqual(self.mask_rgb.shape, (1, 64, 96, 3))
        self.assertEqual(self.mask_rgb[0, 0, 0].tolist(), [255, 255, 255])
        self.assertEqual(self.mask_rgb[0, -1, -1].tolist(), [0, 0, 0])
        self.assertEqual(self.seg["prompt_neg"], "blur")
        self.assertTrue(self.seg["mask"].endswith("mask.png:grow=4:feather=9"))
        for option in ("canvas=" + self.seg["canvas"], "mask=" + self.seg["mask"], "audio=none",
                       "denoise=0.85", "diff-diffusion=auto", "preview=linear"):
            self.assertIn(option, self.options)
        self.assertNotIn("facefix=on", self.options)
        self.assertFalse(Path(self.seg["canvas"]).exists())

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs FFmpeg")
    def test_per_frame_soft_mask_and_silence(self):
        mask = torch.linspace(0, 1, 6).reshape(-1, 1, 1).expand(6, 63, 94)
        _, audio, _, _, _, _ = self.paint(mask=mask, cfg=2, video_options={"negative_prompt": "glare"},
                                          denoise=0.6, diff_diffusion="on")
        self.assertEqual(self.seg["prompt_neg"], "glare")
        self.assertTrue(self.seg["mask"].endswith("mask.mkv"))
        self.assertEqual(self.mask_rgb[:, 0, 0, 0].tolist(), [0, 51, 102, 153, 204, 255] + [255] * 16)
        self.assertIn("diff-diffusion=on", self.options)
        self.assertIn("denoise=0.6", self.options)
        self.assertEqual(tuple(audio["waveform"].shape), (1, 2, 6400))
        self.assertFalse(audio["waveform"].any())

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs FFmpeg")
    def test_aligned_video_uses_exact_frame_count(self):
        images = self.images[:5, :32, :64].contiguous()
        out, _, _, fps, count, report = self.paint(images=images, mask=self.mask[None], frame_rate=23.976)
        self.assertEqual(self.seg["frames"], 5)
        self.assertEqual((fps, count), (23.976, 5))
        self.assertEqual(self.canvas.shape, images.shape)
        torch.testing.assert_close(out, images)
        self.assertNotIn("补边", report)

    def test_invalid_inputs_fail_before_sampling(self):
        for changes in (
            dict(images=self.images[:1]), dict(images=self.images[..., :2]), dict(frame_rate=0),
            dict(mask=torch.ones(3, 10, 10)), dict(mask=torch.zeros(1, 8, 8)), dict(denoise=0),
            dict(cfg=2), dict(runtime_cfg={"upscale": ("upscaler=foo",)}), dict(runtime_cfg={"spectral": "on"}),
            dict(video_options={"controlnet": {}}), dict(video_options={"extend": {}}),
        ):
            with self.subTest(changes=list(changes)), self.assertRaises(ValueError):
                self.paint(**changes)
