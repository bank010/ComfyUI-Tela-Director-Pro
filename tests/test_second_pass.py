"""Exercise the Director's two-stage Tela requests without a GPU or model downloads."""

import json
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

pkg = types.ModuleType("tela_second_pass_test")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg

try:
    import torch
    from safetensors.torch import save_file
except ModuleNotFoundError:
    torch = None
else:
    from tela_second_pass_test.core import runner
    from tela_second_pass_test.core.worker import _build_options
    from tela_second_pass_test.nodes.director_nodes import TelaProDirector
    from tela_second_pass_test.nodes.second_pass import TelaProSecondPass


@unittest.skipIf(torch is None, "requires ComfyUI torch and safetensors")
class TestSecondPass(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        tok = root / "assets/qwen2-tokenizer"
        tok.mkdir(parents=True)
        (tok / "vocab.json").touch()
        self.model = root / "latent_upscale_models" / "h3_upscaler_lms.safetensors"
        self.model.parent.mkdir()
        save_file({"conv_in.weight": torch.zeros(32, 24, 3, 3, 3)}, str(self.model))
        folders = types.SimpleNamespace(
            get_filename_list=lambda kind: [self.model.name],
            get_full_path_or_raise=lambda kind, name: str(root / kind / name),
            get_temp_directory=lambda: str(root),
        )
        self.requests = []
        self.skip_lift = False
        for mock in (
            patch.dict(sys.modules, folder_paths=folders),
            patch.object(runner, "find_executable", return_value=root / "bin/tela"),
            patch.object(runner, "find_h3_library", return_value=root / "lib/libtela.so"),
            patch.object(runner, "resolve_from_comfy_objects", return_value=("m", "t", "v", "a", [])),
            patch.object(runner, "probe_abi_and_version", return_value=("0.5.26", 5)),
            patch.object(runner, "_run_worker", self.render),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def render(self, exe, manifest, path):
        # Emulate only native inference. The plugin builds the real options and media files.
        engine, segments = manifest["engine"], manifest["segments"]
        notes = runner._prepare_features(exe, engine, segments)
        for seg in segments:
            options = _build_options(engine, seg)
            w, h = seg["width"], seg["height"]
            guides = [np.load(g["npy"]).shape for g in seg["guides"]]
            self.requests.append(((w, h), options, guides))
            target = re.search(r":size=(\d+)x(\d+)", " ".join(options))
            if target and not self.skip_lift:
                w, h = map(int, target.groups())
            np.savez(seg["output_npz"], frames=np.zeros((seg["frames"], h, w, 3), dtype=np.uint8),
                     audio=np.empty((0, 2), dtype=np.float32), audio_rate=32000,
                     sample_ms=1, decode_ms=1, peak_bytes=0)
        return notes

    def build(self, mode="split", **changes):
        params = dict(mode=mode, upscaler=self.model.name, lowres_scale=.6, second_steps=2, denoise=.5)
        params.update(changes)
        return TelaProSecondPass().build(**params)[0]

    def direct(self, **changes):
        self.requests.clear()
        params = dict(model=1, clip=2, video_vae=3, audio_vae=4, width=320, height=224, task_type="ref2v",
                      sampler="euler", scheduler="default", steps=12, cfg=1, seed=42,
                      timeline_data=json.dumps([{"prompt": "boat", "frames": 5}]))
        params.update(changes)
        return TelaProDirector().run(**params)

    def test_optional_connection_and_off_keep_single_pass(self):
        socket = TelaProDirector.INPUT_TYPES()["optional"]["second_pass"]
        self.assertEqual(socket[0], TelaProSecondPass.RETURN_TYPES[0])
        self.direct()
        original, = self.requests
        self.assertEqual(original[0], (320, 224))
        self.assertFalse(any(o.startswith("latent-upscaler=") for o in original[1]))
        self.direct(second_pass=self.build("off", upscaler="none"))
        self.assertEqual(self.requests, [original])

    def test_split_uses_final_resolution_for_output_and_next_guide(self):
        timeline = json.dumps([{"prompt": prompt, "frames": 5} for prompt in ("boat", "rain")])
        images, _, _, _, count, report = self.direct(
            timeline_data=timeline, continuity="上一段尾部引导", second_pass=self.build(second_steps=6))
        self.assertEqual(count, 10)
        self.assertEqual(tuple(images.shape), (10, 224, 320, 3))
        self.assertIn("6+6", report)
        self.assertIn("192×128", report)
        self.assertNotIn("TaoMate", report)
        self.assertEqual([r[2] for r in self.requests], [[], [(5, 224, 320, 3)]])
        for size, options, _ in self.requests:
            self.assertEqual(size, (192, 128))
            self.assertIn("steps=12", options)
            self.assertIn(f"latent-upscaler={self.model}:6+6:size=320x224", options)

    def test_split_uses_actual_preset_or_external_sigma_count(self):
        sigmas = torch.tensor([1., .75, .5, 0.])
        for sampler, external, first in (("pika_6", None, 4), ("lightx2v_8", None, 6), ("pika_6", sigmas, 1)):
            with self.subTest(sampler=sampler, first=first):
                self.direct(sampler=sampler, sigmas=external, second_pass=self.build())
                options = self.requests[0][1]
                self.assertIn(f"latent-upscaler={self.model}:{first}+2:size=320x224", options)
                knots, = [o for o in options if o.startswith("knots=")]
                self.assertEqual(knots.count(","), first + 2)
        with self.assertRaises(ValueError):
            self.direct(sampler="pika_6", second_pass=self.build(second_steps=6))
        self.assertFalse(self.requests)

    def test_refine_adds_steps_and_same_size_needs_no_model(self):
        self.direct(second_pass=self.build("refine"))
        size, options, _ = self.requests[0]
        self.assertEqual(size, (192, 128))
        self.assertIn("steps=12", options)
        self.assertIn(f"latent-upscaler={self.model}:denoise=0.5:steps=2:size=320x224", options)
        self.model.unlink()
        self.direct(second_pass=self.build("same_size", upscaler="none", denoise=.3, second_steps=4))
        size, options, _ = self.requests[0]
        self.assertEqual(size, (320, 224))
        self.assertIn("latent-upscaler=none:denoise=0.3:steps=4", options)

    def test_spark_warmup_only_affects_stage_two(self):
        self.assertEqual(TelaProSecondPass.INPUT_TYPES()["optional"]["spark_warmup"][1]["default"], -1)
        self.direct(second_pass=self.build(spark_warmup=-1))
        self.assertFalse(any("spark-warmup" in opt for opt in self.requests[0][1]))
        for mode, fraction in (("split", 0), ("refine", .25), ("same_size", 1)):
            spec = self.build(mode, spark_warmup=fraction)
            with self.subTest(mode=mode), patch.object(runner, "probe_abi_and_version", return_value=("0.6.0", 5)):
                *_, report = self.direct(second_pass=spec)
                overrides = [opt for opt in self.requests[0][1] if "spark-warmup" in opt]
                self.assertEqual(len(overrides), 1)
                self.assertTrue(overrides[0].startswith("latent-upscaler="))
                self.assertTrue(overrides[0].endswith(f":spark-warmup={fraction:g}"))
                self.assertIn(f"Spark 预热 {fraction:g}", report)

    def test_spark_warmup_requires_060_even_when_disabling_warmup(self):
        with self.assertRaisesRegex(RuntimeError, r"0\.6\.0"):
            self.direct(second_pass=self.build(spark_warmup=0))
        self.assertFalse(self.requests)

    def test_invalid_spark_warmup_is_rejected(self):
        for warmup in (-2, -.5, 1.1, float("inf"), float("nan")):
            with self.subTest(value=warmup), self.assertRaisesRegex(ValueError, "spark_warmup"):
                self.build(spark_warmup=warmup)

    def test_conflicts_fail_before_sampling(self):
        for label, kwargs in (
            ("Spectral", dict(runtime_cfg={"spectral": "on"})),
            ("RefVSR", dict(runtime_cfg={"upscale": ("latent-upscaler=upsampler.safetensors:x2",)})),
            ("人物替换", dict(pins_cfg={"enabled": True})),
        ):
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, label):
                self.direct(second_pass=self.build(), **kwargs)
            self.assertFalse(self.requests)

    def test_incompatible_upscalers_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "H3"):
            self.build(upscaler="none")
        for tensors in (
            {"conv_in.weight": torch.zeros(32, 4, 3, 3, 3)},
            {"conv_in.weight": torch.zeros(32, 24, 3, 3, 3), "spatial_residual.depthwise.weight": torch.zeros(1)},
        ):
            save_file(tensors, str(self.model))
            for mode in ("split", "refine"):
                with self.subTest(mode=mode, keys=list(tensors)), self.assertRaises(ValueError):
                    self.build(mode)

    def test_old_runtime_rejects_new_refine_syntax(self):
        with patch.object(runner, "probe_abi_and_version", return_value=("0.5.24", 5)):
            for mode in ("refine", "same_size"):
                with self.subTest(mode=mode), self.assertRaisesRegex(RuntimeError, "0.5.26"):
                    self.direct(second_pass=self.build(mode))
                self.assertFalse(self.requests)

    def test_missing_high_resolution_output_is_not_silently_accepted(self):
        self.skip_lift = True
        with self.assertRaisesRegex(RuntimeError, "320×224"):
            self.direct(second_pass=self.build())
