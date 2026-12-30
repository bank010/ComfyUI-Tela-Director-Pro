"""Exercise native continuation, video options and output trimming at the worker boundary."""

from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

pkg = types.ModuleType("tela_video_options_test")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from tela_video_options_test.core import runner
    from tela_video_options_test.core.plan import ShotSpec, TimelineLayout
    from tela_video_options_test.core.worker import _build_options
    from tela_video_options_test.io_lib import media_io
    from tela_video_options_test.nodes.video_options import TelaProExtend, TelaProNegativePrompt, TelaProPreview


@unittest.skipIf(torch is None, "requires torch")
class VideoOptionsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        tok = root / "assets/qwen2-tokenizer"
        tok.mkdir(parents=True)
        (tok / "vocab.json").touch()
        self.requests = []
        self.frames = []
        self.latent_tails = []
        self.shots = [ShotSpec(i, "boat", "keep" if i == 1 else "", f, i == 2, "ref2v")
                      for i, f in enumerate([39, 56, 5], 1)]
        self.layout = TimelineLayout(32, 32, 32, 24., True, 22, "tail_guide")
        for mock in (
            patch.object(runner, "_choose_work_root", return_value=root),
            patch.object(runner, "find_executable", return_value=root / "bin/tela"),
            patch.object(runner, "find_h3_library", return_value=root / "lib/libtela.so"),
            patch.object(runner, "resolve_from_comfy_objects", return_value=("m", "t", "v", "a", [])),
            patch.object(runner, "_run_worker", self.render),
            patch.object(media_io, "write_lossless_clip", lambda rgb, path, audio: self.frames.append((rgb, audio))),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def render(self, exe, manifest, path):
        engine = manifest["engine"]
        for seg in manifest["segments"]:
            self.requests.append((seg, _build_options(engine, seg)))
            for opt in seg.get("extra_options", []):
                if opt.startswith("extend=") and ".safetensors:" in opt:
                    from safetensors import safe_open

                    file = opt.removeprefix("extend=").split(".safetensors:")[0] + ".safetensors"
                    with safe_open(file, framework="pt", device="cpu") as f:
                        self.assertEqual(f.metadata(), {"format": "tela_av_latent_v1", "family": "h3"})
                        self.latent_tails.append({k: f.get_tensor(k).clone() for k in f.keys()})
            n = seg["frames"]
            ticks = 2 + (n - 5) // 17 * 5
            extra = {}
            if engine.get("capture_audio_latent"):
                at = round(n * 40 / 24)
                extra["audio_latent"] = np.broadcast_to(np.arange(at, dtype=np.float32), (32, 2, at))
            # Use one sample per frame so we can check both overlap boundaries exactly.
            np.savez(seg["output_npz"], frames=np.broadcast_to(np.arange(n, dtype=np.uint8)[:, None, None, None],
                     (n, 32, 32, 3)), audio=np.arange(n, dtype=np.float32)[:, None], audio_rate=24,
                     latent=np.broadcast_to(np.arange(ticks, dtype=np.float32)[None, :, None, None], (24, ticks, 2, 2)),
                     **extra,
                     sample_ms=1, decode_ms=1, peak_bytes=0)
        return []

    def execute(self, options, **changes):
        kwargs = dict(model=1, clip=2, video_vae_obj=3, audio_vae_obj=4, continuity="tail_guide",
                      shots=self.shots, layout=self.layout, video_options=options)
        return runner.execute_shots(**{**kwargs, **changes})

    def test_chain_preserves_timeline_audio_and_explicit_negatives(self):
        base, = TelaProPreview().build()
        opts, = TelaProNegativePrompt().build(" blurry ", base)
        opts, = TelaProExtend().build(video_options=opts)
        self.assertEqual(base, {"preview": "linear"})
        images, audio, latent, _, n, report = self.execute(opts, cfg_scale=2)
        self.assertEqual(n, 100)
        self.assertEqual([s["frames"] for s, _ in self.requests], [39, 107, 5])
        self.assertEqual([s["prompt_neg"] for s, _ in self.requests], ["keep", "blurry", "blurry"])
        self.assertEqual([s["guides"] for s, _ in self.requests], [[], [], []])
        self.assertTrue(all("preview=linear" in o for _, o in self.requests))
        self.assertTrue(any(o.startswith("extend=") and o.endswith(".mkv:39") for o in self.requests[1][1]))
        self.assertIn("音画续写", report)
        self.assertEqual(len(self.frames), 1)
        self.assertEqual(self.frames[0][1]["waveform"].shape[-1], 39)
        expected = list(range(95)) + list(range(5))
        self.assertEqual(images[:, 0, 0, 0].mul(255).round().tolist(), expected)
        self.assertEqual(audio["waveform"][0, 0].tolist(), expected)
        self.assertEqual(latent["samples"].shape[2], 12 + 17 + 2)

    def test_source_and_control_use_actual_prefix_only(self):
        source = torch.linspace(0, 1, 26)[:, None, None, None].expand(26, 32, 32, 3)
        opts, = TelaProExtend().build(mode="soft", source_images=source)
        opts["controlnet"] = types.SimpleNamespace(path=Path("fun"), strength=1,
            prepare_writer=lambda work, shots: lambda shot, carry: ("controlnet=fun", f"control={carry}"))
        self.execute(opts, shots=self.shots[:1], continuity="off", ref_cache="auto", step_cache="tea")
        seg, options = self.requests[0]
        self.assertEqual(self.frames[0][0].shape[0], 22)
        self.assertEqual(self.frames[0][0][0, 0, 0, 0], 41)
        self.assertEqual(seg["ref_cache"], "")
        self.assertIn("control=22", options)
        self.assertTrue(any(o.endswith(":22:no-audio:soft") for o in options))
        self.assertFalse(any(o.startswith("step-cache=tea") for o in options))

    def test_alignment_and_conflicts(self):
        opts, = TelaProExtend().build(carry_frames=141)
        ext = opts["extend"]
        self.assertEqual(ext.prefix_length(120, True), 90)
        self.assertEqual(ext.prefix_length(120, False), 107)
        with self.assertRaisesRegex(ValueError, "39"):
            ext.prefix_length(22, True)
        for kwargs, message in [({"continuity": "off"}, "source_video"), ({"spectral": "speed"}, "Spectral"),
                                ({"second_pass": object()}, "soft")]:
            with self.assertRaisesRegex(ValueError, message):
                self.execute(opts, **kwargs)
        with self.assertRaisesRegex(ValueError, "Negative Prompt"):
            self.execute({}, cfg_scale=1.1)
        with self.assertRaisesRegex(ValueError, "二采"):
            self.execute({"controlnet": object()}, second_pass=object())
        with self.assertRaisesRegex(ValueError, "INT8"):
            self.execute({"controlnet": object()}, quant=("dit=w4a8",))
        self.assertEqual(TelaProExtend().build(mode="off"), ({},))

    @patch.object(runner, "probe_abi_and_version", return_value=("0.6.2", 5))
    def test_audio_video_latent_tail_and_trimmed_fallback(self, _probe):
        opts, = TelaProExtend().build(mode="latent", carry_frames=39, prefix_noise_aug=0.05)
        shots = [replace(self.shots[0], frames=90), self.shots[1], replace(self.shots[2], continuity=True)]
        frames, _, _, _, count, report = self.execute(opts, shots=shots)
        self.assertEqual((len(frames), count), (151, 151))
        tail, = self.latent_tails
        self.assertEqual(tail["video"].shape, (24, 12, 2, 2))
        self.assertEqual(tail["video"][0, :, 0, 0].tolist(), list(range(15, 27)))
        self.assertEqual(tail["audio"].shape, (32, 2, 65))
        self.assertEqual(tail["audio"][0, 0].tolist(), list(range(85, 150)))
        self.assertNotIn("prefix-noise-aug=0.05", self.requests[0][1])
        self.assertIn("prefix-noise-aug=0.05", self.requests[1][1])
        self.assertTrue(any(o.endswith(".safetensors:39") for o in self.requests[1][1]))
        self.assertTrue(any(o.endswith(".mkv:39") for o in self.requests[2][1]))
        self.assertIn("上段已裁切", report)
        self.assertEqual(len(self.frames), 1)

    @patch.object(runner, "probe_abi_and_version", return_value=("0.6.0", 5))
    def test_video_only_latent_context(self, _probe):
        opts, = TelaProExtend().build(mode="latent", carry_frames=22, include_audio=False)
        self.execute(opts)
        self.assertEqual(list(self.latent_tails[0]), ["video"])
        self.assertEqual(self.latent_tails[0]["video"].shape[1], 7)
        self.assertTrue(any(o.endswith(".safetensors:22:no-audio") for o in self.requests[1][1]))
        self.assertEqual(self.frames, [])
        self.assertFalse(any(o.startswith("prefix-noise-aug") for _, opts in self.requests for o in opts))

    def test_latent_and_noise_require_new_runtime_before_render(self):
        for kwargs in ({"mode": "latent"}, {"prefix_noise_aug": 0.1}):
            opts, = TelaProExtend().build(**kwargs)
            with patch.object(runner, "probe_abi_and_version", return_value=("0.5.26", 5)):
                with self.assertRaisesRegex(RuntimeError, "0.6.0"):
                    self.execute(opts)
        self.assertEqual(self.requests, [])
        for aug in (-0.1, 0.51, float("nan")):
            with self.assertRaisesRegex(ValueError, "prefix_noise_aug"):
                TelaProExtend().build(prefix_noise_aug=aug)
        with self.assertRaisesRegex(ValueError, "soft"):
            TelaProExtend().build(mode="soft", prefix_noise_aug=0.05)
