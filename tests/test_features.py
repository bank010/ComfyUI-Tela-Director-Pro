"""Check release-dependent settings and the ComfyUI to worker handoff without a GPU."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
pkg = types.ModuleType("tela_feature_test")
pkg.__path__ = [str(ROOT)]
sys.modules[pkg.__name__] = pkg
from tela_feature_test.nodes import runtime_nodes as settings
from tela_feature_test.core.worker import _build_options

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from tela_feature_test.core import runner
    from tela_feature_test.nodes import director_nodes as nodes


@unittest.skipUnless(torch is not None and importlib.util.find_spec("aiohttp"), "needs ComfyUI dependencies")
class TestRuntimeVersion(unittest.IsolatedAsyncioTestCase):
    async def test_version_tracks_runtime_switches_and_replacements(self):
        from tela_feature_test.core import http_routes as routes

        self.addCleanup(routes._probe_version.cache_clear)
        with tempfile.TemporaryDirectory() as tmp, patch.object(routes, "find_executable") as find, \
             patch.object(routes, "probe_abi_and_version", side_effect=[
                 ("0.5.26", 5), ("0.5.24", 5), ("unknown", 4)
             ]) as probe:
            first, second = Path(tmp) / "first", Path(tmp) / "second"
            first.touch()
            second.touch()
            find.return_value = first
            for _ in range(2):
                response = await routes.route_runtime_version(None)
                self.assertEqual(json.loads(response.text), {"version": "0.5.26", "abi_version": 5})
            probe.assert_called_once_with(first)
            find.return_value = second
            response = await routes.route_runtime_version(None)
            self.assertEqual(json.loads(response.text)["version"], "0.5.24")
            os.utime(second, (1, 1))
            response = await routes.route_runtime_version(None)
            self.assertEqual(json.loads(response.text), {"version": None, "abi_version": 4})

    async def test_missing_runtime_does_not_leak_server_paths(self):
        from tela_feature_test.core import http_routes as routes

        with patch.object(routes, "find_executable", side_effect=FileNotFoundError("/private/bin/tela")):
            response = await routes.route_runtime_version(None)
            self.assertEqual(json.loads(response.text), {"version": None, "abi_version": None})


class TestSettings(unittest.TestCase):
    def test_upgrade_is_explicit_and_respects_external_runtime(self):
        check = settings.TelaProCheckRuntime().check
        status = {"runtime_ready": True, "version": "0.5.18", "status": "ok"}
        with patch.object(settings, "check_runtime_status", side_effect=lambda: status.copy()), \
             patch.object(settings, "install_runtime") as install, patch.dict(os.environ, TELA_EXECUTABLE=""):
            check()
            check(auto_install=False, upgrade=True)
            check(version="v0.5.18")
            install.assert_not_called()
            check(upgrade=True)
            install.assert_called_once_with(version="latest", cuda_variant=None, upgrade=True)
            install.reset_mock()
            check(version="v0.5.24", cuda_variant="cu128")
            install.assert_called_once_with(version="v0.5.24", cuda_variant="cu128", upgrade=False)
            install.reset_mock()
            with patch.dict(os.environ, TELA_EXECUTABLE="/pinned/tela"):
                self.assertIn("TELA_EXECUTABLE", check(upgrade=True)["result"][1])
            install.assert_not_called()

    def test_runtime_defaults_and_precision(self):
        build = settings.TelaProRuntimeSettings().build
        default, = build("spark", "off", .25, "off", "auto", "")
        self.assertEqual((default["upscale"], default["spectral"], default["quant"]), ((), "off", ()))
        cfg, = build("spark", "liteca", .25, "off", "auto", "", quant_text="w4a16",
                     quant_vae_enc="fp16", quant_vae_dec="fp16")
        self.assertEqual(cfg["quant"], ("text=w4a16", "vae-video-enc=fp16", "vae-video-dec=fp16"))
        self.assertEqual(cfg["step_cache"], "liteca")

    def test_workflow_links_and_runtime_widget_order(self):
        for file in (ROOT / "example_workflows").glob("*.json"):
            with self.subTest(file=file.name):
                data = json.loads(file.read_text(encoding="utf-8"))
                by_id = {n["id"]: n for n in data["nodes"]}
                self.assertEqual(len(by_id), len(data["nodes"]))
                for lid, src, idx, dst, port, kind in data["links"]:
                    self.assertIn(lid, by_id[src]["outputs"][idx]["links"])
                    dest = by_id[dst]["inputs"][port]
                    self.assertEqual((dest["link"], dest["type"]), (lid, kind))
                for n in by_id.values():
                    if n["type"] == "TelaProRuntimeSettings":
                        config, = settings.TelaProRuntimeSettings().build(*n["widgets_values"])
                        if file.name == "tela_pro_refmod_pins.json":
                            self.assertEqual(config["step_cache"], "off")
                            self.assertEqual(config["spectral"], "on:0.65@0,1.0@2")
                        else:
                            self.assertEqual(config["step_cache"], "liteca")
                            self.assertEqual(config["spectral"], "off")

    def test_ideogram_flags_are_isolated_from_h3(self):
        cfg = dict(checkpoint="id", text_encoder="te", tokenizer="tok", vram_budget="auto", family="ideogram4",
                   vae="flux2", snapback="off", steps=12, spark="on", video_vae="video", step_cache="liteca")
        opts = _build_options(cfg, dict(canvas="image", mask="mask", denoise=.6, facefix=True, audio_mode="none"))
        for item in ("vae=flux2", "snapback=off", "steps=12", "sampler=euler", "canvas=image", "mask=mask",
                     "denoise=0.6", "facefix=on", "diff-diffusion=auto"):
            self.assertIn(item, opts)
        self.assertFalse(any(o.startswith(("shift=", "audio=", "spark=", "video-vae", "step-cache")) for o in opts))


@unittest.skipIf(torch is None, "requires ComfyUI torch")
class TestRunner(unittest.TestCase):
    def setUp(self):
        self.engine = dict(checkpoint="model", text_encoder="te", tokenizer="tok", vram_budget="auto",
                           sampler="euler", spark="on", steps=25, step_cache="liteca", spectral="speed")
        self.segs = [dict(audio_mode="generate", ref_cache="auto"), dict(audio_mode="none", ref_cache="dna")]

    def prepare(self, version="0.5.24"):
        with patch.object(runner, "probe_abi_and_version", return_value=(version, 5)):
            return runner._prepare_features(Path("tela"), self.engine, self.segs)

    def test_spectral_disables_caches_and_protects_audio_per_shot(self):
        self.assertIn("dense", " ".join(self.prepare()))
        for seg, spark in zip(self.segs, ("off", "on")):
            opts = _build_options(self.engine, seg)
            self.assertIn(f"spark={spark}", opts)
            self.assertIn("spectral=speed", opts)
            self.assertFalse(any(x.startswith(("ref-cache=", "step-cache=")) for x in opts))

    def test_version_gates_and_forward_compatibility(self):
        with self.assertRaisesRegex(RuntimeError, "0.5.24"):
            self.prepare("0.5.23")
        self.prepare("0.5.25")
        self.assertIn("spark=on", _build_options(self.engine, self.segs[0]))
        self.engine.update(spectral="off", step_cache="liteca")
        with self.assertRaisesRegex(RuntimeError, "0.5.24"):
            self.prepare("0.5.19")
        self.engine.update(step_cache="off")
        with patch.object(runner, "probe_abi_and_version") as probe:
            runner._prepare_features(Path("tela"), self.engine, self.segs)
            probe.assert_not_called()

    def test_spectral_parameters_reach_worker_with_correct_grammar(self):
        for version, prefix in (("0.5.23", "fixed"), ("0.5.24", "on")):
            self.engine.update(spectral="on:0.65@0,1.0@2")
            self.prepare(version)
            opts = _build_options(self.engine, self.segs[0])
            self.assertIn(f"spectral={prefix}:0.65@0,1.0@2", opts)
            self.assertIn("spark=off", opts)
        self.engine.update(spectral="speed:0.02:0.6")
        with self.assertRaisesRegex(RuntimeError, "0.5.24"):
            self.prepare("0.5.23")
        self.prepare("0.5.24")
        self.assertIn("spectral=speed:0.02:0.6", _build_options(self.engine, self.segs[0]))

    def test_spectral_delta_limit_depends_on_runtime_and_not_fixed_scale(self):
        for mode in ("on", "speed"):
            with self.subTest(mode=mode):
                self.engine["spectral"] = f"{mode}:0.8:0"
                self.prepare("0.5.25")
                with self.assertRaisesRegex(ValueError, "spectral_delta.*0.25"):
                    self.prepare("0.5.26")
                for params in ("0.25:0.8", "0.8@0,1@2"):
                    self.engine["spectral"] = f"{mode}:{params}"
                    self.prepare("0.5.26")
                    self.assertIn(f"spectral={mode}:{params}", _build_options(self.engine, self.segs[0]))

    def test_spectral_uses_effective_sampler_and_sigmas_for_each_shot(self):
        self.engine.update(sampler="euler", knots="1,0.9,0")
        self.segs[1]["sampler"] = "res_2s"
        with self.assertRaisesRegex(ValueError, "采样器"):
            self.prepare("0.5.26")
        self.segs[1]["sampler"] = "lcm"
        for knots in ("1", "nan,0", "1.2,0", "1,0.5,0.5,0", "1,0.2,0.8,0", "1,-0.2"):
            with self.subTest(knots=knots), self.assertRaisesRegex(ValueError, "Spectral.*SIGMAS"):
                self.segs[1]["knots"] = knots
                self.prepare("0.5.26")
        self.segs[1]["knots"] = "0.999,0.5,0"
        self.prepare("0.5.26")
        self.assertIn("knots=0.999,0.5,0", _build_options(self.engine, self.segs[1]))

    def test_spectral_acceleration_and_sampler_presets_after_audio_fix(self):
        presets = {"lcm": "lcm", "pika_6": "lcm", "lightx2v_8": "euler"}
        for sampler, native in presets.items():
            self.engine["sampler"] = sampler
            for version in ("0.5.25", "0.5.26"):
                with self.subTest(version=version, sampler=sampler):
                    self.prepare(version)
                    opts = _build_options(self.engine, self.segs[0])
                    self.assertIn("spark=on", opts)
                    self.assertIn("spectral=speed", opts)
                    self.assertIn(f"sampler={native}", opts)

    def test_spectral_rejects_incompatible_jobs(self):
        for flag in (dict(canvas="x"), dict(swap_enabled=True), dict(knots="0.8,0.5,0"),
                     dict(extra_options=["latent-upscaler=model:x2"])):
            self.segs = [flag]
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "Spectral"):
                self.prepare()
        self.segs = [{}]
        self.engine["sampler"] = "res_2s"
        with self.assertRaisesRegex(ValueError, "Spectral"):
            self.prepare()

    def test_single_shot_nodes_honor_audio_and_acceleration(self):
        common = dict(model=1, clip=2, video_vae=3, audio_vae=4, width=480, height=864, seconds=3, frame_rate=24,
                      sampler="euler", scheduler="default", steps=25, cfg=1, seed=42, prompt="test", accel_mode="liteca")
        with patch.object(nodes, "execute_shots") as run:
            for cls in (nodes.TelaProTextToVideo, nodes.TelaProImageToVideo, nodes.TelaProReferenceToVideo):
                cls().run(**common, audio_mode="none")
                self.assertEqual(run.call_args.args[0][0].audio_mode, "none")
                self.assertEqual(run.call_args.kwargs["step_cache"], "liteca")
            nodes.TelaProReferenceToVideo().run(**common, audio_mode="forced")
            self.assertEqual(run.call_args.args[0][0].audio_mode, "forced")

    def test_mute_ignores_all_reference_audio(self):
        audio = {"waveform": torch.zeros((1, 2, 32000)), "sample_rate": 32000}
        shot = nodes.ShotSpec(1, "hello", "", 5, False, "ref2v", audio_mode="none", audio_inputs=(audio, audio))
        layout = nodes.TimelineLayout(64, 64, 64, 24, False, 0, "off")
        with tempfile.TemporaryDirectory() as tmp:
            seg = runner._materialize_shot_media(shot, layout, Path(tmp))
        self.assertEqual((seg["audio_mode"], seg["audio_refs"], seg["audio_npy"]), ("none", [], ""))

    def test_finished_progress_stays_at_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "progress.json"
            path.write_text(json.dumps(dict(stage=7, step=0, steps=25, segment=2, segments=2)))
            state = {}
            runner._update_progress(path, state)
            self.assertEqual(state["cur"], 50)

    def test_percent_progress_keeps_the_previous_shots(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "progress.json"
            state = {}
            for percent in (15, 69, 100):
                path.write_text(json.dumps(dict(segment=2, segments=2, percent=percent)))
                runner._update_progress(path, state)
                self.assertEqual(state["cur"], 100 + percent)

    def test_facefix_keeps_unaligned_size_and_tail(self):
        def render(exe, manifest, path):
            seg = manifest["segments"][0]
            self.assertEqual((seg["height"], seg["width"], seg["frames"]), (64, 64, 5))
            np.savez(seg["output_npz"], frames=np.zeros((5, 64, 64, 3), dtype=np.uint8),
                     sample_ms=1, decode_ms=1, peak_bytes=10)
            return []
        with tempfile.TemporaryDirectory() as tmp:
            rt = Path(tmp)
            tok = rt / "assets/qwen2-tokenizer"
            tok.mkdir(parents=True)
            (tok / "vocab.json").touch()
            images = torch.ones((7, 48, 64, 3))
            with patch.object(runner, "find_executable", return_value=rt / "bin/tela"), \
                 patch.object(runner, "find_h3_library", return_value=rt / "lib/libtela.so"), \
                 patch.object(runner, "resolve_from_comfy_objects", return_value=("m","t","v","a",[])), \
                 patch.object(runner, "write_mp4_from_uint8") as write, patch.object(runner, "_run_worker", render):
                frames, *rest = runner.execute_facefix(images, model=1, clip=2, video_vae_obj=3, audio_vae_obj=4,
                                                       face_mask=torch.ones((7, 48, 64)))
                self.assertEqual(frames.shape, images.shape)
                self.assertTrue(torch.equal(frames[5:], images[5:]))
                self.assertEqual(write.call_args.args[0].shape, (5, 64, 64, 3))
