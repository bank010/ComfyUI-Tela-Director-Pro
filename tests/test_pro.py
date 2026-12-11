"""Unit tests for ComfyUI-Tela-Director-Pro (t2v / i2v / ref2v + optional pins character swap)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.plan import frames_for_seconds, parse_timeline_data, snap_canvas, validate_frames  # noqa: E402
from core.worker import _build_options  # noqa: E402
from runtime.c_abi import AudioRef, GuideVideo, GuideVideoV5, InputsV4, InputsV5, Outputs, Picture, PictureV5  # noqa: E402


class TestPlan(unittest.TestCase):
    def test_17n5_and_canvas(self):
        self.assertEqual(validate_frames(5), 5)
        self.assertEqual(validate_frames(73), 73)
        self.assertEqual(validate_frames(124), 124)
        with self.assertRaises(ValueError):
            validate_frames(72)
        self.assertEqual(frames_for_seconds(3.0, 24.0), 73)
        self.assertEqual(snap_canvas(485), 480)
        self.assertEqual(snap_canvas(860), 864)

    def test_parse_t2v_i2v_ref2v_with_pins(self):
        raw = json.dumps({
            "frameRate": 24.0,
            "global": {"commonEnabled": True, "prompt": "Keep face of <Picture 1>.", "refs": ["hero.png"]},
            "segments": [
                {"seconds": 3.0, "audioMode": "forced", "prompt": "walking", "refVideos": ["walk.mp4"], "refAudios": ["voice.wav"], "swapEnabled": True, "pins": "0"},
                {"seconds": 1.0, "enabled": False, "prompt": "skipped"},
                {"seconds": 1.6, "audioMode": "none", "prompt": "smiling", "swapEnabled": False},
            ]
        })
        shots, _ = parse_timeline_data(raw, task_type="ref2v", width=480, height=864, frame_rate=24.0)
        self.assertEqual(len(shots), 2)
        self.assertEqual(shots[0].frames, 73)
        self.assertEqual(shots[0].source_offset, 0)
        self.assertEqual(shots[0].audio_mode, "forced")
        self.assertEqual(shots[1].frames, 39)
        self.assertEqual(shots[1].source_offset, 73)
        self.assertEqual(shots[1].audio_mode, "none")
        self.assertTrue(shots[0].swap_enabled)
        self.assertEqual(shots[0].pins, "0")
        self.assertFalse(shots[1].swap_enabled)

        # External pins_cfg override takes precedence over segment swapEnabled/pins
        shots_ext, _ = parse_timeline_data(
            raw, task_type="ref2v", width=480, height=864, frame_rate=24.0,
            default_swap_enabled=True, default_pins="none,0", default_keyframe_until=0.85,
            override_swap_from_external=True,
        )
        self.assertTrue(all(s.swap_enabled and s.pins == "none,0" and s.keyframe_until == 0.85 for s in shots_ext))

        shots_ext_off, _ = parse_timeline_data(
            raw, task_type="ref2v", width=480, height=864, frame_rate=24.0,
            default_swap_enabled=False, default_pins="none,0",
            override_swap_from_external=True,
        )
        self.assertTrue(all((not s.swap_enabled) and s.pins == "" for s in shots_ext_off))

        # Custom frame rate: node frame_rate parameter overrides stale frameRate in JSON
        shots_30, layout_30 = parse_timeline_data(json.dumps({"frameRate": 24.0, "segments": [{"seconds": 3.0, "prompt": "hi"}]}), frame_rate=30.0)
        self.assertEqual(layout_30.frame_rate, 30.0)
        self.assertEqual(shots_30[0].frames, 90)

        raw_i2v = json.dumps({"segments": [{"frames": 73, "firstFrame": "a.png", "lastFrame": "b.png", "prompt": "morph"}]})
        shots_i2v, _ = parse_timeline_data(raw_i2v, task_type="i2v", width=480, height=864)
        self.assertEqual(shots_i2v[0].task_type, "i2v")
        self.assertEqual(shots_i2v[0].first_frame_file, "a.png")

        raw_t2v = json.dumps({"segments": [{"frames": 73, "prompt": "rainy street"}]})
        shots_t2v, _ = parse_timeline_data(raw_t2v, task_type="t2v", width=480, height=864)
        self.assertEqual(shots_t2v[0].task_type, "t2v")


class TestWorkerOptions(unittest.TestCase):
    def test_pins_and_modes_options(self):
        cfg = {
            "checkpoint": "/m/ref2va.safetensors",
            "text_encoder": "/m/te.safetensors",
            "video_vae": "/m/vvae.safetensors",
            "audio_vae": "/m/avae.safetensors",
            "tokenizer": "/rt/tok",
            "vram_budget": "auto",
            "sampler": "euler",
            "steps": 4,
            "shift": "12/3",
            "spark": "on",
            "step_cache": "tea",
            "step_cache_thresh": 0.30,
            "loras": [],
        }
        opts_no_swap = _build_options(cfg, {"swap_enabled": False, "audio_mode": "generate", "ref_cache": "auto"})
        self.assertNotIn("remake=on", opts_no_swap)
        self.assertIn("spark=on", opts_no_swap)
        self.assertIn("step-cache=tea", opts_no_swap)
        self.assertIn("step-cache-thresh=0.3", opts_no_swap)
        self.assertIn("ref-cache=auto", opts_no_swap)
        self.assertFalse(any(o.startswith("pins=") for o in opts_no_swap))

        opts_swap = _build_options(cfg, {"swap_enabled": True, "pins": "none,0", "keyframe_until": 0.9, "audio_mode": "forced"})
        self.assertIn("remake=on", opts_swap)
        self.assertIn("pins=none,0", opts_swap)
        self.assertIn("keyframe-until=0.9", opts_swap)

        opts_sched = _build_options(cfg, {"knots": "1.0,0.85,0.5,0.0", "audio_mode": "generate"})
        self.assertIn("knots=1.0,0.85,0.5,0.0", opts_sched)
        self.assertFalse(any(o.startswith("steps=") for o in opts_sched))

        opts_ff = _build_options(cfg, {
            "canvas": "/tmp/c.mp4", "mask": "/tmp/m.mp4:grow=6:feather=12",
            "denoise": 0.55, "facefix": True, "audio_mode": "none",
        })
        self.assertIn("canvas=/tmp/c.mp4", opts_ff)
        self.assertIn("mask=/tmp/m.mp4:grow=6:feather=12", opts_ff)
        self.assertIn("denoise=0.55", opts_ff)
        self.assertIn("facefix=on", opts_ff)
        self.assertIn("diff-diffusion=auto", opts_ff)


class TestShotGroupPack(unittest.TestCase):
    def test_pack_multi_picture_and_pins(self):
        import importlib.util, types
        # Import nodes.director_nodes as a proper subpackage so relative imports resolve offline without torch/comfy
        pkg = types.ModuleType("tela_pro_test_pkg")
        pkg.__path__ = [str(ROOT)]
        sys.modules.setdefault("tela_pro_test_pkg", pkg)
        spec = importlib.util.spec_from_file_location("tela_pro_test_pkg.nodes.director_nodes", ROOT / "nodes" / "director_nodes.py")
        subpkg = types.ModuleType("tela_pro_test_pkg.nodes")
        subpkg.__path__ = [str(ROOT / "nodes")]
        sys.modules.setdefault("tela_pro_test_pkg.nodes", subpkg)
        # Ensure core/io_lib/runtime subpackages resolve under tela_pro_test_pkg
        for sub in ("core", "io_lib", "runtime"):
            m = types.ModuleType(f"tela_pro_test_pkg.{sub}")
            m.__path__ = [str(ROOT / sub)]
            sys.modules.setdefault(f"tela_pro_test_pkg.{sub}", m)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except ImportError:
            # Skip if torch isn't installed in minimal local test Python
            self.skipTest("torch not installed in local test interpreter")
        node = mod.TelaProShotGroup()
        (g1,) = node.pack(
            seconds=5.0, prompt="seg1",
            picture_1="img1", picture_2="img2", picture_3="img3",
            video_1="vid1", swap_enabled=True, pins="0,48", source_offset=-1,
        )
        (g2,) = node.pack(
            seconds=4.0, prompt="seg2", prev_groups=g1,
            picture_1="img4", video_1="vid1", swap_enabled=True, pins="0", source_offset=-1,
        )
        self.assertEqual(len(g2), 2)
        self.assertEqual(len(g2[0].image_tensors), 3)
        self.assertEqual(g2[0].pins, "0,48")
        self.assertEqual(g2[0].source_offset, 0)
        self.assertEqual(g2[1].source_offset, g2[0].frames)
        self.assertEqual(g2[1].pins, "0")


class TestAutoSplitLongSwap(unittest.TestCase):
    def test_auto_split_remaps_pins_and_offsets(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed in local test interpreter")
        import importlib.util, types
        pkg_name = "tela_pro_test_pkg"
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(ROOT)]
            sys.modules[pkg_name] = pkg
        for sub in ("core", "io_lib", "runtime", "nodes"):
            if f"{pkg_name}.{sub}" not in sys.modules:
                m = types.ModuleType(f"{pkg_name}.{sub}")
                m.__path__ = [str(ROOT / sub)]
                sys.modules[f"{pkg_name}.{sub}"] = m
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.core.runner", ROOT / "core" / "runner.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _auto_split_long_swap_shot = mod._auto_split_long_swap_shot
        ShotSpec = sys.modules[f"{pkg_name}.core.plan"].ShotSpec
        shot = ShotSpec(
            index=1, prompt="dance", negative_prompt="",
            frames=690, continuity=False, task_type="ref2v",
            swap_enabled=True, pins="none,0,120,350,600",
            image_files=("sheet.png", "kf0.png", "kf120.png", "kf350.png", "kf600.png"),
        )
        parts = _auto_split_long_swap_shot(shot, max_seg_frames=328)
        self.assertEqual(len(parts), 3)
        # Seg 1: 0..327 -> sheet(none), kf0(0), kf120(120)
        self.assertEqual(parts[0].frames, 328)
        self.assertEqual(parts[0].source_offset, 0)
        self.assertEqual(parts[0].pins, "none,0,120")
        self.assertEqual(parts[0].image_files, ("sheet.png", "kf0.png", "kf120.png"))
        # Seg 2: 328..655 -> sheet(none), kf350(350-328=22), kf600(600-328=272)
        self.assertEqual(parts[1].frames, 328)
        self.assertEqual(parts[1].source_offset, 328)
        self.assertEqual(parts[1].pins, "none,22,272")
        self.assertEqual(parts[1].image_files, ("sheet.png", "kf350.png", "kf600.png"))
        # Seg 3: remaining 34 frames -> snapped to 22 frames (17*1+5), unpinned sheet fallback
        self.assertEqual(parts[2].frames, 22)
        self.assertEqual(parts[2].source_offset, 656)
        self.assertEqual(parts[2].pins, "")

    def test_abi_structs(self):
        import ctypes
        self.assertGreater(ctypes.sizeof(InputsV5), ctypes.sizeof(InputsV4))
        self.assertGreater(ctypes.sizeof(PictureV5), ctypes.sizeof(Picture))
        self.assertGreater(ctypes.sizeof(GuideVideoV5), ctypes.sizeof(GuideVideo))
        self.assertEqual(len(AudioRef._fields_), 4)
        self.assertTrue(hasattr(Outputs, "frames"))


if __name__ == "__main__":
    unittest.main()
