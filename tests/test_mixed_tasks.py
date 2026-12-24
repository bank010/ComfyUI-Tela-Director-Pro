"""One Director timeline must keep task-specific media isolated across segments."""

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

pkg = types.ModuleType("tela_mixed_tasks_test")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg

from tela_mixed_tasks_test.core.plan import parse_timeline_data
from tela_mixed_tasks_test.core.refmods import RefMod

try:
    import torch
    from PIL import Image
except ModuleNotFoundError:
    torch = None
else:
    from tela_mixed_tasks_test.core import runner
    from tela_mixed_tasks_test.core.worker import _build_options
    from tela_mixed_tasks_test.nodes.director_nodes import TelaProDirector, TelaProShotGroup


class TestMixedTaskPlan(unittest.TestCase):
    def test_aliases_and_legacy_segments_follow_the_selected_default(self):
        segments = [{"taskType": "t2v"}, {"task_type": "fl2v"}, {"taskKey": "r2v"},
                    {"type": "i2v"}, {"taskType": "inherit", "type": "r2v"}, {}, {"type": "input"}]
        raw = json.dumps([dict(s, prompt="boat", frames=5) for s in segments])
        for default in ("ref2v", "i2v", "t2v"):
            with self.subTest(default=default):
                shots, _ = parse_timeline_data(raw, task_type=default)
                self.assertEqual([s.task_type for s in shots],
                                 ["t2v", "i2v", "ref2v", "i2v", default, default, default])

    def test_hidden_reference_media_and_swap_do_not_affect_other_tasks(self):
        common = dict(commonEnabled=True, prompt="rain", refs=["a.png"], refVideos=["b.mp4"], refAudios=["c.wav"])
        segments = [dict(taskType=task, frames=5, firstFrame="start.png", swapEnabled=True, pins="0", audioMode="forced")
                    for task in ("ref2v", "t2v", "i2v")]
        shots, _ = parse_timeline_data(json.dumps({"global": common, "segments": segments}))
        ref, text, image = shots
        self.assertEqual([s.first_frame_file for s in shots], ["", "", "start.png"])
        self.assertEqual([s.audio_mode for s in shots], ["forced", "generate", "generate"])
        self.assertEqual((ref.image_files, ref.video_files, ref.audio_files), (("a.png",), ("b.mp4",), ("c.wav",)))
        self.assertTrue(ref.swap_enabled)
        for shot in (text, image):
            self.assertEqual((shot.image_files, shot.video_files, shot.audio_files), ((), (), ()))
            self.assertFalse(shot.swap_enabled)
            self.assertEqual(shot.prompt, "rain")


@unittest.skipIf(torch is None, "requires ComfyUI torch and Pillow")
class TestMixedDirector(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name).resolve()
        tok = root / "assets/qwen2-tokenizer"
        tok.mkdir(parents=True)
        (tok / "vocab.json").touch()
        for name, color in (("start", 11), ("end", 22), ("shared", 33), ("boat", 44)):
            Image.new("RGB", (64, 64), (color, 0, 0)).save(root / f"{name}.png")
        folders = types.SimpleNamespace(get_input_directory=lambda: str(root), get_temp_directory=lambda: str(root))
        self.requests = []
        self.options = []
        for mock in (
            patch.dict(sys.modules, folder_paths=folders),
            patch.object(runner, "find_executable", return_value=root / "bin/tela"),
            patch.object(runner, "find_h3_library", return_value=root / "lib/libtela.so"),
            patch.object(runner, "resolve_from_comfy_objects", return_value=("m", "t", "v", "a", [])),
            patch.object(runner, "_run_worker", self.render),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def render(self, exe, manifest, path):
        # Identify each materialized image by its red channel, including previous outputs.
        def red(filename):
            if filename:
                with Image.open(filename) as image:
                    return image.getpixel((0, 0))[0]

        for seg in manifest["segments"]:
            options = dict(opt.split("=", 1) for opt in _build_options(manifest["engine"], seg))
            self.options.append(options)
            self.requests.append((seg["task_type"], red(options.get("first-frame")), red(options.get("last-frame")),
                                  [red(p) for p in seg["sheet_paths"]], len(seg["guides"])))
            shape = (seg["frames"], seg["height"], seg["width"], 3)
            np.savez(seg["output_npz"], frames=np.full(shape, seg["index"], dtype=np.uint8),
                     audio=np.empty((0, 2), dtype=np.float32), audio_rate=32000,
                     sample_ms=1, decode_ms=1, peak_bytes=0)
        return []

    def direct(self, segments, *, common=None, **changes):
        params = dict(model=1, clip=2, video_vae=3, audio_vae=4, width=64, height=64, task_type="ref2v",
                      sampler="euler", scheduler="default", steps=6, cfg=1, seed=42, continuity="关闭",
                      timeline_data=json.dumps({"segments": segments, "global": common or {}}))
        return TelaProDirector().run(**{**params, **changes})

    def test_mixed_batch_preserves_only_the_active_media_and_enabled_duration(self):
        images, _, _, _, count, report = self.direct([
            dict(taskType="t2v", prompt="dusk", frames=5, firstFrame="unused.png", refs=["unused.png"]),
            dict(taskType="ref2v", enabled=False, refs=["unused.png"]),
            dict(taskType="i2v", prompt="rain", frames=22, firstFrame="start.png", lastFrame="end.png",
                 refs=["unused.png"]),
            dict(taskType="ref2v", prompt="boat", frames=5, refs=["boat.png"], firstFrame="unused.png"),
            dict(taskType="inherit", prompt="night", frames=5),
        ], common=dict(commonEnabled=True, refs=["shared.png"]), task_type="t2v")
        self.assertEqual(self.requests, [
            ("t2v", None, None, [], 0),
            ("i2v", 11, 22, [], 0),
            ("ref2v", None, None, [33, 44], 0),
            ("t2v", None, None, [], 0),
        ])
        self.assertEqual(count, 37)
        self.assertEqual(images[:, 0, 0, 0].mul(255).round().tolist(), [1] * 5 + [2] * 22 + [3] * 5 + [4] * 5)
        for i, (task, *_) in enumerate(self.requests, 1):
            self.assertIn(f"段 {i:02d} [{task}]", report)

    def test_continuity_at_mode_changes_respects_explicit_anchors_and_opt_out(self):
        self.direct([
            dict(taskType="ref2v", frames=5, prompt="a", refs=["boat.png"]),
            dict(taskType="i2v", frames=5, prompt="b", lastFrame="end.png"),
            dict(taskType="i2v", frames=5, prompt="c", firstFrame="start.png"),
            dict(taskType="t2v", frames=5, prompt="d", continuity=False),
        ], continuity="上一段末帧")
        self.assertEqual(self.requests, [
            ("ref2v", None, None, [44], 0),
            ("i2v", 1, 22, [], 0),
            ("i2v", 11, None, [], 0),
            ("t2v", None, None, [], 0),
        ])

    def test_tail_guidance_crosses_tasks_without_replacing_the_reference(self):
        self.direct([
            dict(taskType="i2v", frames=5, prompt="a", firstFrame="start.png"),
            dict(taskType="ref2v", frames=5, prompt="b", refs=["boat.png"]),
            dict(taskType="t2v", frames=5, prompt="c"),
        ], continuity="上一段尾部引导")
        self.assertEqual(self.requests, [
            ("i2v", 11, None, [], 0),
            ("ref2v", None, None, [44], 1),
            ("t2v", None, None, [], 1),
        ])

    def test_external_reference_controls_only_apply_to_ref2v(self):
        path = self.root / "shared.safetensors"
        path.touch()
        refmod = RefMod(path, .6)
        self.direct([
            dict(taskType="t2v", frames=5, prompt="a"),
            dict(taskType="ref2v", frames=5, prompt="b", refs=["boat.png"]),
            dict(taskType="i2v", frames=5, prompt="c", firstFrame="start.png"),
        ], refmods=(refmod,), pins_cfg={"frame_pins": ((1, 3),)})
        text, ref, image = self.options
        self.assertEqual(ref["pins"], "3")
        self.assertEqual(ref["refmod"], f"{refmod.source}:0.6:1")
        for opts in (text, image):
            self.assertNotIn("pins", opts)
            self.assertNotIn("refmod", opts)

    def test_wired_groups_keep_their_inferred_tasks(self):
        pack = TelaProShotGroup().pack
        image = torch.ones(1, 64, 64, 3)
        groups, = pack(5, "a")
        groups, = pack(5, "b", prev_groups=groups, first_frame=image)
        groups, = pack(5, "c", prev_groups=groups, picture_1=image * 0)
        self.direct([], shot_groups=groups)
        self.assertEqual(self.requests, [
            ("t2v", None, None, [], 0),
            ("i2v", 255, None, [], 0),
            ("ref2v", None, None, [0], 0),
        ])
