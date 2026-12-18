"""Frame Pins must follow the effective picture order and per-shot duration."""

from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

pkg = types.ModuleType("tela_pins_test")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg

from tela_pins_test.core.plan import ShotSpec
from tela_pins_test.nodes.frame_pins import TelaProFramePins

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from tela_pins_test.core import runner
    from tela_pins_test.core.worker import _h3_options
    from tela_pins_test.nodes import director_nodes as nodes
    from tela_pins_test.nodes.runtime_nodes import TelaProSwapPins


class TestFramePins(unittest.TestCase):
    def test_positions_and_disabled_slots(self):
        node = TelaProFramePins()
        defaults = {k: v[1]["default"] for k, v in node.INPUT_TYPES()["required"].items()}
        cfg, = node.build(**defaults)
        self.assertFalse(cfg["enabled"])
        self.assertEqual(cfg["frame_pins"], ())
        cfg, = node.build(picture_1=0, picture_9=72)
        shot = ShotSpec(1, "a", "", 73, False, "ref2v", frame_pins=cfg["frame_pins"])
        self.assertEqual(shot.pins_for_images(9), "0,none,none,none,none,none,none,none,72")
        with self.assertRaisesRegex(ValueError, "picture_9"):
            shot.pins_for_images(8)
        with self.assertRaisesRegex(ValueError, "Ref2V"):
            replace(shot, task_type="i2v").pins_for_images(9)

    def test_invalid_inputs(self):
        for kwargs in (dict(picture_1=0, picture_2=0), dict(picture_1=-2),
                       dict(picture_1=1.5), dict(picture_1=True), dict(keyframe_until=1.1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TelaProFramePins().build(**kwargs)


@unittest.skipIf(torch is None, "requires ComfyUI torch")
class TestFramePinsHandoff(unittest.TestCase):
    def setUp(self):
        self.image = torch.zeros((1, 8, 8, 3))
        self.common = dict(model=1, clip=2, video_vae=3, audio_vae=4, width=480, height=864,
                           sampler="euler", scheduler="default", steps=6, cfg=1, seed=42)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def single(self, **kwargs):
        with patch.object(nodes, "execute_shots") as run:
            nodes.TelaProReferenceToVideo().run(**self.common, seconds=3, frame_rate=24, prompt="test", **kwargs)
            shots, layout = run.call_args.args
        return runner._materialize_shot_media(shots[0], layout, self.work)

    def director(self, timeline_data="", **kwargs):
        with patch.object(nodes, "execute_shots") as run:
            nodes.TelaProDirector().run(**self.common, task_type="ref2v", timeline_data=timeline_data, **kwargs)
            return run.call_args.args

    def test_image_batch_without_remake_and_legacy_shorthand(self):
        batch = self.image.repeat((3, 1, 1, 1))
        cfg, = TelaProFramePins().build(picture_2=0)
        payload = self.single(picture_1=batch, pins_cfg=cfg)
        opts = _h3_options({}, payload)
        self.assertIn("pins=none,0,none", opts)
        self.assertIn("keyframe-until=0", opts)
        self.assertNotIn("remake=on", opts)
        legacy, = TelaProSwapPins().build(True, "0", .9)
        self.assertEqual(self.single(picture_1=batch, pins_cfg=legacy)["pins"], "none,none,0")

    def test_remake_clips_before_checking_frame_indices(self):
        inputs = dict(picture_1=self.image, video_1_frames=self.image.repeat((25, 1, 1, 1)))
        cfg, = TelaProFramePins().build(remake=True, picture_1=22)
        with self.assertRaisesRegex(ValueError, "0–21"):
            self.single(**inputs, pins_cfg=cfg)
        cfg, = TelaProFramePins().build(remake=True, picture_1=21, keyframe_until=.9)
        payload = self.single(**inputs, pins_cfg=cfg)
        self.assertEqual(payload["frames"], 22)
        opts = _h3_options({}, payload)
        for option in ("remake=on", "pins=21", "keyframe-until=0.9"):
            self.assertIn(option, opts)

    def test_shot_group_preserved_or_overridden_by_director(self):
        cfg, = TelaProFramePins().build(picture_1=7)
        groups, = nodes.TelaProShotGroup().pack(39, "clip", picture_1=self.image,
                                                pins_cfg=cfg, swap_enabled=True, pins="4")
        shots, _ = self.director(shot_groups=groups)
        self.assertFalse(shots[0].swap_enabled)
        self.assertEqual(shots[0].pins_for_images(1), "7")
        disabled, = TelaProSwapPins().build(False, "4", .9)
        shots, _ = self.director(shot_groups=groups, pins_cfg=disabled)
        self.assertEqual(shots[0].pins_for_images(1), "")

    def test_timeline_pictures_precede_unpinned_continuity(self):
        raw = json.dumps([dict(frames=39, prompt="test", refs=["a.png"], swapEnabled=True, pins="0")])
        cfg, = TelaProFramePins().build(picture_1=9)
        shots, layout = self.director(timeline_data=raw, pins_cfg=cfg)
        self.assertFalse(shots[0].swap_enabled)
        with patch.object(runner, "resolve_input_media"), patch.object(runner, "load_image_tensor", return_value=self.image):
            payload = runner._materialize_shot_media(shots[0], layout, self.work, extra_first_frame=self.image)
        self.assertEqual(payload["pins"], "9,none")
        self.assertEqual(Path(payload["sheet_paths"][-1]).name, "continuity.png")
        with self.assertRaisesRegex(ValueError, "picture_1"):
            runner._materialize_shot_media(replace(shots[0], image_files=()), layout, self.work,
                                           extra_first_frame=self.image)
