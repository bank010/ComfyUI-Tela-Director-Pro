"""Panel-only segment controls, including global image deduplication and overrides."""

import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

pkg = types.ModuleType("tela_timeline_test")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg

from tela_timeline_test.core.plan import parse_timeline_data
from tela_timeline_test.core.refmods import RefMod
from tela_timeline_test.nodes.refmods import timeline_refmods

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from tela_timeline_test.nodes import director_nodes as nodes


class TestTimelineOptions(unittest.TestCase):
    def setUp(self):
        self.common = dict(commonEnabled=True, refs=["common.png"])
        self.seg = dict(prompt="one", frames=39, refs=["images/b.png", "common.png"],
                        framePins=[dict(image="images/b.png", frame=38), dict(image="common.png", frame=0)])
        self.root = Path(__file__).resolve().parent
        folders = types.SimpleNamespace(
            get_filename_list=lambda key: ["mods/a.safetensors", "b.safetensors", "model.pt"],
            get_full_path_or_raise=lambda key, name: str(self.root / name),
        )
        patcher = patch.dict(sys.modules, folder_paths=folders)
        patcher.start()
        self.addCleanup(patcher.stop)

    def raw(self, *segments):
        return json.dumps({"global": self.common, "segments": segments})

    def parse(self, *segments, **kwargs):
        return parse_timeline_data(self.raw(*segments), resolve_refmods=timeline_refmods, **kwargs)[0]

    def test_named_pins_and_segment_defaults(self):
        a, b = self.parse(self.seg, dict(prompt="two", frames=22))
        self.assertEqual(a.image_files, ("common.png", "images/b.png"))
        self.assertEqual(a.pins_for_images(2), "0,38")
        self.assertEqual(a.keyframe_until, 0)
        self.assertFalse(a.swap_enabled)
        self.assertEqual(b.pins_for_images(1), "")
        self.assertEqual(b.keyframe_until, .9)

    def test_legacy_fallback_and_external_override(self):
        seg = dict(self.seg, swapEnabled=True, pins="4", framePins=[{}, None, {"frame": -1}])
        a, = self.parse(seg)
        self.assertEqual(a.pins_for_images(2), "none,4")
        a, = self.parse(dict(self.seg, swapEnabled=True, pins="4", keyframeUntil=.7))
        self.assertEqual((a.swap_enabled, a.pins_for_images(2), a.keyframe_until), (True, "0,38", .7))
        a, = self.parse(dict(seg, framePins=[{"image": "missing", "frame": 0}]),
                        override_swap_from_external=True, default_frame_pins=((2, 3),))
        self.assertFalse(a.swap_enabled)
        self.assertEqual(a.pins_for_images(2), "none,3")

    def test_bad_pins(self):
        for rows in ([dict(image="gone", frame=0)], [dict(image="common.png", frame=39)],
                     [dict(image="common.png", frame=False)], [dict(image="common.png", frame=1.5)],
                     [*self.seg["framePins"], dict(image="common.png", frame=3)],
                     [dict(image="images/b.png", frame=0), dict(image="common.png", frame=0)], "0"):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "第 1 段"):
                self.parse(dict(self.seg, framePins=rows))

    def test_non_ref_modes_and_disabled_segments(self):
        bad = dict(self.seg, framePins=["invalid"], refMods=[{"file": "../bad"}])
        for mode in ("t2v", "i2v"):
            a, = self.parse(bad, task_type=mode)
            self.assertEqual((a.frame_pins, a.refmods), ((), ()))
        a, = self.parse(dict(bad, enabled=False), self.seg)
        self.assertEqual(a.index, 1)

    def test_file_order_and_whitelist(self):
        rows = [dict(file="none"), dict(file="missing", strength=0), dict(file=r"mods\a.safetensors"),
                dict(file="b.safetensors", strength=.5, copies=2)]
        a, b = self.parse(dict(self.seg, refMods=rows), self.seg)
        self.assertEqual(a.refmods, (RefMod(self.root / "mods/a.safetensors", 1),
                                     RefMod(self.root / "b.safetensors", .5, 2)))
        self.assertFalse(b.refmods)
        for row in (dict(file="../b.safetensors"), dict(file="model.pt"), dict(file="/tmp/b.safetensors"),
                    dict(file="b.safetensors", strength=False), dict(file="b.safetensors", copies=11)):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "第 2 段"):
                self.parse(self.seg, dict(self.seg, refMods=[row]))

    @unittest.skipIf(torch is None, "requires ComfyUI torch")
    def test_director_appends_panel_files_to_global_and_honors_shot_groups(self):
        params = dict(model=1, clip=2, video_vae=3, audio_vae=4, width=640, height=384,
                      sampler="euler", scheduler="default", steps=6, cfg=1, seed=42, task_type="ref2v")
        raw = self.raw(dict(self.seg, refMods=[dict(file="b.safetensors")]), self.seg)
        global_ref = RefMod(self.root / "shared.safetensors", .75)
        with patch.object(nodes, "execute_shots") as run:
            d = nodes.TelaProDirector()
            d.run(**params, timeline_data=raw, refmods=(global_ref,))
            a, b = run.call_args.args[0]
            self.assertEqual(a.refmods, (global_ref, RefMod(self.root / "b.safetensors", 1)))
            self.assertEqual(b.refmods, (global_ref,))
            self.assertEqual(a.pins_for_images(2), "0,38")
            groups, = nodes.TelaProShotGroup().pack(39, "wired")
            d.run(**params, timeline_data=raw, shot_groups=groups)
            shot, = run.call_args.args[0]
            self.assertEqual((shot.refmods, shot.frame_pins), ((), ()))
