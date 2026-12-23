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

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from tela_timeline_test.nodes import director_nodes as nodes


class TestTimelineOptions(unittest.TestCase):
    def test_director_template_has_a_runnable_timeline_without_uploads(self):
        path = Path(__file__).resolve().parents[1] / "example_workflows" / "tela_pro_director.json"
        graph = json.loads(path.read_text(encoding="utf-8"))
        node = next(n for n in graph["nodes"] if n["type"] == "TelaProDirector")
        values = node["widgets_values"]
        shots, layout = parse_timeline_data(values[9], task_type=values[0], width=values[1],
                                            height=values[2], frame_rate=values[17])
        self.assertEqual([shot.frames for shot in shots], [39, 56])
        self.assertEqual(layout.frame_rate, 24)
        for shot in shots:
            self.assertTrue(shot.prompt.strip())
            self.assertFalse(shot.image_files or shot.video_files or shot.audio_files)

    def setUp(self):
        self.common = dict(commonEnabled=True, refs=["common.png"])
        self.seg = dict(prompt="one", frames=39, refs=["images/b.png", "common.png"],
                        framePins=[dict(image="images/b.png", frame=38), dict(image="common.png", frame=0)])

    def raw(self, *segments):
        return json.dumps({"global": self.common, "segments": segments})

    def parse(self, *segments, **kwargs):
        return parse_timeline_data(self.raw(*segments), **kwargs)[0]

    def test_legacy_frame_pins_are_ignored_without_changing_references(self):
        old = dict(self.seg, pins="0", keyframeUntil=.4, swapEnabled=False)
        a, b = self.parse(old, dict(prompt="two", frames=22))
        self.assertEqual(a.image_files, ("common.png", "images/b.png"))
        self.assertEqual((a.frame_pins, a.pins, a.pins_for_images(2)), ((), "", ""))
        self.assertEqual(a.keyframe_until, .9)
        self.assertFalse(a.swap_enabled)
        self.assertEqual(b.pins_for_images(1), "")
        self.assertEqual(b.keyframe_until, .9)

    def test_legacy_media_and_single_values_preserve_reference_order(self):
        common = {"index": 0, "imageFile": "common.png", "fileName": "original.png",
                  "type": "input", "subfolder": "old"}
        self.common.update(refs=common, refAudios="music.wav")
        seg = dict(self.seg, refs=[{"fileName": "images/b.png"}, "common.png"],
                   refVideos={"videoFile": "videos/walk.mp4", "subfolder": "old", "type": "output"},
                   refAudios=[{"audioFile": "voice.wav", "fileName": "original.wav"}])
        shot, = self.parse(seg)
        self.assertEqual(shot.image_files, ("common.png", "images/b.png"))
        self.assertEqual(shot.pins_for_images(2), "")
        self.assertEqual(shot.video_files, ("videos/walk.mp4",))
        self.assertEqual(shot.audio_files, ("voice.wav", "music.wav"))

    def test_input_descriptors_for_images_and_i2v_endpoints(self):
        image = {"type": "input", "subfolder": "images", "filename": "b.png"}
        seg = dict(self.seg, refs=[{"imageFile": image}, {"name": "images\\b.png", "subfolder": "images"}],
                   framePins=[{"image": image, "frame": 38}],
                   firstFrame={"imageFile": "common.png"}, lastFrame=image)
        shot, = self.parse(seg)
        self.assertEqual(shot.image_files, ("common.png", "images/b.png"))
        self.assertEqual(shot.pins_for_images(2), "")
        shot, = self.parse(seg, task_type="i2v")
        self.assertEqual((shot.first_frame_file, shot.last_frame_file), ("common.png", "images/b.png"))

    def test_invalid_media_values_do_not_become_paths(self):
        refs = [None, {}, {"imageFile": 42}, {"imageFile": {}}, {"filename": "[object Object]"},
                {"name": "pic.png", "subfolder": "../temp"}, {"filename": "C:\\other.png"},
                {"filename": "/outside.png"}, {"filename": "pic.png [output]"}]
        seg = dict(prompt="test", frames=39, refs=refs,
                   refVideos={"filename": "v.mp4", "type": "output"}, refAudios=7,
                   firstFrame={"imageFile": []}, lastFrame=False)
        shot, = self.parse(seg)
        self.assertEqual(shot.image_files, ("common.png",))
        self.assertEqual((shot.video_files, shot.audio_files), ((), ()))
        self.assertEqual((shot.first_frame_file, shot.last_frame_file), ("", ""))

    def test_existing_explicit_paths_keep_comfy_annotations(self):
        self.common["commonEnabled"] = False
        seg = dict(prompt="test", frames=39, refs=["a.png [input]", {"imageFile": "b.png [output]"}])
        shot, = self.parse(seg)
        self.assertEqual(shot.image_files, ("a.png [input]", "b.png [output]"))

    def test_legacy_fallback_and_external_override(self):
        seg = dict(self.seg, swapEnabled=True, pins="4", framePins=[{}, None, {"frame": -1}])
        a, = self.parse(seg)
        self.assertEqual(a.pins_for_images(2), "none,4")
        a, = self.parse(dict(self.seg, swapEnabled=True, pins="4", keyframeUntil=.7))
        self.assertEqual((a.swap_enabled, a.pins_for_images(2), a.keyframe_until), (True, "none,4", .7))
        a, = self.parse(dict(seg, framePins=[{"image": "missing", "frame": 0}]),
                        override_swap_from_external=True, default_frame_pins=((2, 3),), default_keyframe_until=.25)
        self.assertFalse(a.swap_enabled)
        self.assertEqual(a.pins_for_images(2), "none,3")
        self.assertEqual(a.keyframe_until, .25)

    def test_removed_panel_fields_cannot_break_old_workflows(self):
        clean = dict(prompt="one", frames=39, refs=self.seg["refs"])
        for rows in ([dict(image="gone", frame=0)], [dict(image="common.png", frame=39)], "0"):
            with self.subTest(rows=rows):
                old = dict(clean, framePins=rows, pins="3", keyframeUntil="obsolete")
                self.assertEqual(self.parse(old), self.parse(clean))

    def test_non_ref_modes_and_disabled_segments(self):
        bad = dict(self.seg, framePins=["invalid"], refMods=[{"file": "../bad"}])
        for mode in ("t2v", "i2v"):
            a, = self.parse(bad, task_type=mode)
            self.assertEqual((a.frame_pins, a.refmods), ((), ()))
        a, = self.parse(dict(bad, enabled=False), self.seg)
        self.assertEqual(a.index, 1)

    def test_legacy_panel_refmods_are_ignored_without_changing_shots(self):
        first = dict(self.seg, continuity=False)
        second = dict(self.seg, prompt="two", continuity=True)
        old = dict(first, refMods=[dict(file="missing.safetensors", strength=.7, copies=1)])
        shots = self.parse(old, dict(second, refMods="obsolete"))
        self.assertEqual(shots, self.parse(first, second))
        self.assertEqual([s.refmods for s in shots], [(), ()])
        self.assertEqual([s.continuity for s in shots], [False, True])
        self.assertEqual(shots[0].pins_for_images(2), "")

    @unittest.skipIf(torch is None, "requires ComfyUI torch")
    def test_director_ignores_panel_files_and_honors_wired_inputs(self):
        params = dict(model=1, clip=2, video_vae=3, audio_vae=4, width=640, height=384,
                      sampler="euler", scheduler="default", steps=6, cfg=1, seed=42, task_type="ref2v")
        raw = self.raw(dict(self.seg, refMods=[dict(file="missing.safetensors")]), self.seg)
        global_ref = RefMod(Path("shared.safetensors"), .75)
        with patch.object(nodes, "execute_shots") as run, patch.dict(sys.modules, folder_paths=None):
            d = nodes.TelaProDirector()
            d.run(**params, timeline_data=raw)
            self.assertEqual([s.refmods for s in run.call_args.args[0]], [(), ()])
            d.run(**params, timeline_data=raw, refmods=(global_ref,))
            a, b = run.call_args.args[0]
            self.assertEqual(a.refmods, (global_ref,))
            self.assertEqual(b.refmods, (global_ref,))
            self.assertEqual(a.pins_for_images(2), "")
            d.run(**params, timeline_data=raw, pins_cfg={"frame_pins": ((1, 0),), "keyframe_until": 0})
            self.assertEqual([s.pins_for_images(2) for s in run.call_args.args[0]], ["0,none", "0,none"])
            groups, = nodes.TelaProShotGroup().pack(39, "wired")
            d.run(**params, timeline_data=raw, shot_groups=groups)
            shot, = run.call_args.args[0]
            self.assertEqual((shot.refmods, shot.frame_pins), ((), ()))
