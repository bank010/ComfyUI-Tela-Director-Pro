"""File selection, H3_REF_MODS staging, and per-shot option isolation."""

from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

pkg = types.ModuleType("tela_refmod_test")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg

from tela_refmod_test.core.plan import ShotSpec
from tela_refmod_test.core.refmods import RefMod, prepare_refmods
from tela_refmod_test.core.worker import _build_options
from tela_refmod_test.nodes.refmods import TelaProRefMod, register_refmods

try:
    import torch
    from safetensors import safe_open
except ModuleNotFoundError:
    torch = None
else:
    from tela_refmod_test.nodes import director_nodes as director


class TestRefMod(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.file = self.root / "角色" / "hero.safetensors"
        self.file.parent.mkdir()
        self.file.touch()
        self.folders = types.SimpleNamespace(
            models_dir=str(self.root),
            add_model_folder_path=lambda key, path: self.assertEqual((key, Path(path)), ("refmods", self.root / "refmods")),
            get_filename_list=lambda key: ["角色/hero.safetensors", "hero.json", "style.pt"],
            get_full_path_or_raise=lambda key, name: str(self.root / name),
        )
        folders = patch.dict(sys.modules, folder_paths=self.folders)
        folders.start()
        self.addCleanup(folders.stop)
        self.node = TelaProRefMod()
        self.shot = ShotSpec(1, "a", "", 73, False, "ref2v")

    def test_files_and_saved_workflows(self):
        register_refmods()
        files = self.node.INPUT_TYPES()["required"]["refmod"][0]
        self.assertEqual(files, ["none", "角色/hero.safetensors"])
        entry, = self.node.build(r"角色\hero.safetensors", .625, 3)
        self.assertEqual(entry, (RefMod(self.file, .625, 3),))
        first = self.node.IS_CHANGED(files[1])
        self.file.write_bytes(b"updated")
        self.assertNotEqual(first, self.node.IS_CHANGED(files[1]))
        self.assertEqual(self.node.build("missing.safetensors", 0, previous=entry), (entry,))
        self.assertEqual(self.node.build(), ((),))
        with self.assertRaises(ValueError):
            self.node.build("../hero.safetensors")
        self.file.unlink()
        with self.assertRaises(FileNotFoundError):
            prepare_refmods([replace(self.shot, refmods=entry)], self.root)

    def test_invalid_values(self):
        for weight, copies in ((float("nan"), 1), (1.01, 1), (-.1, 1), (True, 1), (1, 1.5), (1, 11), (1, 0)):
            with self.subTest(weight=weight, copies=copies), self.assertRaises(ValueError):
                self.node.build("角色/hero.safetensors", weight, copies)
        for mods in ("test", [1], [(object(), 1)], [(object(), -1)]):
            with self.subTest(mods=mods), self.assertRaises(ValueError):
                self.node.build(mods=mods)

    @unittest.skipIf(torch is None, "requires ComfyUI torch and safetensors")
    def test_loader_selection_and_order_survive_roundtrip(self):
        visual = types.SimpleNamespace(latent=torch.ones((1, 24, 2, 4, 6)).transpose(3, 4),
                                       metadata=lambda: {"kind": "video", "name": "画面"})
        audio = types.SimpleNamespace(latent=torch.zeros((1, 32, 2, 13)), metadata=lambda: {"kind": "audio"})
        prefix, = self.node.build("角色/hero.safetensors", .5, 2)
        mods, = self.node.build(previous=prefix, mods=[(visual, .9), (visual, .9), (audio, .7), (audio, 0)])
        shots = [replace(self.shot, refmods=mods), replace(self.shot, index=2, refmods=prefix),
                 replace(self.shot, index=3), replace(self.shot, index=4, refmods=mods)]
        refs = prepare_refmods(shots, self.root)
        self.assertEqual(len(prefix), 1)
        self.assertEqual(refs[1], refs[4])
        self.assertEqual(refs[2], [f"{self.file}:0.5:2"])
        self.assertNotIn(3, refs)
        self.assertEqual(refs[1][1], refs[1][2])
        self.assertEqual(len(list(self.root.glob("*.safetensors"))), 2)
        for spec, member in ((refs[1][1], visual), (refs[1][3], audio)):
            filename, strength, copies = spec.rsplit(":", 2)
            self.assertEqual(copies, "1")
            self.assertEqual(float(strength), .9 if member is visual else .7)
            with safe_open(filename, framework="pt", device="cpu") as saved:
                self.assertEqual(json.loads(saved.metadata()["refmod_meta"]), member.metadata())
                self.assertTrue(torch.equal(saved.get_tensor("latent"), member.latent))
        cfg = dict(checkpoint="m", text_encoder="te", tokenizer="tok", vram_budget="auto", sampler="euler", steps=6)
        for i in (1, 2, 3):
            opts = _build_options(cfg, {"refmods": refs.get(i, [])})
            self.assertEqual([s[7:] for s in opts if s.startswith("refmod=")], refs.get(i, []))
            self.assertFalse(any(s.startswith(("pins=", "remake=")) for s in opts))

    @unittest.skipIf(torch is None, "requires ComfyUI torch and safetensors")
    def test_malformed_external_tensor(self):
        invalid = types.SimpleNamespace(latent=torch.ones((1, 24, 1, 3, 4)), metadata=lambda: {"kind": "image"})
        with self.assertRaisesRegex(ValueError, "尺寸"):
            prepare_refmods([replace(self.shot, refmods=(RefMod(invalid, 1),))], self.root)

    @unittest.skipIf(torch is None, "requires ComfyUI torch")
    def test_global_and_local_inputs(self):
        common = dict(model=1, clip=2, video_vae=3, audio_vae=4, width=480, height=864, sampler="euler",
                      scheduler="default", steps=6, cfg=1, seed=42)
        shared = (RefMod(self.file, .6),)
        local = (RefMod(self.file, .2),)
        extra = dict(picture_9=9, video_2="v2", video_3="v3", audio_3="a3", refmods=local)
        group = director.TelaProShotGroup()
        one, = group.pack(73, "one", **extra)
        two, = group.pack(73, "two", prev_groups=one)
        with patch.object(director, "execute_shots") as run:
            director.TelaProReferenceToVideo().run(**common, seconds=3, frame_rate=24, prompt="a", **extra)
            shot = run.call_args.args[0][0]
            self.assertEqual((shot.image_tensors, shot.video_inputs, shot.audio_inputs, shot.refmods),
                             ((9,), ("v2", "v3"), ("a3",), local))
            d = director.TelaProDirector()
            d.run(**common, task_type="ref2v", timeline_data="", shot_groups=two, refmods=shared)
            self.assertEqual([s.refmods for s in run.call_args.args[0]], [shared + local, ()])
            self.assertEqual(two[0].refmods, local)
            d.run(**common, task_type="ref2v", timeline_data='[{"prompt":"test","frames":73}]', refmods=shared)
            self.assertEqual(run.call_args.args[0][0].refmods, shared)
            d.run(**common, task_type="t2v", timeline_data="", shot_groups=two)
            self.assertEqual([(s.task_type, s.refmods) for s in run.call_args.args[0]],
                             [("ref2v", local), ("t2v", ())])
            with self.assertRaisesRegex(ValueError, "Ref2V"):
                d.run(**common, task_type="t2v", timeline_data="", shot_groups=two[1:], refmods=shared)
            with self.assertRaisesRegex(ValueError, "Viggle Remake"):
                director.TelaProReferenceToVideo().run(**common, seconds=3, frame_rate=24, prompt="a",
                                                       pins_cfg={"enabled": True}, **extra)
