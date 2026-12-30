"""Check native H3 control options and multi-shot frame partitioning on CPU."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np

pkg = types.ModuleType("tela_control_test")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg

try:
    import torch
    from safetensors.torch import save_file
except ModuleNotFoundError:
    torch = None
else:
    from tela_control_test.core.plan import ShotSpec
    from tela_control_test.nodes.controlnet import TelaProControlNet
    from tela_control_test.runtime import installer


@unittest.skipIf(torch is None, "requires ComfyUI torch and safetensors")
class TestControlNet(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.model = self.root / "model_patches" / "minimax_h3_fun_controlnet_union_2.0_pruned_int8.safetensors"
        self.model.parent.mkdir()
        self.header = {
            "control_proj_in.weight": torch.zeros(1),
            "control_blocks.0.after_proj.weight": torch.zeros(1),
            "control_blocks.0.adaln_proj.linear.weight": torch.zeros(1, 8),
        }
        save_file(self.header, str(self.model))
        folders = types.SimpleNamespace(
            get_filename_list=lambda kind: ["other.safetensors", self.model.name],
            get_full_path_or_raise=lambda kind, name: str(self.root / kind / name),
        )
        mock = patch.dict(sys.modules, folder_paths=folders)
        mock.start()
        self.addCleanup(mock.stop)
        self.node = TelaProControlNet()
        self.image = torch.ones(1, 16, 16, 3)
        self.shots = [ShotSpec(i, "test", "", 5, True, "ref2v") for i in (1, 3, 4)]

    def test_chain_and_static_map(self):
        from PIL import Image

        inputs = self.node.INPUT_TYPES()
        self.assertEqual(inputs["required"]["controlnet"][1]["default"], self.model.name)
        self.assertEqual(inputs["optional"]["video_options"][0], self.node.RETURN_TYPES[0])
        before = {"preview": "linear"}
        out, = self.node.build(self.model.name, 1.5, 0, .75, control_image=self.image, video_options=before)
        self.assertEqual(before, {"preview": "linear"})
        self.assertEqual(out["preview"], "linear")
        write = out["controlnet"].prepare_writer(self.root, self.shots)
        self.assertFalse((self.root / "control.png").exists())
        options = {shot.index: write(shot, 5) for shot in self.shots}
        self.assertEqual(set(options), {1, 3, 4})
        self.assertEqual(len(set(options.values())), 1)
        for model, control in options.values():
            self.assertEqual(model, f"controlnet={self.model}:1.5:0:0.75")
            with Image.open(control.removeprefix("control=")) as im:
                self.assertEqual(im.getpixel((0, 0)), (255, 255, 255))
        with self.assertRaisesRegex(ValueError, "一个 ControlNet"):
            self.node.build(self.model.name, control_image=self.image, video_options=out)
        self.assertEqual(self.node.build("missing", strength=0, video_options=before), (before,))

    def test_dynamic_rank_checks_runtime_only_before_decoding(self):
        self.header["control_blocks.0.adaln_proj.linear.weight"] = torch.zeros(1, 16)
        save_file(self.header, str(self.model), metadata={"minimax_h3_fun_controlnet": "adaln_basis"})
        video = Mock()
        video.get_components.return_value = types.SimpleNamespace(images=self.image, frame_rate=24, audio=None)
        with patch.object(installer, "find_executable", return_value=Path("tela")) as find, \
                patch.object(installer, "probe_abi_and_version") as probe:
            cfg, = self.node.build(self.model.name, control_video=video)
            spec = cfg["controlnet"]
            self.assertEqual(spec.adaln_rank, 16)
            find.assert_not_called()
            probe.assert_not_called()
            for version in ("0.5.26", "0.6.1", "unknown"):
                probe.return_value = (version, 5)
                with self.subTest(version=version), self.assertRaisesRegex(RuntimeError, "16.*0.6.2"):
                    spec.prepare_writer(self.root, self.shots)
            video.get_components.assert_not_called()
            probe.return_value = ("0.6.2", 5)
            writer = spec.prepare_writer(self.root, self.shots)
            self.assertEqual(writer(self.shots[0])[0], f"controlnet={self.model}:1:0:1")
            video.get_components.assert_called_once()

    def test_unpruned_and_invalid_rank_are_rejected(self):
        for shape in ((1,), (1, 0), (1, 2688), (1, 2700), (1, 8, 1)):
            with self.subTest(shape=shape):
                self.header["control_blocks.0.adaln_proj.linear.weight"] = torch.zeros(shape)
                save_file(self.header, str(self.model))
                with self.assertRaisesRegex(ValueError, "pruned"):
                    self.node.build(self.model.name, control_image=self.image)

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs FFmpeg")
    def test_video_and_image_batch_do_not_restart_each_shot(self):
        from PIL import Image

        pixels = torch.arange(8).reshape(-1, 1, 1, 1).expand(8, 16, 16, 3).float() / 255
        comp = types.SimpleNamespace(images=pixels, frame_rate=24, audio=None)
        video = types.SimpleNamespace(get_components=Mock(return_value=comp))
        for source, prefixes in (({"control_video": video}, {}), ({"control_image": pixels}, {1: 5, 3: 2, 4: 5})):
            options, = self.node.build(self.model.name, **source)
            work_dir = self.root / next(iter(source))
            work_dir.mkdir()
            write = options["controlnet"].prepare_writer(work_dir, self.shots)
            per_shot = {}
            for shot in self.shots:
                self.assertEqual(len(list(work_dir.iterdir())), len(per_shot))
                per_shot[shot.index] = write(shot, prefixes.get(shot.index, 0))
            for i, expected in [(1, range(5)), (3, range(5, 8))]:
                path = per_shot[i][1].removeprefix("control=")
                rgb = subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-i", path,
                                               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
                values = np.frombuffer(rgb, dtype=np.uint8).reshape(-1, 16, 16, 3)
                self.assertEqual(values[:, 0, 0, 0].tolist(), [expected[0]] * prefixes.get(i, 0) + list(expected))
            with Image.open(per_shot[4][1].removeprefix("control=")) as im:
                self.assertEqual(im.getpixel((0, 0)), (7, 7, 7))
        video.get_components.assert_called_once()

    def test_invalid_sources_ranges_and_weights(self):
        for changes in ({}, {"control_image": self.image, "control_video": object()}):
            with self.assertRaisesRegex(ValueError, "control_image"):
                self.node.build(self.model.name, **changes)
        for kwargs in (dict(start=.9, end=.3), dict(start=-.2), dict(end=1.1),
                       dict(strength=-.1), dict(strength=float("nan"))):
            with self.assertRaises(ValueError):
                self.node.build(self.model.name, control_image=self.image, **kwargs)
        cfg, = self.node.build(self.model.name, control_image=self.image[:0])
        with self.assertRaisesRegex(ValueError, "为空"):
            cfg["controlnet"].prepare_writer(self.root, self.shots)
        save_file(self.header, str(self.model), metadata={"minimax_h3_fun_controlnet": "unpruned"})
        with self.assertRaisesRegex(ValueError, "pruned"):
            self.node.build(self.model.name, control_image=self.image)
        save_file({"other": torch.zeros(1)}, str(self.model))
        with self.assertRaisesRegex(ValueError, "ControlNet-Union"):
            self.node.build(self.model.name, control_image=self.image)
