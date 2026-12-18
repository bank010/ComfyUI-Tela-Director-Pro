"""Ideogram node and example workflow, independent of ComfyUI and a CUDA runtime."""

import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
pkg = types.ModuleType("tela_ideogram_test")
pkg.__path__ = [str(ROOT)]
render = Mock(return_value=("image", "report"))
with patch.dict(sys.modules, {
    pkg.__name__: pkg,
    f"{pkg.__name__}.core.runner": types.SimpleNamespace(execute_image_render=render),
}):
    from tela_ideogram_test.nodes.ideogram import MISSING_MARKER, TelaProIdeogram


def image(batch=1, height=1024, width=1024):
    return types.SimpleNamespace(ndim=4, shape=(batch, height, width, 3))


class TestIdeogram(unittest.TestCase):
    def setUp(self):
        render.reset_mock()
        self.files = {
            "diffusion_models": "ideogram_4.6_int8_convrot.safetensors",
            "text_encoders": "qwen3vl_8b_int8_convrot.safetensors",
            "vae": "flux2-vae.safetensors",
        }
        self.folders = types.SimpleNamespace(
            get_filename_list=lambda kind: ["minimax_h3.safetensors", self.files[kind]],
            get_full_path_or_raise=lambda kind, name: str(ROOT / kind / name),
        )
        mock_paths = patch.dict(sys.modules, folder_paths=self.folders)
        mock_paths.start()
        self.addCleanup(mock_paths.stop)
        self.defaults = {
            name: spec[1]["default"] for name, spec in TelaProIdeogram.INPUT_TYPES()["required"].items()
        }

    def test_t2i_and_workflow_widgets(self):
        sample = json.loads((ROOT / "example_workflows/tela_pro_ideogram.json").read_text(encoding="utf-8"))
        node = next(n for n in sample["nodes"] if n["type"] == TelaProIdeogram.__name__)
        widgets = node["widgets_values"]
        self.assertEqual(widgets[:7], [*self.files.values(), 0, 0, 12, 42])
        self.assertEqual(widgets[9:], ["on", "auto", 1.0, False])
        args = {**self.defaults, "prompt": widgets[8]}
        self.assertEqual(TelaProIdeogram().run(**args), ("image", "report"))
        kwargs = render.call_args.kwargs
        for key, kind in zip(("model", "clip", "vae_obj"), self.files):
            self.assertEqual(kwargs[key], ROOT / kind / self.files[kind])
        self.assertEqual(kwargs["family"], "ideogram4")
        self.assertEqual((kwargs["width"], kwargs["height"], kwargs["steps"]), (0, 0, 12))
        self.assertEqual(kwargs["ref_images"], ())

    def test_does_not_default_to_an_unrelated_checkpoint(self):
        self.folders.get_filename_list = lambda kind: ["minimax_h3.safetensors"]
        spec = TelaProIdeogram.INPUT_TYPES()["required"]
        self.assertEqual(spec["checkpoint"][1]["default"], MISSING_MARKER)
        with self.assertRaisesRegex(FileNotFoundError, "ideogram_4.6"):
            TelaProIdeogram().run(**{**self.defaults, "checkpoint": MISSING_MARKER})
        render.assert_not_called()

    def test_multi_ref_inpaint(self):
        canvas, mask, a, b = image(), image(), image(batch=2), image()
        TelaProIdeogram().run(**{**self.defaults, "snapback": "off", "width": 1040, "height": 1024},
                               picture_1=a, picture_3=b, canvas_image=canvas, mask=mask, facefix=True, denoise=0.9)
        kwargs = render.call_args.kwargs
        self.assertEqual(kwargs["ref_images"], (a, b))
        self.assertIs(kwargs["canvas_image"], canvas)
        self.assertIs(kwargs["mask_image"], mask)
        self.assertTrue(kwargs["facefix"])
        self.assertEqual((kwargs["snapback"], kwargs["denoise"], kwargs["width"]), ("off", 0.9, 1040))

    def test_invalid_edits_and_geometry(self):
        for edits in (
            {"facefix": True, "canvas_image": image()}, {"mask": image()}, {"denoise": 0.5},
            {"width": 1024}, {"width": 1025, "height": 1024}, {"width": 8192, "height": 256},
            {"width": 8192, "height": 4096}, {"picture_1": image(10)}, {"canvas_image": image(2)},
            {"picture_1": image(2, 4096, 4096)}, {"picture_1": image(1, 128, 128)},
        ):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                TelaProIdeogram().run(**{**self.defaults, **edits})
        render.assert_not_called()
