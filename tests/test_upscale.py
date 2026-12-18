"""Exercise the ComfyUI model selectors and the Tela RefVSR option contract."""

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

# Load plugin modules without executing the ComfyUI entry point.
pkg = types.ModuleType("tela_upscale_test")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg

from tela_upscale_test.nodes.upscale import upscale_inputs, upscale_options, validate_upscale


class TestRefVSR(unittest.TestCase):
    def test_settings_and_model_resolution(self):
        models = {
            "latent_upscale_models": "TaoMate/upsampler.safetensors",
            "loras": "TaoMate/adapter.safetensors",
        }
        root = Path("/ComfyUI 用户/models").resolve()
        folders = types.SimpleNamespace(
            get_filename_list=lambda kind: [models[kind]],
            get_full_path_or_raise=lambda kind, name: str(root / kind / name),
        )
        with patch.dict(sys.modules, folder_paths=folders):
            inputs = upscale_inputs()
            self.assertEqual(inputs["refvsr_upsampler"][0], ["none", models["latent_upscale_models"]])
            self.assertEqual(inputs["refvsr_adapter"][0], ["none", models["loras"]])
            defaults = {name: params["default"] for name, (_, params) in inputs.items()}
            self.assertEqual(upscale_options(**defaults), ())
            opts = upscale_options(models["latent_upscale_models"], models["loras"])
            self.assertEqual(opts, (
                f"lora={root / 'loras' / models['loras']}:1.0",
                f"latent-upscaler={root / 'latent_upscale_models' / models['latent_upscale_models']}"
                ":x2:denoise=0.5:steps=2",
            ))
            custom = upscale_options(models["latent_upscale_models"], models["loras"], 1, 0.4)
            self.assertTrue(custom[1].endswith(":x2:denoise=0.4:steps=1"))

    def test_paired_weights_and_bounds(self):
        for args in [
            ("up", "none"), ("none", "adapter"), ("up", "adapter", 3),
            ("up", "adapter", 0), ("up", "adapter", 1, 0), ("up", "adapter", 2, 1.1),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                upscale_options(*args)

    def test_preflight_only_when_enabled(self):
        opts = ("lora=adapter.safetensors:1.0", "latent-upscaler=upsampler.safetensors:x2:steps=1")
        validate_upscale(opts)
        for conflict in [
            {"spectral": "speed"}, {"spectral": "on"}, {"swap_enabled": True},
            {"facefix": True}, {"image": True}, {"tail_guide": True},
        ]:
            with self.subTest(conflict=conflict):
                validate_upscale((), **conflict)
                with self.assertRaisesRegex(ValueError, "TaoMate"):
                    validate_upscale(opts, **conflict)
