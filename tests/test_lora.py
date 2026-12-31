"""Check native MODEL cloning and Tela's per-LoRA options without loading weights."""

from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

pkg = types.ModuleType("tela_lora_test")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg

from tela_lora_test.io_lib import comfy_bridge as bridge
from tela_lora_test.nodes.lora import TelaProLoRAAdvanced

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from tela_lora_test.core import runner
    from tela_lora_test.core.worker import _build_options


class Patcher:
    """ComfyUI copies attachments on clone, but not arbitrary attributes."""

    def __init__(self, path):
        self.cached_patcher_init = (None, (path,))
        self.attachments = {}

    def clone(self):
        copy = Patcher(self.cached_patcher_init[1][0])
        copy.attachments = self.attachments.copy()
        return copy

    def get_attachment(self, key):
        return self.attachments.get(key)

    def set_attachments(self, key, value):
        self.attachments[key] = value


class TestAdvancedLoRA(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.name = "角色/hero.safetensors"
        self.path = root / "loras" / self.name
        self.path.parent.mkdir(parents=True)
        self.path.touch()
        self.native = root / "loras" / "style.safetensors"
        self.native.touch()
        folders = types.SimpleNamespace(
            get_filename_list=lambda kind: [self.name, self.native.name],
            get_full_path_or_raise=lambda kind, name: str(root / kind / name),
        )
        mock = patch.dict(sys.modules, folder_paths=folders)
        mock.start()
        self.addCleanup(mock.stop)
        self.node = TelaProLoRAAdvanced()
        self.model = Patcher(self.native)

    def test_bypass_default_and_file_cache(self):
        self.assertIs(self.node.apply(self.model, "none")[0], self.model)
        self.assertIs(self.node.apply(self.model, "missing.safetensors", 0)[0], self.model)
        new, = self.node.apply(self.model, self.name)
        self.assertIsNot(new, self.model)
        self.assertEqual(bridge.get_model_loras(new.clone()), (f"{self.path}:1:branch",))
        self.assertEqual(bridge.get_model_loras(self.model), ())
        inputs = dict(model=self.model, lora_name=self.name)
        before = self.node.IS_CHANGED(**inputs)
        self.assertEqual(before, self.node.IS_CHANGED(**inputs))
        self.path.write_bytes(b"updated")
        self.assertNotEqual(before, self.node.IS_CHANGED(**inputs))

    def test_sigma_and_block_selection(self):
        model, = self.node.apply(self.model, self.name, .75, .4)
        self.assertEqual(bridge.get_model_loras(model), (f"{self.path}:0.75:branch:sigma=0.4..1:blocks=0..49",))
        for blocks in ("0..9,15,20..29", "0, 2..4"):
            with self.subTest(blocks=blocks):
                new, = self.node.apply(self.model, self.name, blocks=blocks)
                spec = f"{self.path}:1:branch:blocks=" + blocks.replace(" ", "")
                self.assertEqual(bridge.get_model_loras(new), (spec,))
        point, = self.node.apply(self.model, self.name, sigma_min=.4, sigma_max=.4)
        self.assertIn(":sigma=0.4..0.4:", bridge.get_model_loras(point)[0])

    def test_distinct_windows_on_the_same_file(self):
        early, = self.node.apply(self.model, self.name, .8, .6, 1)
        both, = self.node.apply(early, self.name, .3, 0, .5, "20..29")
        self.assertEqual(bridge.get_model_loras(both), (
            f"{self.path}:0.8:branch:sigma=0.6..1:blocks=0..49",
            f"{self.path}:0.3:branch:sigma=0..0.5:blocks=20..29",
        ))
        self.assertEqual(len(bridge.get_model_loras(early)), 1)

    def test_invalid_values(self):
        for args in [
            dict(strength_model=float("nan")), dict(sigma_min=float("inf")), dict(sigma_max=float("nan")),
            dict(sigma_min=-.01), dict(sigma_max=1.01), dict(sigma_min=.6, sigma_max=.4),
            *(dict(blocks=b) for b in ("-1", "50", "1..50", "3..1", "1,,3", "2..", "0:branch")),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.node.apply(self.model, self.name, **args)

    def test_mixed_native_and_advanced_stack(self):
        class LoraLoader:
            def load_lora(self, model, clip, lora_name, strength_model, strength_clip):
                return model.clone(), clip

        comfy = types.ModuleType("comfy")
        comfy.sd = types.ModuleType("comfy.sd")
        modules = {"comfy": comfy, "comfy.sd": comfy.sd, "nodes": types.SimpleNamespace(LoraLoader=LoraLoader)}
        self.model._tela_pro_loras = ("legacy:1:branch",)
        with patch.dict(sys.modules, modules), patch.object(bridge, "_PATCHED_LORAS", False):
            bridge.install_lora_tracker_hook()
            load = LoraLoader().load_lora
            clip_only, _ = load(self.model, object(), self.native.name, 0, 1)
            native, _ = load(clip_only, None, self.native.name, .5, 0)
            advanced, = self.node.apply(native.clone(), self.name)
            final, _ = load(advanced, None, self.native.name, -.25, 0)
        first = ("legacy:1:branch", f"{self.native}:0.5:branch")
        self.assertEqual(bridge.get_model_loras(native), first)
        expected = (*first, f"{self.path}:1:branch", f"{self.native}:-0.25:branch")
        self.assertEqual(bridge.get_model_loras(final.clone()), expected)

    @unittest.skipIf(torch is None, "requires ComfyUI torch")
    def test_video_image_and_worker_version_gate(self):
        plain, = self.node.apply(self.model, self.name)
        model, = self.node.apply(plain, self.native.name, sigma_min=.4, blocks="0, 2..4")
        spec = f"{self.native}:1:branch:sigma=0.4..1:blocks=0,2..4"
        aux = types.SimpleNamespace(patcher=self.model)
        video = bridge.resolve_from_comfy_objects(model.clone(), aux, aux, aux)[-1]
        image = runner._h3_image_models(model.clone(), aux, aux, False)["loras"]
        self.assertEqual(tuple(video), (f"{self.path}:1:branch", spec))
        self.assertEqual(tuple(image), tuple(video))
        engine = dict(checkpoint="m", text_encoder="te", tokenizer="tok", vram_budget="auto",
                      sampler="euler", steps=8, second_pass="split", loras=video[:1])
        with patch.object(runner, "probe_abi_and_version", return_value=("0.6.2", 5)):
            runner._prepare_features(Path("tela"), engine, [{}])
            for gated in [f"{self.native}:1:branch:blocks=3", spec]:
                engine["loras"] = [video[0], gated]
                with self.assertRaisesRegex(RuntimeError, r"0\.6\.3"):
                    runner._prepare_features(Path("tela"), engine, [{}])
        with patch.object(runner, "probe_abi_and_version", return_value=("0.6.3", 5)):
            report = " ".join(runner._prepare_features(Path("tela"), engine, [{}]))
            self.assertIn("sigma=0.4..1", report)
            self.assertIn("blocks=0,2..4", report)
            self.assertNotIn(str(self.native), report)
        opts = [o for o in _build_options(engine, {}) if o.startswith("lora=")]
        self.assertEqual(opts, ["lora=none", f"lora={video[0]}", f"lora={spec}"])
