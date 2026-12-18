"""H3 Spectral setup, per-shot checks and version-specific option syntax."""

from pathlib import Path
import sys
import types
import unittest


pkg = types.ModuleType("tela_spectral_test")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg

from tela_spectral_test.core.spectral import spectral_for_version, validate_spectral
from tela_spectral_test.nodes.runtime_nodes import TelaProRuntimeSettings


class TestSpectral(unittest.TestCase):
    @staticmethod
    def build(mode, **kwargs):
        cfg, = TelaProRuntimeSettings().build("spark", "off", .25, "off", "auto", "", spectral=mode, **kwargs)
        return cfg["spectral"]

    def test_widgets_append_and_defaults_preserve_old_workflows(self):
        widget_names = list(TelaProRuntimeSettings.INPUT_TYPES()["optional"])
        self.assertEqual(widget_names[-4:], ["refvsr_denoise", "spectral_delta", "spectral_min_scale", "spectral_schedule"])
        for mode in ("off", "on", "speed"):
            self.assertEqual(self.build(mode), mode)
        self.assertEqual(self.build("off", spectral_schedule="disabled"), "off")

    def test_online_and_fixed(self):
        for mode in ("on", "speed"):
            settings = dict(spectral_delta=.002, spectral_min_scale=.6)
            self.assertEqual(self.build(mode, **settings), f"{mode}:0.002:0.6")
            self.assertEqual(self.build(mode, **settings, spectral_schedule=" 0.65@0,1.0@2 "),
                             f"{mode}:0.65@0,1.0@2")
            self.assertEqual(validate_spectral(f"{mode}:1.0@2,0.65@0"), mode)
            self.assertEqual(validate_spectral(f"{mode}:30x52@0,46x80@2"), mode)

    def test_v0523_uses_fixed_keyword_only_for_explicit_schedules(self):
        option = self.build("on", spectral_schedule="0.65@0,1.0@2")
        self.assertEqual(spectral_for_version(option, (0, 5, 23)), "fixed:0.65@0,1.0@2")
        self.assertEqual(spectral_for_version(option, (0, 5, 24)), option)
        self.assertEqual(spectral_for_version("on:0.1:0.6", (0, 5, 23)), "on:0.1:0.6")

    def test_invalid_parameters(self):
        for option in ("off:1", "fixed:1@0", "on:", "on:0", "on:1", "speed:0.2:-1",
                       "on:0.2:nan", "on:0.2:0.3:0.4", "on:0.7@1", "speed:1@0,0.6@1",
                       "on:0.6@0,0.7@0", "on:0.65@0,", "speed:1.2@0", "on:0.5@-1",
                       "on:0.6@0,1@4294967296", "on:31x52@0", "on:30x52@0,46x50@2"):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "Spectral"):
                validate_spectral(option)
        with self.assertRaisesRegex(ValueError, "步号"):
            self.build("on", spectral_schedule="0.5")

    def test_step_limits_follow_sigmas_and_presets(self):
        engine = {"sampler": "pika_6", "steps": 25}
        option = "speed:0.65@0,1@6"
        with self.assertRaisesRegex(ValueError, "0 至 5"):
            validate_spectral(option, engine, [{}])
        validate_spectral(option, engine, [{"sampler": "lightx2v_8"}])
        with self.assertRaisesRegex(ValueError, "0 至 1"):
            validate_spectral("on:0.65@0,1@2", engine, [{}, {"knots": "1,0.5,0"}])
        validate_spectral("on:0.65@0,1@2", {"sampler": "euler", "steps": 0}, [{}])

    def test_canvas_bounds_and_keyframe_conflicts(self):
        seg = {"width": 1280, "height": 736, "pins": "0", "keyframe_until": 0}
        validate_spectral("on:30x52@0,46x80@2", {}, [seg])
        with self.assertRaisesRegex(ValueError, "46x80"):
            validate_spectral("speed:48x80@0", {}, [seg])
        with self.assertRaisesRegex(ValueError, "keyframe_until"):
            validate_spectral("on", {}, [{**seg, "keyframe_until": .9}])
