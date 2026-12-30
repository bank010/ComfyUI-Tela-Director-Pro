"""CPU-only checks for the two Tela C API symbol families."""

from __future__ import annotations

import ctypes as c
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import worker  # noqa: E402
from runtime import c_abi  # noqa: E402


def _library(prefix, abi):
    # sizeof from the 64-bit v0.5.0, v0.5.18 and v0.5.24 engine.h headers.
    sizes = dict(inputs=160 if abi == 5 else 144, outputs=128, output_spec=32,
                 picture=32 if abi == 5 else 24, video=64 if abi == 5 else 56, progress_event=200)
    if abi == 5:
        sizes["audio_ref"] = 24
    exports = {prefix + key + "_bytes": Mock(return_value=n) for key, n in sizes.items()}
    exports[prefix + "abi_version"] = Mock(return_value=abi)
    for name in ("open", "open_ex", "set", "render", "close", "error", "set_progress", "free_vram", "get_output_spec"):
        exports[prefix + name] = Mock(return_value=0)
    return SimpleNamespace(**exports)


ENGINE = dict(checkpoint="model", text_encoder="text", tokenizer="tok", vram_budget="auto",
              sampler="euler", steps=12, step_cache_thresh=0.25)


class TestABI(unittest.TestCase):
    def test_capture_audio_latent_is_opt_in_and_precedes_vram_release(self):
        fake = _library("tela_", 5)
        fake.tela_open_ex.return_value = 7
        pixels = (c.c_uint8 * 3)(10, 20, 30)
        samples = np.arange(192, dtype=np.float32).reshape(32, 2, 3)

        def render(engine, inputs, outputs):
            out = c.cast(outputs, c.POINTER(c_abi.Outputs)).contents
            out.frames = pixels
            out.frame_count = out.width = out.height = 1
            return 0

        def query(engine, data, count, dims, rank):
            self.assertEqual(engine, 7)
            c.cast(data, c.POINTER(c.POINTER(c.c_float)))[0] = samples.ctypes.data_as(c.POINTER(c.c_float))
            c.cast(count, c.POINTER(c.c_size_t))[0] = samples.size
            dims[:3] = samples.shape
            c.cast(rank, c.POINTER(c.c_int))[0] = 3
            return 0

        fake.tela_render.side_effect = render
        fake.tela_get_audio_latent = Mock(side_effect=query)
        fake.tela_free_vram.side_effect = lambda engine: samples.fill(0)
        with TemporaryDirectory() as tmp, patch.object(c, "CDLL", return_value=fake):
            manifest = Path(tmp) / "job.json"
            paths = [Path(tmp) / f"out-{i}.npz" for i in range(2)]
            segments = [dict(prompt="test", width=32, height=32, frames=5, seed=1, output_npz=str(p)) for p in paths]
            job = dict(library="mock", engine=ENGINE, segments=segments[:1])
            manifest.write_text(json.dumps(job))
            worker._run_job(manifest)
            fake.tela_get_audio_latent.assert_not_called()
            with np.load(paths[0]) as result:
                self.assertNotIn("audio_latent", result)
            job.update(engine=dict(ENGINE, capture_audio_latent=True), clear_vram_between_segments=True, segments=segments)
            manifest.write_text(json.dumps(job))
            worker._run_job(manifest)
            self.assertEqual(fake.tela_get_audio_latent.call_count, 2)
            self.assertEqual(fake.tela_get_audio_latent.argtypes, [
                c.c_void_p, c.POINTER(c.POINTER(c.c_float)), c.POINTER(c.c_size_t),
                c.POINTER(c.c_int), c.POINTER(c.c_int),
            ])
            with np.load(paths[0]) as first, np.load(paths[1]) as second:
                self.assertEqual(first["audio_latent"].dtype, np.float32)
                np.testing.assert_array_equal(first["audio_latent"], np.arange(192).reshape(32, 2, 3))
                np.testing.assert_array_equal(second["audio_latent"], np.zeros((32, 2, 3)))

    def test_audio_latent_absent_invalid_and_native_error(self):
        fake = _library("tela_", 5)
        with patch.object(c, "CDLL", return_value=fake):
            fake, *_ = c_abi.load_h3_library(ROOT / "engine")
        self.assertIsNone(worker._audio_latent(fake, 7))
        fake.tela_get_audio_latent = Mock(return_value=0)
        self.assertIsNone(worker._audio_latent(fake, 7))  # null pointer, zero count and rank
        fake.tela_get_audio_latent.return_value = 1
        fake.tela_error.return_value = b"native failure"
        with self.assertRaisesRegex(RuntimeError, "get_audio_latent.*native failure"):
            worker._audio_latent(fake, 7)
        fake.tela_error.assert_called_once_with(None)
        samples = (c.c_float * 64)(float("nan"))
        for present, n, shape, ndim in (
            (False, 64, (32, 2, 1), 3), (True, 63, (32, 2, 1), 3),
            (True, 64, (32, 2, 1), 4), (True, 64, (2, 32, 1), 3),
            (True, 0, (32, 2, 0), 3), (True, 64, (32, 2, 1), 3),
        ):
            def query(engine, data, count, dims, rank):
                if present:
                    c.cast(data, c.POINTER(c.POINTER(c.c_float)))[0] = samples
                c.cast(count, c.POINTER(c.c_size_t))[0] = n
                dims[:3] = shape
                c.cast(rank, c.POINTER(c.c_int))[0] = ndim
                return 0

            fake.tela_get_audio_latent.side_effect = query
            with self.subTest(present=present, n=n, shape=shape, ndim=ndim):
                with self.assertRaisesRegex(RuntimeError, "audio latent"):
                    worker._audio_latent(fake, 7)

    def test_optional_progress_pass_abi(self):
        fake = _library("tela_", 5)
        with patch.object(c, "CDLL", return_value=fake):
            lib, *_ = c_abi.load_h3_library(ROOT / "engine")
            self.assertFalse(hasattr(lib, "tela_get_progress_pass"))
            self.assertEqual(c_abi.progress_band(None, 1), (0., 1.))

            def query(engine, index, count, lo, hi):
                c.cast(lo, c.POINTER(c.c_double))[0] = .75
                c.cast(hi, c.POINTER(c.c_double))[0] = 1.
                return 0

            fake.tela_get_progress_pass = Mock(side_effect=query)
            lib, *_ = c_abi.load_h3_library(ROOT / "engine")
            fn = lib.tela_get_progress_pass
            self.assertEqual(fn.argtypes, [c.c_void_p, c.POINTER(c.c_int), c.POINTER(c.c_int),
                                            c.POINTER(c.c_double), c.POINTER(c.c_double)])
            self.assertEqual(c_abi.progress_band(fn, 1), (.75, 1.))
            fn.side_effect = None
            fn.return_value = -1
            self.assertEqual(c_abi.progress_band(fn, 1), (0., 1.))

    def test_weighted_progress_across_passes_and_shots(self):
        fake = _library("tela_", 5)
        fake.tela_open_ex.return_value = 7
        band = [0., .75]

        def query(engine, index, count, lo, hi):
            c.cast(lo, c.POINTER(c.c_double))[0] = band[0]
            c.cast(hi, c.POINTER(c.c_double))[0] = band[1]
            return 0

        def render(engine, inputs, outputs):
            cb = fake.tela_open_ex.call_args.args[2]
            for stage in (2, 3, 4, 7, 0, 8, 2, 4, 5, 6, 7):
                if stage == 0:
                    band[:] = [.75, 1.]
                ev = c_abi.ProgressEvent(stage=stage, step=0, steps=1, block=1, blocks=2)
                cb(None, c.byref(ev))
                events.append(json.loads(progress.read_text()))
            return 0

        fake.tela_get_progress_pass = Mock(side_effect=query)
        fake.tela_render.side_effect = render
        events = []
        with TemporaryDirectory() as tmp, patch.object(c, "CDLL", return_value=fake), patch.object(worker, "_save_output"):
            manifest = Path(tmp) / "job.json"
            progress = Path(tmp) / "progress.json"
            seg = dict(prompt="test", width=32, height=32, frames=5, seed=1, output_npz="unused")
            job = dict(library="mock", engine=ENGINE, progress_file=str(progress), segments=[seg],
                       progress_offset=1, progress_segments=3)
            manifest.write_text(json.dumps(job))
            worker._run_job(manifest)
            self.assertEqual([e["percent"] for e in events], [18, 43, 68, 68, 68, 68, 68, 85, 86, 95, 99])
            self.assertEqual(json.loads(progress.read_text()), {"percent": 100, "segment": 2, "segments": 3})

    def test_loader_matches_one_complete_symbol_family(self):
        for prefix, abi in (("h3_", 4), ("h3_", 5), ("tela_", 5)):
            fake = _library(prefix, abi)
            with self.subTest(prefix=prefix, abi=abi), patch.object(c, "CDLL", return_value=fake):
                lib, version, inputs, pic, vid = c_abi.load_h3_library(ROOT / "engine")
                self.assertEqual(version, abi)
                self.assertIs(inputs, c_abi.InputsV5 if abi == 5 else c_abi.InputsV4)
                self.assertIs(pic, c_abi.PictureV5 if abi == 5 else c_abi.Picture)
                self.assertIs(vid, c_abi.GuideVideoV5 if abi == 5 else c_abi.GuideVideo)
                self.assertIs(lib.h3_render, getattr(fake, prefix + "render"))
                self.assertEqual(lib.h3_render.argtypes, [c.c_void_p, c.POINTER(inputs), c.POINTER(c_abi.Outputs)])
                self.assertIs(lib.h3_open_ex.restype, c.c_void_p)
                self.assertIs(lib.h3_open_ex.argtypes[2], c_abi.PROGRESS_CB)

    def test_invalid_libraries_fail_before_open(self):
        mismatch = _library("tela_", 5)
        mismatch.tela_audio_ref_bytes.return_value = 16
        mixed = _library("tela_", 5)
        mixed.h3_render = mixed.tela_render
        del mixed.tela_render
        for fake, expected in ((SimpleNamespace(), "abi_version"), (_library("tela_", 6), "ABI v6"),
                               (mismatch, "AudioRef"), (mixed, "tela_render")):
            with self.subTest(expected=expected), patch.object(c, "CDLL", return_value=fake):
                with self.assertRaisesRegex(RuntimeError, expected):
                    c_abi.load_h3_library(ROOT / "engine")

    def test_worker_resets_segment_state_and_propagates_native_errors(self):
        fake = _library("tela_", 5)
        fake.tela_open_ex.return_value = 7
        fake.tela_error.return_value = b"native failure"
        pixels = (c.c_uint8 * 3)(10, 20, 30)
        sound = (c.c_float * 2)(0.25, 0.5)

        def render(engine, inputs, outputs):
            out = c.cast(outputs, c.POINTER(c_abi.Outputs)).contents
            out.frames = pixels
            out.frame_count = out.width = out.height = 1
            out.audio, out.audio_samples, out.audio_rate = sound, 1, 32000
            return 0

        fake.tela_render.side_effect = render
        with TemporaryDirectory() as tmp, patch.object(c, "CDLL", return_value=fake):
            manifest = Path(tmp) / "job.json"
            output = Path(tmp) / "output.npz"
            seg = dict(prompt="test", width=32, height=32, frames=5, seed=1, output_npz=str(output))
            job = dict(library=str(Path(tmp) / "engine"), engine=ENGINE, clear_vram_between_segments=True,
                       segments=[dict(seg, swap_enabled=True, pins="0"), seg])
            manifest.write_text(json.dumps(job), encoding="utf-8")
            worker._run_job(manifest)
            _, options, count = fake.tela_set.call_args.args
            self.assertEqual(options[0], b"reset=on")
            self.assertIn(b"checkpoint=model", options[:count])
            self.assertNotIn(b"remake=on", options[:count])
            self.assertNotIn(b"pins=0", options[:count])
            with np.load(output) as data:
                self.assertEqual(data["frames"].tolist(), [[[[10, 20, 30]]]])
                self.assertEqual(data["audio"].tolist(), [[0.25, 0.5]])
                self.assertNotIn("latent", data)
            fake.tela_free_vram.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "free_vram.*native failure"):
                worker._run_job(manifest)
            self.assertEqual(fake.tela_close.call_count, 2)
            self.assertFalse(fake.tela_set_progress.call_args.args[1])

    def test_multitrack_audio_requires_v5(self):
        fake = _library("h3_", 4)
        with TemporaryDirectory() as tmp, patch.object(c, "CDLL", return_value=fake):
            manifest = Path(tmp) / "job.json"
            manifest.write_text(json.dumps(dict(library=str(Path(tmp) / "engine"),
                                                segments=[dict(audio_refs=[{}, {}])])), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ABI v5"):
                worker._run_job(manifest)
            fake.h3_open_ex.assert_not_called()

    def test_buffer_shapes_and_dtypes_before_pointer_conversion(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.npy"
            np.save(path, np.zeros((5, 2, 2, 1), dtype=np.uint8))
            with self.assertRaisesRegex(ValueError, "RGB24"):
                worker._load_rgb(str(path))
            np.save(path, np.zeros((2, 2), dtype=np.int16))
            with self.assertRaisesRegex(ValueError, "PCM"):
                worker._load_pcm(str(path))
            np.save(path, np.asfortranarray(np.ones((4, 2), dtype=np.float32)))
            self.assertTrue(worker._load_pcm(str(path)).flags.c_contiguous)

    def test_liteca_and_reuse_do_not_take_a_threshold(self):
        for cache in ("liteca", "reuse", "tea", "taylor", "reuse+tea", "reuse+taylor"):
            with self.subTest(cache=cache):
                opts = worker._build_options(dict(ENGINE, step_cache=cache), {})
                self.assertIn(f"step-cache={cache}", opts)
                self.assertEqual("step-cache-thresh=0.25" in opts, cache not in ("liteca", "reuse"))


if __name__ == "__main__":
    unittest.main()
