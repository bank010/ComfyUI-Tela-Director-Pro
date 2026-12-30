"""Tela C ABI bindings for native/include/tela/engine.h and legacy h3/engine.h."""

from __future__ import annotations

import ctypes as c
import os
from pathlib import Path
import sys

RGB = c.POINTER(c.c_uint8)
PCM = c.POINTER(c.c_float)

PIKA_KNOTS = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"
VIGGLE_SWAP_KNOTS = "1.0,0.990476,0.965243,0.923077,0.8,0.631579,0.0"
VIGGLE_EDIT_KNOTS = "1.0,0.983607,0.96,0.923077,0.857143,0.705882,0.0"
LIGHTX2V_8_KNOTS = "1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0"


class Picture(c.Structure):
    _fields_ = [
        ("rgb", RGB),
        ("width", c.c_int),
        ("height", c.c_int),
        ("megapixels", c.c_double),
    ]


class PictureV5(Picture):
    _fields_ = [("window_mask", c.c_uint64)]


class GuideVideo(c.Structure):
    _fields_ = [
        ("rgb", RGB),
        ("frames", c.c_int),
        ("width", c.c_int),
        ("height", c.c_int),
        ("fps", c.c_float),
        ("megapixels", c.c_double),
        ("audio", PCM),
        ("audio_samples", c.c_int),
        ("audio_rate", c.c_int),
        ("audio_channels", c.c_int),
    ]


class GuideVideoV5(GuideVideo):
    _fields_ = [("window_mask", c.c_uint64)]


class AudioRef(c.Structure):
    _fields_ = [
        ("pcm", PCM),
        ("samples", c.c_int),
        ("rate", c.c_int),
        ("channels", c.c_int),
    ]


class InputsV4(c.Structure):
    _fields_ = [
        ("guide", RGB), ("guide_frames", c.c_int), ("guide_width", c.c_int),
        ("guide_height", c.c_int), ("guide_fps", c.c_float),
        ("sheet", RGB), ("sheet_width", c.c_int), ("sheet_height", c.c_int),
        ("prompt", c.c_char_p),
        ("audio", PCM), ("audio_samples", c.c_int), ("audio_rate", c.c_int), ("audio_channels", c.c_int),
        ("width", c.c_int), ("height", c.c_int), ("frames", c.c_int),
        ("seed", c.c_uint64), ("request", c.c_char_p),
        ("sheets", c.POINTER(Picture)), ("sheet_count", c.c_int),
        ("prompt_neg", c.c_char_p), ("cfg_scale", c.c_float),
        ("guides", c.POINTER(GuideVideo)), ("guide_count", c.c_int),
    ]


class InputsV5(c.Structure):
    _fields_ = [
        ("guide", RGB), ("guide_frames", c.c_int), ("guide_width", c.c_int),
        ("guide_height", c.c_int), ("guide_fps", c.c_float),
        ("sheet", RGB), ("sheet_width", c.c_int), ("sheet_height", c.c_int),
        ("prompt", c.c_char_p),
        ("audio", PCM), ("audio_samples", c.c_int), ("audio_rate", c.c_int), ("audio_channels", c.c_int),
        ("width", c.c_int), ("height", c.c_int), ("frames", c.c_int),
        ("seed", c.c_uint64), ("request", c.c_char_p),
        ("sheets", c.POINTER(PictureV5)), ("sheet_count", c.c_int),
        ("prompt_neg", c.c_char_p), ("cfg_scale", c.c_float),
        ("guides", c.POINTER(GuideVideoV5)), ("guide_count", c.c_int),
        ("audio_refs", c.POINTER(AudioRef)), ("audio_ref_count", c.c_int),
    ]


class Outputs(c.Structure):
    _fields_ = [
        ("frames", RGB),
        ("frame_count", c.c_int),
        ("width", c.c_int),
        ("height", c.c_int),
        ("audio", PCM),
        ("audio_samples", c.c_int),
        ("audio_rate", c.c_int),
        ("latent", c.POINTER(c.c_float)),
        ("latent_floats", c.c_size_t),
        ("is_cache_hit", c.c_int),
        ("encode_ms", c.c_double),
        ("pack_ms", c.c_double),
        ("sample_ms", c.c_double),
        ("decode_ms", c.c_double),
        ("restore_ms", c.c_double),
        ("step_ms", c.POINTER(c.c_double)),
        ("steps", c.c_int),
        ("peak_bytes", c.c_size_t),
    ]


class OutputSpec(c.Structure):
    _fields_ = [
        ("fps", c.c_float),
        ("latent_c", c.c_int),
        ("latent_t", c.c_int),
        ("latent_h", c.c_int),
        ("latent_w", c.c_int),
        ("family", c.c_char_p),
    ]


class ProgressEvent(c.Structure):
    _fields_ = [
        ("stage", c.c_int),
        ("step", c.c_int), ("steps", c.c_int),
        ("block", c.c_int), ("blocks", c.c_int),
        ("frames", c.c_int), ("width", c.c_int), ("height", c.c_int),
        ("video_t", c.c_int), ("video_h", c.c_int), ("video_w", c.c_int),
        ("packed_rows", c.c_int),
        ("resident_blocks", c.c_int), ("total_blocks", c.c_int),
        ("is_spark", c.c_int), ("spark_topk", c.c_float),
        ("cc", c.c_int), ("gpu_name", c.c_char_p), ("quant", c.c_char_p),
        ("vram_budget", c.c_size_t), ("stream_bytes", c.c_size_t),
        ("stage_ms", c.c_double), ("encode_ms", c.c_double),
        ("dit_ms", c.c_double), ("decode_ms", c.c_double),
        ("denoised", c.POINTER(c.c_float)), ("is_device", c.c_int),
        ("cuda_stream", c.c_void_p), ("label", c.c_char_p),
        ("decoded_rgb", RGB), ("decoded_w", c.c_int), ("decoded_h", c.c_int),
        ("latent_channels", c.c_int), ("step_tflops", c.c_double),
    ]


PROGRESS_CB = c.CFUNCTYPE(None, c.c_void_p, c.POINTER(ProgressEvent))


def load_h3_library(lib_path: Path):
    """Bind one complete symbol family, preserving the worker's h3_* aliases.

    Tela renamed the exports without changing ABI v5. Never pick a family
    by filename or mix versions of individual functions within a library.
    """
    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(lib_path.parent))
        bin_dir = lib_path.parent.parent / "bin"
        if bin_dir != lib_path.parent and bin_dir.is_dir():
            os.add_dll_directory(str(bin_dir))
    lib = c.CDLL(str(lib_path))
    if hasattr(lib, "tela_abi_version"):
        prefix = "tela_"
    elif hasattr(lib, "h3_abi_version"):
        prefix = "h3_"
    else:
        raise RuntimeError(f"{lib_path}: missing tela_abi_version / h3_abi_version")

    def bind(name, restype, *argtypes):
        try:
            fn = getattr(lib, prefix + name)
        except AttributeError as exc:
            raise RuntimeError(f"{lib_path}: missing export {prefix}{name}") from exc
        fn.restype = restype
        fn.argtypes = list(argtypes)
        if prefix != "h3_":
            setattr(lib, "h3_" + name, fn)
        return fn

    abi = int(bind("abi_version", c.c_uint32)())
    if abi not in (4, 5):
        raise RuntimeError(f"{lib_path}: unsupported Tela ABI v{abi}, expected ABI v4 or v5.")

    input_cls = InputsV5 if abi == 5 else InputsV4
    pic_cls = PictureV5 if abi == 5 else Picture
    vid_cls = GuideVideoV5 if abi == 5 else GuideVideo

    checks = [
        ("inputs_bytes", input_cls),
        ("outputs_bytes", Outputs),
        ("picture_bytes", pic_cls),
        ("video_bytes", vid_cls),
        ("output_spec_bytes", OutputSpec),
        ("progress_event_bytes", ProgressEvent),
    ]
    if abi == 5:
        checks.append(("audio_ref_bytes", AudioRef))
    for fn_name, struct_cls in checks:
        got = int(bind(fn_name, c.c_size_t)())
        exp = c.sizeof(struct_cls)
        if got != exp:
            raise RuntimeError(f"{lib_path}: ABI size mismatch for {struct_cls.__name__}: lib={got} py={exp}")

    options = c.POINTER(c.c_char_p)
    bind("open_ex", c.c_void_p, options, c.c_int, PROGRESS_CB, c.c_void_p)
    bind("open", c.c_void_p, options, c.c_int)
    bind("set", c.c_int, c.c_void_p, options, c.c_int)
    bind("render", c.c_int, c.c_void_p, c.POINTER(input_cls), c.POINTER(Outputs))
    bind("close", None, c.c_void_p)
    bind("error", c.c_char_p, c.c_void_p)
    bind("set_progress", None, c.c_void_p, PROGRESS_CB, c.c_void_p)
    bind("free_vram", c.c_int, c.c_void_p)
    bind("get_output_spec", c.c_int, c.c_void_p, c.POINTER(OutputSpec))
    if abi == 5 and prefix == "tela_" and hasattr(lib, "tela_get_audio_latent"):
        bind("get_audio_latent", c.c_int, c.c_void_p, c.POINTER(c.POINTER(c.c_float)),
             c.POINTER(c.c_size_t), c.POINTER(c.c_int), c.POINTER(c.c_int))
    # v0.5.26 adds a query without changing ABI v5 or the event layout.
    if prefix == "tela_" and hasattr(lib, "tela_get_progress_pass"):
        bind("get_progress_pass", c.c_int, c.c_void_p, c.POINTER(c.c_int), c.POINTER(c.c_int),
             c.POINTER(c.c_double), c.POINTER(c.c_double))
    return lib, abi, input_cls, pic_cls, vid_cls


def progress_band(query, engine) -> tuple[float, float]:
    """Read the current pass inside the render callback, before Tela resets its tracker."""
    if query is not None and engine:
        start, end = c.c_double(), c.c_double()
        # The engine accepts null pointers for unneeded pass index/count.
        if query(engine, None, None, c.byref(start), c.byref(end)) == 0:
            if 0 <= start.value < end.value <= 1:
                return start.value, end.value
    return 0.0, 1.0
