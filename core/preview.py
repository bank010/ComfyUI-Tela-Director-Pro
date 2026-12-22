"""Pass one bounded, owned X0 frame from the isolated worker to ComfyUI."""
from __future__ import annotations

import ctypes as c
from functools import lru_cache
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np

_MAX_EDGE = 512
_H3_CHANNELS = 24


@lru_cache(maxsize=1)
def _cuda_driver():
    # Use Tela's current CUDA context. Initializing torch here can consume VRAM
    # that Tela has already budgeted for sampling.
    driver = c.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
    driver.cuStreamSynchronize.argtypes = [c.c_void_p]
    driver.cuMemcpyDtoH_v2.argtypes = [c.c_void_p, c.c_uint64, c.c_size_t]
    return driver


def _middle_frame(ev):
    # STEP_X0 exposes the same middle RGB frame as tela_get_preview_frames.
    # Both pointers belong to Tela and expire when the callback returns.
    if ev.decoded_rgb and 0 < ev.decoded_w <= 8192 and 0 < ev.decoded_h <= 8192:
        shape = (ev.decoded_h, ev.decoded_w, 3)
        rgb = np.ctypeslib.as_array(ev.decoded_rgb, shape=shape)
        stride = (max(shape) + _MAX_EDGE - 1) // _MAX_EDGE
        return rgb[::stride, ::stride].copy()

    t, h, w = ev.video_t, ev.video_h, ev.video_w
    if (not ev.denoised or ev.latent_channels != _H3_CHANNELS or not 0 < t <= 8192
            or not 0 < h <= _MAX_EDGE or not 0 < w <= _MAX_EDGE):
        return None
    if not ev.is_device:
        latent = np.ctypeslib.as_array(ev.denoised, shape=(_H3_CHANNELS, t, h, w))
        return latent[:, t // 2].copy()

    # A device pointer must never be dereferenced as a CPU array. Wait only
    # for the producing stream and transfer one plane per channel, not all T.
    driver = _cuda_driver()
    if driver.cuStreamSynchronize(ev.cuda_stream):
        raise RuntimeError("CUDA preview stream failed")
    frame = np.empty((_H3_CHANNELS, h, w), np.float32)
    size = h * w * frame.itemsize
    src = c.cast(ev.denoised, c.c_void_p).value + (t // 2) * size
    for i in range(_H3_CHANNELS):
        if driver.cuMemcpyDtoH_v2(frame.ctypes.data + i * size, src + i * t * size, size):
            raise RuntimeError("CUDA preview transfer failed")
    return frame


class PreviewWriter:
    def __init__(self, progress_file: Path):
        self.path = progress_file.with_suffix(".preview.npy")
        self.segment = None
        self.next_time = 0.
        self.warned = False
        self.lock = threading.Lock()

    def capture(self, ev, segment: int) -> None:
        # Never queue work referencing a borrowed buffer. A concurrent callback
        # can safely skip a frame instead of waiting for the previous writer.
        if ev.stage != 4 or not self.lock.acquire(blocking=False):  # TELA_STAGE_STEP_X0
            return
        try:
            now = time.monotonic()
            if segment == self.segment and now < self.next_time:
                return
            self.segment, self.next_time = segment, now + .3
            frame = _middle_frame(ev)
            if frame is None:
                return
            tmp = self.path.with_suffix(".tmp")
            with tmp.open("wb") as out:
                np.save(out, frame, allow_pickle=False)
            tmp.replace(self.path)
        except Exception as exc:
            if not self.warned:
                print(f"[Tela Pro] 跳过采样预览: {exc}", file=sys.stderr)
                self.warned = True
        finally:
            self.lock.release()


def read_preview(progress_file: Path, last_state: dict):
    """Return a ComfyUI preview tuple only for a newly published frame."""
    path = progress_file.with_suffix(".preview.npy")
    try:
        with path.open("rb") as src:
            stat = os.fstat(src.fileno())
            stamp = (path, stat.st_ino, stat.st_mtime_ns)
            if stamp == last_state.get("preview_stamp"):
                return None
            last_state["preview_stamp"] = stamp
            frame = np.load(src, allow_pickle=False)
        if frame.ndim != 3 or min(frame.shape) <= 0 or max(frame.shape) > _MAX_EDGE:
            return None
        if frame.dtype == np.float32 and frame.shape[0] == _H3_CHANNELS:
            # Keep all Comfy imports out of the isolated worker.
            from comfy.latent_formats import MiniMaxH3Video
            factors = np.asarray(MiniMaxH3Video.latent_rgb_factors, dtype=np.float32)
            bias = np.asarray(MiniMaxH3Video.latent_rgb_factors_bias, dtype=np.float32)
            rgb = frame.transpose(1, 2, 0) @ factors + bias
            frame = np.clip((rgb + 1) * 127.5, 0, 255).astype(np.uint8)
        if frame.dtype != np.uint8 or frame.shape[2] != 3:
            return None
        from PIL import Image
        return "JPEG", Image.fromarray(frame), _MAX_EDGE
    except FileNotFoundError:
        return None
    except Exception as exc:
        if not last_state.get("preview_warned"):
            print(f"[Tela Pro] 跳过采样预览: {exc}", file=sys.stderr)
            last_state["preview_warned"] = True
        return None
