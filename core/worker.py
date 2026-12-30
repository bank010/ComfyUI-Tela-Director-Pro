"""Render segments with Tela's native C API (tela_* or legacy h3_*)."""

from __future__ import annotations

import ctypes as c
import json
import math
from pathlib import Path
import sys
import traceback

import numpy as np

_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from core.preview import PreviewWriter  # noqa: E402
from runtime.c_abi import (  # noqa: E402
    LIGHTX2V_8_KNOTS,
    PIKA_KNOTS,
    PROGRESS_CB,
    VIGGLE_SWAP_KNOTS,
    AudioRef,
    Outputs,
    OutputSpec,
    load_h3_library,
    progress_band,
)


def _encode_opt(option: str) -> bytes:
    return option.encode("utf-8")


def _load_pcm(path: str) -> np.ndarray:
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if arr.dtype != np.float32 or arr.ndim != 2 or arr.shape[1] not in (1, 2):
        raise ValueError(f"Expected float32 PCM [samples, 1 or 2] in {path}, got {arr.dtype} {arr.shape}")
    return np.ascontiguousarray(arr)


def _load_rgb(path: str) -> np.ndarray:
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if arr.dtype != np.uint8 or arr.ndim != 4 or arr.shape[3] != 3:
        raise ValueError(f"Expected RGB24 [frames, height, width, 3] in {path}, got {arr.dtype} {arr.shape}")
    return np.ascontiguousarray(arr)


def _default_knots_for_sampler(sampler: str, swap_enabled: bool) -> str | None:
    if swap_enabled and sampler == "euler":
        return VIGGLE_SWAP_KNOTS
    if sampler == "pika_6":
        return PIKA_KNOTS
    if sampler == "lightx2v_8":
        return LIGHTX2V_8_KNOTS
    return None


def _h3_options(cfg: dict, seg: dict) -> list[str]:
    sampler = seg.get("sampler") or cfg["sampler"]
    eff_sampler = "lcm" if sampler == "pika_6" else ("euler" if sampler == "lightx2v_8" else sampler)
    steps = int(seg.get("steps") or cfg["steps"])
    swap_enabled = bool(seg.get("swap_enabled", False))

    opts = [
        f"sampler={eff_sampler}",
        f"shift={cfg.get('shift', '12/3')}",
        f"audio={seg.get('audio_mode', 'generate')}",
    ]
    if cfg.get("video_vae"):
        opts.append(f"video-vae={cfg['video_vae']}")
        opts.append(f"video-vae-decode={cfg['video_vae']}")
    if cfg.get("audio_vae"):
        opts.append(f"audio-vae={cfg['audio_vae']}")
    if cfg.get("image_vae"):
        opts.append(f"image-vae={cfg['image_vae']}")
    spark_val = seg.get("spark", cfg.get("spark", "on"))
    if spark_val in ("on", "off"):
        opts.append(f"spark={spark_val}")
    if cfg.get("spectral", "off") != "off":
        opts.append(f"spectral={cfg['spectral']}")
    cache = cfg.get("step_cache")
    if cache and cache != "off":
        opts.append(f"step-cache={cache}")
        if cache in ("tea", "taylor", "reuse+tea", "reuse+taylor") and cfg.get("step_cache_thresh"):
            opts.append(f"step-cache-thresh={float(cfg['step_cache_thresh']):g}")

    knots = seg.get("knots") or cfg.get("knots") or _default_knots_for_sampler(sampler, swap_enabled)
    if knots:
        opts.append(f"knots={knots}")
    elif int(steps) > 0:
        opts.append(f"steps={steps}")

    # i2v keyframe anchors (FL2VA)
    if seg.get("first_frame"):
        opts.append(f"first-frame={seg['first_frame']}")
    if seg.get("last_frame"):
        opts.append(f"last-frame={seg['last_frame']}")

    # Character swap switch (remake + optional pins)
    if swap_enabled:
        opts.append("remake=on")
    if seg.get("pins"):
        opts.append(f"pins={seg['pins']}")
        opts.append(f"keyframe-until={float(seg.get('keyframe_until', 0.9)):g}")
    if seg.get("ref_cache"):
        opts.append(f"ref-cache={seg['ref_cache']}")
    for spec in seg.get("refmods", ()):
        opts.append(f"refmod={spec}")
    return opts


def _build_options(cfg: dict, seg: dict) -> list[str]:
    # Only the middle frame reaches ComfyUI. Keep TAE at its lowest temporal
    # scale rather than decoding an entire 24 fps clip at each sampler step.
    preview = {"on": "on:fps=6", "linear": "linear"}.get(cfg.get("preview"), "off")
    opts = [
        f"checkpoint={cfg['checkpoint']}",
        f"text-encoder={cfg['text_encoder']}",
        f"tokenizer={cfg['tokenizer']}",
        f"vram-budget={cfg['vram_budget']}",
        f"preview={preview}",
        "lora=none",
    ]
    if cfg.get("family") == "ideogram4":
        opts.extend([
            f"vae={cfg['vae']}",
            f"snapback={cfg.get('snapback', 'on')}",
            "sampler=euler",
            f"steps={int(seg.get('steps') or cfg['steps'])}",
        ])
    else:
        opts.extend(_h3_options(cfg, seg))
    for q in cfg.get("quant") or ():
        opts.append(f"quant={q}")
    for lora_spec in cfg.get("loras") or ():
        opts.append(f"lora={lora_spec}")

    # Localized canvas / mask / FaceFix crop-and-paste
    if seg.get("canvas"):
        opts.append(f"canvas={seg['canvas']}")
        if seg.get("mask"):
            opts.append(f"mask={seg['mask']}")
        if seg.get("denoise") is not None and float(seg["denoise"]) < 1.0 - 1e-6:
            opts.append(f"denoise={float(seg['denoise']):g}")
    if seg.get("facefix"):
        opts.append("facefix=on")
        opts.append("diff-diffusion=auto")

    for extra in seg.get("extra_options") or ():
        opts.append(str(extra))
    return opts


def _engine_error(lib, engine, operation: str) -> RuntimeError:
    err = lib.h3_error(engine)
    detail = err.decode("utf-8", errors="replace") if err else "unknown error"
    return RuntimeError(f"Tela {operation} failed: {detail}")


def _audio_latent(lib, engine) -> np.ndarray | None:
    """Borrow the last render's normalized H3 audio latent until the engine advances."""
    query = getattr(lib, "tela_get_audio_latent", None)
    if query is None:
        return None
    data = c.POINTER(c.c_float)()
    count, dims, rank = c.c_size_t(), (c.c_int * 4)(), c.c_int()
    if query(engine, c.byref(data), c.byref(count), dims, c.byref(rank)):
        raise _engine_error(lib, None, "get_audio_latent")
    if not data and count.value == rank.value == 0:
        return None
    shape = tuple(dims[:3])
    if (not data or rank.value != 3 or shape[:2] != (32, 2)
            or shape[2] <= 0 or math.prod(shape) != count.value):
        raise RuntimeError(f"Tela returned invalid audio latent: rank={rank.value}, shape={shape}, floats={count.value}")
    latent = np.ctypeslib.as_array(data, shape=shape)
    if not np.isfinite(latent).all():
        raise RuntimeError("Tela returned non-finite audio latent values")
    return latent


def _save_output(lib, engine, out: Outputs, path: str, *, capture_audio_latent: bool = False) -> None:
    # Native buffers belong to the engine. Save synchronously before set,
    # render or free_vram can invalidate them, avoiding a second video copy.
    if not out.frames or min(out.frame_count, out.height, out.width) <= 0:
        raise RuntimeError("Tela returned no decoded RGB frames")
    frames = np.ctypeslib.as_array(out.frames, shape=(out.frame_count, out.height, out.width, 3))
    if out.audio_samples < 0 or (out.audio_samples and (not out.audio or out.audio_rate <= 0)):
        raise RuntimeError("Tela returned invalid PCM data")
    if out.audio_samples:
        audio = np.ctypeslib.as_array(out.audio, shape=(out.audio_samples, 2))
        audio_rate = out.audio_rate
    else:
        audio = np.zeros((0, 2), dtype=np.float32)
        audio_rate = 32000

    save_dict = {
        "frames": frames,
        "audio": audio,
        "audio_rate": np.array(audio_rate, dtype=np.int32),
        "encode_ms": np.array(out.encode_ms, dtype=np.float64),
        "sample_ms": np.array(out.sample_ms, dtype=np.float64),
        "decode_ms": np.array(out.decode_ms, dtype=np.float64),
        "peak_bytes": np.array(out.peak_bytes, dtype=np.uint64),
    }
    if out.latent_floats:
        spec = OutputSpec()
        if lib.h3_get_output_spec(engine, c.byref(spec)):
            raise _engine_error(lib, engine, "get_output_spec")
        shape = (spec.latent_c, spec.latent_t, spec.latent_h, spec.latent_w)
        if not out.latent or min(shape) <= 0 or math.prod(shape) != out.latent_floats:
            raise RuntimeError(f"Tela returned invalid latent: shape={shape}, floats={out.latent_floats}")
        save_dict["latent"] = np.ctypeslib.as_array(out.latent, shape=shape)
    if capture_audio_latent:
        latent = _audio_latent(lib, engine)
        if latent is not None:
            save_dict["audio_latent"] = latent
    np.savez(path, **save_dict)


def _render_percent(ev, band: tuple[float, float]) -> int | None:
    """Map Tela's zero-based steps and one-based blocks into the current sampling pass."""
    lo, hi = band
    if ev.stage in (0, 1):  # encode
        return 5 if ev.stage == 0 else 15
    if ev.stage in (5, 6, 7):  # decode and done can also finish an intermediate pass
        return round(18 + 67 * hi) if hi < 1 else (86, 95, 99)[ev.stage - 5]
    if ev.stage == 2:
        fraction = 0.0
    elif ev.stage == 3 and ev.steps > 0 and ev.blocks > 0:
        fraction = (ev.step + ev.block / ev.blocks) / ev.steps
    elif ev.stage == 4 and ev.steps > 0:
        fraction = (ev.step + 1) / ev.steps
    else:
        return None  # Calibration has a separate step counter.
    return round(18 + 67 * (lo + (hi - lo) * min(1.0, max(0.0, fraction))))


def _run_job(manifest_path: Path) -> None:
    from PIL import Image

    job = json.loads(manifest_path.read_text(encoding="utf-8"))
    lib_path = Path(job["library"]).resolve()
    lib, abi, input_cls, pic_cls, vid_cls = load_h3_library(lib_path)
    progress_file = Path(job["progress_file"]) if job.get("progress_file") else None
    # Older libraries do not accept preview=linear. Keep their original
    # options and progress handling, even for a workflow with preview enabled.
    preview = None
    engine_cfg = job.get("engine", {})
    if (engine_cfg.get("preview") in ("linear", "on") and progress_file
            and abi == 5 and hasattr(lib, "tela_get_preview_frames")):
        preview = PreviewWriter(progress_file)
    else:
        engine_cfg["preview"] = "off"
    get_pass = getattr(lib, "tela_get_progress_pass", None)
    offset = int(job.get("progress_offset", 0))
    total_segments = int(job.get("progress_segments", len(job["segments"])))
    last_percent = -1

    def write_progress(ev_dict: dict) -> None:
        if not progress_file:
            return
        try:
            tmp = progress_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(ev_dict), encoding="utf-8")
            tmp.replace(progress_file)
        except Exception:
            pass

    @PROGRESS_CB
    def on_progress(_ctx, ev_ptr):
        nonlocal last_percent
        if not ev_ptr or not progress_file:
            return
        ev = ev_ptr.contents
        if preview is not None:
            preview.capture(ev, current_seg_idx)
        if get_pass is not None:
            percent = _render_percent(ev, progress_band(get_pass, engine))
            if percent is not None and percent > last_percent:
                last_percent = percent
                write_progress({"percent": percent, "segment": current_seg_idx, "segments": total_segments})
            return
        write_progress({
            "stage": int(ev.stage),
            "step": int(ev.step),
            "steps": int(ev.steps),
            "block": int(ev.block),
            "blocks": int(ev.blocks),
            "segment": current_seg_idx,
            "segments": total_segments,
        })

    engine = None
    current_seg_idx = offset + 1
    try:
        segments = job["segments"]
        if not segments:
            raise ValueError("worker 收到空 segments")
        if abi < 5 and any(seg.get("audio_refs") for seg in segments):
            raise ValueError("多路音频参考需要 Tela ABI v5，请先升级运行时。")

        first_opts = [_encode_opt(o) for o in _build_options(engine_cfg, segments[0])]
        c_first = (c.c_char_p * len(first_opts))(*first_opts)
        engine = lib.h3_open_ex(c_first, len(first_opts), on_progress, None)
        if not engine:
            raise _engine_error(lib, None, "open_ex")

        for idx, seg in enumerate(segments):
            current_seg_idx = offset + idx + 1
            last_percent = -1
            if idx > 0:
                # Both APIs merge options into the previous state. Reapply a
                # full snapshot so anchors, pins and remake stay segment-local.
                seg_opts = [b"reset=on", *map(_encode_opt, _build_options(engine_cfg, seg))]
                c_seg = (c.c_char_p * len(seg_opts))(*seg_opts)
                if lib.h3_set(engine, c_seg, len(seg_opts)):
                    raise _engine_error(lib, engine, "set")

            refs_rgb = []
            for img_path in seg.get("sheet_paths") or ():
                with Image.open(img_path) as im:
                    refs_rgb.append(np.ascontiguousarray(np.array(im.convert("RGB"), dtype=np.uint8)))
            sheet_mp = float(seg.get("sheet_megapixels") or 0.0)
            if abi == 5:
                c_sheets = (pic_cls * len(refs_rgb))(*(
                    pic_cls(arr.ctypes.data_as(c.POINTER(c.c_uint8)), arr.shape[1], arr.shape[0], sheet_mp, 0)
                    for arr in refs_rgb
                ))
            else:
                c_sheets = (pic_cls * len(refs_rgb))(*(
                    pic_cls(arr.ctypes.data_as(c.POINTER(c.c_uint8)), arr.shape[1], arr.shape[0], sheet_mp)
                    for arr in refs_rgb
                ))

            guide_arrs = []
            guide_audio_arrs = []
            c_guides_items = []
            for g_item in seg.get("guides") or ():
                g_arr = _load_rgb(g_item["npy"])
                guide_arrs.append(g_arr)
                gf, gh, gw = g_arr.shape[:3]
                g_mp = float(g_item.get("megapixels") or 0.23)
                if g_item.get("audio_npy"):
                    ga_arr = _load_pcm(g_item["audio_npy"])
                    guide_audio_arrs.append(ga_arr)
                    g_aud_ptr = ga_arr.ctypes.data_as(c.POINTER(c.c_float))
                    g_aud_samples, g_aud_ch = ga_arr.shape
                    g_aud_rate = int(g_item.get("audio_rate") or 32000)
                else:
                    g_aud_ptr = c.POINTER(c.c_float)()
                    g_aud_samples = g_aud_ch = g_aud_rate = 0
                g_args = (
                    g_arr.ctypes.data_as(c.POINTER(c.c_uint8)), gf, gw, gh,
                    float(g_item.get("fps") or 24.0), g_mp,
                    g_aud_ptr, g_aud_samples, g_aud_rate, g_aud_ch,
                )
                if abi == 5:
                    g_args = (*g_args, 0)
                c_guides_items.append(vid_cls(*g_args))
            c_guides = (vid_cls * len(c_guides_items))(*c_guides_items)

            sound_arr = None
            aud_ptr = c.POINTER(c.c_float)()
            aud_samples = aud_rate = aud_ch = 0
            if seg.get("audio_npy"):
                sound_arr = _load_pcm(seg["audio_npy"])
                aud_ptr = sound_arr.ctypes.data_as(c.POINTER(c.c_float))
                aud_samples, aud_ch = sound_arr.shape
                aud_rate = int(seg.get("audio_rate") or 32000)

            audio_ref_arrs = []
            c_audio_refs = (AudioRef * 0)()
            if abi == 5 and seg.get("audio_refs"):
                for item in seg["audio_refs"]:
                    arr = _load_pcm(item["path"])
                    audio_ref_arrs.append((arr, int(item["rate"])))
                c_audio_refs = (AudioRef * len(audio_ref_arrs))(*(
                    AudioRef(arr.ctypes.data_as(c.POINTER(c.c_float)), arr.shape[0], rate, arr.shape[1])
                    for arr, rate in audio_ref_arrs
                ))

            neg_bytes = seg.get("prompt_neg", "").encode("utf-8") if seg.get("prompt_neg") else None
            cfg_scale = float(seg.get("cfg_scale") or 1.0)
            kwargs_in = dict(
                prompt=seg["prompt"].encode("utf-8"),
                audio=aud_ptr, audio_samples=aud_samples, audio_rate=aud_rate, audio_channels=aud_ch,
                width=int(seg["width"]), height=int(seg["height"]), frames=int(seg["frames"]),
                seed=int(seg["seed"]),
                sheets=c_sheets, sheet_count=len(refs_rgb),
                prompt_neg=neg_bytes, cfg_scale=cfg_scale,
                guides=c_guides, guide_count=len(c_guides_items),
            )
            if abi == 5:
                kwargs_in["audio_refs"] = c_audio_refs
                kwargs_in["audio_ref_count"] = len(audio_ref_arrs)
            inputs = input_cls(**kwargs_in)

            out = Outputs()
            if lib.h3_render(engine, c.byref(inputs), c.byref(out)):
                raise _engine_error(lib, engine, "render")
            _save_output(lib, engine, out, seg["output_npz"],
                         capture_audio_latent=abi == 5 and engine_cfg.get("capture_audio_latent") is True)
            if get_pass is not None:
                write_progress({"percent": 100, "segment": current_seg_idx, "segments": total_segments})
            if job.get("clear_vram_between_segments") and idx + 1 < len(segments):
                if lib.h3_free_vram(engine):
                    raise _engine_error(lib, engine, "free_vram")
    finally:
        if engine:
            lib.h3_set_progress(engine, PROGRESS_CB(), None)
            lib.h3_close(engine)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: worker.py <manifest.json>", file=sys.stderr)
        sys.exit(2)
    try:
        _run_job(Path(sys.argv[1]))
    except Exception as exc:  # noqa: BLE001
        print(f"[Tela-Director-Pro Worker ERROR] {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
