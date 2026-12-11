"""Subprocess worker that runs Tela C ABI across segments via h3_open_ex / h3_set / h3_render."""

from __future__ import annotations

import ctypes as c
import json
from pathlib import Path
import sys
import traceback

import numpy as np

_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from runtime.c_abi import (  # noqa: E402
    LIGHTX2V_8_KNOTS,
    PIKA_KNOTS,
    PROGRESS_CB,
    VIGGLE_SWAP_KNOTS,
    AudioRef,
    Outputs,
    OutputSpec,
    load_h3_library,
)


def _encode_opt(option: str) -> bytes:
    return option.encode("utf-8")


def _default_knots_for_sampler(sampler: str, swap_enabled: bool) -> str | None:
    if swap_enabled and sampler == "euler":
        return VIGGLE_SWAP_KNOTS
    if sampler == "pika_6":
        return PIKA_KNOTS
    if sampler == "lightx2v_8":
        return LIGHTX2V_8_KNOTS
    return None


def _build_options(cfg: dict, seg: dict) -> list[str]:
    sampler = seg.get("sampler") or cfg["sampler"]
    eff_sampler = "lcm" if sampler == "pika_6" else ("euler" if sampler == "lightx2v_8" else sampler)
    steps = int(seg.get("steps") or cfg["steps"])
    swap_enabled = bool(seg.get("swap_enabled", False))

    opts = [
        f"checkpoint={cfg['checkpoint']}",
        f"text-encoder={cfg['text_encoder']}",
        f"tokenizer={cfg['tokenizer']}",
        f"vram-budget={cfg['vram_budget']}",
        f"sampler={eff_sampler}",
        f"shift={cfg.get('shift', '12/3')}",
        f"audio={seg.get('audio_mode', 'generate')}",
        "preview=off",
        "lora=none",
    ]
    if cfg.get("video_vae"):
        opts.append(f"video-vae={cfg['video_vae']}")
        opts.append(f"video-vae-decode={cfg['video_vae']}")
    if cfg.get("audio_vae"):
        opts.append(f"audio-vae={cfg['audio_vae']}")
    if cfg.get("image_vae"):
        opts.append(f"image-vae={cfg['image_vae']}")
    spark_val = cfg.get("spark", "on")
    if spark_val in ("on", "off"):
        opts.append(f"spark={spark_val}")
    if cfg.get("step_cache") and cfg["step_cache"] != "off":
        opts.append(f"step-cache={cfg['step_cache']}")
        if cfg.get("step_cache_thresh"):
            opts.append(f"step-cache-thresh={float(cfg['step_cache_thresh']):g}")
    for q in cfg.get("quant") or ():
        opts.append(f"quant={q}")

    knots = seg.get("knots") or cfg.get("knots") or _default_knots_for_sampler(sampler, swap_enabled)
    if knots:
        opts.append(f"knots={knots}")
    elif int(steps) > 0:
        opts.append(f"steps={steps}")

    for lora_spec in cfg.get("loras") or ():
        opts.append(f"lora={lora_spec}")

    # i2v keyframe anchors (FL2VA)
    if seg.get("first_frame"):
        opts.append(f"first-frame={seg['first_frame']}")
    if seg.get("last_frame"):
        opts.append(f"last-frame={seg['last_frame']}")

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

    # Character swap switch (remake + optional pins)
    if swap_enabled:
        opts.append("remake=on")
    if seg.get("pins"):
        opts.append(f"pins={seg['pins']}")
        opts.append(f"keyframe-until={float(seg.get('keyframe_until', 0.9)):g}")

    if seg.get("ref_cache"):
        opts.append(f"ref-cache={seg['ref_cache']}")

    for extra in seg.get("extra_options") or ():
        opts.append(str(extra))
    return opts


def _run_job(manifest_path: Path) -> None:
    from PIL import Image

    job = json.loads(manifest_path.read_text(encoding="utf-8"))
    lib_path = Path(job["library"]).resolve()
    lib, abi, input_cls, pic_cls, vid_cls = load_h3_library(lib_path)
    progress_file = Path(job["progress_file"]) if job.get("progress_file") else None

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
        if not ev_ptr:
            return
        ev = ev_ptr.contents
        write_progress({
            "stage": int(ev.stage),
            "step": int(ev.step),
            "steps": int(ev.steps),
            "block": int(ev.block),
            "blocks": int(ev.blocks),
            "segment": current_seg_idx,
            "segments": len(job["segments"]),
        })

    engine = None
    current_seg_idx = 0
    try:
        segments = job["segments"]
        if not segments:
            raise ValueError("worker 收到空 segments")

        first_opts = [_encode_opt(o) for o in _build_options(job["engine"], segments[0])]
        c_first = (c.c_char_p * len(first_opts))(*first_opts)
        engine = lib.h3_open_ex(c_first, len(first_opts), c.cast(on_progress, c.c_void_p), None)
        if not engine:
            err = lib.h3_error(None)
            raise RuntimeError(err.decode("utf-8", errors="replace") if err else "h3_open_ex failed")

        for idx, seg in enumerate(segments):
            current_seg_idx = idx + 1
            if idx > 0:
                seg_opts = [_encode_opt(o) for o in _build_options(job["engine"], seg)]
                c_seg = (c.c_char_p * len(seg_opts))(*seg_opts)
                if lib.h3_set(engine, c_seg, len(seg_opts)):
                    err = lib.h3_error(engine)
                    raise RuntimeError(err.decode("utf-8", errors="replace") if err else "h3_set failed")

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
                g_arr = np.load(g_item["npy"], mmap_mode="r", allow_pickle=False)
                guide_arrs.append(g_arr)
                gf, gh, gw = g_arr.shape[:3]
                g_mp = float(g_item.get("megapixels") or 0.23)
                if g_item.get("audio_npy"):
                    ga_arr = np.load(g_item["audio_npy"], mmap_mode="r", allow_pickle=False)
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
                sound_arr = np.load(seg["audio_npy"], mmap_mode="r", allow_pickle=False)
                aud_ptr = sound_arr.ctypes.data_as(c.POINTER(c.c_float))
                aud_samples, aud_ch = sound_arr.shape
                aud_rate = int(seg.get("audio_rate") or 32000)

            audio_ref_arrs = []
            c_audio_refs = (AudioRef * 0)()
            if abi == 5 and seg.get("audio_refs"):
                for item in seg["audio_refs"]:
                    arr = np.load(item["path"], mmap_mode="r", allow_pickle=False)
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
                err = lib.h3_error(engine)
                raise RuntimeError(err.decode("utf-8", errors="replace") if err else "h3_render failed")

            f_count, out_h, out_w = int(out.frame_count), int(out.height), int(out.width)
            frames = np.ctypeslib.as_array(out.frames, shape=(f_count * out_h * out_w * 3,)).reshape(f_count, out_h, out_w, 3).copy()
            if out.audio and out.audio_samples > 0:
                audio = np.ctypeslib.as_array(out.audio, shape=(out.audio_samples * 2,)).reshape(-1, 2).copy()
                audio_rate = int(out.audio_rate)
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
            if out.latent and out.latent_floats > 0:
                spec = OutputSpec()
                if lib.h3_get_output_spec(engine, c.byref(spec)) == 0 and spec.latent_c > 0:
                    shape = (int(spec.latent_c), int(spec.latent_t), int(spec.latent_h), int(spec.latent_w))
                    save_dict["latent"] = np.ctypeslib.as_array(out.latent, shape=(int(out.latent_floats),)).reshape(shape).copy()

            np.savez(seg["output_npz"], **save_dict)
            if out.latent:
                del save_dict
            if job.get("clear_vram_between_segments") and idx + 1 < len(segments):
                lib.h3_free_vram(engine)
    finally:
        if engine is not None:
            lib.h3_set_progress(engine, None, None)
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
