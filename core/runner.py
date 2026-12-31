"""Orchestrates t2v / i2v / ref2v (+ optional swap pins) execution through Tela C ABI."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

from .continuation import trim_extension
from .plan import MAX_REF_IMAGES, SecondPass, ShotSpec, TimelineLayout, sampling_steps, snap_canvas
from .preview import read_preview
from .refmods import prepare_refmods
from .spectral import spectral_for_version, validate_spectral
from ..io_lib.comfy_bridge import get_model_loras, resolve_from_comfy_objects
from ..io_lib.media_io import (
    audio_dict_to_pcm_f32,
    ensure_ffmpeg_shim_dir,
    extract_video_components,
    join_audios,
    load_audio_file,
    load_image_tensor,
    mask_tensor_to_uint8_rgb,
    resolve_input_media,
    save_png,
    tensor_to_uint8_rgb,
    write_mp4_from_uint8,
)
from ..io_lib.paths import list_models, resolve_model_path
from ..runtime.installer import find_executable, find_h3_library, plugin_root, probe_abi_and_version, runtime_root_from_executable, subprocess_env


def _release_comfy_vram() -> None:
    try:
        import comfy.model_management as mm
        mm.unload_all_models()
        mm.soft_empty_cache()
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _check_interrupted() -> None:
    try:
        import comfy.model_management as mm
        mm.throw_exception_if_processing_interrupted()
    except ImportError:
        pass


def _update_progress(progress_file: Path, last_state: dict) -> None:
    if not progress_file.is_file():
        return
    try:
        data = json.loads(progress_file.read_text(encoding="utf-8"))
    except Exception:
        return
    seg = int(data.get("segment") or 1)
    segs = max(1, int(data.get("segments") or 1))
    if "percent" in data:
        steps, done = 100, int(data["percent"])
    else:
        stage = data.get("stage")
        if stage == 8:  # Calibration uses an independent step count.
            return
        step = int(data.get("step") or 0)
        steps = max(1, int(data.get("steps") or 1))
        # Decode and done events don't carry the last sampling step.
        done = steps if stage in (5, 6, 7) else min(step + 1, steps)
    total = steps * segs
    cur = min(total, (seg - 1) * steps + done)
    preview = read_preview(progress_file, last_state)
    if preview is None and cur == last_state.get("cur") and last_state.get("total") == total:
        return
    last_state["cur"] = cur
    try:
        from comfy.utils import ProgressBar
        pbar = last_state.get("pbar")
        if pbar is None or last_state.get("total") != total:
            pbar = ProgressBar(total)
            last_state["pbar"] = pbar
            last_state["total"] = total
        if preview is None:
            pbar.update_absolute(cur, total)
        else:
            pbar.update_absolute(cur, total, preview)
    except Exception:
        pass


def _save_image_tensor_to_png(tensor: torch.Tensor, dst: Path) -> str:
    arr = tensor_to_uint8_rgb(tensor)
    save_png(arr[0], dst)
    return str(dst)


def _compute_scheduler_knots(scheduler: str, sampler: str, steps: int, video_shift: float, custom_sigmas=None) -> str | None:
    """Compute Tela `--knots` CSV from ComfyUI `SIGMAS` or `comfy.samplers` scheduler (aligned with Mie-Tela)."""
    if custom_sigmas is not None:
        s = custom_sigmas.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if s.ndim != 1 or s.numel() < 2 or not s.isfinite().all() or float(s[0]) > 1.0 or float(s[-1]) != 0.0 or not (s[:-1] > s[1:]).all():
            raise ValueError("SIGMAS 必须是 [0, 1] 内严格递减且以 0 结尾的一维张量")
        return ",".join(format(float(v), ".9g") for v in s.tolist())

    if not scheduler or scheduler == "default":
        return None
    if sampler == "pika_6":
        raise ValueError("pika_6 预设固定 6 步日程；如需自定义 scheduler 请把 sampler 改为 euler 或 lcm")
    if sampler == "lightx2v_8":
        raise ValueError("lightx2v_8 预设固定 8 步日程；如需自定义 scheduler 请把 sampler 改为 euler")

    from comfy import model_sampling, samplers

    flow = model_sampling.ModelSamplingDiscreteFlow()
    flow.set_parameters(shift=float(video_shift))
    sigmas = samplers.calculate_sigmas(flow, scheduler, int(steps))
    s = sigmas.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return ",".join(format(float(v), ".8g") for v in s.tolist())


def _materialize_shot_media(
    shot: ShotSpec,
    layout: TimelineLayout,
    work_dir: Path,
    *,
    extra_first_frame=None,
    extra_last_frame=None,
    extra_ref_images: tuple = (),
    extra_ref_videos: tuple = (),
    extra_ref_audios: tuple = (),
    audio_mode: str = "generate",
    seed: int = 0,
    sampler: str = "euler",
    steps: int = 8,
    cfg_scale: float = 1.0,
    ref_cache: str = "off",
    knots: str | None = None,
) -> dict:
    seg_dir = work_dir / f"seg_{shot.index:03d}"
    seg_dir.mkdir(parents=True, exist_ok=True)

    first_frame_path = ""
    last_frame_path = ""
    sheet_paths: list[str] = []
    guides_payload: list[dict] = []
    audio_items: list[dict] = []
    eff_audio_mode = shot.audio_mode or audio_mode

    if shot.task_type == "i2v":
        ff_t = shot.first_frame_tensor if shot.first_frame_tensor is not None else extra_first_frame
        lf_t = shot.last_frame_tensor if shot.last_frame_tensor is not None else extra_last_frame
        if ff_t is not None:
            first_frame_path = _save_image_tensor_to_png(ff_t, seg_dir / "first_frame.png")
        elif shot.first_frame_file:
            t = load_image_tensor(resolve_input_media(shot.first_frame_file))
            first_frame_path = _save_image_tensor_to_png(t, seg_dir / "first_frame.png")

        if lf_t is not None:
            last_frame_path = _save_image_tensor_to_png(lf_t, seg_dir / "last_frame.png")
        elif shot.last_frame_file:
            t = load_image_tensor(resolve_input_media(shot.last_frame_file))
            last_frame_path = _save_image_tensor_to_png(t, seg_dir / "last_frame.png")
    elif shot.task_type == "ref2v":
        for t in (*shot.image_tensors, *extra_ref_images):
            if t is None:
                continue
            arr = tensor_to_uint8_rgb(t)
            for k in range(arr.shape[0]):
                if len(sheet_paths) >= MAX_REF_IMAGES:
                    break
                p = seg_dir / f"pic_{len(sheet_paths) + 1:02d}.png"
                save_png(arr[k], p)
                sheet_paths.append(str(p))
        for fn in shot.image_files:
            if len(sheet_paths) >= MAX_REF_IMAGES:
                break
            t = load_image_tensor(resolve_input_media(fn))
            sheet_paths.append(_save_image_tensor_to_png(t, seg_dir / f"pic_{len(sheet_paths) + 1:02d}.png"))

        for v_obj in (*shot.video_inputs, *extra_ref_videos):
            if v_obj is None or len(guides_payload) >= 3:
                continue
            start_f = int(shot.source_offset or 0)
            vt, va = extract_video_components(v_obj, target_fps=24.0, max_frames=shot.frames, start_frame=start_f)
            if vt.shape[0] == 0 and start_f > 0:
                # Caller already passed a pre-trimmed video clip for this segment
                vt, va = extract_video_components(v_obj, target_fps=24.0, max_frames=shot.frames, start_frame=0)
            if shot.swap_enabled and vt.shape[0] < shot.frames:
                # Auto-trim remake target frames down to largest 17k+5 <= guide length so user doesn't hit frame-mismatch errors
                max_valid = ((int(vt.shape[0]) - 5) // 17) * 17 + 5
                if max_valid >= 5:
                    shot = replace(shot, frames=max_valid)
                    vt = vt[:max_valid]
                    if va is not None:
                        from ..io_lib.media_io import slice_audio_for_frames
                        va = slice_audio_for_frames(va, 0, max_valid, 24.0)
                else:
                    raise ValueError(f"参考视频太短（只有 {vt.shape[0]} 帧），至少需要 5 帧。")
            idx = len(guides_payload) + 1
            gp = seg_dir / f"video_{idx}.npy"
            np.save(gp, tensor_to_uint8_rgb(vt), allow_pickle=False)
            g_entry = {"npy": str(gp), "fps": 24.0, "megapixels": 0.28 if shot.swap_enabled else 0.23, "audio_npy": "", "audio_rate": 32000}
            if va is not None and eff_audio_mode != "none":
                pcm, sr = audio_dict_to_pcm_f32(va)
                gap = seg_dir / f"video_{idx}_audio.npy"
                np.save(gap, pcm, allow_pickle=False)
                g_entry["audio_npy"] = str(gap)
                g_entry["audio_rate"] = sr
            guides_payload.append(g_entry)

        for vfn in shot.video_files:
            if len(guides_payload) >= 3:
                break
            vpath = resolve_input_media(vfn)
            start_f = int(shot.source_offset or 0)
            vt, va = extract_video_components(vpath, target_fps=24.0, max_frames=shot.frames, start_frame=start_f)
            if vt.shape[0] == 0 and start_f > 0:
                vt, va = extract_video_components(vpath, target_fps=24.0, max_frames=shot.frames, start_frame=0)
            if shot.swap_enabled and vt.shape[0] < shot.frames:
                max_valid = ((int(vt.shape[0]) - 5) // 17) * 17 + 5
                if max_valid >= 5:
                    shot = replace(shot, frames=max_valid)
                    vt = vt[:max_valid]
                    if va is not None:
                        from ..io_lib.media_io import slice_audio_for_frames
                        va = slice_audio_for_frames(va, 0, max_valid, 24.0)
                else:
                    raise ValueError(f"参考视频「{vfn}」剩余长度太短（只有 {vt.shape[0]} 帧），至少需要 5 帧。")
            idx = len(guides_payload) + 1
            gp = seg_dir / f"video_{idx}.npy"
            np.save(gp, tensor_to_uint8_rgb(vt), allow_pickle=False)
            g_entry = {"npy": str(gp), "fps": 24.0, "megapixels": 0.28 if shot.swap_enabled else 0.23, "audio_npy": "", "audio_rate": 32000}
            if va is not None and eff_audio_mode != "none":
                pcm, sr = audio_dict_to_pcm_f32(va)
                gap = seg_dir / f"video_{idx}_audio.npy"
                np.save(gap, pcm, allow_pickle=False)
                g_entry["audio_npy"] = str(gap)
                g_entry["audio_rate"] = sr
            guides_payload.append(g_entry)

        for a_obj in (*shot.audio_inputs, *extra_ref_audios):
            if eff_audio_mode == "none" or a_obj is None or len(audio_items) >= 3:
                continue
            pcm, sr = audio_dict_to_pcm_f32(a_obj)
            ap = seg_dir / f"audio_{len(audio_items) + 1}.npy"
            np.save(ap, pcm, allow_pickle=False)
            audio_items.append({"path": str(ap), "rate": sr})

        for afn in shot.audio_files:
            if eff_audio_mode == "none" or len(audio_items) >= 3:
                break
            adict = load_audio_file(resolve_input_media(afn))
            if adict is None:
                continue
            pcm, sr = audio_dict_to_pcm_f32(adict)
            ap = seg_dir / f"audio_{len(audio_items) + 1}.npy"
            np.save(ap, pcm, allow_pickle=False)
            audio_items.append({"path": str(ap), "rate": sr})
    else:
        # t2v: if continuity feeds a tail guide or last frame in multi-segment t2v
        if extra_ref_videos:
            vt, va = extract_video_components(extra_ref_videos[0], target_fps=24.0, max_frames=shot.frames)
            gp = seg_dir / "video_1.npy"
            np.save(gp, tensor_to_uint8_rgb(vt), allow_pickle=False)
            g_entry = {"npy": str(gp), "fps": 24.0, "megapixels": 0.23, "audio_npy": "", "audio_rate": 32000}
            if va is not None and eff_audio_mode != "none":
                pcm, sr = audio_dict_to_pcm_f32(va)
                gap = seg_dir / "video_1_audio.npy"
                np.save(gap, pcm, allow_pickle=False)
                g_entry["audio_npy"] = str(gap)
                g_entry["audio_rate"] = sr
            guides_payload.append(g_entry)
        elif extra_first_frame is not None:
            first_frame_path = _save_image_tensor_to_png(extra_first_frame, seg_dir / "first_frame.png")

    audio_npy = ""
    audio_rate = 32000
    audio_refs_payload: list[dict] = []

    if len(audio_items) == 1:
        audio_npy = audio_items[0]["path"]
        audio_rate = audio_items[0]["rate"]
    elif len(audio_items) > 1:
        audio_refs_payload = audio_items
        eff_audio_mode = "generate"

    if eff_audio_mode == "forced":
        has_single_guide_audio = len(guides_payload) == 1 and bool(guides_payload[0]["audio_npy"]) and not audio_refs_payload
        if not audio_npy and not has_single_guide_audio:
            eff_audio_mode = "generate"

    pins_str = shot.pins_for_images(len(sheet_paths))
    # In Ref2V the previous frame is an unpinned picture. Add it last so it
    # cannot displace a timeline image or satisfy a missing user reference.
    if shot.task_type == "ref2v" and extra_first_frame is not None and len(sheet_paths) < MAX_REF_IMAGES:
        sheet_paths.append(_save_image_tensor_to_png(extra_first_frame, seg_dir / "continuity.png"))
        if pins_str:
            pins_str += ",none"

    return {
        "index": shot.index,
        "task_type": shot.task_type,
        "swap_enabled": bool(shot.swap_enabled),
        "pins": pins_str,
        "keyframe_until": float(shot.keyframe_until),
        "prompt": shot.prompt,
        "prompt_neg": shot.negative_prompt,
        "cfg_scale": float(cfg_scale),
        "width": snap_canvas(layout.width),
        "height": snap_canvas(layout.height),
        "frames": int(shot.frames),
        "seed": int(seed),
        "sampler": sampler,
        "steps": int(steps),
        "knots": knots or "",
        "first_frame": first_frame_path,
        "last_frame": last_frame_path,
        "sheet_paths": sheet_paths,
        "sheet_megapixels": 0.92 if (sheet_paths and not shot.swap_enabled) else 0.0,
        "guides": guides_payload,
        "audio_npy": audio_npy,
        "audio_rate": audio_rate,
        "audio_refs": audio_refs_payload,
        "audio_mode": eff_audio_mode,
        "ref_cache": "" if ref_cache == "off" else ref_cache,
        "output_npz": str(seg_dir / "output.npz"),
    }


def _choose_work_root() -> Path:
    """Prefer ComfyUI temp directory (usually on larger data disk like /root/autodl-tmp) over small /tmp overlay."""
    candidates: list[Path] = []
    try:
        import folder_paths
        candidates.append(Path(folder_paths.get_temp_directory()))
    except Exception:
        pass
    candidates.append(Path(tempfile.gettempdir()))
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            usage = shutil.disk_usage(cand)
            if usage.free >= 2 * 1024 ** 3:
                return cand.resolve()
        except Exception:
            continue
    return Path(tempfile.gettempdir())


def _prepare_features(exe: Path, engine: dict, segments: list[dict]) -> list[str]:
    """Translate node settings once the actual per-shot audio and sampling plans are known."""
    spectral = engine.get("spectral", "off")
    cache = engine.get("step_cache", "off")
    upscale = any(opt.startswith("latent-upscaler=") for s in segments for opt in s.get("extra_options", ()))
    ideogram = engine.get("family") == "ideogram4"
    notes = []
    required = (0, 0, 0)
    if any(q in ("vae-video-dec=fp16", "text=int4", "text=w4a16") for q in engine.get("quant", ())):
        required = (0, 5, 22)
    if ideogram:
        required = max(required, (0, 5, 24) if any(s.get("canvas") for s in segments) else (0, 5, 21))
        notes.append("Ideogram 4.6")
    if spectral != "off":
        mode = validate_spectral(spectral, engine, segments)
        if upscale or any(s.get("swap_enabled") or s.get("canvas") or s.get("facefix") for s in segments):
            raise ValueError("Spectral 不能与人物替换、画布重绘、FaceFix 或潜空间放大同时启用。")
        # Spectral changes token layout, so cached rows are no longer valid.
        engine["step_cache"] = "off"
        for seg in segments:
            seg["ref_cache"] = ""
        notes.append(f"spectral={spectral}，步间缓存与参考缓存关闭")
        required = (0, 5, 24) if mode == "speed" else (0, 5, 23)
    elif cache == "liteca":
        required = (0, 5, 24)
        notes.append("LiteCa 已请求，少于 10 步、随机或多阶段采样、动态锁帧和局部遮罩会自动跳过")
    if engine.get("second_pass"):
        # Same-size refine and adjustable refine steps require the newer option syntax.
        required = (0, 5, 24) if engine["second_pass"] == "split" else (0, 5, 26)
    elif upscale:
        required = (0, 5, 24)
        notes.append("TaoMate-RefVSR 2×")
        if any(len(s.get("guides", ())) == 1 for s in segments):
            notes.append("单路视频直接放大原片，跳过第一阶段生成。LATENT 可能包含补边，成片请使用 images")
    if any(opt.startswith("latent-upscaler=") and ":spark-warmup=" in opt
           for s in segments for opt in s.get("extra_options", ())):
        required = max(required, (0, 6, 0))
    for index, spec in enumerate(engine.get("loras") or (), 1):
        modifiers = [part for part in spec.split(":") if part.startswith(("sigma=", "blocks="))]
        if modifiers:
            required = max(required, (0, 6, 3))
            notes.append(f"LoRA #{index} · " + " · ".join(modifiers))
    if required != (0, 0, 0):
        ver, _ = probe_abi_and_version(exe)
        current = tuple(map(int, ver.split("."))) if ver != "unknown" else ()
        if current < required:
            minimum = ".".join(map(str, required))
            raise RuntimeError(
                f"当前 Tela {ver}，所选功能需要 v{minimum} 或更高版本。"
                "请运行 Tela Pro Check Runtime，开启 auto_install 和 upgrade，或更新 TELA_EXECUTABLE。"
            )
        if spectral != "off":
            engine["spectral"] = spectral_for_version(spectral, current)
        # sfumato-ai/tela#458 landed after the v0.5.24 binaries. Chunked Spark
        # can corrupt generated audio at the spectral resolution transition.
        if (spectral != "off" and current <= (0, 5, 24) and engine.get("spark") != "off"
                and any(s.get("audio_mode") == "generate" for s in segments)):
            for seg in segments:
                if seg.get("audio_mode") == "generate":
                    seg["spark"] = "off"
            notes.append(f"Tela {ver} 音频保护，生成音频的片段已切换为 dense 注意力")
    return notes


def _run_worker(exe: Path, manifest: dict, manifest_path: Path) -> list[str]:
    notes = _prepare_features(exe, manifest["engine"], manifest["segments"])
    needs_media = any(
        s.get("first_frame") or s.get("last_frame") or s.get("canvas")
        or any(opt.startswith(("extend=", "control=")) for opt in s.get("extra_options", ()))
        for s in manifest["segments"]
    )
    shim = ensure_ffmpeg_shim_dir(manifest_path.parent / "_bin") if needs_media else None
    env = subprocess_env(exe, extra_bin_dirs=(shim,) if shim else ())
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    progress = Path(manifest["progress_file"])
    _release_comfy_vram()
    # Native Tela logs can fill an unread PIPE and block render indefinitely.
    # Start in the runtime root so Python-hosted libtela finds its assets/ and presets/.
    with manifest_path.with_suffix(".log").open("w+b") as log:
        proc = subprocess.Popen(
            [sys.executable, str(plugin_root() / "core" / "worker.py"), str(manifest_path.resolve())],
            stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(runtime_root_from_executable(exe)),
        )
        last_state = {}
        try:
            while proc.poll() is None:
                _check_interrupted()
                _update_progress(progress, last_state)
                try:
                    proc.wait(timeout=0.3)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
        if proc.returncode != 0:
            log.seek(max(0, log.seek(0, os.SEEK_END) - 4096))
            tail = log.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Tela Worker 失败 (exit {proc.returncode}):\n{tail}")
    _update_progress(progress, last_state)
    return notes


def execute_shots(
    shots: list[ShotSpec],
    layout: TimelineLayout,
    *,
    model=None,
    clip=None,
    video_vae_obj=None,
    audio_vae_obj=None,
    checkpoint: str = "",
    text_encoder: str = "",
    video_vae: str = "",
    audio_vae: str = "",
    loras: list[str] = (),
    sampler: str = "euler",
    scheduler: str = "default",
    custom_sigmas=None,
    steps: int = 8,
    cfg_scale: float = 1.0,
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
    spark: str = "on",
    spectral: str = "off",
    step_cache: str = "off",
    step_cache_thresh: float = 0.25,
    vram_budget: str = "auto",
    seed: int = 7,
    continuity: str = "off",
    continuity_frames: int = 22,
    clear_vram_between_segments: bool = True,
    audio_mode: str = "generate",
    ref_cache: str = "off",
    quant: tuple[str, ...] = (),
    extra_options: tuple[str, ...] = (),
    second_pass: SecondPass | None = None,
    video_options: dict | None = None,
    inpaint: dict | None = None,
    shared_images: tuple = (),
    shared_videos: tuple = (),
    shared_audios: tuple = (),
) -> tuple[torch.Tensor, dict, dict, float, int, str]:
    opts = video_options or {}
    extension = opts.get("extend")
    control = opts.get("controlnet")
    negative = str(opts.get("negative_prompt") or "").strip()
    if negative:
        shots = [s if (s.negative_prompt or "").strip() else replace(s, negative_prompt=negative) for s in shots]
    if cfg_scale > 1 and any(not (s.negative_prompt or "").strip() for s in shots):
        raise ValueError("CFG 大于 1 时请接入 Tela Pro Negative Prompt 并填写负面提示词。")
    upscale = any(opt.startswith("latent-upscaler=") for opt in extra_options)
    if extension or control:
        if spectral != "off" or inpaint or upscale:
            raise ValueError("音画续写或 ControlNet 不能同时使用 Spectral、局部重绘或 TaoMate 放大。")
    if extension:
        if extension.source is None and (continuity == "off" or not any(s.continuity for s in shots[1:])):
            raise ValueError("音画续写请接 source_video 或 source_images，或在多段导演台启用衔接并勾选衔接上一组。")
        if any(s.swap_enabled for s in shots):
            raise ValueError("音画续写暂不支持人物替换。")
        if second_pass is not None and extension.mode != "soft":
            raise ValueError("锁定续写不能同时使用二采，请将音画续写切换到 soft。")
        if extension.mode == "latent" and (continuity == "off" or not any(s.continuity for s in shots[1:])):
            raise ValueError("latent 续写需要在导演台启用衔接，并让至少一个后续素材组衔接上一组。单段视频请使用 locked。")
    if control:
        if second_pass is not None:
            raise ValueError("ControlNet 不支持二采，请断开 second_pass。")
        if any(opt.startswith("dit=") and opt not in ("dit=int8", "dit=bf16") for opt in quant):
            raise ValueError("ControlNet 需要匹配的 INT8 或 BF16 底模。")
        step_cache = ref_cache = "off"

    exe = find_executable()
    if extension and (extension.mode == "latent" or extension.prefix_noise_aug):
        # Fail before sampling a potentially long first shot on older runtimes.
        version, _ = probe_abi_and_version(exe)
        if version == "unknown" or tuple(map(int, version.split("."))) < (0, 6, 0):
            raise RuntimeError(f"latent 续写和前缀加噪需要 Tela v0.6.0 或更高版本，当前 {version}。请先升级运行时。")
    lib_path = find_h3_library(exe)
    rt_root = runtime_root_from_executable(exe)
    tokenizer_dir = rt_root / "assets" / "qwen2-tokenizer"
    if not (tokenizer_dir / "vocab.json").is_file():
        raise FileNotFoundError(f"缺少 tokenizer: {tokenizer_dir}")

    if model is not None and clip is not None and video_vae_obj is not None and audio_vae_obj is not None:
        ckpt_path, te_path, vvae_path, avae_path, model_loras = resolve_from_comfy_objects(
            model, clip, video_vae_obj, audio_vae_obj,
        )
        resolved_loras = [*model_loras]
    else:
        ckpt_path = resolve_model_path("diffusion_models", checkpoint)
        te_path = resolve_model_path("text_encoders", text_encoder)
        vvae_path = resolve_model_path("vae", video_vae)
        avae_path = resolve_model_path("vae", audio_vae)
        resolved_loras = []

    for item in loras:
        if Path(item.rsplit(":", 2)[0]).is_file():
            resolved_loras.append(item)
            continue
        parts = item.rsplit(":", 2)
        if len(parts) == 3:
            lp = resolve_model_path("loras", parts[0])
            resolved_loras.append(f"{lp}:{parts[1]}:{parts[2]}")
        else:
            lp = resolve_model_path("loras", item)
            resolved_loras.append(f"{lp}:1.0:branch")

    base_tmp = _choose_work_root()
    work_dir = Path(tempfile.mkdtemp(prefix="tela-pro-", dir=base_tmp))

    try:
        refmods = prepare_refmods(shots, work_dir)
        knots_csv = _compute_scheduler_knots(scheduler, sampler, int(steps), float(video_shift), custom_sigmas=custom_sigmas)
        sequential_continuity = extension is not None or (continuity in ("last_frame", "tail_guide") and len(shots) > 1)
        images_out: list[torch.Tensor] = []
        audios_out: list[dict | None] = []
        latents_out: list[torch.Tensor] = []
        frame_counts: list[int] = []
        report_lines = [
            "ComfyUI-Tela-Director-Pro",
            f"canvas={layout.width}x{layout.height} fps={layout.frame_rate:g} continuity={continuity}",
            f"runtime={exe}",
        ]
        write_control = control.prepare_writer(work_dir, shots) if control else None
        if control:
            report_lines.append(f"ControlNet · {control.path.name} · 强度 {control.strength:g} · 步间缓存与参考缓存关闭")
        if opts.get("preview") in ("on", "linear"):
            report_lines.append(f"实时预览 · {opts['preview']}")
        first_layout = layout
        if second_pass is not None:
            total = sampling_steps(sampler, steps, knots_csv)
            first_layout, option, note = second_pass.plan(layout, total)
            extra_options = (*extra_options, option)
            report_lines.append(note)

        cursor = 0

        def run_worker_batch(seg_payloads: list[dict], batch_tag: str) -> list[dict]:
            progress_file = work_dir / f"progress_{batch_tag}.json"
            manifest_path = work_dir / f"manifest_{batch_tag}.json"
            for seg in seg_payloads:
                if inpaint:
                    seg.update(inpaint)
                if extra_options:
                    seg.setdefault("extra_options", []).extend(extra_options)
                if seg["index"] in refmods:
                    seg["refmods"] = refmods[seg["index"]]
                    report_lines.append(f"段 {seg['index']:02d} · RefMod × {len(seg['refmods'])}")
            manifest = {
                "library": str(lib_path),
                "progress_file": str(progress_file),
                # Continuity renders launch one worker per shot. Keep the whole timeline's range.
                "progress_offset": len(images_out),
                "progress_segments": len(shots),
                "clear_vram_between_segments": bool(clear_vram_between_segments),
                "engine": {
                    "checkpoint": str(ckpt_path),
                    "text_encoder": str(te_path),
                    "video_vae": str(vvae_path),
                    "audio_vae": str(avae_path),
                    "tokenizer": str(tokenizer_dir),
                    "vram_budget": vram_budget,
                    "sampler": sampler,
                    "steps": int(steps),
                    "shift": f"{video_shift:g}/{audio_shift:g}",
                    "spark": spark,
                    "spectral": spectral,
                    "step_cache": step_cache,
                    "step_cache_thresh": float(step_cache_thresh),
                    "loras": resolved_loras,
                    "quant": list(quant),
                },
                "segments": seg_payloads,
            }
            if opts.get("preview") in ("on", "linear"):
                manifest["engine"]["preview"] = opts["preview"]
            if second_pass is not None:
                manifest["engine"]["second_pass"] = second_pass.mode
            if (extension and extension.mode == "latent" and extension.include_audio
                    and seg_payloads[0]["audio_mode"] != "none" and len(images_out) + 1 < len(shots)
                    and shots[len(images_out) + 1].continuity):
                manifest["engine"]["capture_audio_latent"] = True
            for note in _run_worker(exe, manifest, manifest_path):
                if note not in report_lines:
                    report_lines.append(note)

            results = []
            for seg in seg_payloads:
                with np.load(seg["output_npz"], allow_pickle=False) as npz:
                    f_arr = npz["frames"]
                    a_arr = npz["audio"]
                    a_rate = int(npz["audio_rate"])
                    lat_arr = npz["latent"] if "latent" in npz else None
                    audio_latent = npz["audio_latent"] if "audio_latent" in npz else None
                    sample_ms = float(npz["sample_ms"])
                    decode_ms = float(npz["decode_ms"])
                    peak_mb = int(npz["peak_bytes"]) // (1024 * 1024)
                if second_pass is not None and f_arr.shape[1:3] != (layout.height, layout.width):
                    raise RuntimeError(
                        f"第 {seg['index']} 段二采返回 {f_arr.shape[2]}×{f_arr.shape[1]}，"
                        f"预期 {layout.width}×{layout.height}。请检查 Tela 版本及放大模型。"
                    )
                results.append({
                    "frames": torch.from_numpy(f_arr).float().div_(255.0).contiguous(),
                    "audio": (
                        {"waveform": torch.from_numpy(a_arr).transpose(0, 1).unsqueeze(0).contiguous(), "sample_rate": a_rate}
                        if a_arr.shape[0] > 0 else None
                    ),
                    "latent": torch.from_numpy(lat_arr).unsqueeze(0).contiguous() if lat_arr is not None else None,
                    "audio_latent": torch.from_numpy(audio_latent) if audio_latent is not None else None,
                    "sample_ms": sample_ms,
                    "decode_ms": decode_ms,
                    "peak_mb": peak_mb,
                })
            return results

        if not sequential_continuity:
            payloads = []
            running_cursor = 0
            for s in shots:
                p = _materialize_shot_media(
                    s, first_layout, work_dir,
                    extra_ref_images=shared_images,
                    extra_ref_videos=shared_videos,
                    extra_ref_audios=shared_audios,
                    audio_mode=audio_mode,
                    seed=seed, sampler=sampler, steps=steps, cfg_scale=cfg_scale, ref_cache=ref_cache, knots=knots_csv,
                )
                if write_control:
                    p["extra_options"] = list(write_control(s, 0))
                payloads.append(p)
                running_cursor += int(p["frames"])
            # If user set multiple segments referencing the SAME video file with source_offset=0 (or default cumulative cursor),
            # parse_timeline_data already populated shot.source_offset cumulatively (0, f1, f1+f2...).
            batch_res = run_worker_batch(payloads, "all")
            for shot, seg, res in zip(shots, payloads, batch_res):
                actual_f = int(res["frames"].shape[0])
                images_out.append(res["frames"])
                audios_out.append(res["audio"])
                if res["latent"] is not None:
                    latents_out.append(res["latent"])
                frame_counts.append(actual_f)
                t0 = cursor / layout.frame_rate
                cursor += actual_f
                tag = f"{shot.task_type}{'+swap' if shot.swap_enabled else ''}"
                report_lines.append(
                    f"段 {shot.index:02d} [{tag}] {t0:05.2f}s–{cursor/layout.frame_rate:05.2f}s "
                    f"{actual_f}f | dit={res['sample_ms']/1000:.1f}s dec={res['decode_ms']/1000:.1f}s peak={res['peak_mb']}MB"
                )
        else:
            previous_result = None
            for shot in shots:
                previous_frames = previous_result["frames"] if previous_result is not None else None
                ext_imgs = tuple(shared_images)
                ext_vids = tuple(shared_videos)
                ext_first = None
                if extension is None and shot.continuity and previous_frames is not None:
                    if shot.task_type == "i2v":
                        if shot.first_frame_tensor is None and not shot.first_frame_file:
                            ext_first = previous_frames[-1:].contiguous()
                    elif shot.task_type == "t2v":
                        if continuity == "tail_guide":
                            tail_n = min(continuity_frames, previous_frames.shape[0])
                            ext_vids = (previous_frames[-tail_n:].contiguous(),)
                        else:
                            ext_first = previous_frames[-1:].contiguous()
                    else:
                        if continuity == "last_frame" and not shot.swap_enabled:
                            ext_first = previous_frames[-1:].contiguous()
                        elif continuity == "tail_guide" and not shot.video_inputs and not shot.video_files and not ext_vids:
                            tail_n = min(continuity_frames, previous_frames.shape[0])
                            ext_vids = (previous_frames[-tail_n:].contiguous(),)
                payload = _materialize_shot_media(
                    shot, first_layout, work_dir,
                    extra_first_frame=ext_first,
                    extra_ref_images=ext_imgs,
                    extra_ref_videos=ext_vids,
                    extra_ref_audios=shared_audios,
                    audio_mode=audio_mode,
                    seed=seed, sampler=sampler, steps=steps, cfg_scale=cfg_scale, ref_cache=ref_cache, knots=knots_csv,
                )
                carry = 0
                if extension and (
                    (previous_frames is None and extension.source is not None)
                    or (previous_frames is not None and continuity != "off" and shot.continuity)
                ):
                    carry, note = extension.prepare(payload, work_dir, previous_result)
                    report_lines.append(note)
                if write_control:
                    payload.setdefault("extra_options", []).extend(write_control(shot, carry))
                res = run_worker_batch([payload], f"seg_{shot.index:03d}")[0]
                if carry:
                    trim_extension(res, carry, shot.frames)
                actual_f = int(res["frames"].shape[0])
                previous_result = res
                images_out.append(res["frames"])
                audios_out.append(res["audio"])
                if res["latent"] is not None:
                    latents_out.append(res["latent"])
                frame_counts.append(actual_f)
                t0 = cursor / layout.frame_rate
                cursor += actual_f
                tag = f"{shot.task_type}{'+swap' if shot.swap_enabled else ''}"
                report_lines.append(
                    f"段 {shot.index:02d} [{tag}] {t0:05.2f}s–{cursor/layout.frame_rate:05.2f}s "
                    f"{actual_f}f | dit={res['sample_ms']/1000:.1f}s dec={res['decode_ms']/1000:.1f}s peak={res['peak_mb']}MB"
                )

        if len({tuple(img.shape[1:]) for img in images_out}) != 1:
            raise ValueError("分段输出尺寸不一致。使用 TaoMate 直接放大视频时，请统一各段源视频的分辨率。")
        all_images = images_out[0] if len(images_out) == 1 else torch.cat(images_out, dim=0).contiguous()
        report_lines.append(f"输出尺寸 {all_images.shape[2]}×{all_images.shape[1]}")
        joined_audio = join_audios(audios_out, frame_counts, fps=layout.frame_rate)
        if latents_out and all(
            lat.shape[0] == latents_out[0].shape[0]
            and lat.shape[1] == latents_out[0].shape[1]
            and lat.shape[3] == latents_out[0].shape[3]
            and lat.shape[4] == latents_out[0].shape[4]
            for lat in latents_out
        ):
            out_latent = {"samples": torch.cat(latents_out, dim=2).contiguous()}
        else:
            out_latent = {"samples": torch.zeros((1, 24, 1, all_images.shape[1] // 16, all_images.shape[2] // 16))}
        report_lines.append(f"总计 {cursor} 帧 ({cursor/layout.frame_rate:.2f}s)")
        return all_images, joined_audio, out_latent, float(layout.frame_rate), int(cursor), "\n".join(report_lines)
    finally:
        if os.environ.get("TELA_PRO_KEEP_TMP") != "1":
            shutil.rmtree(work_dir, ignore_errors=True)


def execute_facefix(
    images: torch.Tensor,
    *,
    model,
    clip,
    video_vae_obj,
    audio_vae_obj,
    ref_face: torch.Tensor | None = None,
    face_mask: torch.Tensor | None = None,
    audio: dict | None = None,
    prompt: str = "Sharp natural eyes, lips, and realistic skin texture matching <Picture 1>.",
    sampler: str = "euler",
    scheduler: str = "default",
    custom_sigmas=None,
    steps: int = 4,
    cfg_scale: float = 1.0,
    denoise: float = 0.60,
    feather_px: int = 12,
    grow_px: int = 6,
    crop_megapixels: float = 0.35,
    auto_expand: float = 1.45,
    frame_rate: float = 24.0,
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
    spark: str = "on",
    step_cache: str = "off",
    step_cache_thresh: float = 0.25,
    ref_cache: str = "auto",
    vram_budget: str = "auto",
    seed: int = 42,
    quant: tuple[str, ...] = (),
) -> tuple[torch.Tensor, dict, dict, float, int, str]:
    """Run Tela native `--canvas` + `--mask` + `--facefix` crop-and-paste on an existing video batch."""
    exe = find_executable()
    lib_path = find_h3_library(exe)
    rt_root = runtime_root_from_executable(exe)
    tokenizer_dir = rt_root / "assets" / "qwen2-tokenizer"
    if not (tokenizer_dir / "vocab.json").is_file():
        raise FileNotFoundError(f"缺少 tokenizer: {tokenizer_dir}")

    ckpt_path, te_path, vvae_path, avae_path, resolved_loras = resolve_from_comfy_objects(
        model, clip, video_vae_obj, audio_vae_obj,
    )

    f_in = int(images.shape[0])
    if f_in < 5:
        raise ValueError(f"视频人脸修复至少需要 5 帧，当前只有 {f_in} 帧。")

    # RefVSR crops RGB back to twice the source size (e.g. 1280×720).
    # Pad to H3's 32-pixel canvas, then unpad before appending untouched frames.
    out_w = (int(images.shape[2]) + 31) // 32 * 32
    out_h = (int(images.shape[1]) + 31) // 32 * 32
    # Auto-chunk long videos (> 450 frames) into <= 396-frame (17*23+5) windows so Spark FaceFix never exceeds VRAM/RAM
    max_chunk_f = 396  # 17 * 23 + 5 (~16.5s)
    if f_in > 450:
        chunk_imgs: list[torch.Tensor] = []
        chunk_reports: list[str] = []
        offset = 0
        idx = 1
        while offset < f_in:
            remain = f_in - offset
            take = remain if remain <= max_chunk_f else max_chunk_f
            # Keep tail chunk >= 5 frames by pulling back if needed
            if 0 < remain - max_chunk_f < 5:
                take = remain
            if take > 450:
                take = 396
            sub_imgs = images[offset:offset + take].contiguous()
            sub_mask = face_mask[offset:offset + take] if face_mask is not None and face_mask.shape[0] >= offset + take else face_mask
            res_imgs, _, _, _, _, rep = execute_facefix(
                sub_imgs,
                model=model, clip=clip, video_vae_obj=video_vae_obj, audio_vae_obj=audio_vae_obj,
                ref_face=ref_face, face_mask=sub_mask, audio=None, prompt=prompt,
                sampler=sampler, scheduler=scheduler, custom_sigmas=custom_sigmas,
                steps=steps, cfg_scale=cfg_scale, denoise=denoise,
                feather_px=feather_px, grow_px=grow_px,
                crop_megapixels=crop_megapixels, auto_expand=auto_expand,
                frame_rate=frame_rate, video_shift=video_shift, audio_shift=audio_shift,
                spark=spark, ref_cache=ref_cache, vram_budget=vram_budget,
                step_cache=step_cache, step_cache_thresh=step_cache_thresh,
                seed=seed + idx - 1, quant=quant,
            )
            chunk_imgs.append(res_imgs)
            chunk_reports.append(f"Chunk {idx} ({offset}..{offset + take}): {rep}")
            offset += take
            idx += 1
        all_out = torch.cat(chunk_imgs, dim=0).contiguous()
        out_audio = audio if audio is not None else join_audios([None], [int(all_out.shape[0])], fps=float(frame_rate))
        out_latent = {"samples": torch.zeros((1, 24, 1, out_h // 16, out_w // 16))}
        return all_out, out_audio, out_latent, float(frame_rate), int(all_out.shape[0]), "\n".join(chunk_reports)

    valid_f = ((f_in - 5) // 17) * 17 + 5
    src_frames = images[:valid_f].contiguous()
    h, w = int(src_frames.shape[1]), int(src_frames.shape[2])

    base_tmp = _choose_work_root()
    work_dir = Path(tempfile.mkdtemp(prefix="tela-pro-ff-", dir=base_tmp))

    try:
        # 1. Materialize canvas MP4 (at 24fps for Tela geometry)
        canvas_u8 = tensor_to_uint8_rgb(src_frames)
        padding = ((0, 0), (0, out_h - h), (0, out_w - w), (0, 0))
        if out_h != h or out_w != w:
            canvas_u8 = np.pad(canvas_u8, padding, mode="edge")
        canvas_mp4 = work_dir / "canvas.mp4"
        write_mp4_from_uint8(canvas_u8, 24.0, canvas_mp4, audio=None)

        # 2. Materialize mask MP4 (either explicit ComfyUI MASK/IMAGE or automatic YuNet face detector)
        if face_mask is not None:
            mask_u8 = mask_tensor_to_uint8_rgb(face_mask, target_frames=valid_f, height=h, width=w)
        else:
            try:
                from ..io_lib.face_detect import detect_face_mask_video
                mask_u8 = detect_face_mask_video(src_frames, expand_scale=float(auto_expand))
            except ValueError:
                # No clear face in this chunk: return chunk unmodified without failing the whole long video
                out_audio = audio if audio is not None else join_audios([None], [f_in], fps=float(frame_rate))
                out_latent = {"samples": torch.zeros((1, 24, 1, out_h // 16, out_w // 16))}
                return images.detach().cpu().float(), out_audio, out_latent, float(frame_rate), f_in, f"Tela Pro FaceFix | skipped {f_in}f (no face detected)"
        if out_h != h or out_w != w:
            mask_u8 = np.pad(mask_u8, padding, mode="constant")
        mask_mp4 = work_dir / "face_mask.mp4"
        write_mp4_from_uint8(mask_u8, 24.0, mask_mp4, audio=None)
        mask_spec = f"{mask_mp4}"
        if int(grow_px) > 0:
            mask_spec += f":grow={int(grow_px)}"
        if int(feather_px) > 0:
            mask_spec += f":feather={int(feather_px)}"

        # 3. Optional high-res face reference sheet
        sheet_paths: list[str] = []
        if ref_face is not None:
            ref_u8 = tensor_to_uint8_rgb(ref_face)
            p = work_dir / "ref_face.png"
            save_png(ref_u8[0], p)
            sheet_paths.append(str(p))

        knots_csv = _compute_scheduler_knots(scheduler, sampler, int(steps), float(video_shift), custom_sigmas=custom_sigmas)
        out_npz = work_dir / "output.npz"
        progress_file = work_dir / "progress.json"
        manifest_path = work_dir / "manifest.json"
        manifest = {
            "library": str(lib_path),
            "progress_file": str(progress_file),
            "clear_vram_between_segments": True,
            "engine": {
                "checkpoint": str(ckpt_path),
                "text_encoder": str(te_path),
                "video_vae": str(vvae_path),
                "audio_vae": str(avae_path),
                "tokenizer": str(tokenizer_dir),
                "vram_budget": vram_budget,
                "sampler": sampler,
                "steps": int(steps),
                "shift": f"{video_shift:g}/{audio_shift:g}",
                "spark": spark,
                "step_cache": step_cache,
                "step_cache_thresh": step_cache_thresh,
                "loras": resolved_loras,
                "quant": list(quant),
            },
            "segments": [{
                "index": 1,
                "task_type": "ref2v",
                "swap_enabled": False,
                "pins": "",
                "keyframe_until": 0.0,
                "prompt": prompt,
                "prompt_neg": "",
                "cfg_scale": float(cfg_scale),
                "width": out_w,
                "height": out_h,
                "frames": int(valid_f),
                "seed": int(seed),
                "sampler": sampler,
                "steps": int(steps),
                "knots": knots_csv or "",
                "canvas": str(canvas_mp4),
                "mask": mask_spec,
                "denoise": float(denoise),
                "facefix": True,
                "sheet_paths": sheet_paths,
                "sheet_megapixels": 0.92 if sheet_paths else 0.0,
                "guides": [],
                "audio_npy": "",
                "audio_rate": 32000,
                "audio_refs": [],
                "audio_mode": "none",
                "ref_cache": "" if ref_cache == "off" else ref_cache,
                "extra_options": [f"megapixels={float(crop_megapixels):.2f}"] if float(crop_megapixels) > 0 else [],
                "output_npz": str(out_npz),
            }],
        }
        notes = _run_worker(exe, manifest, manifest_path)

        with np.load(out_npz, allow_pickle=False) as npz:
            f_arr = npz["frames"]
            lat_arr = npz["latent"] if "latent" in npz else None
            sample_ms = float(npz["sample_ms"])
            decode_ms = float(npz["decode_ms"])
            peak_mb = int(npz["peak_bytes"]) // (1024 * 1024)

        out_frames = torch.from_numpy(f_arr[:, :h, :w]).float().div_(255.0).contiguous()
        # Preserve trailing frames if input frame count exceeded 17k+5
        if valid_f < f_in:
            out_frames = torch.cat([out_frames, images[valid_f:].detach().cpu().float()], dim=0).contiguous()
        out_audio = audio if audio is not None else join_audios([None], [int(out_frames.shape[0])], fps=float(frame_rate))
        out_latent = {"samples": torch.from_numpy(lat_arr).unsqueeze(0).contiguous()} if lat_arr is not None else {"samples": torch.zeros((1, 24, 1, out_h // 16, out_w // 16))}
        report = (
            f"Tela Pro FaceFix | full={w}x{h} frames={out_frames.shape[0]} denoise={denoise:.2f} "
            f"dit={sample_ms/1000:.1f}s dec={decode_ms/1000:.1f}s peak={peak_mb}MB"
        )
        return out_frames, out_audio, out_latent, float(frame_rate), int(out_frames.shape[0]), " | ".join([report, *notes])
    finally:
        if os.environ.get("TELA_PRO_KEEP_TMP") != "1":
            shutil.rmtree(work_dir, ignore_errors=True)


def _find_vae(*filenames: str) -> str:
    # Respect ComfyUI extra_model_paths and subdirectories before Tela's fallback.
    available = list_models("vae")
    for name in filenames:
        for selection in (name, *(item for item in available if Path(item).name == name)):
            try:
                path = resolve_model_path("vae", selection)
            except (ImportError, FileNotFoundError, KeyError):
                continue
            if path.is_file():
                return str(path)
    return ""


def _h3_image_models(model, clip, vae_obj, need_ref_enc: bool) -> dict:
    from ..io_lib.comfy_bridge import _extract_path_from_patcher

    ckpt_path = _extract_path_from_patcher(model, "MODEL (UNETLoader)")
    clip_patcher = getattr(clip, "patcher", None)
    if clip_patcher is None:
        raise ValueError("CLIP 对象缺少 patcher，请使用 ComfyUI CLIPLoader(type=minimax)")
    te_path = _extract_path_from_patcher(clip_patcher, "CLIP (CLIPLoader)")
    resolved_loras = list(get_model_loras(model))

    image_vae_val = "auto"
    vvae_path = ""
    if vae_obj is not None:
        vae_patcher = getattr(vae_obj, "patcher", None)
        if vae_patcher is None:
            raise ValueError("vae 对象缺少 patcher，请使用 ComfyUI VAELoader")
        vae_p = _extract_path_from_patcher(vae_patcher, "vae (VAELoader)")
        if "video_vae" in vae_p.name.lower() or "vit3d" in vae_p.name.lower():
            vvae_path = str(vae_p)
        else:
            image_vae_val = str(vae_p)

    if vae_obj is None:
        image_vae_val = _find_vae(
            "ostris_h3_image_vae_fp16.safetensors", "minimax_h3_image_vae_fp16.safetensors",
        ) or "auto"
    if (need_ref_enc or image_vae_val == "auto") and not vvae_path:
        vvae_path = _find_vae(
            "minimax_h3_video_vae_int8_convrot.safetensors", "minimax_h3_video_vae_fp16.safetensors",
        )
        if need_ref_enc and not vvae_path:
            raise FileNotFoundError(
                "接入参考图/画布编辑时，底层需要 models/vae/minimax_h3_video_vae_int8_convrot.safetensors（或 fp16）进行潜在空间编码（2D Image VAE 仅支持解码）。"
            )

    return {
        "checkpoint": str(ckpt_path), "text_encoder": str(te_path),
        "video_vae": vvae_path, "image_vae": image_vae_val, "loras": resolved_loras,
    }


def execute_image_render(
    *,
    model,
    clip,
    vae_obj=None,
    family: str = "h3",
    snapback: str = "on",
    facefix: bool = False,
    spectral: str = "off",
    step_cache: str = "off",
    step_cache_thresh: float = 0.25,
    ref_cache: str = "off",
    width: int = 1024,
    height: int = 1024,
    prompt: str = "",
    ref_images: tuple = (),
    canvas_image=None,
    mask_image=None,
    denoise: float = 1.0,
    grow_px: int = 8,
    feather_px: int = 12,
    sampler: str = "euler",
    steps: int = 0,
    cfg: float = 1.0,
    seed: int = 42,
    spark: str = "on",
    vram_budget: str = "auto",
    quant: tuple[str, ...] = (),
) -> tuple[torch.Tensor, str]:
    """Render a single frame using H3 or the independent Ideogram image stack."""

    exe = find_executable()
    lib_path = find_h3_library(exe)
    rt_root = runtime_root_from_executable(exe)
    tokenizer_dir = rt_root / "assets" / "qwen2-tokenizer"
    if not (tokenizer_dir / "vocab.json").is_file():
        raise FileNotFoundError(f"缺少 tokenizer: {tokenizer_dir}")

    if family == "ideogram4":
        models = {
            "family": family, "checkpoint": str(model), "text_encoder": str(clip),
            "vae": str(vae_obj), "snapback": snapback,
        }
    else:
        models = _h3_image_models(model, clip, vae_obj, bool(ref_images) or canvas_image is not None)
        models.update(
            shift="3/3", spark=spark, spectral=spectral,
            step_cache=step_cache, step_cache_thresh=step_cache_thresh,
        )

    base_tmp = _choose_work_root()
    work_dir = Path(tempfile.mkdtemp(prefix="tela-pro-img-", dir=base_tmp))

    try:
        sheet_paths: list[str] = []
        for idx, t in enumerate(ref_images):
            if t is None:
                continue
            arr = tensor_to_uint8_rgb(t)
            for k in range(arr.shape[0]):
                if len(sheet_paths) >= 9:
                    break
                p = work_dir / f"ref_{len(sheet_paths) + 1:02d}.png"
                save_png(arr[k], p)
                sheet_paths.append(str(p))

        canvas_path = ""
        if canvas_image is not None:
            c_arr = tensor_to_uint8_rgb(canvas_image)
            cp = work_dir / "canvas.png"
            save_png(c_arr[0], cp)
            canvas_path = str(cp)

        mask_spec = ""
        if mask_image is not None:
            if not canvas_path:
                raise ValueError("接入 mask 遮罩时必须同时接入 canvas_image。")
            m_arr = mask_tensor_to_uint8_rgb(mask_image, target_frames=1, height=int(canvas_image.shape[1]), width=int(canvas_image.shape[2]))
            mp = work_dir / "mask.png"
            save_png(m_arr[0], mp)
            mask_spec = str(mp)
            if int(grow_px) > 0:
                mask_spec += f":grow={int(grow_px)}"
            if int(feather_px) > 0:
                mask_spec += f":feather={int(feather_px)}"

        # Ideogram accepts 16-pixel multiples or (0, 0) for automatic reference size.
        out_w, out_h = (width, height) if family == "ideogram4" else (snap_canvas(width), snap_canvas(height))
        out_npz = work_dir / "output.npz"
        progress_file = work_dir / "progress.json"
        manifest_path = work_dir / "manifest.json"
        manifest = {
            "library": str(lib_path),
            "progress_file": str(progress_file),
            "clear_vram_between_segments": True,
            "engine": {
                **models,
                "tokenizer": str(tokenizer_dir),
                "vram_budget": vram_budget,
                "sampler": sampler,
                "steps": int(steps),
                "quant": list(quant),
            },
            "segments": [{
                "index": 1,
                "task_type": "ref2v" if sheet_paths else "t2v",
                "swap_enabled": False,
                "pins": "",
                "keyframe_until": 0.0,
                "prompt": prompt,
                "prompt_neg": "",
                "cfg_scale": float(cfg),
                "width": out_w,
                "height": out_h,
                "frames": 1,
                "seed": int(seed),
                "sampler": sampler,
                "steps": int(steps),
                "knots": "",
                "canvas": canvas_path,
                "mask": mask_spec,
                "denoise": float(denoise) if canvas_path else 1.0,
                "facefix": facefix,
                "sheet_paths": sheet_paths,
                "sheet_megapixels": 0.0,
                "guides": [],
                "audio_npy": "",
                "audio_rate": 32000,
                "audio_refs": [],
                "audio_mode": "none",
                "ref_cache": "" if ref_cache == "off" else ref_cache,
                "output_npz": str(out_npz),
            }],
        }
        notes = _run_worker(exe, manifest, manifest_path)

        with np.load(out_npz, allow_pickle=False) as npz:
            f_arr = npz["frames"]
            sample_ms = float(npz["sample_ms"])
            decode_ms = float(npz["decode_ms"])
            peak_mb = int(npz["peak_bytes"]) // (1024 * 1024)

        out_img = torch.from_numpy(f_arr).float().div_(255.0).contiguous()
        report = f"Tela Pro Image | {out_img.shape[2]}x{out_img.shape[1]} dit={sample_ms/1000:.2f}s dec={decode_ms/1000:.2f}s peak={peak_mb}MB"
        return out_img, " | ".join([report, *notes])
    finally:
        if os.environ.get("TELA_PRO_KEEP_TMP") != "1":
            shutil.rmtree(work_dir, ignore_errors=True)
