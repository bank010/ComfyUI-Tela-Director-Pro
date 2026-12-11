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
import time

import numpy as np
import torch

from .plan import ShotSpec, TimelineLayout, snap_canvas
from ..io_lib.comfy_bridge import resolve_from_comfy_objects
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
from ..io_lib.paths import resolve_model_path
from ..runtime.installer import find_executable, find_h3_library, plugin_root, runtime_root_from_executable, subprocess_env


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
    step = int(data.get("step") or 0)
    steps = max(1, int(data.get("steps") or 1))
    seg = int(data.get("segment") or 1)
    segs = max(1, int(data.get("segments") or 1))
    total = steps * segs
    cur = min(total, (seg - 1) * steps + step + 1)
    if cur == last_state.get("cur"):
        return
    last_state["cur"] = cur
    try:
        from comfy.utils import ProgressBar
        pbar = last_state.get("pbar")
        if pbar is None or last_state.get("total") != total:
            pbar = ProgressBar(total)
            last_state["pbar"] = pbar
            last_state["total"] = total
        pbar.update_absolute(cur, total)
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
                if len(sheet_paths) >= 9:
                    break
                p = seg_dir / f"pic_{len(sheet_paths) + 1:02d}.png"
                save_png(arr[k], p)
                sheet_paths.append(str(p))
        for fn in shot.image_files:
            if len(sheet_paths) >= 9:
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
            if va is not None:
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
            if va is not None:
                pcm, sr = audio_dict_to_pcm_f32(va)
                gap = seg_dir / f"video_{idx}_audio.npy"
                np.save(gap, pcm, allow_pickle=False)
                g_entry["audio_npy"] = str(gap)
                g_entry["audio_rate"] = sr
            guides_payload.append(g_entry)

        for a_obj in (*shot.audio_inputs, *extra_ref_audios):
            if a_obj is None or len(audio_items) >= 3:
                continue
            pcm, sr = audio_dict_to_pcm_f32(a_obj)
            ap = seg_dir / f"audio_{len(audio_items) + 1}.npy"
            np.save(ap, pcm, allow_pickle=False)
            audio_items.append({"path": str(ap), "rate": sr})

        for afn in shot.audio_files:
            if len(audio_items) >= 3:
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
            if va is not None:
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
    eff_audio_mode = shot.audio_mode or audio_mode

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

    # Format pins strictly to match sheet_paths count if user gave a single index like "0"
    pins_str = (shot.pins or "").strip() if shot.swap_enabled else ""
    if pins_str and len(sheet_paths) > 1 and "," not in pins_str and " " not in pins_str:
        pins_str = ",".join(["none"] * (len(sheet_paths) - 1) + [pins_str])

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
                return cand
        except Exception:
            continue
    return Path(tempfile.gettempdir())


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
    shared_images: tuple = (),
    shared_videos: tuple = (),
    shared_audios: tuple = (),
) -> tuple[torch.Tensor, dict, dict, float, int, str]:
    exe = find_executable()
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
    shim_dir = ensure_ffmpeg_shim_dir(work_dir / "_bin")
    env = subprocess_env(exe, extra_bin_dirs=(shim_dir,) if shim_dir else ())

    try:
        knots_csv = _compute_scheduler_knots(scheduler, sampler, int(steps), float(video_shift), custom_sigmas=custom_sigmas)
        sequential_continuity = continuity in ("last_frame", "tail_guide") and len(shots) > 1
        images_out: list[torch.Tensor] = []
        audios_out: list[dict | None] = []
        latents_out: list[torch.Tensor] = []
        frame_counts: list[int] = []
        report_lines = [
            "ComfyUI-Tela-Director-Pro",
            f"canvas={layout.width}x{layout.height} fps={layout.frame_rate:g} continuity={continuity}",
            f"runtime={exe}",
        ]

        previous_frames: torch.Tensor | None = None
        cursor = 0

        def run_worker_batch(seg_payloads: list[dict], batch_tag: str) -> list[dict]:
            progress_file = work_dir / f"progress_{batch_tag}.json"
            manifest_path = work_dir / f"manifest_{batch_tag}.json"
            manifest = {
                "library": str(lib_path),
                "progress_file": str(progress_file),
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
                    "step_cache": step_cache,
                    "step_cache_thresh": float(step_cache_thresh),
                    "loras": resolved_loras,
                    "quant": list(quant),
                },
                "segments": seg_payloads,
            }
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

            worker_py = plugin_root() / "core" / "worker.py"
            _release_comfy_vram()
            proc = subprocess.Popen(
                [sys.executable, str(worker_py), str(manifest_path)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=env, cwd=str(work_dir),
            )
            last_state = {}
            try:
                while proc.poll() is None:
                    _check_interrupted()
                    _update_progress(progress_file, last_state)
                    time.sleep(0.3)
            except Exception:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise

            stdout, stderr = proc.communicate()
            if proc.returncode != 0:
                err_txt = (stderr or b"").decode("utf-8", errors="replace").strip()
                out_txt = (stdout or b"").decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"Tela Worker 失败 (exit {proc.returncode}):\n{err_txt[-2000:]}\n{out_txt[-500:]}")

            results = []
            for seg in seg_payloads:
                with np.load(seg["output_npz"], allow_pickle=False) as npz:
                    f_arr = npz["frames"]
                    a_arr = npz["audio"]
                    a_rate = int(npz["audio_rate"])
                    lat_arr = npz["latent"] if "latent" in npz else None
                    sample_ms = float(npz["sample_ms"])
                    decode_ms = float(npz["decode_ms"])
                    peak_mb = int(npz["peak_bytes"]) // (1024 * 1024)
                results.append({
                    "frames": torch.from_numpy(f_arr).float().div_(255.0).contiguous(),
                    "audio": (
                        {"waveform": torch.from_numpy(a_arr).transpose(0, 1).unsqueeze(0).contiguous(), "sample_rate": a_rate}
                        if a_arr.shape[0] > 0 else None
                    ),
                    "latent": torch.from_numpy(lat_arr).unsqueeze(0).contiguous() if lat_arr is not None else None,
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
                    s, layout, work_dir,
                    extra_ref_images=shared_images,
                    extra_ref_videos=shared_videos,
                    extra_ref_audios=shared_audios,
                    audio_mode=audio_mode,
                    seed=seed, sampler=sampler, steps=steps, cfg_scale=cfg_scale, ref_cache=ref_cache, knots=knots_csv,
                )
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
            for shot in shots:
                ext_imgs = tuple(shared_images)
                ext_vids = tuple(shared_videos)
                ext_first = None
                if shot.continuity and previous_frames is not None:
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
                            ext_imgs = (*ext_imgs, previous_frames[-1:].contiguous())
                        elif continuity == "tail_guide" and not shot.video_inputs and not shot.video_files and not ext_vids:
                            tail_n = min(continuity_frames, previous_frames.shape[0])
                            ext_vids = (previous_frames[-tail_n:].contiguous(),)
                payload = _materialize_shot_media(
                    shot, layout, work_dir,
                    extra_first_frame=ext_first,
                    extra_ref_images=ext_imgs,
                    extra_ref_videos=ext_vids,
                    extra_ref_audios=shared_audios,
                    audio_mode=audio_mode,
                    seed=seed, sampler=sampler, steps=steps, cfg_scale=cfg_scale, ref_cache=ref_cache, knots=knots_csv,
                )
                res = run_worker_batch([payload], f"seg_{shot.index:03d}")[0]
                actual_f = int(res["frames"].shape[0])
                previous_frames = res["frames"]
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

        all_images = torch.cat(images_out, dim=0).contiguous()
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
            out_latent = {"samples": torch.zeros((1, 24, 1, layout.height // 16, layout.width // 16))}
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
    ref_cache: str = "auto",
    vram_budget: str = "auto",
    seed: int = 42,
    quant: tuple[str, ...] = (),
) -> tuple[torch.Tensor, dict, dict, float, int, str]:
    """Run Tela native `--canvas` + `--mask` + `--facefix` crop-and-paste on an existing video batch."""
    from ..io_lib.face_detect import detect_face_mask_video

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

    out_w = snap_canvas(int(images.shape[2]))
    out_h = snap_canvas(int(images.shape[1]))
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
    shim_dir = ensure_ffmpeg_shim_dir(work_dir / "_bin")
    env = subprocess_env(exe, extra_bin_dirs=(shim_dir,) if shim_dir else ())

    try:
        # 1. Materialize canvas MP4 (at 24fps for Tela geometry)
        canvas_u8 = tensor_to_uint8_rgb(src_frames)
        canvas_mp4 = work_dir / "canvas.mp4"
        write_mp4_from_uint8(canvas_u8, 24.0, canvas_mp4, audio=None)

        # 2. Materialize mask MP4 (either explicit ComfyUI MASK/IMAGE or automatic YuNet face detector)
        if face_mask is not None:
            mask_u8 = mask_tensor_to_uint8_rgb(face_mask, target_frames=valid_f, height=h, width=w)
        else:
            try:
                mask_u8 = detect_face_mask_video(src_frames, expand_scale=float(auto_expand))
            except ValueError:
                # No clear face in this chunk: return chunk unmodified without failing the whole long video
                out_audio = audio if audio is not None else join_audios([None], [f_in], fps=float(frame_rate))
                out_latent = {"samples": torch.zeros((1, 24, 1, out_h // 16, out_w // 16))}
                return images.detach().cpu().float(), out_audio, out_latent, float(frame_rate), f_in, f"Tela Pro FaceFix | skipped {f_in}f (no face detected)"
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
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

        worker_py = plugin_root() / "core" / "worker.py"
        _release_comfy_vram()
        proc = subprocess.Popen(
            [sys.executable, str(worker_py), str(manifest_path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=env, cwd=str(work_dir),
        )
        last_state = {}
        try:
            while proc.poll() is None:
                _check_interrupted()
                _update_progress(progress_file, last_state)
                time.sleep(0.3)
        except Exception:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise

        stdout, stderr = proc.communicate()
        if proc.returncode != 0:
            err_txt = (stderr or b"").decode("utf-8", errors="replace").strip()
            out_txt = (stdout or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Tela FaceFix 失败 (exit {proc.returncode}):\n{err_txt[-2000:]}\n{out_txt[-500:]}")

        with np.load(out_npz, allow_pickle=False) as npz:
            f_arr = npz["frames"]
            lat_arr = npz["latent"] if "latent" in npz else None
            sample_ms = float(npz["sample_ms"])
            decode_ms = float(npz["decode_ms"])
            peak_mb = int(npz["peak_bytes"]) // (1024 * 1024)

        out_frames = torch.from_numpy(f_arr).float().div_(255.0).contiguous()
        # Preserve trailing frames if input frame count exceeded 17k+5
        if valid_f < f_in:
            out_frames = torch.cat([out_frames, images[valid_f:].detach().cpu().float()], dim=0).contiguous()
        out_audio = audio if audio is not None else join_audios([None], [int(out_frames.shape[0])], fps=float(frame_rate))
        out_latent = {"samples": torch.from_numpy(lat_arr).unsqueeze(0).contiguous()} if lat_arr is not None else {"samples": torch.zeros((1, 24, 1, out_h // 16, out_w // 16))}
        report = (
            f"Tela Pro FaceFix | full={out_w}x{out_h} frames={out_frames.shape[0]} denoise={denoise:.2f} "
            f"dit={sample_ms/1000:.1f}s dec={decode_ms/1000:.1f}s peak={peak_mb}MB"
        )
        return out_frames, out_audio, out_latent, float(frame_rate), int(out_frames.shape[0]), report
    finally:
        if os.environ.get("TELA_PRO_KEEP_TMP") != "1":
            shutil.rmtree(work_dir, ignore_errors=True)


def _auto_find_video_vae() -> str:
    for name in ("minimax_h3_video_vae_int8_convrot.safetensors", "minimax_h3_video_vae_fp16.safetensors"):
        try:
            p = resolve_model_path("vae", name)
            if p.is_file():
                return str(p)
        except Exception:
            continue
    return ""


def execute_image_render(
    *,
    model,
    clip,
    vae_obj=None,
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
    """Single-frame image generation / editing via MiniMax-H3-Image (auto PDD 6-step) or Ref2VA stills."""
    from ..io_lib.comfy_bridge import _extract_path_from_patcher

    exe = find_executable()
    lib_path = find_h3_library(exe)
    rt_root = runtime_root_from_executable(exe)
    tokenizer_dir = rt_root / "assets" / "qwen2-tokenizer"
    if not (tokenizer_dir / "vocab.json").is_file():
        raise FileNotFoundError(f"缺少 tokenizer: {tokenizer_dir}")

    ckpt_path = _extract_path_from_patcher(model, "MODEL (UNETLoader)")
    clip_patcher = getattr(clip, "patcher", None)
    if clip_patcher is None:
        raise ValueError("CLIP 对象缺少 patcher，请使用 ComfyUI CLIPLoader(type=minimax)")
    te_path = _extract_path_from_patcher(clip_patcher, "CLIP (CLIPLoader)")
    resolved_loras = list(getattr(model, "_tela_pro_loras", ()) or ())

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

    need_ref_enc = any(x is not None for x in ref_images) or canvas_image is not None
    if need_ref_enc and not vvae_path:
        vvae_path = _auto_find_video_vae()
        if not vvae_path:
            raise FileNotFoundError(
                "接入参考图/画布编辑时，底层需要 models/vae/minimax_h3_video_vae_int8_convrot.safetensors（或 fp16）进行潜在空间编码（2D Image VAE 仅支持解码）。"
            )

    avae_path = ""

    base_tmp = _choose_work_root()
    work_dir = Path(tempfile.mkdtemp(prefix="tela-pro-img-", dir=base_tmp))
    shim_dir = ensure_ffmpeg_shim_dir(work_dir / "_bin")
    env = subprocess_env(exe, extra_bin_dirs=(shim_dir,) if shim_dir else ())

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

        out_w = snap_canvas(int(width))
        out_h = snap_canvas(int(height))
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
                "image_vae": image_vae_val,
                "audio_vae": avae_path,
                "tokenizer": str(tokenizer_dir),
                "vram_budget": vram_budget,
                "sampler": sampler,
                "steps": int(steps),
                "shift": "3/3",
                "spark": spark,
                "loras": resolved_loras,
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
                "facefix": False,
                "sheet_paths": sheet_paths,
                "sheet_megapixels": 0.0,
                "guides": [],
                "audio_npy": "",
                "audio_rate": 32000,
                "audio_refs": [],
                "audio_mode": "none",
                "ref_cache": "",
                "output_npz": str(out_npz),
            }],
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

        worker_py = plugin_root() / "core" / "worker.py"
        _release_comfy_vram()
        proc = subprocess.Popen(
            [sys.executable, str(worker_py), str(manifest_path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=env, cwd=str(work_dir),
        )
        last_state = {}
        try:
            while proc.poll() is None:
                _check_interrupted()
                _update_progress(progress_file, last_state)
                time.sleep(0.25)
        except Exception:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise

        stdout, stderr = proc.communicate()
        if proc.returncode != 0:
            err_txt = (stderr or b"").decode("utf-8", errors="replace").strip()
            out_txt = (stdout or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Tela Pro Image 失败 (exit {proc.returncode}):\n{err_txt[-2000:]}\n{out_txt[-500:]}")

        with np.load(out_npz, allow_pickle=False) as npz:
            f_arr = npz["frames"]
            sample_ms = float(npz["sample_ms"])
            decode_ms = float(npz["decode_ms"])
            peak_mb = int(npz["peak_bytes"]) // (1024 * 1024)

        out_img = torch.from_numpy(f_arr).float().div_(255.0).contiguous()
        report = f"Tela Pro Image | {out_w}x{out_h} dit={sample_ms/1000:.2f}s dec={decode_ms/1000:.2f}s peak={peak_mb}MB"
        return out_img, report
    finally:
        if os.environ.get("TELA_PRO_KEEP_TMP") != "1":
            shutil.rmtree(work_dir, ignore_errors=True)
