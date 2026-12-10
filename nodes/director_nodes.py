"""Simple, focused nodes: Director (t2v/i2v/ref2v + pins swap), TextToVideo, ImageToVideo, ReferenceToVideo, ShotGroup."""

from __future__ import annotations

from dataclasses import replace

from ..core.plan import (
    DEFAULT_FRAMES,
    MAX_FRAMES,
    MIN_FRAMES,
    ShotSpec,
    TimelineLayout,
    frames_for_seconds,
    parse_timeline_data,
    snap_canvas,
    validate_frames,
)
from ..core.runner import execute_shots

SAMPLER_CHOICES = ["euler", "lcm", "pika_6", "lightx2v_8", "res_multistep", "piflow"]
SCHEDULER_CHOICES = ["default", "simple", "normal", "karras", "exponential", "sgm_uniform", "beta", "linear_quadratic", "kl_optimal"]
AUDIO_CHOICES = ["generate", "forced", "none"]
ATTENTION_CHOICES = ["spark", "default", "dense"]
ACCEL_CHOICES = ["none", "tea_cache", "ref_cache_auto", "tea+ref_cache", "taylor", "reuse"]
DIRECTOR_TASK_CHOICES = [
    "ref2v — 参考生视频 (Reference to Video)",
    "i2v — 图生视频 / 首尾帧 (Image to Video)",
    "t2v — 文生视频 (Text to Video)",
]
CONTINUITY_CHOICES = ["关闭", "上一段末帧", "上一段尾部引导"]
CONTINUITY_MAP = {"关闭": "off", "上一段末帧": "last_frame", "上一段尾部引导": "tail_guide"}


def _resolve_accel(attention: str, accel_mode: str, rt: dict) -> tuple[str, str, float, str]:
    spark_val = rt.get("spark") or ("on" if attention == "spark" else ("off" if attention == "dense" else "default"))
    step_cache = rt.get("step_cache") or "off"
    thresh = float(rt.get("step_cache_thresh", 0.25))
    ref_cache = rt.get("ref_cache") or "off"
    if not rt:
        if accel_mode == "tea_cache":
            step_cache, thresh = "tea", 0.30
        elif accel_mode == "ref_cache_auto":
            ref_cache = "auto"
        elif accel_mode == "tea+ref_cache":
            step_cache, thresh, ref_cache = "tea", 0.30, "auto"
        elif accel_mode == "taylor":
            step_cache, thresh = "taylor", 0.22
        elif accel_mode == "reuse":
            step_cache, thresh = "reuse", 0.22
    return spark_val, step_cache, thresh, ref_cache


class TelaProTextToVideo:
    """文生视频 (T2V)：纯提示词生成有声视频，接入 ComfyUI 官方 MODEL/CLIP/VAE。"""

    CATEGORY = "TelaDirectorPro"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "AUDIO", "LATENT", "FLOAT", "INT", "STRING")
    RETURN_NAMES = ("images", "audio", "latent", "fps", "frame_count", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "UNETLoader (FL2VA / T2VA)"}),
                "clip": ("CLIP", {"tooltip": "CLIPLoader (type=minimax)"}),
                "video_vae": ("VAE", {"tooltip": "VAELoader (video_vae)"}),
                "audio_vae": ("VAE", {"tooltip": "VAELoader (audio_vae_fp32)"}),
                "width": ("INT", {"default": 480, "min": 64, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 864, "min": 64, "max": 4096, "step": 32}),
                "seconds": ("FLOAT", {"default": 3.0, "min": 0.2, "max": 600.0, "step": 0.1}),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5}),
                "sampler": (SAMPLER_CHOICES, {"default": "euler"}),
                "scheduler": (SCHEDULER_CHOICES, {"default": "default"}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "seed": ("INT", {"default": 7, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
            },
            "optional": {
                "video_shift": ("FLOAT", {"default": 6.0, "min": 1.0, "max": 24.0, "step": 0.1}),
                "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 24.0, "step": 0.1}),
                "attention": (ATTENTION_CHOICES, {"default": "spark"}),
                "accel_mode": (ACCEL_CHOICES, {"default": "none", "tooltip": "Tela 加速方案：tea_cache / ref_cache_auto / tea+ref_cache / taylor / reuse"}),
                "audio_mode": (AUDIO_CHOICES, {"default": "generate"}),
                "sigmas": ("SIGMAS",),
                "runtime_cfg": ("TELA_PRO_RUNTIME_CFG",),
            },
        }

    def run(
        self,
        model, clip, video_vae, audio_vae,
        width, height, seconds, frame_rate, sampler, scheduler, steps, cfg, seed, prompt,
        video_shift=6.0, audio_shift=3.0, attention="spark", accel_mode="none",
        audio_mode="generate", sigmas=None, runtime_cfg=None,
    ):
        rt = runtime_cfg or {}
        spark_val, step_cache, thresh, ref_cache = _resolve_accel(attention, accel_mode, rt)
        fps = max(1.0, float(frame_rate or 24.0))
        shot = ShotSpec(
            index=1, prompt=prompt, negative_prompt="",
            frames=frames_for_seconds(seconds, fps), continuity=False, task_type="t2v",
        )
        layout = TimelineLayout(
            width=snap_canvas(width), height=snap_canvas(height),
            ref_max_size=max(snap_canvas(width), snap_canvas(height)), frame_rate=fps,
            continuity_enabled=False, continuity_overlap=22, continuity_mode="last_frame",
        )
        return execute_shots(
            [shot], layout,
            model=model, clip=clip, video_vae_obj=video_vae, audio_vae_obj=audio_vae,
            sampler=sampler, scheduler=scheduler, custom_sigmas=sigmas, steps=int(steps), cfg_scale=float(cfg),
            video_shift=float(video_shift),
            audio_shift=float(audio_shift),
            spark=spark_val,
            step_cache=step_cache,
            step_cache_thresh=thresh,
            vram_budget=rt.get("vram_budget", "auto"),
            seed=int(seed), audio_mode=audio_mode, ref_cache=ref_cache,
            quant=tuple(rt.get("quant") or ()),
        )


class TelaProImageToVideo:
    """图生视频 / 首尾帧 (I2V)：支持首帧、尾帧或首尾帧，接入 ComfyUI 官方 MODEL/CLIP/VAE。"""

    CATEGORY = "TelaDirectorPro"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "AUDIO", "LATENT", "FLOAT", "INT", "STRING")
    RETURN_NAMES = ("images", "audio", "latent", "fps", "frame_count", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "UNETLoader (FL2VA)"}),
                "clip": ("CLIP", {"tooltip": "CLIPLoader (type=minimax)"}),
                "video_vae": ("VAE", {"tooltip": "VAELoader (video_vae)"}),
                "audio_vae": ("VAE", {"tooltip": "VAELoader (audio_vae_fp32)"}),
                "width": ("INT", {"default": 480, "min": 64, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 864, "min": 64, "max": 4096, "step": 32}),
                "seconds": ("FLOAT", {"default": 3.0, "min": 0.2, "max": 600.0, "step": 0.1}),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5}),
                "sampler": (SAMPLER_CHOICES, {"default": "euler"}),
                "scheduler": (SCHEDULER_CHOICES, {"default": "default"}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "seed": ("INT", {"default": 7, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
            },
            "optional": {
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
                "video_shift": ("FLOAT", {"default": 6.0, "min": 1.0, "max": 24.0, "step": 0.1}),
                "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 24.0, "step": 0.1}),
                "attention": (ATTENTION_CHOICES, {"default": "spark"}),
                "accel_mode": (ACCEL_CHOICES, {"default": "none", "tooltip": "Tela 加速方案：tea_cache / ref_cache_auto / tea+ref_cache / taylor / reuse"}),
                "audio_mode": (AUDIO_CHOICES, {"default": "generate"}),
                "sigmas": ("SIGMAS",),
                "runtime_cfg": ("TELA_PRO_RUNTIME_CFG",),
            },
        }

    def run(
        self,
        model, clip, video_vae, audio_vae,
        width, height, seconds, frame_rate, sampler, scheduler, steps, cfg, seed, prompt,
        first_frame=None, last_frame=None,
        video_shift=6.0, audio_shift=3.0, attention="spark", accel_mode="none",
        audio_mode="generate", sigmas=None, runtime_cfg=None,
    ):
        rt = runtime_cfg or {}
        spark_val, step_cache, thresh, ref_cache = _resolve_accel(attention, accel_mode, rt)
        fps = max(1.0, float(frame_rate or 24.0))
        shot = ShotSpec(
            index=1, prompt=prompt, negative_prompt="",
            frames=frames_for_seconds(seconds, fps), continuity=False, task_type="i2v",
            first_frame_tensor=first_frame, last_frame_tensor=last_frame,
        )
        layout = TimelineLayout(
            width=snap_canvas(width), height=snap_canvas(height),
            ref_max_size=max(snap_canvas(width), snap_canvas(height)), frame_rate=fps,
            continuity_enabled=False, continuity_overlap=22, continuity_mode="last_frame",
        )
        return execute_shots(
            [shot], layout,
            model=model, clip=clip, video_vae_obj=video_vae, audio_vae_obj=audio_vae,
            sampler=sampler, scheduler=scheduler, custom_sigmas=sigmas, steps=int(steps), cfg_scale=float(cfg),
            video_shift=float(video_shift),
            audio_shift=float(audio_shift),
            spark=spark_val,
            step_cache=step_cache,
            step_cache_thresh=thresh,
            vram_budget=rt.get("vram_budget", "auto"),
            seed=int(seed), audio_mode=audio_mode, ref_cache=ref_cache,
            quant=tuple(rt.get("quant") or ()),
        )


class TelaProReferenceToVideo:
    """参考生视频 (Ref2V)：支持图片、视频、音频 + 可选人物替换 Pins 开关。"""

    CATEGORY = "TelaDirectorPro"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "AUDIO", "LATENT", "FLOAT", "INT", "STRING")
    RETURN_NAMES = ("images", "audio", "latent", "fps", "frame_count", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "UNETLoader (Ref2VA)"}),
                "clip": ("CLIP", {"tooltip": "CLIPLoader (type=minimax)"}),
                "video_vae": ("VAE", {"tooltip": "VAELoader (video_vae)"}),
                "audio_vae": ("VAE", {"tooltip": "VAELoader (audio_vae_fp32)"}),
                "width": ("INT", {"default": 480, "min": 64, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 864, "min": 64, "max": 4096, "step": 32}),
                "seconds": ("FLOAT", {"default": 3.0, "min": 0.2, "max": 600.0, "step": 0.1}),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5}),
                "sampler": (SAMPLER_CHOICES, {"default": "euler"}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "seed": ("INT", {"default": 7, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
            },
            "optional": {
                "picture_1": ("IMAGE",),
                "picture_2": ("IMAGE",),
                "picture_3": ("IMAGE",),
                "video_1": ("VIDEO",),
                "video_1_frames": ("IMAGE",),
                "audio_1": ("AUDIO",),
                "audio_2": ("AUDIO",),
                "video_shift": ("FLOAT", {"default": 12.0, "min": 1.0, "max": 24.0, "step": 0.1}),
                "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 24.0, "step": 0.1}),
                "attention": (ATTENTION_CHOICES, {"default": "spark"}),
                "accel_mode": (ACCEL_CHOICES, {"default": "ref_cache_auto", "tooltip": "Tela 加速方案：ref_cache_auto / tea_cache / tea+ref_cache / taylor / reuse"}),
                "audio_mode": (AUDIO_CHOICES, {"default": "generate"}),
                "pins_cfg": ("TELA_PRO_PINS", {"tooltip": "可选接 Tela Pro Swap Pins 节点（启用/禁用人物替换）"}),
                "sigmas": ("SIGMAS",),
                "runtime_cfg": ("TELA_PRO_RUNTIME_CFG",),
            },
        }

    def run(
        self,
        model, clip, video_vae, audio_vae,
        width, height, seconds, frame_rate, sampler, scheduler, steps, cfg, seed, prompt,
        picture_1=None, picture_2=None, picture_3=None,
        video_1=None, video_1_frames=None,
        audio_1=None, audio_2=None,
        video_shift=12.0, audio_shift=3.0, attention="spark", accel_mode="ref_cache_auto",
        audio_mode="generate", pins_cfg=None, sigmas=None, runtime_cfg=None,
    ):
        rt = runtime_cfg or {}
        pc = pins_cfg or {}
        spark_val, step_cache, thresh, ref_cache = _resolve_accel(attention, accel_mode, rt)
        fps = max(1.0, float(frame_rate or 24.0))
        imgs = tuple(x for x in (picture_1, picture_2, picture_3) if x is not None)
        vid = video_1 if video_1 is not None else video_1_frames
        vids = (vid,) if vid is not None else ()
        auds = tuple(x for x in (audio_1, audio_2) if x is not None)

        shot = ShotSpec(
            index=1, prompt=prompt, negative_prompt="",
            frames=frames_for_seconds(seconds, fps), continuity=False, task_type="ref2v",
            swap_enabled=bool(pc.get("enabled", False)),
            pins=str(pc.get("pins") or ""),
            keyframe_until=float(pc.get("keyframe_until", 0.9)),
            image_tensors=imgs, video_inputs=vids, audio_inputs=auds,
        )
        layout = TimelineLayout(
            width=snap_canvas(width), height=snap_canvas(height),
            ref_max_size=max(snap_canvas(width), snap_canvas(height)), frame_rate=fps,
            continuity_enabled=False, continuity_overlap=22, continuity_mode="last_frame",
        )
        return execute_shots(
            [shot], layout,
            model=model, clip=clip, video_vae_obj=video_vae, audio_vae_obj=audio_vae,
            sampler=sampler, scheduler=scheduler, custom_sigmas=sigmas, steps=int(steps), cfg_scale=float(cfg),
            video_shift=float(video_shift),
            audio_shift=float(audio_shift),
            spark=spark_val,
            step_cache=step_cache,
            step_cache_thresh=thresh,
            vram_budget=rt.get("vram_budget", "auto"),
            seed=int(seed), audio_mode=audio_mode, ref_cache=ref_cache,
            quant=tuple(rt.get("quant") or ()),
        )


class TelaProShotGroup:
    """多段接线积木：定义单个片段（ref2v / i2v / t2v）并串联进 shot_groups。"""

    CATEGORY = "TelaDirectorPro"
    FUNCTION = "pack"
    RETURN_TYPES = ("TELA_PRO_SHOT_GROUP",)
    RETURN_NAMES = ("shot_groups",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seconds": ("FLOAT", {"default": 3.0, "min": 0.2, "max": 600.0, "step": 0.1}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
            },
            "optional": {
                "prev_groups": ("TELA_PRO_SHOT_GROUP",),
                "picture_1": ("IMAGE",),
                "picture_2": ("IMAGE",),
                "video_1": ("VIDEO",),
                "audio_1": ("AUDIO",),
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
                "audio_mode": (AUDIO_CHOICES, {"default": "generate"}),
                "pins_cfg": ("TELA_PRO_PINS",),
                "continuity": ("BOOLEAN", {"default": True}),
            },
        }

    def pack(
        self,
        seconds, prompt,
        prev_groups=None, picture_1=None, picture_2=None,
        video_1=None, audio_1=None, first_frame=None, last_frame=None,
        audio_mode="generate", pins_cfg=None, continuity=True,
    ):
        groups = list(prev_groups or ())
        pc = pins_cfg or {}
        imgs = tuple(x for x in (picture_1, picture_2) if x is not None)
        vids = (video_1,) if video_1 is not None else ()
        auds = (audio_1,) if audio_1 is not None else ()
        if first_frame is not None or last_frame is not None:
            task = "i2v"
        elif imgs or vids or auds:
            task = "ref2v"
        else:
            task = "t2v"

        shot = ShotSpec(
            index=len(groups) + 1,
            prompt=prompt,
            negative_prompt="",
            frames=frames_for_seconds(seconds, 24.0),
            continuity=bool(continuity),
            task_type=task,
            swap_enabled=bool(pc.get("enabled", False)),
            pins=str(pc.get("pins") or ""),
            keyframe_until=float(pc.get("keyframe_until", 0.9)),
            audio_mode=audio_mode,
            image_tensors=imgs,
            video_inputs=vids,
            audio_inputs=auds,
            first_frame_tensor=first_frame,
            last_frame_tensor=last_frame,
            source_offset=0,
            duration_sec=float(seconds),
        )
        groups.append(shot)
        return (tuple(groups),)


class TelaProDirector:
    """多段长视频导演台（对齐 bank010）：支持 ref2v / i2v / t2v，可选 Pins 人物替换（启用/禁用）及中英文界面切换。"""

    CATEGORY = "TelaDirectorPro"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "AUDIO", "LATENT", "FLOAT", "INT", "STRING")
    RETURN_NAMES = ("images", "audio", "latent", "fps", "frame_count", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "UNETLoader（ref2v 用 ref2va，i2v/t2v 用 fl2va）"}),
                "clip": ("CLIP", {"tooltip": "CLIPLoader（type=minimax）"}),
                "video_vae": ("VAE", {"tooltip": "VAELoader（video_vae）"}),
                "audio_vae": ("VAE", {"tooltip": "VAELoader（audio_vae_fp32）"}),
                "task_type": (DIRECTOR_TASK_CHOICES, {"default": "ref2v — 参考生视频 (Reference to Video)"}),
                "global_prompt": ("STRING", {"default": "", "multiline": True}),
                "width": ("INT", {"default": 480, "min": 64, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 864, "min": 64, "max": 4096, "step": 32}),
                "sampler": (SAMPLER_CHOICES, {"default": "euler"}),
                "scheduler": (SCHEDULER_CHOICES, {"default": "default"}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "seed": ("INT", {"default": 7, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "timeline_data": ("STRING", {"default": "", "multiline": True}),
            },
            "optional": {
                "shot_groups": ("TELA_PRO_SHOT_GROUP",),
                "pins_cfg": ("TELA_PRO_PINS", {"tooltip": "可选接 Tela Pro Swap Pins（人物替换启用/禁用）"}),
                "video_shift": ("FLOAT", {"default": 12.0, "min": 1.0, "max": 24.0, "step": 0.1}),
                "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 24.0, "step": 0.1}),
                "attention": (ATTENTION_CHOICES, {"default": "spark"}),
                "accel_mode": (ACCEL_CHOICES, {"default": "ref_cache_auto", "tooltip": "Tela 加速方案：ref_cache_auto(DnA) / tea_cache / tea+ref_cache / taylor / reuse"}),
                "continuity": (CONTINUITY_CHOICES, {"default": "上一段尾部引导"}),
                "continuity_frames": ("INT", {"default": 22, "min": 22, "max": 362, "step": 17}),
                "clear_vram_between_segments": ("BOOLEAN", {"default": True}),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5}),
                "sigmas": ("SIGMAS",),
                "runtime_cfg": ("TELA_PRO_RUNTIME_CFG",),
            },
        }

    def run(
        self,
        model, clip, video_vae, audio_vae,
        task_type, global_prompt, width, height, sampler, scheduler, steps, cfg, seed,
        timeline_data,
        shot_groups=None, pins_cfg=None,
        video_shift=12.0, audio_shift=3.0, attention="spark", accel_mode="ref_cache_auto",
        continuity="上一段尾部引导", continuity_frames=22, clear_vram_between_segments=True,
        frame_rate=24.0, sigmas=None, runtime_cfg=None,
    ):
        rt = runtime_cfg or {}
        pc = pins_cfg or {}
        spark_val, step_cache, thresh, ref_cache = _resolve_accel(attention, accel_mode, rt)
        w = snap_canvas(width)
        h = snap_canvas(height)
        cont_mode = CONTINUITY_MAP.get(continuity, "off")
        low = task_type.lower()
        eff_task = "t2v" if "t2v" in low else ("i2v" if "i2v" in low else "ref2v")
        has_external_pins = pins_cfg is not None
        swap_en = bool(pc.get("enabled", False))
        pins_val = str(pc.get("pins") or "")
        ku_val = float(pc.get("keyframe_until", 0.9))

        if shot_groups:
            fps = max(1.0, float(frame_rate or 24.0))
            shots: list[ShotSpec] = []
            for idx, g in enumerate(shot_groups, start=1):
                merged_prompt = "\n\n".join(p.strip() for p in (global_prompt, g.prompt) if p and p.strip())
                eff_frames = frames_for_seconds(g.duration_sec, fps) if g.duration_sec is not None else g.frames
                if has_external_pins:
                    s_en, s_pins, s_ku = swap_en, pins_val, ku_val
                else:
                    s_en, s_pins, s_ku = g.swap_enabled, g.pins, g.keyframe_until
                shots.append(replace(
                    g,
                    index=idx,
                    prompt=merged_prompt,
                    frames=eff_frames,
                    task_type=eff_task,
                    swap_enabled=s_en,
                    pins=s_pins,
                    keyframe_until=s_ku,
                ))
            layout = TimelineLayout(
                width=w, height=h, ref_max_size=max(w, h), frame_rate=fps,
                continuity_enabled=(cont_mode != "off"),
                continuity_overlap=int(continuity_frames),
                continuity_mode=cont_mode,
            )
        else:
            shots, layout = parse_timeline_data(
                timeline_data,
                task_type=eff_task,
                global_prompt=global_prompt,
                width=w, height=h, ref_max_size=max(w, h), frame_rate=float(frame_rate or 24.0),
                default_swap_enabled=swap_en,
                default_pins=pins_val,
                default_keyframe_until=ku_val,
                default_audio_mode="generate",
                override_swap_from_external=has_external_pins,
            )

        return execute_shots(
            shots, layout,
            model=model, clip=clip, video_vae_obj=video_vae, audio_vae_obj=audio_vae,
            sampler=sampler, scheduler=scheduler, custom_sigmas=sigmas, steps=int(steps), cfg_scale=float(cfg),
            video_shift=float(video_shift),
            audio_shift=float(audio_shift),
            spark=spark_val,
            step_cache=step_cache,
            step_cache_thresh=thresh,
            vram_budget=rt.get("vram_budget", "auto"),
            seed=int(seed),
            continuity=cont_mode,
            continuity_frames=int(continuity_frames),
            clear_vram_between_segments=bool(clear_vram_between_segments),
            audio_mode="generate",
            ref_cache=ref_cache,
            quant=tuple(rt.get("quant") or ()),
        )
