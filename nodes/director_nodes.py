"""Simple, focused nodes with comprehensive parameter tooltips: Director, TextToVideo, ImageToVideo, ReferenceToVideo, ShotGroup."""

from __future__ import annotations

from dataclasses import replace

from .upscale import validate_upscale
from .video_options import VIDEO_OPTIONS
from ..core.plan import (
    MAX_REF_IMAGES,
    MAX_REF_VIDEOS,
    MAX_REF_AUDIOS,
    ShotSpec,
    TimelineLayout,
    frames_for_seconds,
    parse_timeline_data,
    snap_canvas,
    snap_frames,
)
from ..core.runner import execute_facefix, execute_image_render, execute_shots

SAMPLER_CHOICES = ["euler", "lcm", "pika_6", "lightx2v_8", "res_multistep", "piflow",
                   "dpmpp_2m", "res_2s", "euler_ancestral", "dpmpp_2m_sde", "er_sde", "dpmpp_3m_sde"]
SCHEDULER_CHOICES = ["default", "simple", "normal", "karras", "exponential", "sgm_uniform", "beta", "linear_quadratic", "kl_optimal"]
AUDIO_CHOICES = ["generate", "forced", "none"]
ATTENTION_CHOICES = ["spark", "default", "dense"]
ACCEL_CHOICES = ["none", "tea_cache", "ref_cache_auto", "tea+ref_cache", "taylor", "reuse", "liteca"]
DIRECTOR_TASK_CHOICES = [
    "ref2v — 参考生视频 (Reference to Video)",
    "i2v — 图生视频 / 首尾帧 (Image to Video)",
    "t2v — 文生视频 (Text to Video)",
]
CONTINUITY_CHOICES = ["关闭", "上一段末帧", "上一段尾部引导"]
CONTINUITY_MAP = {"关闭": "off", "上一段末帧": "last_frame", "上一段尾部引导": "tail_guide"}

_COMMON_MODEL_TOOLTIPS = {
    "model": "主扩散模型：接 ComfyUI 官方 UNETLoader（支持串接 LoraLoaderModelOnly）。Ref2V 选 ref2va 权重，I2V/T2V 选 fl2va 权重。",
    "clip": "文本/视觉编码器：接 ComfyUI 官方 CLIPLoader（type 必须选择 minimax）。",
    "video_vae": "视频 VAE：接 ComfyUI 官方 VAELoader（如 minimax_h3_video_vae_int8_convrot 或 fp16）。",
    "audio_vae": "音频 VAE：接 ComfyUI 官方 VAELoader（必须为 minimax_h3_audio_vae_fp32，否则无声或参考编码失败）。",
}

_COMMON_PARAM_TOOLTIPS = {
    "width": "输出画面宽度（像素，自动对齐为 32 的倍数）。竖屏常用 480（快速）或 736（高清），横屏 864 / 1312。",
    "height": "输出画面高度（像素，自动对齐为 32 的倍数）。竖屏常用 864（快速）或 1312（高清），横屏 480 / 736。",
    "seconds": "视频时长（秒，支持小数如 1.5、3.2），内部按当前帧率自动换算为最接近的 17k+5 帧数。",
    "frame_rate": "输出帧率（FPS，默认 24.0；支持 1~120 自定义，并输出给 CreateVideo 封装成片）。",
    "sampler": "采样器算法：euler=通用首选；lcm=配合Pika等LCM加速LoRA；pika_6=固定6步Pika预设；lightx2v_8=固定8步Turbo预设；res_multistep=高精度多步；piflow=pi-H3专用。dpmpp_2m 可搭配 LiteCa。res_2s、随机采样器不支持 LiteCa。",
    "scheduler": "噪声调度器：default=使用Tela/采样器内置默认日程；选 simple/karras/exponential 等则会按下方 video_shift 生成对应 sigma 序列（使用 pika_6/lightx2v_8 时请保持 default）。",
    "steps": "去噪步数：配合 4 步加速 LoRA 填 4；8 步 LoRA 填 8；不用加速 LoRA 跑底模建议 25~32。",
    "cfg": "提示词引导强度：使用加速 LoRA 时一般填 1.0；视频中大于 1 时需接 Tela Pro Negative Prompt。",
    "seed": "随机种子：固定值可复现画面，配合下方生成后控制可设每次随机。",
    "video_shift": "视频流匹配时间偏移（Shift）：Ref2V 推荐 12.0，I2V/T2V 推荐 6.0。值越大高噪阶段停留越久、构图越稳。",
    "audio_shift": "音频流匹配时间偏移（Shift）：默认 3.0，控制生成音频与画面的节拍对齐。",
    "attention": "注意力模式：spark=稀疏注意力（显著提速且防背景闪烁，推荐）；default=由运行时自动决定；dense=全量密集注意力。",
    "accel_mode": "liteca=确定性采样的多步加速（建议 Euler 10 步以上）；ref_cache_auto=DnA参考KV复用（Ref2V推荐）；tea_cache=多步TeaCache跳步（25步底模推荐）；tea+ref_cache=双开；taylor/reuse=预测或块复用；none=关闭。",
    "audio_mode": "声音模式：generate=模型生成配音/音效（单段音频可作音色参考）；forced=原封不动保留参考视频或单条音频的原声；none=静音。",
    "sigmas": "可选：直接接入外部 ManualSigmas 等节点输出的 SIGMAS 序列（接入后会覆盖 scheduler 和 steps）。",
    "runtime_cfg": "可选：接入 Tela Pro Runtime Settings 节点，覆盖显存、量化与缓存，启用 Spectral 或视频放大。",
}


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
        elif accel_mode == "liteca":
            step_cache = "liteca"
        elif accel_mode == "taylor":
            step_cache, thresh = "taylor", 0.22
        elif accel_mode == "reuse":
            step_cache, thresh = "reuse", 0.22
    return spark_val, step_cache, thresh, ref_cache


def _video_options(rt: dict, shots: list[ShotSpec], continuity: str = "off") -> dict:
    options = rt.get("upscale", ())
    spectral = rt.get("spectral", "off")
    for shot in shots:
        if shot.refmods and shot.task_type != "ref2v":
            raise ValueError(f"第 {shot.index} 段已连接 RefMod，请将导演台任务切换为 Ref2V。")
        if shot.swap_enabled and len(shot.video_inputs) + len(shot.video_files) > 1:
            raise ValueError(f"第 {shot.index} 段开启了 Viggle Remake，只能接入一路引导视频。")
    swap = any(s.swap_enabled for s in shots)
    if spectral != "off" and swap:
        raise ValueError("Spectral 与人物替换（Swap / remake）冲突，请关闭 spectral 或关闭各段的 Swap。")
    uses_tail = continuity == "tail_guide" and any(
        s.continuity and (s.task_type == "t2v" or
                          (s.task_type == "ref2v" and not s.video_inputs and not s.video_files))
        for s in shots[1:]
    )
    validate_upscale(options, spectral=spectral, swap_enabled=swap, tail_guide=uses_tail)
    return {"spectral": spectral, "extra_options": options}


class TelaProTextToVideo:
    """文生视频 (T2V)：纯提示词生成有声视频，接入 ComfyUI 官方 MODEL/CLIP/VAE。"""

    CATEGORY = "TelaDirectorPro"
    DESCRIPTION = "单段文生视频（T2V）：只用提示词即可同时生成画面与同步立体声音频。"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "AUDIO", "LATENT", "FLOAT", "INT", "STRING")
    RETURN_NAMES = ("images", "audio", "latent", "fps", "frame_count", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "UNETLoader（推荐 FL2VA / T2VA 权重，可串 LoraLoaderModelOnly）。"}),
                "clip": ("CLIP", {"tooltip": _COMMON_MODEL_TOOLTIPS["clip"]}),
                "video_vae": ("VAE", {"tooltip": _COMMON_MODEL_TOOLTIPS["video_vae"]}),
                "audio_vae": ("VAE", {"tooltip": _COMMON_MODEL_TOOLTIPS["audio_vae"]}),
                "width": ("INT", {"default": 480, "min": 64, "max": 4096, "step": 32, "tooltip": _COMMON_PARAM_TOOLTIPS["width"]}),
                "height": ("INT", {"default": 864, "min": 64, "max": 4096, "step": 32, "tooltip": _COMMON_PARAM_TOOLTIPS["height"]}),
                "seconds": ("FLOAT", {"default": 3.0, "min": 0.2, "max": 600.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["seconds"]}),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5, "tooltip": _COMMON_PARAM_TOOLTIPS["frame_rate"]}),
                "sampler": (SAMPLER_CHOICES, {"default": "euler", "tooltip": _COMMON_PARAM_TOOLTIPS["sampler"]}),
                "scheduler": (SCHEDULER_CHOICES, {"default": "default", "tooltip": _COMMON_PARAM_TOOLTIPS["scheduler"]}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100, "tooltip": _COMMON_PARAM_TOOLTIPS["steps"]}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["cfg"]}),
                "seed": ("INT", {"default": 7, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True, "tooltip": _COMMON_PARAM_TOOLTIPS["seed"]}),
                "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "画面、运镜、人物动作及声音/台词描述；说话台词可用 <d>[Language] 台词 </d> 语法。"}),
            },
            "optional": {
                "video_shift": ("FLOAT", {"default": 6.0, "min": 1.0, "max": 24.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["video_shift"]}),
                "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 24.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["audio_shift"]}),
                "attention": (ATTENTION_CHOICES, {"default": "spark", "tooltip": _COMMON_PARAM_TOOLTIPS["attention"]}),
                "accel_mode": (ACCEL_CHOICES, {"default": "none", "tooltip": _COMMON_PARAM_TOOLTIPS["accel_mode"]}),
                "audio_mode": (AUDIO_CHOICES, {"default": "generate", "tooltip": _COMMON_PARAM_TOOLTIPS["audio_mode"]}),
                "sigmas": ("SIGMAS", {"tooltip": _COMMON_PARAM_TOOLTIPS["sigmas"]}),
                "runtime_cfg": ("TELA_PRO_RUNTIME_CFG", {"tooltip": _COMMON_PARAM_TOOLTIPS["runtime_cfg"]}),
                "video_options": VIDEO_OPTIONS,
            },
        }

    def run(
        self,
        model, clip, video_vae, audio_vae,
        width, height, seconds, frame_rate, sampler, scheduler, steps, cfg, seed, prompt,
        video_shift=6.0, audio_shift=3.0, attention="spark", accel_mode="none",
        audio_mode="generate", sigmas=None, runtime_cfg=None, video_options=None,
    ):
        rt = runtime_cfg or {}
        spark_val, step_cache, thresh, ref_cache = _resolve_accel(attention, accel_mode, rt)
        fps = max(1.0, float(frame_rate or 24.0))
        shot = ShotSpec(
            index=1, prompt=prompt, negative_prompt="",
            frames=frames_for_seconds(seconds, fps), continuity=False, audio_mode=audio_mode, task_type="t2v",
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
            video_options=video_options, **_video_options(rt, [shot]),
        )


class TelaProImageToVideo:
    """图生视频 / 首尾帧 (I2V)：支持首帧、尾帧或首尾帧，接入 ComfyUI 官方 MODEL/CLIP/VAE。"""

    CATEGORY = "TelaDirectorPro"
    DESCRIPTION = "单段图生视频 / 首尾帧（I2V / FL2VA）：仅接首帧=图生视频，仅接尾帧=尾帧到达，首尾帧都接=过渡动画。"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "AUDIO", "LATENT", "FLOAT", "INT", "STRING")
    RETURN_NAMES = ("images", "audio", "latent", "fps", "frame_count", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "UNETLoader（推荐 FL2VA 权重，可串 LoraLoaderModelOnly）。"}),
                "clip": ("CLIP", {"tooltip": _COMMON_MODEL_TOOLTIPS["clip"]}),
                "video_vae": ("VAE", {"tooltip": _COMMON_MODEL_TOOLTIPS["video_vae"]}),
                "audio_vae": ("VAE", {"tooltip": _COMMON_MODEL_TOOLTIPS["audio_vae"]}),
                "width": ("INT", {"default": 480, "min": 64, "max": 4096, "step": 32, "tooltip": _COMMON_PARAM_TOOLTIPS["width"]}),
                "height": ("INT", {"default": 864, "min": 64, "max": 4096, "step": 32, "tooltip": _COMMON_PARAM_TOOLTIPS["height"]}),
                "seconds": ("FLOAT", {"default": 3.0, "min": 0.2, "max": 600.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["seconds"]}),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5, "tooltip": _COMMON_PARAM_TOOLTIPS["frame_rate"]}),
                "sampler": (SAMPLER_CHOICES, {"default": "euler", "tooltip": _COMMON_PARAM_TOOLTIPS["sampler"]}),
                "scheduler": (SCHEDULER_CHOICES, {"default": "default", "tooltip": _COMMON_PARAM_TOOLTIPS["scheduler"]}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100, "tooltip": _COMMON_PARAM_TOOLTIPS["steps"]}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["cfg"]}),
                "seed": ("INT", {"default": 7, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True, "tooltip": _COMMON_PARAM_TOOLTIPS["seed"]}),
                "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "描述从首帧到尾帧之间的运动、镜头变化与声音（注意：不要在 I2V 里写 <Picture 1>）。"}),
            },
            "optional": {
                "first_frame": ("IMAGE", {"tooltip": "可选：第0帧起始画面。"}),
                "last_frame": ("IMAGE", {"tooltip": "可选：最后一帧结束画面（若与首帧接同一张图则生成无缝循环）。"}),
                "video_shift": ("FLOAT", {"default": 6.0, "min": 1.0, "max": 24.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["video_shift"]}),
                "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 24.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["audio_shift"]}),
                "attention": (ATTENTION_CHOICES, {"default": "spark", "tooltip": _COMMON_PARAM_TOOLTIPS["attention"]}),
                "accel_mode": (ACCEL_CHOICES, {"default": "none", "tooltip": _COMMON_PARAM_TOOLTIPS["accel_mode"]}),
                "audio_mode": (AUDIO_CHOICES, {"default": "generate", "tooltip": _COMMON_PARAM_TOOLTIPS["audio_mode"]}),
                "sigmas": ("SIGMAS", {"tooltip": _COMMON_PARAM_TOOLTIPS["sigmas"]}),
                "runtime_cfg": ("TELA_PRO_RUNTIME_CFG", {"tooltip": _COMMON_PARAM_TOOLTIPS["runtime_cfg"]}),
                "video_options": VIDEO_OPTIONS,
            },
        }

    def run(
        self,
        model, clip, video_vae, audio_vae,
        width, height, seconds, frame_rate, sampler, scheduler, steps, cfg, seed, prompt,
        first_frame=None, last_frame=None,
        video_shift=6.0, audio_shift=3.0, attention="spark", accel_mode="none",
        audio_mode="generate", sigmas=None, runtime_cfg=None, video_options=None,
    ):
        rt = runtime_cfg or {}
        spark_val, step_cache, thresh, ref_cache = _resolve_accel(attention, accel_mode, rt)
        fps = max(1.0, float(frame_rate or 24.0))
        shot = ShotSpec(
            index=1, prompt=prompt, negative_prompt="",
            frames=frames_for_seconds(seconds, fps), continuity=False, audio_mode=audio_mode, task_type="i2v",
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
            video_options=video_options, **_video_options(rt, [shot]),
        )


def _additional_refs(first_picture: int, first_audio: int) -> dict:
    """Append sockets after the original inputs so saved link indices stay valid."""
    return {
        **{f"picture_{i}": ("IMAGE", {"tooltip": f"第 {i} 张参考图，图片批次展开后最多保留九张。"})
           for i in range(first_picture, MAX_REF_IMAGES + 1)},
        **{f"video_{i}": ("VIDEO", {"tooltip": f"第 {i} 路参考视频。Viggle Remake 只接受一路视频。"})
           for i in range(2, MAX_REF_VIDEOS + 1)},
        **{f"audio_{i}": ("AUDIO", {"tooltip": f"第 {i} 条独立参考音频。多路参考需要 ABI v5。"})
           for i in range(first_audio, MAX_REF_AUDIOS + 1)},
        "refmods": ("TELA_PRO_REFMODS", {"tooltip": "接 Tela Pro RefMod，仅作用于本段。不占用参考图序号。"}),
    }


def _connected(*values):
    return tuple(value for value in values if value is not None)


class TelaProReferenceToVideo:
    """参考生视频 (Ref2V)：支持图片、视频、音频 + 可选人物替换 Pins 开关。"""

    CATEGORY = "TelaDirectorPro"
    DESCRIPTION = "单段参考生视频（Ref2V）：支持最多 9 张图片、3 路视频、3 条音频，可接 RefMod、逐图锁帧或人物替换。"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "AUDIO", "LATENT", "FLOAT", "INT", "STRING")
    RETURN_NAMES = ("images", "audio", "latent", "fps", "frame_count", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "UNETLoader（必须使用 Ref2VA 权重，可串 LoraLoaderModelOnly）。"}),
                "clip": ("CLIP", {"tooltip": _COMMON_MODEL_TOOLTIPS["clip"]}),
                "video_vae": ("VAE", {"tooltip": _COMMON_MODEL_TOOLTIPS["video_vae"]}),
                "audio_vae": ("VAE", {"tooltip": _COMMON_MODEL_TOOLTIPS["audio_vae"]}),
                "width": ("INT", {"default": 480, "min": 64, "max": 4096, "step": 32, "tooltip": _COMMON_PARAM_TOOLTIPS["width"]}),
                "height": ("INT", {"default": 864, "min": 64, "max": 4096, "step": 32, "tooltip": _COMMON_PARAM_TOOLTIPS["height"]}),
                "seconds": ("FLOAT", {"default": 3.0, "min": 0.2, "max": 600.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["seconds"]}),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5, "tooltip": _COMMON_PARAM_TOOLTIPS["frame_rate"]}),
                "sampler": (SAMPLER_CHOICES, {"default": "euler", "tooltip": _COMMON_PARAM_TOOLTIPS["sampler"]}),
                "scheduler": (SCHEDULER_CHOICES, {"default": "default", "tooltip": _COMMON_PARAM_TOOLTIPS["scheduler"]}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100, "tooltip": _COMMON_PARAM_TOOLTIPS["steps"]}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["cfg"]}),
                "seed": ("INT", {"default": 7, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True, "tooltip": _COMMON_PARAM_TOOLTIPS["seed"]}),
                "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "用 <Picture 1> / <Video 1> / <Audio 1> 引用左侧接入的素材；当 audio_mode=forced 保原声时不要写 <d> 台词标签。"}),
            },
            "optional": {
                "picture_1": ("IMAGE", {"tooltip": "第 1 张参考图，在提示词里用 <Picture 1> 引用（通常用于锁人物脸/外貌）。"}),
                "picture_2": ("IMAGE", {"tooltip": "第 2 张参考图，在提示词里用 <Picture 2> 引用（如服装/道具/第二角色）。"}),
                "picture_3": ("IMAGE", {"tooltip": "第 3 张参考图，在提示词里用 <Picture 3> 引用（如场景参考）。"}),
                "video_1": ("VIDEO", {"tooltip": "参考视频（接 LoadVideo），在提示词里用 <Video 1> 引用，用于动作/表情/运镜引导；若含音轨且 audio_mode=forced 会沿用其原声。"}),
                "video_1_frames": ("IMAGE", {"tooltip": "备用：若用 VHS 等节点输出的是 IMAGE 帧序列，可接这里代替 video_1。"}),
                "audio_1": ("AUDIO", {"tooltip": "第 1 条参考音频（音色克隆或配音），在提示词里用 <Audio 1> 引用。"}),
                "audio_2": ("AUDIO", {"tooltip": "第 2 条参考音频（多说话人场景），在提示词里用 <Audio 2> 引用。多路参考音频使用 generate，选择 none 可静音。"}),
                "video_shift": ("FLOAT", {"default": 12.0, "min": 1.0, "max": 24.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["video_shift"]}),
                "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 24.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["audio_shift"]}),
                "attention": (ATTENTION_CHOICES, {"default": "spark", "tooltip": _COMMON_PARAM_TOOLTIPS["attention"]}),
                "accel_mode": (ACCEL_CHOICES, {"default": "ref_cache_auto", "tooltip": _COMMON_PARAM_TOOLTIPS["accel_mode"]}),
                "audio_mode": (AUDIO_CHOICES, {"default": "generate", "tooltip": _COMMON_PARAM_TOOLTIPS["audio_mode"]}),
                "pins_cfg": ("TELA_PRO_PINS", {"tooltip": "接 Frame Pins 为每张参考图指定关键帧，或接 Swap Pins 控制人物替换。"}),
                "sigmas": ("SIGMAS", {"tooltip": _COMMON_PARAM_TOOLTIPS["sigmas"]}),
                "runtime_cfg": ("TELA_PRO_RUNTIME_CFG", {"tooltip": _COMMON_PARAM_TOOLTIPS["runtime_cfg"]}),
                **_additional_refs(4, 3),
                "video_options": VIDEO_OPTIONS,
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
        picture_4=None, picture_5=None, picture_6=None, picture_7=None, picture_8=None, picture_9=None,
        video_2=None, video_3=None, audio_3=None, refmods=None, video_options=None,
    ):
        rt = runtime_cfg or {}
        pc = pins_cfg or {}
        spark_val, step_cache, thresh, ref_cache = _resolve_accel(attention, accel_mode, rt)
        fps = max(1.0, float(frame_rate or 24.0))
        imgs = _connected(picture_1, picture_2, picture_3, picture_4, picture_5,
                          picture_6, picture_7, picture_8, picture_9)
        vid = video_1 if video_1 is not None else video_1_frames
        vids = _connected(vid, video_2, video_3)
        auds = _connected(audio_1, audio_2, audio_3)

        shot = ShotSpec(
            index=1, prompt=prompt, negative_prompt="",
            frames=frames_for_seconds(seconds, fps), continuity=False, audio_mode=audio_mode, task_type="ref2v",
            swap_enabled=bool(pc.get("enabled", False)),
            pins=str(pc.get("pins") or ""),
            frame_pins=pc.get("frame_pins", ()),
            keyframe_until=float(pc.get("keyframe_until", 0.9)),
            image_tensors=imgs, video_inputs=vids, audio_inputs=auds,
            refmods=tuple(refmods or ()),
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
            video_options=video_options, **_video_options(rt, [shot]),
        )


class TelaProShotGroup:
    """多段接线积木：定义单个片段（ref2v / i2v / t2v）并串联进 shot_groups。"""

    CATEGORY = "TelaDirectorPro"
    DESCRIPTION = "纯接线模式的多段积木：每个积木代表一段视频，通过 prev_groups 串成一条链后接进 Tela Pro Director 的 shot_groups。"
    FUNCTION = "pack"
    RETURN_TYPES = ("TELA_PRO_SHOT_GROUP",)
    RETURN_NAMES = ("shot_groups",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("INT", {"default": 73, "min": 5, "max": 14400, "step": 1, "tooltip": "本段生成帧数（自动对齐到最接近的 17k+5 帧数，如 73、124、175、192、328；若开启人物替换且参考视频更短，会自动按参考视频长度向下对齐）。"}),
                "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "本段的分镜提示词（如启用了公共参数会自动拼接公共提示词）。"}),
            },
            "optional": {
                "prev_groups": ("TELA_PRO_SHOT_GROUP", {"tooltip": "接上一段 Shot Group 的输出，实现多段串联。"}),
                "picture_1": ("IMAGE", {"tooltip": "本段第 1 张参考图 (<Picture 1>)，也支持接入多张图的 Image Batch（如上游一次生成的多个关键帧）。"}),
                "picture_2": ("IMAGE", {"tooltip": "本段第 2 张参考图 (<Picture 2>)，Ref2V 模式用。"}),
                "picture_3": ("IMAGE", {"tooltip": "本段第 3 张参考图 (<Picture 3>)，Ref2V 模式用。"}),
                "picture_4": ("IMAGE", {"tooltip": "本段第 4 张参考图 (<Picture 4>)，Ref2V 模式用。"}),
                "video_1": ("VIDEO", {"tooltip": "本段参考视频 (<Video 1>)：接上游 LoadVideo 或视频片段输出。"}),
                "audio_1": ("AUDIO", {"tooltip": "本段参考/原声音乐 (<Audio 1>)，Ref2V 模式用。"}),
                "first_frame": ("IMAGE", {"tooltip": "本段首帧（I2V 模式用）。"}),
                "last_frame": ("IMAGE", {"tooltip": "本段尾帧（I2V 模式用）。"}),
                "audio_mode": (AUDIO_CHOICES, {"default": "forced", "tooltip": _COMMON_PARAM_TOOLTIPS["audio_mode"]}),
                "swap_enabled": ("BOOLEAN", {"default": False, "tooltip": "直接在本积木内开启人物替换（Viggle Remake）；也可外接 pins_cfg 统一接管。"}),
                "pins": ("STRING", {"default": "", "tooltip": "关键帧锁定帧号（仅 swap_enabled=True 时生效）：例如 '0,212' 或 'none,0'，留空则不锁帧。"}),
                "source_offset": ("INT", {"default": -1, "min": -1, "max": 100000, "tooltip": "当多段接入同一个完整原视频时：-1=自动按前面段落总帧数顺延截取，>=0=手动指定从原视频第几帧开始截。"}),
                "pins_cfg": ("TELA_PRO_PINS", {"tooltip": "接 Frame Pins 或 Swap Pins 覆盖本段的换人和锁帧设置。导演台的 pins_cfg 优先。"}),
                "continuity": ("BOOLEAN", {"default": True, "tooltip": "True=允许本段从上一段结尾衔接（需导演台开启 continuity）；False=本段独立生成不衔接上段。"}),
                **_additional_refs(5, 2),
            },
        }

    def pack(
        self,
        frames, prompt,
        prev_groups=None, picture_1=None, picture_2=None, picture_3=None, picture_4=None,
        video_1=None, audio_1=None, first_frame=None, last_frame=None,
        audio_mode="forced", swap_enabled=False, pins="", source_offset=-1,
        pins_cfg=None, continuity=True,
        picture_5=None, picture_6=None, picture_7=None, picture_8=None, picture_9=None,
        video_2=None, video_3=None, audio_2=None, audio_3=None, refmods=None,
    ):
        groups = list(prev_groups or ())
        pc = pins_cfg or {}
        imgs = _connected(picture_1, picture_2, picture_3, picture_4, picture_5,
                          picture_6, picture_7, picture_8, picture_9)
        vids = _connected(video_1, video_2, video_3)
        auds = _connected(audio_1, audio_2, audio_3)
        if first_frame is not None or last_frame is not None:
            task = "i2v"
        elif imgs or vids or auds or refmods:
            task = "ref2v"
        else:
            task = "t2v"

        eff_swap = bool(pc.get("enabled", False)) if pins_cfg is not None else bool(swap_enabled)
        eff_pins = str(pc.get("pins") or "") if pins_cfg is not None else str(pins or "").strip()
        eff_ku = float(pc.get("keyframe_until", 0.9)) if pins_cfg is not None else 0.9
        eff_offset = sum(g.frames for g in groups) if int(source_offset) < 0 else int(source_offset)
        eff_frames = snap_frames(int(frames))

        shot = ShotSpec(
            index=len(groups) + 1,
            prompt=prompt,
            negative_prompt="",
            frames=eff_frames,
            continuity=bool(continuity),
            task_type=task,
            swap_enabled=eff_swap,
            pins=eff_pins,
            frame_pins=pc.get("frame_pins", ()),
            keyframe_until=eff_ku,
            audio_mode=audio_mode,
            image_tensors=imgs,
            video_inputs=vids,
            audio_inputs=auds,
            refmods=tuple(refmods or ()),
            first_frame_tensor=first_frame,
            last_frame_tensor=last_frame,
            source_offset=eff_offset,
            duration_sec=None,
        )
        groups.append(shot)
        return (tuple(groups),)


class TelaProDirector:
    """多段长视频导演台（对齐 bank010）：支持 ref2v / i2v / t2v，可选 Pins 人物替换（启用/禁用）及中英文界面切换。"""

    CATEGORY = "TelaDirectorPro"
    DESCRIPTION = "多段长视频导演台：支持 ref2v（参考图/视频/音频）、i2v（首尾帧）、t2v（文生），内置时间轴 UI 与中英文切换，也支持外接 ShotGroup 积木链。"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "AUDIO", "LATENT", "FLOAT", "INT", "STRING")
    RETURN_NAMES = ("images", "audio", "latent", "fps", "frame_count", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": _COMMON_MODEL_TOOLTIPS["model"]}),
                "clip": ("CLIP", {"tooltip": _COMMON_MODEL_TOOLTIPS["clip"]}),
                "video_vae": ("VAE", {"tooltip": _COMMON_MODEL_TOOLTIPS["video_vae"]}),
                "audio_vae": ("VAE", {"tooltip": _COMMON_MODEL_TOOLTIPS["audio_vae"]}),
                "task_type": (DIRECTOR_TASK_CHOICES, {
                    "default": "ref2v — 参考生视频 (Reference to Video)",
                    "tooltip": "选择整条时间轴的任务模式：ref2v（参考图/视频/音频生成）、i2v（首尾帧过渡）、t2v（纯文生视频）。",
                }),
                "width": ("INT", {"default": 480, "min": 64, "max": 4096, "step": 32, "tooltip": _COMMON_PARAM_TOOLTIPS["width"]}),
                "height": ("INT", {"default": 864, "min": 64, "max": 4096, "step": 32, "tooltip": _COMMON_PARAM_TOOLTIPS["height"]}),
                "sampler": (SAMPLER_CHOICES, {"default": "euler", "tooltip": _COMMON_PARAM_TOOLTIPS["sampler"]}),
                "scheduler": (SCHEDULER_CHOICES, {"default": "default", "tooltip": _COMMON_PARAM_TOOLTIPS["scheduler"]}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100, "tooltip": _COMMON_PARAM_TOOLTIPS["steps"]}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["cfg"]}),
                "seed": ("INT", {"default": 7, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True, "tooltip": _COMMON_PARAM_TOOLTIPS["seed"]}),
                "timeline_data": ("STRING", {"default": "", "multiline": True, "tooltip": "内部字段：由下方导演台面板自动序列化保存（不要手动修改）。"}),
            },
            "optional": {
                "shot_groups": ("TELA_PRO_SHOT_GROUP", {"tooltip": "可选：接入外接 ShotGroup 积木链；接入后将优先使用积木内容，忽略下方面板列表。"}),
                "pins_cfg": ("TELA_PRO_PINS", {"tooltip": "接 Frame Pins 或 Swap Pins 统一控制每段的换人和锁帧设置。锁帧从各段第 0 帧开始计算。"}),
                "video_shift": ("FLOAT", {"default": 12.0, "min": 1.0, "max": 24.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["video_shift"]}),
                "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 24.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["audio_shift"]}),
                "attention": (ATTENTION_CHOICES, {"default": "spark", "tooltip": _COMMON_PARAM_TOOLTIPS["attention"]}),
                "accel_mode": (ACCEL_CHOICES, {"default": "ref_cache_auto", "tooltip": _COMMON_PARAM_TOOLTIPS["accel_mode"]}),
                "continuity": (CONTINUITY_CHOICES, {
                    "default": "上一段尾部引导",
                    "tooltip": "多段衔接方式：关闭=各段独立；上一段末帧=把上段最后一帧传给下段；上一段尾部引导=把上段结尾画面连续引导给下段（长视频最顺滑）。",
                }),
                "continuity_frames": ("INT", {
                    "default": 22,
                    "min": 22,
                    "max": 362,
                    "step": 17,
                    "tooltip": "仅当 continuity=上一段尾部引导 时生效：截取上段末尾多少帧作为下段运动引导（默认 22 帧 ≈ 0.9秒）。",
                }),
                "clear_vram_between_segments": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "每跑完一段调用 h3_free_vram 释放临时显存缓存，防止多段长视频爆显存（推荐保持开启）。",
                }),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5, "tooltip": _COMMON_PARAM_TOOLTIPS["frame_rate"]}),
                "sigmas": ("SIGMAS", {"tooltip": _COMMON_PARAM_TOOLTIPS["sigmas"]}),
                "runtime_cfg": ("TELA_PRO_RUNTIME_CFG", {"tooltip": _COMMON_PARAM_TOOLTIPS["runtime_cfg"]}),
                "refmods": ("TELA_PRO_REFMODS", {"tooltip": "兼容旧工作流已连接的全片 RefMod。"}),
                "second_pass": ("TELA_PRO_SECOND_PASS", {"tooltip": "可选，接 Tela Pro Second Pass 为每段启用二采。"}),
                "video_options": VIDEO_OPTIONS,
            },
        }

    def run(
        self,
        model, clip, video_vae, audio_vae,
        task_type, width, height, sampler, scheduler, steps, cfg, seed,
        timeline_data,
        shot_groups=None, pins_cfg=None,
        video_shift=12.0, audio_shift=3.0, attention="spark", accel_mode="ref_cache_auto",
        continuity="上一段尾部引导", continuity_frames=22, clear_vram_between_segments=True,
        frame_rate=24.0, sigmas=None, runtime_cfg=None, refmods=None, second_pass=None, video_options=None,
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
        frame_pins = pc.get("frame_pins", ())
        ku_val = float(pc.get("keyframe_until", 0.9))

        if shot_groups:
            fps = max(1.0, float(frame_rate or 24.0))
            shots: list[ShotSpec] = []
            for idx, g in enumerate(shot_groups, start=1):
                eff_frames = frames_for_seconds(g.duration_sec, fps) if g.duration_sec is not None else g.frames
                if has_external_pins:
                    s_en, s_pins, s_ku = swap_en, pins_val, ku_val
                else:
                    s_en, s_pins, s_ku = g.swap_enabled, g.pins, g.keyframe_until
                shots.append(replace(
                    g,
                    index=idx,
                    frames=eff_frames,
                    task_type=eff_task,
                    swap_enabled=s_en,
                    pins=s_pins,
                    frame_pins=frame_pins if has_external_pins else g.frame_pins,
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
                global_prompt="",
                width=w, height=h, ref_max_size=max(w, h), frame_rate=float(frame_rate or 24.0),
                default_swap_enabled=swap_en,
                default_pins=pins_val,
                default_frame_pins=frame_pins,
                default_keyframe_until=ku_val,
                default_audio_mode="generate",
                override_swap_from_external=has_external_pins,
            )

        if refmods:
            shots = [replace(s, refmods=(*refmods, *s.refmods)) for s in shots]

        if second_pass is not None:
            if rt.get("upscale"):
                raise ValueError("二采不能叠加 TaoMate-RefVSR，请将 Runtime Settings 的两个 RefVSR 模型设为 none。")
            if rt.get("spectral", "off") != "off":
                raise ValueError("二采不能叠加 Spectral，请将 Runtime Settings 的 spectral 设为 off。")
            if any(shot.swap_enabled for shot in shots):
                raise ValueError("二采与人物替换冲突，请关闭人物替换或将二采模式设为 off。")

        return execute_shots(
            shots, layout, second_pass=second_pass, video_options=video_options,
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
            **_video_options(rt, shots, cont_mode),
        )


class TelaProFaceFix:
    """视频人脸修复（Tela 原生 --canvas + --mask + --facefix）：裁切高分重绘人脸并羽化贴回，背景和原声完全不变。"""

    CATEGORY = "TelaDirectorPro"
    DESCRIPTION = "第二步视频人脸修复：接在人物替换或 Ref2V 后面。支持自动人脸追踪遮罩（或外接 face_mask），底层调用 Tela 原生 --facefix 只重绘裁切放大的人脸区域并羽化贴回，背景与原声零损失。"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "AUDIO", "LATENT", "FLOAT", "INT", "STRING")
    RETURN_NAMES = ("images", "audio", "latent", "fps", "frame_count", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "UNETLoader：可直接共用 viggle-remake-swap-nvfp4（steps=6 / simple），也支持 Ref2VA + 4步/6步 LoRA。"}),
                "clip": ("CLIP", {"tooltip": _COMMON_MODEL_TOOLTIPS["clip"]}),
                "video_vae": ("VAE", {"tooltip": _COMMON_MODEL_TOOLTIPS["video_vae"]}),
                "audio_vae": ("VAE", {"tooltip": _COMMON_MODEL_TOOLTIPS["audio_vae"]}),
                "images": ("IMAGE", {"tooltip": "待修复的视频帧序列（直接接上一级 Director 或 Ref2V 的 images 输出）。"}),
                "denoise": ("FLOAT", {"default": 0.55, "min": 0.1, "max": 1.0, "step": 0.05, "tooltip": "重绘强度：推荐 0.45~0.65，既恢复人脸锐度又保留原口型与表情节奏。"}),
                "sampler": (SAMPLER_CHOICES, {"default": "euler", "tooltip": _COMMON_PARAM_TOOLTIPS["sampler"]}),
                "scheduler": (SCHEDULER_CHOICES, {"default": "simple", "tooltip": _COMMON_PARAM_TOOLTIPS["scheduler"]}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100, "tooltip": "Ref2VA 4步 LoRA 填 4；6步 Pika 填 6；无 LoRA 填 20~25。"}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["cfg"]}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True, "tooltip": _COMMON_PARAM_TOOLTIPS["seed"]}),
                "prompt": ("STRING", {
                    "default": "Sharp natural eyes, lips, and realistic skin texture matching <Picture 1>.",
                    "multiline": True,
                    "tooltip": "修脸提示词：配合 ref_face 时保留 <Picture 1>，描述清晰自然五官与肤质。",
                }),
            },
            "optional": {
                "ref_face": ("IMAGE", {"tooltip": "推荐接入高清人物参考照或三视图 (<Picture 1>)，让五官严格对齐参考身份。"}),
                "face_mask": ("MASK", {"tooltip": "可选：自定义人脸遮罩；不接时自动使用内置 YuNet 逐帧追踪主人物面部并生成平滑椭圆遮罩。"}),
                "audio": ("AUDIO", {"tooltip": "可选：透传上一级输出的 AUDIO，原封不动保留原声。"}),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5, "tooltip": _COMMON_PARAM_TOOLTIPS["frame_rate"]}),
                "crop_megapixels": ("FLOAT", {"default": 0.35, "min": 0.26, "max": 1.0, "step": 0.05, "tooltip": "人脸裁切框内重绘的像素总量（MP）：默认 0.35（远大于全图中的人脸像素），越大五官越细腻。"}),
                "feather_px": ("INT", {"default": 12, "min": 0, "max": 64, "step": 2, "tooltip": "遮罩边缘羽化像素（默认 12px，消除贴回接缝）。"}),
                "grow_px": ("INT", {"default": 6, "min": 0, "max": 48, "step": 2, "tooltip": "遮罩外扩像素（默认 6px）。"}),
                "auto_expand": ("FLOAT", {"default": 1.45, "min": 1.0, "max": 2.5, "step": 0.05, "tooltip": "自动人脸检测遮罩放大倍数（1.45 包住全脸+下巴+眉毛）。"}),
                "video_shift": ("FLOAT", {"default": 12.0, "min": 1.0, "max": 24.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["video_shift"]}),
                "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 24.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["audio_shift"]}),
                "attention": (ATTENTION_CHOICES, {"default": "spark", "tooltip": _COMMON_PARAM_TOOLTIPS["attention"]}),
                "accel_mode": (ACCEL_CHOICES, {"default": "ref_cache_auto", "tooltip": _COMMON_PARAM_TOOLTIPS["accel_mode"]}),
                "sigmas": ("SIGMAS", {"tooltip": _COMMON_PARAM_TOOLTIPS["sigmas"]}),
                "runtime_cfg": ("TELA_PRO_RUNTIME_CFG", {"tooltip": _COMMON_PARAM_TOOLTIPS["runtime_cfg"]}),
            },
        }

    def run(
        self,
        model, clip, video_vae, audio_vae, images, denoise,
        sampler, scheduler, steps, cfg, seed, prompt,
        ref_face=None, face_mask=None, audio=None, frame_rate=24.0,
        crop_megapixels=0.35, feather_px=12, grow_px=6, auto_expand=1.45,
        video_shift=12.0, audio_shift=3.0, attention="spark", accel_mode="ref_cache_auto",
        sigmas=None, runtime_cfg=None,
    ):
        rt = runtime_cfg or {}
        validate_upscale(rt.get("upscale", ()), facefix=True)
        if rt.get("spectral", "off") != "off":
            raise ValueError("FaceFix 不支持 Spectral，请为修脸节点单独关闭 spectral。")
        spark_val, step_cache, thresh, ref_cache = _resolve_accel(attention, accel_mode, rt)
        return execute_facefix(
            images,
            model=model, clip=clip, video_vae_obj=video_vae, audio_vae_obj=audio_vae,
            ref_face=ref_face, face_mask=face_mask, audio=audio, prompt=prompt,
            sampler=sampler, scheduler=scheduler, custom_sigmas=sigmas,
            steps=int(steps), cfg_scale=float(cfg), denoise=float(denoise),
            feather_px=int(feather_px), grow_px=int(grow_px),
            crop_megapixels=float(crop_megapixels), auto_expand=float(auto_expand),
            frame_rate=float(frame_rate or 24.0),
            video_shift=float(video_shift), audio_shift=float(audio_shift),
            spark=spark_val, ref_cache=ref_cache, step_cache=step_cache, step_cache_thresh=thresh,
            vram_budget=rt.get("vram_budget", "auto"),
            seed=int(seed),
            quant=tuple(rt.get("quant") or ()),
        )


class TelaProImage:
    """MiniMax-H3-Image 图像生成/编辑节点（frames=1 + 2D Image VAE）：直接用于生成三视图与融合关键帧。"""

    CATEGORY = "TelaDirectorPro"
    DESCRIPTION = "基于 Tela 原生 MiniMax-H3-Image 的单帧图像生成与编辑节点（自动 6 步 PDD 加速 + 2D Image VAE）。支持文生图、多图参考融合（生成三视图/关键帧）以及可选 canvas+mask 局部重绘。"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "UNETLoader：推荐 minimax-h3-image-nvfp4 / int4（自动 6 步 PDD 加速）。"}),
                "clip": ("CLIP", {"tooltip": _COMMON_MODEL_TOOLTIPS["clip"]}),
                "width": ("INT", {"default": 1024, "min": 64, "max": 4736, "step": 32, "tooltip": "输出图像宽度（自动对齐为 32 的倍数，最高支持 4736 / 16MP）。"}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 4736, "step": 32, "tooltip": "输出图像高度（自动对齐为 32 的倍数）。"}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 50, "tooltip": "去噪步数：0=由模型自动选择官方 6 步 PDD 加速日程；手动填数字可覆盖（如 Ref2VA 底模填 25）。"}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1, "tooltip": _COMMON_PARAM_TOOLTIPS["cfg"]}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True, "tooltip": _COMMON_PARAM_TOOLTIPS["seed"]}),
                "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "图像提示词：用 <Picture 1>、<Picture 2> 引用下方接入的参考图（做人物替换关键帧时，建议把人物三视图接 picture_1，原视频帧接 picture_2）。"}),
            },
            "optional": {
                "vae": ("VAE", {"tooltip": "2D Image VAE（ostris_h3_image_vae_fp16，负责高分图像解码，消除拼块接缝；不接则自动查找）。"}),
                "picture_1": ("IMAGE", {"tooltip": "第 1 张参考图 (<Picture 1>)，支持接单张或 Image Batch（做人物替换关键帧时，建议把人物三视图接 picture_1，原视频帧接 picture_2）。"}),
                "picture_2": ("IMAGE", {"tooltip": "第 2 张参考图 (<Picture 2>)。"}),
                "picture_3": ("IMAGE", {"tooltip": "第 3 张参考图 (<Picture 3>)。"}),
                "canvas_image": ("IMAGE", {"tooltip": "可选：底图画布（如从原视频抽取的一帧），配合 mask/denoise 做局部或整图编辑。"}),
                "mask": ("MASK", {"tooltip": "可选：编辑遮罩（白色区域重绘，黑色区域像素级锁定保留）。"}),
                "denoise": ("FLOAT", {"default": 0.85, "min": 0.05, "max": 1.0, "step": 0.05, "tooltip": "仅在接入 canvas_image 时生效：重绘强度。"}),
                "attention": (ATTENTION_CHOICES, {"default": "spark", "tooltip": _COMMON_PARAM_TOOLTIPS["attention"]}),
                "runtime_cfg": ("TELA_PRO_RUNTIME_CFG", {"tooltip": _COMMON_PARAM_TOOLTIPS["runtime_cfg"]}),
            },
        }

    def run(
        self,
        model, clip,
        width, height, steps, cfg, seed, prompt,
        vae=None, picture_1=None, picture_2=None, picture_3=None,
        canvas_image=None, mask=None, denoise=0.85,
        attention="spark", runtime_cfg=None,
    ):
        rt = runtime_cfg or {}
        spark_val = rt.get("spark") or ("on" if attention == "spark" else ("off" if attention == "dense" else "default"))
        validate_upscale(rt.get("upscale", ()), image=True)
        refs = tuple(x for x in (picture_1, picture_2, picture_3) if x is not None)
        return execute_image_render(
            spectral=rt.get("spectral", "off"),
            step_cache=rt.get("step_cache", "off"),
            step_cache_thresh=rt.get("step_cache_thresh", 0.25),
            ref_cache=rt.get("ref_cache", "off"),
            model=model, clip=clip, vae_obj=vae,
            width=int(width), height=int(height), prompt=prompt,
            ref_images=refs, canvas_image=canvas_image, mask_image=mask,
            denoise=float(denoise), sampler="euler", steps=int(steps), cfg=float(cfg),
            seed=int(seed), spark=spark_val,
            vram_budget=rt.get("vram_budget", "auto"),
            quant=tuple(rt.get("quant") or ()),
        )
