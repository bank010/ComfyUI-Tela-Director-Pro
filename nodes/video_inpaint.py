"""Full-canvas MiniMax-H3 video inpainting with a still or per-frame mask."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .director_nodes import SAMPLER_CHOICES, SCHEDULER_CHOICES, _COMMON_MODEL_TOOLTIPS, _resolve_accel
from ..core import runner
from ..core.plan import MAX_FRAMES, ShotSpec, TimelineLayout
from ..io_lib import media_io


def _write_media(folder: Path, images, mask, layout: TimelineLayout, frames: int,
                 grow_px: int, feather_px: int) -> tuple[str, str]:
    # H3 expects a 32-aligned canvas and 17k+5 frames. Repeat the last frame
    # instead of truncating an edit at the end of a non-aligned video.
    count, height, width = images.shape[:3]
    padding = ((0, frames - count), (0, layout.height - height), (0, layout.width - width), (0, 0))
    aligned = (count, height, width) == (frames, layout.height, layout.width)
    mask_rgb = media_io.mask_tensor_to_uint8_rgb(mask, height=height, width=width)
    if not mask_rgb.any():
        raise ValueError("重绘遮罩全黑，请将需要修改的区域标为白色。")
    if mask_rgb.shape[0] == 1:
        still = np.pad(mask_rgb[0], padding[1:], mode="edge")
        mask_path = media_io.save_png(still, folder / "mask.png")
    else:
        if not aligned:
            mask_rgb = np.pad(mask_rgb, padding, mode="edge")
        mask_path = media_io.write_lossless_clip(mask_rgb, folder / "mask.mkv")
    del mask_rgb
    spec = str(mask_path)
    if grow_px:
        spec += f":grow={grow_px}"
    if feather_px:
        spec += f":feather={feather_px}"
    rgb = media_io.tensor_to_uint8_rgb(images)
    if not aligned:
        rgb = np.pad(rgb, padding, mode="edge")
    canvas = media_io.write_lossless_clip(rgb, folder / "canvas.mkv")
    return str(canvas), spec


class TelaProVideoInpaint:
    CATEGORY = "TelaDirectorPro"
    DESCRIPTION = "用 H3 的画布和遮罩局部重绘视频。白色区域重绘，黑色区域保留。接入 audio 可透传原声。"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "AUDIO", "LATENT", "FLOAT", "INT", "STRING")
    RETURN_NAMES = ("images", "audio", "latent", "fps", "frame_count", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                **{key: (kind, {"tooltip": _COMMON_MODEL_TOOLTIPS[key]}) for key, kind in (
                    ("model", "MODEL"), ("clip", "CLIP"), ("video_vae", "VAE"), ("audio_vae", "VAE")
                )},
                "images": ("IMAGE", {"tooltip": "接入原视频帧序列，如导演台 images。输出保持原始帧数和宽高。"}),
                "mask": ("MASK", {"tooltip": "白色重绘，黑色保留，灰色过渡。单张遮罩用于全片，逐帧遮罩需与视频帧数一致。"}),
                "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "描述重绘区域中希望看到的内容。"}),
                "denoise": ("FLOAT", {"default": 0.85, "min": 0.01, "max": 1.0, "step": 0.01,
                                      "tooltip": "较低强度保留更多原画面结构。"}),
                "sampler": (SAMPLER_CHOICES, {"default": "euler"}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 20.0, "step": 0.1}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "原声直接透传。未接时输出等长静音。"}),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5,
                                         "tooltip": "接入原视频 fps，保持音画同步。"}),
                "negative_prompt": ("STRING", {"default": "", "tooltip": "当 CFG 大于 1 时需要填写负面提示词。"}),
                "scheduler": (SCHEDULER_CHOICES, {"default": "default"}),
                "grow_px": ("INT", {"default": 0, "min": 0, "max": 64, "tooltip": "向外扩展白色区域的像素数。"}),
                "feather_px": ("INT", {"default": 0, "min": 0, "max": 64, "tooltip": "扩展后再羽化边缘。"}),
                "diff_diffusion": (["auto", "on", "off"], {"default": "auto", "tooltip": "auto 在软遮罩上自动启用差异扩散。"}),
                "runtime_cfg": ("TELA_PRO_RUNTIME_CFG", {"tooltip": "可设置量化和显存预算。请关闭 Spectral 和 RefVSR。"}),
                "video_options": ("TELA_PRO_VIDEO_OPTIONS", {"tooltip": "可选预览和负面提示词。"}),
            },
        }

    def run(self, model, clip, video_vae, audio_vae, images, mask, prompt,
            denoise=0.85, sampler="euler", steps=8, cfg=1.0, seed=42, audio=None, frame_rate=24.0,
            negative_prompt="", scheduler="default", grow_px=0, feather_px=0, diff_diffusion="auto",
            runtime_cfg=None, video_options=None):
        rt = runtime_cfg or {}
        options = video_options or {}
        if set(options) - {"preview", "negative_prompt"}:
            raise ValueError("视频局部重绘仅支持预览和负面提示词，请断开续写或 ControlNet。")
        if rt.get("upscale") or rt.get("spectral", "off") != "off":
            raise ValueError("视频局部重绘不支持 Spectral 或 TaoMate-RefVSR，请在高级设置中关闭。")
        negative = negative_prompt.strip() or str(options.get("negative_prompt") or "").strip()
        if cfg > 1 and not negative:
            raise ValueError("CFG 大于 1 时，视频局部重绘需要负面提示词。")
        if not 0 < denoise <= 1 or diff_diffusion not in ("auto", "on", "off"):
            raise ValueError("请检查重绘强度 denoise 和差异扩散 diff_diffusion 设置。")
        if images.ndim != 4 or images.shape[-1] != 3 or min(images.shape) < 1:
            raise ValueError("images 需要非空的 RGB 视频帧序列 [帧数, 高, 宽, 3]。")
        count, h, w = images.shape[:3]
        if not 2 <= count <= MAX_FRAMES or not 1 <= frame_rate <= 120:
            raise ValueError(f"视频局部重绘需要 2 到 {MAX_FRAMES} 帧，帧率应在 1 到 120 之间。")
        if mask.ndim not in (2, 3) or min(mask.shape) < 1 or (mask.ndim == 3 and mask.shape[0] not in (1, count)):
            raise ValueError(f"请使用单张遮罩或与视频一致的 {count} 帧遮罩。")

        frames = count + (5 - count) % 17
        layout = TimelineLayout(width=w + (-w % 32), height=h + (-h % 32), ref_max_size=max(h, w),
                                frame_rate=float(frame_rate), continuity_enabled=False, continuity_overlap=0,
                                continuity_mode="off")
        shot = ShotSpec(index=1, prompt=prompt, negative_prompt=negative, frames=frames, continuity=False,
                        task_type="ref2v", audio_mode="none")
        spark, step_cache, thresh, ref_cache = _resolve_accel("spark", "none", rt)
        with TemporaryDirectory(prefix="tela-pro-inpaint-", dir=runner._choose_work_root()) as tmp:
            canvas, spec = _write_media(Path(tmp), images, mask, layout, frames, grow_px, feather_px)
            result, _, latent, fps, _, report = runner.execute_shots(
                [shot], layout, model=model, clip=clip, video_vae_obj=video_vae, audio_vae_obj=audio_vae,
                sampler=sampler, scheduler=scheduler, steps=steps, cfg_scale=cfg, seed=seed, audio_mode="none",
                spark=spark, step_cache=step_cache, step_cache_thresh=thresh, ref_cache=ref_cache,
                vram_budget=rt.get("vram_budget", "auto"), quant=tuple(rt.get("quant") or ()),
                inpaint={"canvas": canvas, "mask": spec, "denoise": denoise},
                extra_options=(f"diff-diffusion={diff_diffusion}",), video_options=video_options,
            )
        if result.shape != (frames, layout.height, layout.width, 3):
            raise RuntimeError("Tela 返回的重绘视频帧数或尺寸与画布不一致。")
        output = result[:count, :h, :w].contiguous()
        if audio is None:
            audio = media_io.join_audios([None], [count], fps=fps)
        report += f"\n视频局部重绘 · denoise={denoise:g} · 输出 {w}×{h} · {count} 帧 @ {fps:g} fps"
        if output.shape != result.shape:
            report += " · images 已裁去补边与补帧，LATENT 保留引擎内部尺寸"
        return output, audio, latent, fps, count, report
