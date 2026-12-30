"""Small chainable settings nodes. Video tensors stay outside the worker manifest."""

from __future__ import annotations

from ..core.continuation import Extension


VIDEO_OPTIONS = ("TELA_PRO_VIDEO_OPTIONS", {
    "tooltip": "可选，串联音画续写、ControlNet、实时预览或负面提示词。",
})


class _VideoOption:
    CATEGORY = "TelaDirectorPro"
    FUNCTION = "build"
    RETURN_TYPES = ("TELA_PRO_VIDEO_OPTIONS",)
    RETURN_NAMES = ("video_options",)


class TelaProExtend(_VideoOption):
    DESCRIPTION = ("原生音画续写。可接已有视频为第一段提供上下文，或让导演台中勾选衔接的各段使用上一段结尾。"
                   "latent 模式直接传递上段潜变量，省去片尾重编码。只输出新增内容。")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (["locked", "soft", "off", "latent"], {
                    "tooltip": "locked 锁定片尾，soft 柔性引导且可搭配二采。latent 在导演台各段间传递原生音画潜变量（Tela ≥ 0.6.0）。off 关闭。",
                }),
                "carry_frames": ("INT", {
                    "default": 39, "min": 5, "max": 362, "step": 17,
                    "tooltip": "取片尾作为上下文，不占新片时长。带声锁定按 39、90、141… 帧向下对齐。",
                }),
                "include_audio": ("BOOLEAN", {
                    "default": True, "tooltip": "源片有音轨时同时延续声音。关闭时仅使用画面。",
                }),
            },
            "optional": {
                "source_video": ("VIDEO", {"tooltip": "可接 Load Video。留空时从导演台第二组开始续写。"}),
                "source_images": ("IMAGE", {"tooltip": "或接上一节点的 images 画面批次，按 24 fps 读取。"}),
                "source_audio": ("AUDIO", {"tooltip": "可选，与 source_images 配套使用。"}),
                "video_options": VIDEO_OPTIONS,
                "prefix_noise_aug": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 0.5, "step": 0.01,
                    "tooltip": "仅用于 locked / latent。对锁定片尾的引导加噪，减轻重复续写的累积偏差。0 关闭，可试 0.05。需 Tela ≥ 0.6.0。",
                }),
            },
        }

    def build(self, mode="locked", carry_frames=39, include_audio=True,
              source_video=None, source_images=None, source_audio=None, video_options=None, prefix_noise_aug=0.0):
        opts = dict(video_options or {})
        if mode == "off":
            return (opts,)
        if "extend" in opts:
            raise ValueError("请只连接一个音画续写节点。")
        if mode not in ("locked", "soft", "latent") or not 5 <= carry_frames <= 362:
            raise ValueError("请检查续写模式及片尾帧数。")
        if not 0 <= prefix_noise_aug <= 0.5:
            raise ValueError("prefix_noise_aug 需在 0 到 0.5 之间。")
        if mode == "soft" and prefix_noise_aug:
            raise ValueError("soft 不锁定片尾，请将 prefix_noise_aug 设为 0。")
        if source_video is not None and source_images is not None:
            raise ValueError("续写的 source_video 和 source_images 只接其中一个。")
        if source_audio is not None and source_images is None:
            raise ValueError("source_audio 需搭配 source_images，source_video 会直接读取内置音轨。")
        source = source_images if source_video is None else source_video
        opts["extend"] = Extension(mode, carry_frames, include_audio, source, source_audio, prefix_noise_aug)
        return (opts,)


class TelaProPreview(_VideoOption):
    DESCRIPTION = "在 ComfyUI 的采样进度中显示 Tela 当前画面。无需另接解码器。"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"preview": (["linear", "on", "off"], {
                "default": "linear",
                "tooltip": "linear 快速预览，无需下载模型。on 使用引擎自动预览，可能下载 TAEH3。off 只显示进度。",
            })},
            "optional": {"video_options": VIDEO_OPTIONS},
        }

    def build(self, preview="linear", video_options=None):
        return ({**(video_options or {}), "preview": preview},)


class TelaProNegativePrompt(_VideoOption):
    DESCRIPTION = "H3 视频在 CFG 大于 1 时需要负面提示词。已有分段负面词优先。"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"negative_prompt": ("STRING", {"default": "", "multiline": True})},
            "optional": {"video_options": VIDEO_OPTIONS},
        }

    def build(self, negative_prompt, video_options=None):
        return ({**(video_options or {}), "negative_prompt": negative_prompt.strip()},)
