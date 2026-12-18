"""Ideogram 4.6 dev image generation and editing with Tela's native model loaders."""

from __future__ import annotations

import math

from .runtime_nodes import VRAM_CHOICES
from ..core.runner import execute_image_render
from ..io_lib.paths import MISSING_MARKER, combo_options, resolve_model_path


_WEIGHTS = {
    "diffusion_models": ("ideogram_4.6_int8_convrot", "ideogram_4.6_bf16"),
    "text_encoders": ("qwen3vl_8b_int8_convrot", "qwen3vl_8b_bf16"),
    "vae": ("flux2-vae", "flux2_vae"),
}


def _weight_input(category: str, tooltip: str):
    names = _WEIGHTS[category]
    choices, meta = combo_options(category, names, tooltip=tooltip)
    # Avoid silently selecting a different model family in an H3 installation.
    if not any(name in meta["default"].lower() for name in names):
        if MISSING_MARKER not in choices:
            choices.insert(0, MISSING_MARKER)
        meta["default"] = MISSING_MARKER
    return choices, meta


def _weight_path(category, name):
    if not name or name == MISSING_MARKER:
        raise FileNotFoundError(f"请在 models/{category} 中选择 Ideogram 4.6 配套权重，例如 {_WEIGHTS[category][0]}.safetensors。")
    return resolve_model_path(category, name)


def _check_size(width, height, label):
    lo, hi = sorted((width, height))
    if lo < 256 or hi > 8192 or hi > lo * 6 or width * height > 4096**2:
        raise ValueError(f"Ideogram {label}尺寸 {width}×{height} 超出限制。单边 256–8192，面积不超过 4096²，长短边之比不超过 6。")


def _check_inputs(width, height, refs, canvas, mask, denoise, facefix):
    if not 0 < denoise <= 1:
        raise ValueError("Ideogram denoise 必须大于 0 且不超过 1。")
    if facefix and (canvas is None or mask is None):
        raise ValueError("Ideogram FaceFix 需要同时接入 canvas_image 和 mask。")
    if canvas is None and (mask is not None or denoise < 1):
        raise ValueError("使用 mask 或将 denoise 设为小于 1 时，需要接入 canvas_image。")
    if canvas is not None and (canvas.ndim != 4 or canvas.shape[0] != 1):
        raise ValueError("canvas_image 只能接入一张画布。")
    if mask is not None and mask.ndim >= 3 and mask.shape[0] != 1:
        raise ValueError("mask 只能接入一张遮罩。")
    if width or height:
        if width % 16 or height % 16 or not width or not height:
            raise ValueError("Ideogram 宽高需同时设为 0，或同时设为 16 的正整数倍。")
        _check_size(width, height, "输出")
    elif canvas is not None:
        h, w = canvas.shape[1:3]
        _check_size(round(w / 16) * 16, round(h / 16) * 16, "画布")

    # Match v0.5.24 snap_reference_size() and the total 32×32 reference token budget.
    count = tokens = 0
    for image in refs:
        batch, h, w, _ = image.shape
        if min(batch, h, w) < 1:
            raise ValueError("Ideogram 参考图不能为空。")
        scale = min(1.0, math.sqrt(4096**2 / (h * w)))
        rw, rh = int(w * scale) // 32, int(h * scale) // 32
        _check_size(rw * 32, rh * 32, "参考图")
        count += batch
        tokens += batch * rw * rh
    if count > 9:
        raise ValueError("Pro 图像节点最多接入 9 张参考图，含批次内图片。")
    if tokens > 20480:
        raise ValueError(f"Ideogram 参考图共需 {tokens} 个 token，上限 20480。请缩小图片或减少张数。")


class TelaProIdeogram:
    CATEGORY = "TelaDirectorPro"
    DESCRIPTION = "用 Tela 原生 Ideogram 4.6 dev 文生图、多图参考编辑或遮罩重绘。直接选择模型文件，使用无 CFG 的 Euler 采样。"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")

    @classmethod
    def INPUT_TYPES(cls):
        side = {
            "default": 0, "min": 0, "max": 8192, "step": 16,
            "tooltip": "宽高都设为 0 时，按画布或第一张参考图确定尺寸，纯文生图默认 1024×1024。手动设置需为 16 的倍数且不小于 256。",
        }
        return {
            "required": {
                "checkpoint": _weight_input("diffusion_models", "选择 Ideogram 4.6 dev INT8-ConvRot 或 BF16 模型。"),
                "text_encoder": _weight_input("text_encoders", "选择 Qwen3-VL-8B INT8-ConvRot 或 BF16。H3 的 32B 权重与此模型不兼容。"),
                "vae": _weight_input("vae", "选择配套的 32 通道 Flux.2 VAE（flux2-vae.safetensors）。"),
                "width": ("INT", side.copy()),
                "height": ("INT", side.copy()),
                "steps": ("INT", {"default": 12, "min": 1, "max": 100}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "描述画面或编辑要求。多图可用 first image、second image 指代。"}),
                "snapback": (["on", "off"], {
                    "default": "on",
                    "tooltip": "未接画布且输出和首张参考图同尺寸时，on 可保留原图未改动区域。整体换景或重新布光时选 off。",
                }),
                "vram_budget": (VRAM_CHOICES, {"default": "auto"}),
            },
            "optional": {
                "picture_1": ("IMAGE", {"tooltip": "参考图，支持批次。三个端口合计最多 9 张。"}),
                "picture_2": ("IMAGE",),
                "picture_3": ("IMAGE",),
                "canvas_image": ("IMAGE", {"tooltip": "接入一张底图做图生图或局部重绘。"}),
                "mask": ("MASK", {"tooltip": "白色区域重绘，黑色区域保留。需要接入画布。"}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 1.0, "step": 0.01,
                                      "tooltip": "接入画布后可降低重绘强度。不接画布时保持 1。"}),
                "facefix": ("BOOLEAN", {"default": False, "tooltip": "裁剪遮罩区域进行局部精修后贴回。需要画布和遮罩。"}),
            },
        }

    def run(
        self, checkpoint, text_encoder, vae, width, height, steps, seed, prompt, snapback, vram_budget,
        picture_1=None, picture_2=None, picture_3=None, canvas_image=None, mask=None, denoise=1.0, facefix=False,
    ):
        refs = tuple(t for t in (picture_1, picture_2, picture_3) if t is not None)
        _check_inputs(width, height, refs, canvas_image, mask, denoise, facefix)
        return execute_image_render(
            model=_weight_path("diffusion_models", checkpoint),
            clip=_weight_path("text_encoders", text_encoder), vae_obj=_weight_path("vae", vae),
            family="ideogram4", snapback=snapback, facefix=facefix, vram_budget=vram_budget,
            width=width, height=height, steps=steps, seed=seed, prompt=prompt,
            ref_images=refs, canvas_image=canvas_image, mask_image=mask, denoise=denoise,
        )
