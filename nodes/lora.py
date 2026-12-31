"""Per-LoRA H3 denoising windows and transformer block selection for Tela."""

from __future__ import annotations

import math
import re

from ..io_lib.comfy_bridge import get_model_loras, set_model_loras
from ..io_lib.paths import combo_options, resolve_model_path


def _h3_blocks(value: str) -> str:
    if not value.strip():
        return ""
    parts = []
    for item in value.split(","):
        match = re.fullmatch(r"([0-9]+)(?:\s*\.\.\s*([0-9]+))?", item.strip())
        if not match:
            raise ValueError("blocks 请填写 H3 层号或连续范围，例如 0..9,15,20..29。")
        start = int(match[1])
        end = int(match[2]) if match[2] else start
        if not 0 <= start <= end <= 49:
            raise ValueError("H3 blocks 层号为 0 到 49，范围起点不能大于终点。")
        parts.append(str(start) if start == end else f"{start}..{end}")
    return ",".join(parts)


class TelaProLoRAAdvanced:
    CATEGORY = "TelaDirectorPro"
    DESCRIPTION = (
        "接在模型加载器与 Tela Pro 的 model 之间，可串联多个 LoRA。"
        "由 Tela 加载权重，仅作用于 Tela H3 节点。限制 sigma 或层号需要 Tela v0.6.3 及以上。"
    )
    FUNCTION = "apply"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "接 H3 模型或上一个 LoRA 节点的 MODEL 输出。"}),
            "lora_name": combo_options("loras", (), include_none=True, tooltip="选择 models/loras 下的文件。none 直接传递模型。"),
            "strength_model": ("FLOAT", {
                "default": 1.0, "min": -20.0, "max": 20.0, "step": 0.01,
                "tooltip": "只调节本节点的 LoRA 强度。0 关闭本节点。",
            }),
            "sigma_min": ("FLOAT", {
                "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "噪声下限。采样通常从 1 降到 0，调高下限会提前停用这个 LoRA。",
            }),
            "sigma_max": ("FLOAT", {
                "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "噪声上限。调低上限会推迟启用。0 到 1 表示全程生效，区间包含两端。",
            }),
            "blocks": ("STRING", {
                "default": "", "multiline": False,
                "tooltip": "可选 H3 层号 0 到 49，例如 0..9,15,20..29。留空全程加载完整 LoRA，限制 sigma 时默认选中 0..49 层。",
            }),
        }}

    @classmethod
    def IS_CHANGED(cls, model=None, lora_name="none", strength_model=1.0, **kwargs):
        if not lora_name or lora_name == "none" or strength_model == 0:
            return None
        path = resolve_model_path("loras", lora_name)
        stat = path.stat()
        return str(path), stat.st_size, stat.st_mtime_ns

    def apply(self, model, lora_name, strength_model=1.0, sigma_min=0.0, sigma_max=1.0, blocks=""):
        if not lora_name or lora_name == "none" or strength_model == 0:
            return (model,)
        if not math.isfinite(strength_model) or not -20 <= strength_model <= 20:
            raise ValueError("LoRA 强度 strength_model 必须在 -20 到 20 之间。")
        if not 0 <= sigma_min <= sigma_max <= 1:
            raise ValueError("LoRA 噪声范围应满足 0 ≤ sigma_min ≤ sigma_max ≤ 1。")
        mask = _h3_blocks(blocks)
        path = resolve_model_path("loras", lora_name)
        spec = f"{path}:{strength_model:.12g}:branch"
        if sigma_min != 0 or sigma_max != 1:
            spec += f":sigma={sigma_min:.12g}..{sigma_max:.12g}"
            # Non-block H3 weights can be folded once at load time and cannot switch per step.
            mask = mask or "0..49"
        if mask:
            spec += f":blocks={mask}"

        # Tela reads the file itself. Only the cloned MODEL branch carries this request.
        output = model.clone()
        set_model_loras(output, (*get_model_loras(model), spec))
        return (output,)
