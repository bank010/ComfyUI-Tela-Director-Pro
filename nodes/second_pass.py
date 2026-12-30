"""Optional MiniMax-H3 two-stage sampling for the multi-shot Director."""

from __future__ import annotations

from ..core.plan import SecondPass
from ..io_lib.paths import list_models, resolve_model_path


class TelaProSecondPass:
    CATEGORY = "TelaDirectorPro"
    DESCRIPTION = "接到多段导演台的 second_pass。每段使用 Tela 原生二采，导演台宽高始终是成片尺寸。"
    FUNCTION = "build"
    RETURN_TYPES = ("TELA_PRO_SECOND_PASS",)
    RETURN_NAMES = ("second_pass",)

    @classmethod
    def INPUT_TYPES(cls):
        models = list_models("latent_upscale_models")
        preferred = next((m for m in models if "h3" in m.lower()), "none")
        return {
            "required": {
                "mode": (["split", "refine", "same_size", "off"], {
                    "default": "split",
                    "tooltip": "split 分段采样，总步数不变。refine 一采完成后放大再降噪。same_size 原尺寸再降噪。off 关闭。",
                }),
                "upscaler": (["none", *models], {
                    "default": preferred,
                    "tooltip": "在 models/latent_upscale_models 选择 H3 潜空间放大模型。same_size 和 off 忽略此项。",
                }),
                "lowres_scale": ("FLOAT", {
                    "default": 0.6, "min": 0.5, "max": 0.95, "step": 0.01,
                    "tooltip": "一采边长相对成片的比例，自动对齐 32 像素。0.6 表示约 60%。原尺寸模式忽略此项。",
                }),
                "second_steps": ("INT", {
                    "default": 2, "min": 1, "max": 100,
                    "tooltip": "二采步数。split 从总步数中分配，例如导演台 12 步、此处 6 步即 6+6。其余模式为额外步数。",
                }),
                "denoise": ("FLOAT", {
                    "default": 0.5, "min": 0.01, "max": 1.0, "step": 0.01,
                    "tooltip": "仅 refine 和 same_size 生效。越低越贴近一采画面。split 沿用原噪声日程。",
                }),
            },
            "optional": {
                "spark_warmup": ("FLOAT", {
                    "default": -1.0, "min": -1.0, "max": 1.0, "step": 0.05,
                    "tooltip": "仅调整二采的 Spark 预热比例。-1 沿用引擎设置，0 关闭预热，1 全程密集注意力。自定义比例需 Tela v0.6.0 或更高版本。",
                }),
            },
        }

    def build(self, mode, upscaler="none", lowres_scale=0.6, second_steps=2, denoise=0.5, spark_warmup=-1.0):
        if mode == "off":
            return (None,)
        if mode not in ("split", "refine", "same_size"):
            raise ValueError("未知二采模式，请选择 split、refine、same_size 或 off。")
        if not 1 <= second_steps <= 100 or not 0 < denoise <= 1 or not 0.5 <= lowres_scale < 1:
            raise ValueError("请检查二采步数、降噪强度和一采比例。")
        if spark_warmup != -1 and not 0 <= spark_warmup <= 1:
            raise ValueError("二采 spark_warmup 请填 -1（沿用引擎设置）或 0 到 1 之间的比例。")
        path = None
        if mode != "same_size":
            if upscaler == "none":
                raise ValueError("请在二采节点选择 H3 放大模型，或切换到无需模型的 same_size。")
            path = resolve_model_path("latent_upscale_models", upscaler)
            # Only inspect the header. A TaoMate checkpoint changes the meaning of a video guide.
            from safetensors import safe_open

            with safe_open(str(path), framework="pt", device="cpu") as weights:
                keys = weights.keys()
                if any(k.startswith("spatial_residual.") for k in keys):
                    raise ValueError("TaoMate-RefVSR 请使用 Runtime Settings，二采节点需要 H3 放大模型。")
                if ("conv_in.weight" not in keys or
                        weights.get_slice("conv_in.weight").get_shape()[1:] != [24, 3, 3, 3]):
                    raise ValueError(f"{path.name} 不是 H3 3D 潜空间放大模型。")
        return (SecondPass(mode, path, lowres_scale, second_steps, denoise, spark_warmup),)
