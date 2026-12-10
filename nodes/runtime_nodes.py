"""Runtime check & optional Character Swap Pins node."""

from __future__ import annotations

from ..runtime.installer import check_runtime_status, install_runtime

VRAM_CHOICES = ["auto", "24gb", "16gb", "12gb", "8gb", "6gb", "4gb", "3gb"]
ATTENTION_CHOICES = ["spark", "default", "dense"]
STEP_CACHE_CHOICES = ["off", "tea", "taylor", "reuse", "reuse+tea", "reuse+taylor"]


class TelaProCheckRuntime:
    CATEGORY = "TelaDirectorPro"
    FUNCTION = "check"
    RETURN_TYPES = ("BOOLEAN", "STRING")
    RETURN_NAMES = ("runtime_ready", "status")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "auto_install": ("BOOLEAN", {"default": True, "tooltip": "Auto download official sfumato-ai/tela binary if missing."}),
                "cuda_variant": (["auto", "cu128", "cu134"], {"default": "auto"}),
                "version": ("STRING", {"default": "latest"}),
            }
        }

    @classmethod
    def IS_CHANGED(cls, **_kwargs):
        return float("nan")

    def check(self, auto_install=True, cuda_variant="auto", version="latest"):
        st = check_runtime_status()
        if not st["runtime_ready"] and auto_install:
            try:
                install_runtime(
                    version=version.strip() or "latest",
                    cuda_variant=None if cuda_variant == "auto" else cuda_variant,
                )
                st = check_runtime_status()
            except Exception as exc:
                return {"ui": {"text": [f"Install failed: {exc}"]}, "result": (False, f"Install failed: {exc}")}
        return {"ui": {"text": [st["status"]]}, "result": (bool(st["runtime_ready"]), st["status"])}


class TelaProSwapPins:
    """人物替换 Pins 开关节点（启用/禁用）：可随时接上或断开，用于 Ref2V 人物替换锁帧。"""

    CATEGORY = "TelaDirectorPro"
    FUNCTION = "build"
    RETURN_TYPES = ("TELA_PRO_PINS",)
    RETURN_NAMES = ("pins_cfg",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "enabled": ("BOOLEAN", {"default": True, "tooltip": "启用=开启人物替换模式(remake/pins)；禁用=普通参考生视频"}),
                "pins": ("STRING", {"default": "none,0", "tooltip": "关键帧索引：如 0 或 none,0（最后一张图锁定第0帧）"}),
                "keyframe_until": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "关键帧锁定释放的 sigma 阈值"}),
            }
        }

    def build(self, enabled, pins, keyframe_until):
        return ({
            "enabled": bool(enabled),
            "pins": (pins or "").strip() if enabled else "",
            "keyframe_until": float(keyframe_until),
        },)


class TelaProRuntimeSettings:
    """可选：Tela 引擎高级设置（注意力/StepCache/RefCache/显存/量化精度）。"""

    CATEGORY = "TelaDirectorPro"
    FUNCTION = "build"
    RETURN_TYPES = ("TELA_PRO_RUNTIME_CFG",)
    RETURN_NAMES = ("runtime_cfg",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "attention": (ATTENTION_CHOICES, {"default": "spark"}),
                "step_cache": (STEP_CACHE_CHOICES, {"default": "off", "tooltip": "多步加速缓存（25步推荐 tea + 0.30）"}),
                "step_cache_thresh": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 0.80, "step": 0.05}),
                "ref_cache": (["off", "auto", "dna"], {"default": "off", "tooltip": "参考 token KV 复用加速（Ref2V 推荐 auto）"}),
                "vram_budget": (VRAM_CHOICES, {"default": "auto"}),
                "custom_vram_budget": ("STRING", {"default": ""}),
            },
            "optional": {
                "quant_dit": (["auto", "int8", "w4a8", "nvfp4", "nvfp4a8", "bf16"], {"default": "auto"}),
                "quant_attn": (["auto", "fp8", "fp4", "int8"], {"default": "auto"}),
                "quant_text": (["auto", "w4a8", "nvfp4a8", "int8", "bf16"], {"default": "auto"}),
            },
        }

    def build(
        self,
        attention, step_cache, step_cache_thresh, ref_cache,
        vram_budget, custom_vram_budget,
        quant_dit="auto", quant_attn="auto", quant_text="auto",
    ):
        quant = []
        if quant_dit != "auto":
            quant.append(f"dit={quant_dit}")
        if quant_attn != "auto":
            quant.append(f"attn={quant_attn}")
        if quant_text != "auto":
            quant.append(f"text={quant_text}")
        spark_val = "on" if attention == "spark" else ("off" if attention == "dense" else "default")
        return ({
            "spark": spark_val,
            "step_cache": step_cache,
            "step_cache_thresh": float(step_cache_thresh),
            "vram_budget": custom_vram_budget.strip() or vram_budget,
            "ref_cache": ref_cache,
            "quant": tuple(quant),
        },)
