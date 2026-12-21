"""Runtime check, Swap Pins switch, and advanced Runtime Settings with full parameter tooltips."""

from __future__ import annotations

import os

from .upscale import upscale_inputs, upscale_options
from ..core.spectral import spectral_option
from ..io_lib.media_tools import media_tool_status
from ..runtime.installer import check_runtime_status, install_runtime

VRAM_CHOICES = ["auto", "24gb", "16gb", "12gb", "8gb", "6gb", "4gb", "3gb"]
ATTENTION_CHOICES = ["spark", "default", "dense"]
STEP_CACHE_CHOICES = ["off", "tea", "taylor", "reuse", "reuse+tea", "reuse+taylor", "liteca"]


class TelaProCheckRuntime:
    CATEGORY = "TelaDirectorPro"
    DESCRIPTION = "检查 NVIDIA 显卡、CUDA 驱动与 Tela 运行时，可从官方 GitHub 安装引擎。分别显示 FFmpeg 和 FFprobe 状态，媒体工具仅检测，不影响 runtime_ready。"
    FUNCTION = "check"
    RETURN_TYPES = ("BOOLEAN", "STRING")
    RETURN_NAMES = ("runtime_ready", "status")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "auto_install": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "本地未检测到 Tela 运行时时，自动从 sfumato-ai/tela 官方发布页下载并解压到插件 .runtime/ 目录。",
                }),
                "cuda_variant": (["auto", "cu128", "cu134"], {
                    "default": "auto",
                    "tooltip": "选择 CUDA 编译版本：auto 根据驱动自动选择（CUDA 13.0+ 用 cu134，否则 cu128）。",
                }),
                "version": ("STRING", {
                    "default": "latest",
                    "tooltip": "要安装的 Tela 版本号：填 latest 安装最新版，也可填 v0.5.26。自动安装开启时，明确指定版本会切换至该版本。",
                }),
            },
            "optional": {
                "upgrade": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "开启 auto_install 和 upgrade 后，联网检查并激活指定版本，即使当前运行时已就绪。升级后可关闭。",
                }),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **_kwargs):
        return float("nan")

    def check(self, auto_install=True, cuda_variant="auto", version="latest", upgrade=False):
        st = check_runtime_status()
        version = version.strip() or "latest"
        switch = version != "latest" and version.lstrip("v") != str(st.get("version")).lstrip("v")
        if auto_install and (upgrade or switch or not st["runtime_ready"]):
            if os.environ.get("TELA_EXECUTABLE"):
                st["status"] += " | TELA_EXECUTABLE 已指定外部运行时，未执行安装或切换。"
            else:
                try:
                    install_runtime(
                        version=version,
                        cuda_variant=None if cuda_variant == "auto" else cuda_variant,
                        upgrade=upgrade,
                    )
                    st = check_runtime_status()
                except Exception as exc:
                    st["status"] = f"Tela 安装失败: {exc} | {st['status']}"
                    st["runtime_ready"] = False
        message = f"{st['status']} | {media_tool_status()}"
        return {"ui": {"text": [message]}, "result": (bool(st["runtime_ready"]), message)}


class TelaProSwapPins:
    """人物替换 Pins 开关节点（启用/禁用）：可随时接上或断开，用于 Ref2V 人物替换锁帧。"""

    CATEGORY = "TelaDirectorPro"
    DESCRIPTION = "独立的人物替换（Swap / Pins）开关。接入 Ref2V 或 Director 后会接管所有分段的人物替换开关；断开则恢复逐段控制。"
    FUNCTION = "build"
    RETURN_TYPES = ("TELA_PRO_PINS",)
    RETURN_NAMES = ("pins_cfg",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "enabled": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "总开关：True=开启人物替换（remake=on + pins）；False=禁用人物替换（按普通 Ref2V 参考生视频执行）。",
                }),
                "pins": ("STRING", {
                    "default": "",
                    "tooltip": "可选锁帧索引（纯人物替换请留空！）。仅当你额外传了已经融合好背景的定妆关键帧图时才填：如 '0' 锁第0帧，或 'none,0' 表示第1张人物图不锁、第2张定妆照锁第0帧。",
                }),
                "keyframe_until": ("FLOAT", {
                    "default": 0.9,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "关键帧锁定释放的 sigma 阈值（默认 0.9 表示高噪阶段放行引导，仅在前段约束画面结构）。",
                }),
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
    DESCRIPTION = "可选的高级底层参数面板，用于覆盖显存上限、步间缓存阈值、量化精度（W4A8/NVFP4/INT8）、Spectral 和 TaoMate 视频放大。不接则使用主节点默认配置。"
    FUNCTION = "build"
    RETURN_TYPES = ("TELA_PRO_RUNTIME_CFG",)
    RETURN_NAMES = ("runtime_cfg",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "attention": (ATTENTION_CHOICES, {
                    "default": "spark",
                    "tooltip": "注意力计算模式：spark=稀疏注意力（长视频提速明显）；default=跟随模型默认；dense=全量密集注意力。",
                }),
                "step_cache": (STEP_CACHE_CHOICES, {
                    "default": "off",
                    "tooltip": "liteca 推荐 10 步以上的 Euler、DPM++ 2M 等确定性采样。tea/taylor 支持阈值。Spectral 优先于缓存。",
                }),
                "step_cache_thresh": ("FLOAT", {
                    "default": 0.25,
                    "min": 0.05,
                    "max": 0.80,
                    "step": 0.05,
                    "tooltip": "TeaCache / Taylor 触发阈值（不影响 LiteCa）：越大跳过越多、速度越快但细节可能略降；25步推荐 0.30，8~12步推荐 0.15~0.22。",
                }),
                "ref_cache": (["off", "auto", "dna"], {
                    "default": "off",
                    "tooltip": "参考 token KV 复用加速：auto=参考占比>=35%时自动开启 DnA 缓存；dna=强制开启；off=关闭。",
                }),
                "vram_budget": (VRAM_CHOICES, {
                    "default": "auto",
                    "tooltip": "限制 Tela 占用的显存上限（如 12gb / 8gb / 6gb），显存不足时自动流式换出层权重；32GB显卡建议 auto。",
                }),
                "custom_vram_budget": ("STRING", {
                    "default": "",
                    "tooltip": "自定义精确显存上限（如 7230mb 或 18gb），填写后会覆盖上方下拉框。",
                }),
            },
            "optional": {
                "quant_dit": (["auto", "int8", "w4a8", "nvfp4", "nvfp4a8", "bf16", "w4a4"], {
                    "default": "auto",
                    "tooltip": "DiT 主模型运行时精度：auto=自动；w4a8=通用省显存；nvfp4/nvfp4a8=50系Blackwell高速；int8/bf16=高精度。",
                }),
                "quant_attn": (["auto", "fp8", "fp4", "int8"], {
                    "default": "auto",
                    "tooltip": "Attention 计算量化精度（fp8 在 40/50 系最快，auto 自动选择）。",
                }),
                "quant_text": (["auto", "w4a8", "nvfp4a8", "int8", "bf16", "int4", "w4a16", "nvfp4"], {
                    "default": "auto",
                    "tooltip": "Qwen3-VL 文本编码器精度。int4 / w4a8 直接使用预量化权重，w4a16 从 INT8 重新打包。",
                }),
                "quant_vae_enc": (["auto", "int8", "fp16"], {
                    "default": "auto", "tooltip": "H3 视频 VAE 编码精度，须与连接的 VAE 权重匹配。",
                }),
                "quant_vae_dec": (["auto", "int8", "int8:bf16", "int4", "fp16"], {
                    "default": "auto", "tooltip": "视频 VAE 解码精度。fp16 需要 FP16 VAE，int4 需要兼容的 GPU。",
                }),
                "spectral": (["off", "on", "speed"], {
                    "default": "off",
                    "tooltip": "on 在前几步降低生成画面分辨率，speed 也会缩小密集参考素材。不能与换人、画布重绘、FaceFix 或潜空间放大合用。",
                }),
                **upscale_inputs(),
                "spectral_delta": ("FLOAT", {
                    "default": 0.01, "min": 0.000001, "max": 0.999999, "step": 0.001, "round": 0.000001,
                    "tooltip": "Spectral 自动模式的噪声阈值，默认 0.01。Tela v0.5.26 起上限为 0.25，固定步表不受影响。",
                }),
                "spectral_min_scale": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Spectral 自动模式的最小边长比例。0 由引擎选择，0.65 表示从约 65% 的边长起步。",
                }),
                "spectral_schedule": ("STRING", {
                    "default": "", "dynamicPrompts": False,
                    "tooltip": "留空使用自动模式。输入 0.65@0,1.0@2 可在第 2 步恢复全尺寸，也支持潜空间高x宽@步号。填写后覆盖 delta 和 min_scale，需将 spectral 设为 on 或 speed。",
                }),
            },
        }

    def build(
        self,
        attention, step_cache, step_cache_thresh, ref_cache,
        vram_budget, custom_vram_budget,
        quant_dit="auto", quant_attn="auto", quant_text="auto",
        quant_vae_enc="auto", quant_vae_dec="auto", spectral="off",
        refvsr_upsampler="none", refvsr_adapter="none", refvsr_steps=2, refvsr_denoise=0.5,
        spectral_delta=0.01, spectral_min_scale=0.0, spectral_schedule="",
    ):
        quant = []
        if quant_dit != "auto":
            quant.append(f"dit={quant_dit}")
        if quant_attn != "auto":
            quant.append(f"attn={quant_attn}")
        if quant_text != "auto":
            quant.append(f"text={quant_text}")
        if quant_vae_enc != "auto":
            quant.append(f"vae-video-enc={quant_vae_enc}")
        if quant_vae_dec != "auto":
            quant.append(f"vae-video-dec={quant_vae_dec}")
        spark_val = "on" if attention == "spark" else ("off" if attention == "dense" else "default")
        return ({
            "spark": spark_val,
            "step_cache": step_cache,
            "step_cache_thresh": float(step_cache_thresh),
            "vram_budget": custom_vram_budget.strip() or vram_budget,
            "ref_cache": ref_cache,
            "quant": tuple(quant),
            "spectral": spectral_option(spectral, spectral_delta, spectral_min_scale, spectral_schedule),
            "upscale": upscale_options(refvsr_upsampler, refvsr_adapter, refvsr_steps, refvsr_denoise),
        },)
