"""TaoMate-RefVSR video upscaling via Tela's native two-stage H3 pipeline."""

from __future__ import annotations

from ..io_lib.paths import combo_options, resolve_model_path


def upscale_inputs() -> dict:
    return {
        "refvsr_upsampler": combo_options(
            "latent_upscale_models", (), include_none=True,
            tooltip="TaoMate-RefVSR 视频放大 2×。选择 upsampler.safetensors 并配套选择下方 LoRA。"
                    "仅接一路参考视频时，Tela 会直接放大该视频，跳过第一阶段生成。",
        ),
        "refvsr_adapter": combo_options(
            "loras", (), include_none=True,
            tooltip="选择同一套 TaoMate-RefVSR 的 adapter.safetensors。搭配 MiniMax-H3 Ref2VA 底模，"
                    "自动按强度 1.0 加载，无需再用 LoRA 加载器接入该文件。",
        ),
        "refvsr_steps": ("INT", {
            "default": 2, "min": 1, "max": 2,
            "tooltip": "放大后的 Euler 细化步数。默认 2 步，选 1 步可减少计算量。",
        }),
        "refvsr_denoise": ("FLOAT", {
            "default": 0.5, "min": 0.01, "max": 1.0, "step": 0.01,
            "tooltip": "放大后细化时的起始 sigma。默认 0.5，值越小越贴近原片。",
        }),
    }


def upscale_options(
    refvsr_upsampler: str = "none",
    refvsr_adapter: str = "none",
    refvsr_steps: int = 2,
    refvsr_denoise: float = 0.5,
) -> tuple[str, ...]:
    if refvsr_upsampler == refvsr_adapter == "none":
        return ()
    if "none" in (refvsr_upsampler, refvsr_adapter):
        raise ValueError(
            "TaoMate-RefVSR 需要同时选择 latent_upscale_models 下的 upsampler.safetensors "
            "和 loras 下的配套 adapter.safetensors。两项都选 none 可关闭放大。"
        )
    if refvsr_steps not in (1, 2):
        raise ValueError("refvsr_steps 只支持 1 或 2 步。")
    if not 0 < refvsr_denoise <= 1:
        raise ValueError("refvsr_denoise 必须大于 0 且不超过 1。")

    upsampler = resolve_model_path("latent_upscale_models", refvsr_upsampler)
    adapter = resolve_model_path("loras", refvsr_adapter)
    # Explicit :steps also makes Tela reject a non-RefVSR latent upsampler.
    return (
        f"lora={adapter}:1.0",
        f"latent-upscaler={upsampler}:x2:denoise={refvsr_denoise:g}:steps={int(refvsr_steps)}",
    )


def validate_upscale(
    options: tuple[str, ...], *, spectral: str = "off", swap_enabled: bool = False,
    facefix: bool = False, image: bool = False, tail_guide: bool = False,
) -> None:
    if not any(opt.startswith("latent-upscaler=") for opt in options):
        return
    if spectral != "off":
        raise ValueError("TaoMate-RefVSR 与 Spectral 不能同时启用，请将 spectral 设为 off。")
    if swap_enabled:
        raise ValueError("TaoMate-RefVSR 与人物替换（Swap / remake）不能同时启用。")
    if facefix or image:
        raise ValueError("请仅将启用 TaoMate-RefVSR 的设置连接到视频生成节点，Image 和 FaceFix 需单独配置。")
    # Tela treats a single video guide as a clip to upscale, skipping generation.
    if tail_guide:
        raise ValueError("TaoMate-RefVSR 会直接放大上一段尾部视频，请将多段衔接从 tail_guide 改为 last_frame 或 off。")
