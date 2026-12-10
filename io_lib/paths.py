"""ComfyUI model path resolution & weight defaults (independent of Mie-Tela / AIMixer)."""

from __future__ import annotations

from pathlib import Path

MISSING_MARKER = "(未找到模型)"

DEFAULT_TEXT_ENCODER_CANDIDATES = (
    "qwen3vl_32b_minimax_h3_nvfp4_awq",
    "qwen3vl_32b_minimax_h3_int4",
    "qwen3vl_32b_minimax_h3_int8_convrot",
    "minimax_h3",
)
DEFAULT_VIDEO_VAE_CANDIDATES = (
    "minimax_h3_video_vae_int8_convrot",
    "minimax_h3_video_vae_fp16",
)
DEFAULT_AUDIO_VAE_CANDIDATES = (
    "minimax_h3_audio_vae_fp32",
    "audio_vae",
)
DEFAULT_CKPT_CANDIDATES = (
    "minimax-h3-ref2va-nvfp4",
    "minimax-h3-ref2va-int4",
    "minimax_h3_ref2va_int8_convrot",
    "ref2va",
    "_tela",
)


def list_models(category: str) -> list[str]:
    try:
        import folder_paths
        return list(folder_paths.get_filename_list(category) or [])
    except Exception:
        return []


def combo_options(category: str, preferred: tuple[str, ...], *, include_none: bool = False, **extra):
    names = list_models(category)
    if include_none:
        options = ["none", *names]
        default = "none"
    else:
        options = names or [MISSING_MARKER]
        default = options[0]
        for needle in preferred:
            hit = next((n for n in options if needle in n.lower()), None)
            if hit:
                default = hit
                break
    return (options, {"default": default, **extra})


def resolve_model_path(category: str, selection: str) -> Path:
    import folder_paths

    if not selection or selection in (MISSING_MARKER, "none"):
        raise FileNotFoundError(f"请在 {category} 中选择一个有效模型文件")
    resolved = folder_paths.get_full_path_or_raise(category, selection)
    return Path(resolved).resolve()
