"""Resolve disk paths and LoRA stacks directly from ComfyUI native MODEL / CLIP / VAE / CONDITIONING objects."""

from __future__ import annotations

import logging
from pathlib import Path
from tempfile import mkdtemp

log = logging.getLogger("ComfyUI-Tela-Director-Pro.comfy_bridge")

_PATCHED_LORAS = False


def install_lora_tracker_hook() -> None:
    """Wrap comfy.sd.load_lora_for_models once so LoraLoader / LoraLoaderModelOnly record file paths onto ModelPatcher."""
    global _PATCHED_LORAS
    if _PATCHED_LORAS:
        return
    try:
        import comfy.sd
        import nodes as comfy_nodes
    except Exception:
        return

    if getattr(comfy.sd, "_tela_pro_lora_hooked", False):
        _PATCHED_LORAS = True
        return

    orig_load_lora = comfy_nodes.LoraLoader.load_lora

    def wrapped_load_lora(self, model, clip, lora_name, strength_model, strength_clip):
        m_out, c_out = orig_load_lora(self, model, clip, lora_name, strength_model, strength_clip)
        if strength_model != 0 and m_out is not None and lora_name:
            try:
                import folder_paths
                lpath = str(Path(folder_paths.get_full_path_or_raise("loras", lora_name)).resolve())
                prev = list(getattr(model, "_tela_pro_loras", ()) or ())
                prev.append(f"{lpath}:{float(strength_model):g}:branch")
                m_out._tela_pro_loras = tuple(prev)
            except Exception:
                pass
        return (m_out, c_out)

    comfy_nodes.LoraLoader.load_lora = wrapped_load_lora
    comfy.sd._tela_pro_lora_hooked = True
    _PATCHED_LORAS = True


def _extract_path_from_patcher(patcher, kind: str) -> Path:
    init = getattr(patcher, "cached_patcher_init", None)
    if isinstance(init, tuple) and len(init) >= 2 and isinstance(init[1], tuple) and init[1]:
        arg0 = init[1][0]
        if isinstance(arg0, (list, tuple)) and arg0:
            arg0 = arg0[0]
        if isinstance(arg0, (str, Path)):
            p = Path(arg0).resolve()
            if p.is_file():
                return p
    raise ValueError(
        f"无法从 ComfyUI {kind} 对象解析磁盘路径。"
        f"请确保使用 ComfyUI 官方的 UNETLoader / CLIPLoader(type=minimax) / VAELoader 加载模型。"
    )


def resolve_from_comfy_objects(model, clip, video_vae, audio_vae) -> tuple[Path, Path, Path, Path, list[str]]:
    """Extract (checkpoint_path, text_encoder_path, video_vae_path, audio_vae_path, loras) from native ComfyUI objects."""
    ckpt_path = _extract_path_from_patcher(model, "MODEL (UNETLoader)")
    clip_patcher = getattr(clip, "patcher", None)
    if clip_patcher is None:
        raise ValueError("CLIP 对象缺少 patcher，请使用 ComfyUI CLIPLoader(type=minimax)")
    te_path = _extract_path_from_patcher(clip_patcher, "CLIP (CLIPLoader)")
    vvae_patcher = getattr(video_vae, "patcher", None)
    if vvae_patcher is None:
        raise ValueError("video_vae 对象缺少 patcher，请使用 ComfyUI VAELoader")
    vvae_path = _extract_path_from_patcher(vvae_patcher, "video_vae (VAELoader)")
    avae_patcher = getattr(audio_vae, "patcher", None)
    if avae_patcher is None:
        raise ValueError("audio_vae 对象缺少 patcher，请使用 ComfyUI VAELoader")
    avae_path = _extract_path_from_patcher(avae_patcher, "audio_vae (VAELoader)")

    loras = list(getattr(model, "_tela_pro_loras", ()) or ())
    if getattr(model, "patches", None) and not loras:
        # Fallback: user applied a custom patcher or LoRA before our hook; dump delta or warn clearly
        log.warning("检测到 MODEL 上存在 LoRA patches，但未经过 LoraLoader 记录路径；如加速效果未生效请确认使用官方 LoraLoader / LoraLoaderModelOnly。")
    return ckpt_path, te_path, vvae_path, avae_path, loras


def extract_conditioning_prompt(conditioning) -> str:
    """Best-effort extract text prompt if user feeds ComfyUI CLIPTextEncode CONDITIONING."""
    if not conditioning:
        return ""
    texts = []
    for item in conditioning:
        if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], dict):
            meta = item[1]
            for k in ("prompt", "text", "positive_prompt"):
                if isinstance(meta.get(k), str) and meta[k].strip():
                    texts.append(meta[k].strip())
    return "\n".join(dict.fromkeys(texts))


def materialize_latent_canvas(latent_dict: dict, work_dir: Path) -> Path:
    """Save ComfyUI H3 LATENT video tensor to a .safetensors canvas file for Tela C++ inpaint/refine."""
    from safetensors.torch import save_file
    import torch

    samples = latent_dict["samples"]
    if getattr(samples, "is_nested", False):
        video_lat = samples.tensors[0]
    else:
        video_lat = samples
    # Expected shape [B, 24, T, H, W] -> squeeze batch to [24, T, H, W]
    if video_lat.ndim == 5:
        video_lat = video_lat[0]
    out_path = work_dir / "input_canvas_latent.safetensors"
    save_file({"video": video_lat.detach().cpu().to(torch.float32).contiguous()}, str(out_path))
    return out_path
