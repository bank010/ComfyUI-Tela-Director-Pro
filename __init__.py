"""ComfyUI-Tela-Director-Pro: Simple, bilingual Tela T2V / I2V / Ref2V & Multi-Segment Director."""

from __future__ import annotations

import logging

from .io_lib.comfy_bridge import install_lora_tracker_hook
from .nodes.director_nodes import (
    TelaProDirector,
    TelaProFaceFix,
    TelaProImage,
    TelaProImageToVideo,
    TelaProReferenceToVideo,
    TelaProShotGroup,
    TelaProTextToVideo,
)
from .nodes.ideogram import TelaProIdeogram
from .nodes.lora import TelaProLoRAAdvanced
from .nodes.frame_pins import TelaProFramePins
from .nodes.refmods import TelaProRefMod, register_refmods
from .nodes.second_pass import TelaProSecondPass
from .nodes.controlnet import TelaProControlNet
from .nodes.video_inpaint import TelaProVideoInpaint
from .nodes.video_options import TelaProExtend, TelaProPreview, TelaProNegativePrompt
from .nodes.runtime_nodes import TelaProCheckRuntime, TelaProRuntimeSettings, TelaProSwapPins

_log = logging.getLogger("ComfyUI-Tela-Director-Pro")

install_lora_tracker_hook()
register_refmods()

try:
    from .runtime.installer import install_runtime
    install_runtime(offline_only=True)
except Exception as _exc:
    _log.debug("Offline Tela runtime pre-check skipped: %s", _exc)

try:
    from .core.http_routes import register_routes as _register_pro_routes
    _register_pro_routes()
except Exception as _exc:
    _log.debug("HTTP routes registration deferred: %s", _exc)

NODE_CLASS_MAPPINGS = {
    "TelaProLoRAAdvanced": TelaProLoRAAdvanced,
    "TelaProExtend": TelaProExtend,
    "TelaProControlNet": TelaProControlNet,
    "TelaProVideoInpaint": TelaProVideoInpaint,
    "TelaProPreview": TelaProPreview,
    "TelaProNegativePrompt": TelaProNegativePrompt,
    "TelaProCheckRuntime": TelaProCheckRuntime,
    "TelaProRuntimeSettings": TelaProRuntimeSettings,
    "TelaProSwapPins": TelaProSwapPins,
    "TelaProFramePins": TelaProFramePins,
    "TelaProRefMod": TelaProRefMod,
    "TelaProTextToVideo": TelaProTextToVideo,
    "TelaProImageToVideo": TelaProImageToVideo,
    "TelaProReferenceToVideo": TelaProReferenceToVideo,
    "TelaProShotGroup": TelaProShotGroup,
    "TelaProDirector": TelaProDirector,
    "TelaProSecondPass": TelaProSecondPass,
    "TelaProFaceFix": TelaProFaceFix,
    "TelaProImage": TelaProImage,
    "TelaProIdeogram": TelaProIdeogram,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TelaProLoRAAdvanced": "Tela Pro LoRA Advanced (LoRA 高级控制)",
    "TelaProExtend": "Tela Pro Extend (音画续写)",
    "TelaProControlNet": "Tela Pro ControlNet (结构控制)",
    "TelaProVideoInpaint": "Tela Pro Video Inpaint (视频局部重绘)",
    "TelaProPreview": "Tela Pro Preview (实时预览)",
    "TelaProNegativePrompt": "Tela Pro Negative Prompt (负面提示词)",
    "TelaProCheckRuntime": "Tela Pro Check Runtime (运行时检查)",
    "TelaProRuntimeSettings": "Tela Pro Runtime Settings (高级设置)",
    "TelaProSwapPins": "Tela Pro Swap Pins (人物替换开关)",
    "TelaProFramePins": "Tela Pro Frame Pins (逐图锁帧)",
    "TelaProRefMod": "Tela Pro RefMod (复用参考素材)",
    "TelaProTextToVideo": "Tela Pro T2V (文生视频)",
    "TelaProImageToVideo": "Tela Pro I2V (图生视频/首尾帧)",
    "TelaProReferenceToVideo": "Tela Pro Ref2V (参考生视频)",
    "TelaProShotGroup": "Tela Pro Shot Group (分段积木)",
    "TelaProDirector": "Tela Pro Director (多段导演台)",
    "TelaProSecondPass": "Tela Pro Second Pass (二采)",
    "TelaProFaceFix": "Tela Pro FaceFix (视频人脸修复)",
    "TelaProIdeogram": "Tela Pro Ideogram 4.6 (文生图/编辑)",
    "TelaProImage": "Tela Pro Image (关键帧/三视图生成)",
}

WEB_DIRECTORY = "./js"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
