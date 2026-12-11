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
from .nodes.runtime_nodes import TelaProCheckRuntime, TelaProRuntimeSettings, TelaProSwapPins

_log = logging.getLogger("ComfyUI-Tela-Director-Pro")

install_lora_tracker_hook()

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
    "TelaProCheckRuntime": TelaProCheckRuntime,
    "TelaProRuntimeSettings": TelaProRuntimeSettings,
    "TelaProSwapPins": TelaProSwapPins,
    "TelaProTextToVideo": TelaProTextToVideo,
    "TelaProImageToVideo": TelaProImageToVideo,
    "TelaProReferenceToVideo": TelaProReferenceToVideo,
    "TelaProShotGroup": TelaProShotGroup,
    "TelaProDirector": TelaProDirector,
    "TelaProFaceFix": TelaProFaceFix,
    "TelaProImage": TelaProImage,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TelaProCheckRuntime": "Tela Pro Check Runtime (运行时检查)",
    "TelaProRuntimeSettings": "Tela Pro Runtime Settings (高级设置)",
    "TelaProSwapPins": "Tela Pro Swap Pins (人物替换开关)",
    "TelaProTextToVideo": "Tela Pro T2V (文生视频)",
    "TelaProImageToVideo": "Tela Pro I2V (图生视频/首尾帧)",
    "TelaProReferenceToVideo": "Tela Pro Ref2V (参考生视频)",
    "TelaProShotGroup": "Tela Pro Shot Group (分段积木)",
    "TelaProDirector": "Tela Pro Director (多段导演台)",
    "TelaProFaceFix": "Tela Pro FaceFix (视频人脸修复)",
    "TelaProImage": "Tela Pro Image (关键帧/三视图生成)",
}

WEB_DIRECTORY = "./js"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
