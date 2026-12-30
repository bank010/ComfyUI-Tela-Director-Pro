"""MiniMax-H3 Fun ControlNet-Union for the Director's video options chain."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from .video_options import VIDEO_OPTIONS, _VideoOption
from ..core.plan import FPS, ShotSpec
from ..io_lib import media_io
from ..io_lib.paths import combo_options, resolve_model_path
from ..runtime import installer


# Tela's H3 adaln_prune.h defines the unpruned width as hidden / 2.
_H3_TIME_OUT_DIM = 5376 // 2


@dataclass(frozen=True)
class ControlNetSpec:
    path: Path
    strength: float
    start: float
    end: float
    source: object
    adaln_rank: int = 8

    def prepare_writer(self, work_dir: Path, shots: list[ShotSpec]) -> Callable[[ShotSpec, int], tuple[str, str]]:
        """Decode once. Call the writer once per enabled shot, in output order."""
        if self.adaln_rank != 8:
            version, _ = installer.probe_abi_and_version(installer.find_executable())
            if version == "unknown" or tuple(map(int, version.split("."))) < (0, 6, 2):
                raise RuntimeError(
                    f"ControlNet 的 AdaLN 秩为 {self.adaln_rank}，需要 Tela v0.6.2 或更高版本"
                    f"（当前 {version}）。请升级运行时并使用相同 AdaLN 秩的 H3 底模。"
                )
        frames, _ = media_io.extract_video_components(
            self.source, target_fps=FPS, max_frames=sum(shot.frames for shot in shots),
        )
        if frames.ndim != 4 or min(frames.shape) < 1 or frames.shape[-1] not in (1, 3, 4):
            raise ValueError("ControlNet 控制素材为空或格式无效，请使用 IMAGE 帧或 VIDEO。")
        model = f"controlnet={self.path}:{self.strength:g}:{self.start:g}:{self.end:g}"
        offset = 0
        still = None

        def write_control(shot: ShotSpec, carry: int = 0) -> tuple[str, str]:
            nonlocal offset, still
            if len(frames) == 1:
                if still is None:
                    still = media_io.save_png(media_io.tensor_to_uint8_rgb(frames)[0], work_dir / "control.png")
                return model, f"control={still}"
            # Tela repeats the last frame of a short control clip automatically.
            # A shot starting beyond the source still needs one input frame.
            start = min(offset, len(frames) - 1)
            rgb = media_io.tensor_to_uint8_rgb(frames[start:start + shot.frames])
            if len(rgb) == 1:
                path = media_io.save_png(rgb[0], work_dir / f"control_{shot.index:03d}.png")
            else:
                # --extend adds context before the new frames. Keep the control
                # aligned without consuming source frames for the overlap.
                if carry:
                    rgb = np.pad(rgb, ((carry, 0), (0, 0), (0, 0), (0, 0)), mode="edge")
                path = media_io.write_lossless_clip(rgb, work_dir / f"control_{shot.index:03d}.mkv")
            offset += shot.frames
            return model, f"control={path}"

        return write_control


def _check_checkpoint(path: Path) -> int:
    # model_patches also contains unrelated adapters. Read only the header and
    # leave block layout and the matching DiT's AdaLN table to Tela's own probe.
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as weights:
        adaln = "control_blocks.0.adaln_proj.linear.weight"
        if not {"control_proj_in.weight", "control_blocks.0.after_proj.weight", adaln}.issubset(weights.keys()):
            raise ValueError(f"{path.name} 不是 MiniMax-H3 Fun ControlNet-Union 权重。")
        form = (weights.metadata() or {}).get("minimax_h3_fun_controlnet")
        shape = weights.get_slice(adaln).get_shape()
        if (form and form != "adaln_basis") or len(shape) != 2 or not 1 <= shape[1] < _H3_TIME_OUT_DIM:
            raise ValueError("ControlNet 需要与 H3 底模匹配的 pruned 权重（adaln_basis）。")
        return shape[1]


class TelaProControlNet(_VideoOption):
    DESCRIPTION = (
        "使用 H3 Fun ControlNet-Union v1/v2 控制姿态、深度或边缘。接入已预处理的控制图或控制视频。"
        "多段按时间顺序使用控制帧，不足时延续末帧。需匹配的 pruned H3 视频底模（INT8 或 BF16）。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "controlnet": combo_options(
                    "model_patches", ("h3_fun_controlnet_union_2", "h3_fun_controlnet_union"),
                    tooltip="选择 models/model_patches 下的 MiniMax-H3 Fun ControlNet-Union pruned 权重。",
                ),
                "strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "step": 0.05,
                    "tooltip": "结构控制强度，设为 0 时跳过 ControlNet，保留串联的其他选项。",
                }),
                "start": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "控制开始生效的采样进度，0 表示从第一步开始。",
                }),
                "end": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "控制结束的采样进度，1 表示持续到最后一步。",
                }),
            },
            "optional": {
                "control_image": ("IMAGE", {"tooltip": "单张控制图或逐帧图像批次。与 control_video 二选一。"}),
                "control_video": ("VIDEO", {"tooltip": "控制视频，按 24 fps 读取，不使用其音轨。"}),
                "video_options": VIDEO_OPTIONS,
            },
        }

    def build(self, controlnet, strength=1.0, start=0.0, end=1.0,
              control_image=None, control_video=None, video_options=None):
        options = dict(video_options or {})
        if strength == 0:
            return (options,)
        if "controlnet" in options:
            raise ValueError("每条视频选项链只能启用一个 ControlNet。")
        if not math.isfinite(strength) or strength < 0 or not 0 <= start <= end <= 1:
            raise ValueError("ControlNet 强度应为非负有限数，采样区间需满足 0 ≤ start ≤ end ≤ 1。")
        if (control_image is None) == (control_video is None):
            raise ValueError("ControlNet 需要接入 control_image 或 control_video 其中一项。")
        path = resolve_model_path("model_patches", controlnet)
        rank = _check_checkpoint(path)
        source = control_video if control_video is not None else control_image
        options["controlnet"] = ControlNetSpec(path, strength, start, end, source, rank)
        return (options,)
