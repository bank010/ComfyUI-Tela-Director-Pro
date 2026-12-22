"""Prepare a native Tela --extend prefix and remove its overlap after decoding."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .plan import FPS, MAX_FRAMES


@dataclass(frozen=True)
class Extension:
    mode: str
    carry_frames: int
    include_audio: bool
    source: object = None
    audio: object = None

    def prefix_length(self, available: int, with_audio: bool) -> int:
        # Locked audio has a shared 51-frame clock with the H3 video VAE.
        minimum, stride = (39, 51) if with_audio and self.mode == "locked" else (5, 17)
        limit = min(available, self.carry_frames)
        if limit < minimum:
            if minimum == 39:
                raise ValueError("音画锁定需要至少 39 帧，请增加片尾帧数、选择 soft 或关闭 include_audio。")
            raise ValueError("续写至少需要 5 帧源画面。")
        return minimum + (limit - minimum) // stride * stride

    def prepare(self, seg: dict, work_dir: Path, previous, previous_audio) -> tuple[int, str]:
        from ..io_lib.media_io import extract_video_components, slice_audio_for_frames, tensor_to_uint8_rgb, write_lossless_clip

        if previous is None:
            frames, audio = extract_video_components(self.source, target_fps=FPS)
            if self.audio is not None:
                audio = self.audio
        else:
            frames, audio = previous, previous_audio
        if not self.include_audio or seg["audio_mode"] == "none":
            audio = None
        if audio is not None and seg["audio_mode"] == "forced":
            raise ValueError("续写原声时，请把本段声音改为生成，或关闭 include_audio 以保留本段强制音轨。")

        carry = self.prefix_length(len(frames), audio is not None)
        audio = slice_audio_for_frames(audio, len(frames) - carry, carry, FPS)
        if seg.get("first_frame"):
            raise ValueError(f"第 {seg['index']} 段已使用音画续写，请清空该段首帧或关闭衔接。")
        if seg.get("pins"):
            seg["pins"] = ",".join(str(int(p) + carry) if p.strip().isdigit() else p
                                   for p in seg["pins"].split(","))
        # H3 requires a 5+17k total. Padding is discarded together with the source prefix.
        wanted = carry + seg["frames"]
        seg["frames"] = wanted + (5 - wanted) % 17
        if seg["frames"] > MAX_FRAMES:
            raise ValueError("续写加上前段上下文后超出最大帧数，请缩短当前段。")
        path = work_dir / f"extend_{seg['index']:03d}.mkv"
        write_lossless_clip(tensor_to_uint8_rgb(frames[-carry:]), path, audio)
        spec = f"extend={path}:{carry}"
        if audio is None:
            spec += ":no-audio"
        if self.mode == "soft":
            spec += ":soft"
        seg.setdefault("extra_options", []).append(spec)
        detail = "音画" if audio is not None else "画面"
        return carry, f"段 {seg['index']:02d} · {detail}续写 {self.mode} · 使用片尾 {carry} 帧"


def trim_extension(result: dict, carry: int, frames: int) -> None:
    from ..io_lib.media_io import slice_audio_for_frames

    if len(result["frames"]) < carry + frames:
        raise RuntimeError("Tela 续写返回的画面不足，无法去除重复片尾。")
    result["frames"] = result["frames"][carry:carry + frames].clone()
    result["audio"] = slice_audio_for_frames(result["audio"], carry, frames, FPS)
    if result.get("latent") is not None:
        # One five-frame head (2 latent frames), followed by 17-frame blocks (5 each).
        offset = 2 + 5 * ((carry - 5) // 17)
        length = 2 + 5 * ((frames - 5) // 17)
        result["latent"] = result["latent"][:, :, offset:offset + length].contiguous()
