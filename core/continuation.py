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
    prefix_noise_aug: float = 0.0

    def prefix_length(self, available: int, with_audio: bool) -> int:
        # Locked audio has a shared 51-frame clock with the H3 video VAE.
        minimum, stride = (39, 51) if with_audio and self.mode != "soft" else (5, 17)
        limit = min(available, self.carry_frames)
        if limit < minimum:
            if minimum == 39:
                raise ValueError("音画锁定需要至少 39 帧，请增加片尾帧数、选择 soft 或关闭 include_audio。")
            raise ValueError("续写至少需要 5 帧源画面。")
        return minimum + (limit - minimum) // stride * stride

    def prepare(self, seg: dict, work_dir: Path, previous: dict | None) -> tuple[int, str]:
        from ..io_lib.media_io import extract_video_components, slice_audio_for_frames, tensor_to_uint8_rgb, write_lossless_clip

        if previous is None:
            frames, audio = extract_video_components(self.source, target_fps=FPS)
            if self.audio is not None:
                audio = self.audio
        else:
            frames, audio = previous["frames"], previous["audio"]
        if not self.include_audio or seg["audio_mode"] == "none":
            audio = None
        if audio is not None and seg["audio_mode"] == "forced":
            raise ValueError("续写原声时，请把本段声音改为生成，或关闭 include_audio 以保留本段强制音轨。")

        carry = self.prefix_length(len(frames), audio is not None)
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
        # A user-supplied source clip has no engine latent. Only the first
        # segment needs to encode that clip, subsequent shots reuse native data.
        # After trimming 5+17k frames the first retained latent is out of phase.
        # A :tail slice of the original untrimmed output would include padding.
        trimmed = previous is not None and previous.get("trimmed", False)
        use_latent = self.mode == "latent" and previous is not None and not trimmed
        if use_latent:
            path = work_dir / f"extend_{seg['index']:03d}.safetensors"
            _write_latent_tail(path, previous, seg, carry, audio is not None)
        else:
            audio = slice_audio_for_frames(audio, len(frames) - carry, carry, FPS)
            path = work_dir / f"extend_{seg['index']:03d}.mkv"
            write_lossless_clip(tensor_to_uint8_rgb(frames[-carry:]), path, audio)
        spec = f"extend={path}:{carry}"
        if audio is None:
            spec += ":no-audio"
        if self.mode == "soft":
            spec += ":soft"
        seg.setdefault("extra_options", []).append(spec)
        if self.prefix_noise_aug:
            seg["extra_options"].append(f"prefix-noise-aug={self.prefix_noise_aug:g}")
        detail = "音画" if audio is not None else "画面"
        mode = "locked" if self.mode == "latent" and not use_latent else self.mode
        note = f"段 {seg['index']:02d} · {detail}续写 {mode} · 使用片尾 {carry} 帧"
        if self.mode == "latent" and trimmed:
            note += "（上段已裁切，改用实际片尾以避免错位）"
        if self.prefix_noise_aug:
            note += f" · 前缀加噪 {self.prefix_noise_aug:g}"
        return carry, note


def _write_latent_tail(path: Path, previous: dict, seg: dict, carry: int, with_audio: bool) -> None:
    """Write only the required native H3 context, with no RGB or PCM round-trip."""
    from safetensors.torch import save_file

    latent = previous.get("latent")
    ticks = 2 + 5 * ((carry - 5) // 17)
    if (latent is None or latent.ndim != 5 or tuple(latent.shape[:2]) != (1, 24)
            or latent.shape[2] < ticks or tuple(latent.shape[-2:]) != (seg["height"] // 16, seg["width"] // 16)):
        raise ValueError("上段缺少同尺寸的 H3 视频潜变量，无法使用 latent 续写，请切换到 locked。")
    tensors = {"video": latent[0, :, -ticks:].contiguous()}
    if with_audio:
        audio = previous.get("audio_latent")
        audio_ticks = round(carry * 40 / FPS)
        if audio is None or audio.ndim != 3 or tuple(audio.shape[:2]) != (32, 2) or audio.shape[-1] < audio_ticks:
            raise ValueError("上段缺少 H3 音频潜变量，请关闭 include_audio 或使用 locked 续写。")
        tensors["audio"] = audio[:, :, -audio_ticks:].contiguous()
    save_file(tensors, str(path), metadata={"format": "tela_av_latent_v1", "family": "h3"})


def trim_extension(result: dict, carry: int, frames: int) -> None:
    from ..io_lib.media_io import slice_audio_for_frames

    if len(result["frames"]) < carry + frames:
        raise RuntimeError("Tela 续写返回的画面不足，无法去除重复片尾。")
    result["frames"] = result["frames"][carry:carry + frames].clone()
    result["audio"] = slice_audio_for_frames(result["audio"], carry, frames, FPS)
    result["trimmed"] = True
    result.pop("audio_latent", None)
    if result.get("latent") is not None:
        # One five-frame head (2 latent frames), followed by 17-frame blocks (5 each).
        offset = 2 + 5 * ((carry - 5) // 17)
        length = 2 + 5 * ((frames - 5) // 17)
        result["latent"] = result["latent"][:, :, offset:offset + length].contiguous()
