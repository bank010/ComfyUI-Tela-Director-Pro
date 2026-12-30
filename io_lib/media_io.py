"""Independent media IO helpers for ComfyUI-Tela-Director-Pro (no AIMixer dependency)."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import wave

import numpy as np
import torch

from .media_tools import find_ffmpeg, find_ffprobe


def ensure_ffmpeg_shim_dir(shim_dir: Path) -> str | None:
    """Create a shim folder with `ffmpeg` and `ffprobe` (pure Python fallback if system ffprobe is absent)."""
    ffmpeg_bin = find_ffmpeg()
    ffprobe_bin = find_ffprobe()
    if not ffprobe_bin and os.name == "nt":
        raise FileNotFoundError("当前首尾帧或画布编辑需要 ffprobe.exe。请安装完整 FFmpeg 并加入 PATH，或设置 TELA_FFPROBE。")
    # Older Tela versions only search PATH, even when explicit overrides exist.
    if (ffprobe_bin and Path(shutil.which("ffmpeg") or "") == Path(ffmpeg_bin)
            and Path(shutil.which("ffprobe") or "") == Path(ffprobe_bin)):
        return None
    shim_dir.mkdir(parents=True, exist_ok=True)
    dst_ffmpeg = shim_dir / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if not dst_ffmpeg.exists():
        try:
            dst_ffmpeg.symlink_to(ffmpeg_bin)
        except OSError:
            shutil.copy2(ffmpeg_bin, dst_ffmpeg)
    dst_ffprobe = shim_dir / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
    if ffprobe_bin and not dst_ffprobe.exists():
        try:
            dst_ffprobe.symlink_to(ffprobe_bin)
        except OSError:
            shutil.copy2(ffprobe_bin, dst_ffprobe)
    elif not dst_ffprobe.exists() and os.name != "nt":
        import sys
        shim_py = Path(__file__).resolve().with_name("ffprobe_shim.py")
        dst_ffprobe.write_text(
            f"#!/bin/sh\nexport TELA_PRO_FFMPEG_BIN={shlex.quote(ffmpeg_bin)}\nexec {shlex.quote(sys.executable)} {shlex.quote(str(shim_py))} \"$@\"\n",
            encoding="utf-8",
        )
        dst_ffprobe.chmod(0o755)
    return str(shim_dir)


def resolve_input_media(name: str) -> Path:
    import folder_paths

    raw = str(name).replace("\\", "/").strip()
    if not raw or raw.startswith("/") or ".." in raw.split("/"):
        raise ValueError(f"非法媒体路径: {name}")
    base = Path(folder_paths.get_input_directory())
    for cand in (base / raw, base / Path(raw).name):
        if cand.is_file():
            return cand.resolve()
    try:
        annotated = folder_paths.get_annotated_filepath(Path(raw).name)
    except Exception:
        annotated = None
    if annotated and Path(annotated).is_file():
        return Path(annotated).resolve()
    raise FileNotFoundError(f"在 ComfyUI input 目录找不到 {raw}")


def load_image_tensor(path: str | Path) -> torch.Tensor:
    from PIL import Image

    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).contiguous()


def tensor_to_uint8_rgb(tensor: torch.Tensor) -> np.ndarray:
    """Convert ComfyUI IMAGE [B, H, W, C] float32 0..1 to uint8 [B, H, W, 3]."""
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    t = tensor.detach().cpu()
    if t.shape[-1] == 1:
        t = t.repeat(1, 1, 1, 3)
    elif t.shape[-1] > 3:
        t = t[..., :3]
    return (t.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).numpy().copy()


def mask_tensor_to_uint8_rgb(mask: torch.Tensor, target_frames: int | None = None,
                             height: int | None = None, width: int | None = None) -> np.ndarray:
    """Convert ComfyUI MASK ([H,W] or [B,H,W]) or IMAGE to RGB24 uint8 [F, H, W, 3] for Tela mask."""
    t = mask.detach().cpu().float()
    if t.ndim == 2:
        t = t.unsqueeze(0)
    elif t.ndim == 4:
        # [B, H, W, C] -> luma
        if t.shape[-1] >= 3:
            t = 0.299 * t[..., 0] + 0.587 * t[..., 1] + 0.114 * t[..., 2]
        else:
            t = t[..., 0]
    if height is not None and width is not None and (t.shape[1] != height or t.shape[2] != width):
        t = torch.nn.functional.interpolate(
            t.unsqueeze(1), size=(height, width), mode="bilinear", align_corners=False,
        ).squeeze(1)
    if target_frames is not None and t.shape[0] != target_frames:
        if t.shape[0] == 1:
            t = t.expand(target_frames, -1, -1)
        elif t.shape[0] > target_frames:
            t = t[:target_frames]
        else:
            pad = t[-1:].expand(target_frames - t.shape[0], -1, -1)
            t = torch.cat([t, pad], dim=0)
    u8 = (t.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).unsqueeze(-1).repeat(1, 1, 1, 3)
    return np.ascontiguousarray(u8.numpy())


def save_png(arr_hwc_u8: np.ndarray, path: Path) -> Path:
    from PIL import Image

    Image.fromarray(arr_hwc_u8, mode="RGB").save(path)
    return path


def write_mp4_from_uint8(frames_fhwc: np.ndarray, fps: float, out_path: Path,
                         audio: dict | None = None) -> Path:
    """Write RGB24 [F, H, W, 3] (+ optional ComfyUI AUDIO) to an mp4 using ffmpeg."""
    return _write_clip(frames_fhwc, fps, out_path, audio, lossless=False)


def write_lossless_clip(frames_fhwc: np.ndarray, out_path: Path, audio: dict | None = None) -> Path:
    """Stage native H3 inputs in Matroska without changing RGB values or adding AAC priming."""
    return _write_clip(frames_fhwc, 24.0, out_path, audio, lossless=True)


def _write_clip(frames_fhwc, fps, out_path, audio, *, lossless):
    ffmpeg = find_ffmpeg()
    if frames_fhwc.dtype != np.uint8 or frames_fhwc.ndim != 4 or frames_fhwc.shape[3] != 3 or not frames_fhwc.size:
        raise ValueError("写视频需要非空的 RGB24 画面。")
    _, h, w, _ = frames_fhwc.shape
    raw_video = memoryview(np.ascontiguousarray(frames_fhwc)).cast("B")
    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "pipe:0",
    ]
    wav_path = None
    try:
        if audio is not None and audio.get("waveform") is not None:
            wf = audio["waveform"]
            sr = int(audio.get("sample_rate") or 32000)
            if wf.ndim == 3:
                wf = wf[0]
            pcm = (wf.detach().cpu().transpose(0, 1).float().clamp(-1.0, 1.0) * 32767.0).round().numpy().astype("<i2")
            wav_path = out_path.with_suffix(".wav")
            with wave.open(str(wav_path), "wb") as wf_out:
                wf_out.setnchannels(pcm.shape[1])
                wf_out.setsampwidth(2)
                wf_out.setframerate(sr)
                wf_out.writeframes(pcm.tobytes())
            cmd.extend(["-i", str(wav_path)])
            cmd.extend(["-c:a", "pcm_s16le"] if lossless else ["-c:a", "aac", "-b:a", "192k"])
        if lossless:
            cmd.extend(["-c:v", "ffv1", "-pix_fmt", "bgr0"])
        else:
            cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14"])
        cmd.append(str(out_path))
        proc = subprocess.run(cmd, input=raw_video, capture_output=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg 写视频失败: {proc.stderr.decode('utf-8', errors='replace')}")
        return out_path
    finally:
        if wav_path is not None:
            wav_path.unlink(missing_ok=True)


def write_raw_video_dir(frames_fhwc: np.ndarray, out_dir: Path, prefix: str = "frame") -> Path:
    """Fallback lossless image sequence when no mp4 muxing is desired."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(frames_fhwc.shape[0]):
        save_png(frames_fhwc[i], out_dir / f"{prefix}_{i:05d}.png")
    return out_dir


def extract_video_components(video_input, target_fps: float = 24.0,
                             max_frames: int | None = None,
                             start_frame: int = 0) -> tuple[torch.Tensor, dict | None]:
    """Decode ComfyUI VIDEO or IMAGE batch or file path into (frames [F,H,W,3] @ target_fps, audio_dict|None)."""
    if isinstance(video_input, torch.Tensor):
        t = video_input.detach().cpu().float()
        if t.ndim == 3:
            t = t.unsqueeze(0)
        if start_frame > 0:
            t = t[start_frame:]
        if max_frames is not None and t.shape[0] > max_frames:
            t = t[:max_frames]
        return t.contiguous(), None

    if hasattr(video_input, "get_components"):
        comp = video_input.get_components()
        imgs = comp.images.detach().cpu().float()
        src_fps = float(comp.frame_rate) if comp.frame_rate else float(target_fps)
        audio = comp.audio
        if abs(src_fps - target_fps) > 0.05 and imgs.shape[0] > 1:
            duration = imgs.shape[0] / src_fps
            out_n = max(1, int(round(duration * target_fps)))
            idx = torch.linspace(0, imgs.shape[0] - 1, out_n).round().long().clamp(0, imgs.shape[0] - 1)
            imgs = imgs[idx]
        if start_frame > 0:
            imgs = imgs[start_frame:]
        if max_frames is not None and imgs.shape[0] > max_frames:
            imgs = imgs[:max_frames]
        audio_sliced = slice_audio_for_frames(audio, start_frame, imgs.shape[0], target_fps) if audio is not None else None
        return imgs.contiguous(), audio_sliced

    if isinstance(video_input, (str, Path)):
        return load_video_file_resampled(Path(video_input), target_fps=target_fps,
                                         max_frames=max_frames, start_frame=start_frame)

    raise TypeError(f"不支持的视频输入类型: {type(video_input)}")


def slice_audio_for_frames(audio: dict | None, start_frame: int, num_frames: int, fps: float = 24.0) -> dict | None:
    if audio is None or audio.get("waveform") is None:
        return None
    sr = int(audio["sample_rate"])
    wf = audio["waveform"]
    if wf.ndim == 2:
        wf = wf.unsqueeze(0)
    total = wf.shape[-1]
    s0 = int(round((start_frame / fps) * sr))
    s1 = int(round(((start_frame + num_frames) / fps) * sr))
    if s0 >= total:
        return None
    sliced = wf[..., max(0, s0):min(total, s1)].contiguous()
    if sliced.shape[-1] == 0:
        return None
    return {"waveform": sliced, "sample_rate": sr}


def _cfr_indices(count, source_fps, target_fps, start, limit):
    # Retain the endpoint-inclusive sampling used by older workflows.
    total = count
    if count > 1 and abs(source_fps - target_fps) > 0.05:
        total = max(1, round(count / source_fps * target_fps))
    stop = total if limit is None else min(total, start + limit)
    scale = (count - 1) / (total - 1) if total > 1 else 0
    return np.rint(np.arange(start, stop) * scale).astype(np.int64)


def _video_indices(stream, packets, fps, start, limit):
    # Inspect packet timing without decoding or retaining compressed frames.
    # B-frames can arrive out of presentation order.
    from array import array

    tick = float(stream.time_base)
    src_fps = float(stream.average_rate or stream.guessed_rate or fps)
    times = array("q")
    last_pts = last_duration = None
    # A different CFR needs the full frame count for the old endpoint grid.
    # On the native frame clock stop demuxing once even DTS is past the cut.
    cutoff = None
    if limit is not None and abs(src_fps - fps) <= 0.05:
        cutoff = (start + limit + 1) / (fps * tick)
    for packet in packets:
        if not packet.size:
            continue
        if packet.pts is None:
            raise ValueError("no video timestamps")
        times.append(packet.pts)
        if last_pts is None or packet.pts > last_pts:
            last_pts, last_duration = packet.pts, packet.duration
        if cutoff is not None and packet.dts is not None and packet.dts - times[0] > cutoff:
            break
    if not times:
        raise ValueError("no video packets")
    pts = np.frombuffer(times, dtype=np.int64)
    pts.sort()
    pts -= pts[0]
    expected = np.arange(len(pts)) / (src_fps * tick)
    if len(pts) == 1 or np.all(np.abs(pts - expected) < 1):
        return _cfr_indices(len(pts), src_fps, fps, start, limit)
    duration = pts[-1] * tick + (last_duration * tick if last_duration else 1 / src_fps)
    total = max(1, round(duration * fps))
    stop = total if limit is None else min(total, start + limit)
    # The currently displayed frame remains in force until the next PTS.
    targets = np.arange(start, stop) / (fps * tick)
    tolerance = min(0.5, 0.05 / (fps * tick))  # account for timestamp rounding, e.g. 42 ms at 24 fps
    return np.searchsorted(pts, targets + tolerance, side="right") - 1


def _selected_rgb(frames, indices, rgb, width, height):
    if not len(indices):
        return np.empty((0, height, width, 3), dtype=np.uint8)
    selected = []
    for i, frame in enumerate(frames):
        if i != indices[len(selected)]:
            continue
        pixels = rgb(frame)
        while len(selected) < len(indices) and indices[len(selected)] == i:
            selected.append(pixels)
        if len(selected) == len(indices):
            break
    if len(selected) != len(indices):
        raise ValueError("incomplete video timestamps")
    return np.stack(selected)


def _opencv_resampled(path, fps, start, limit):
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频: {path}")
        rate = cap.get(cv2.CAP_PROP_FPS)
        # Some containers estimate frame count from duration. Count without
        # retaining pixels so the CFR fallback keeps the old sampling grid.
        count = sum(1 for _ in iter(cap.grab, False))
        if not count:
            raise RuntimeError(f"视频为空或无法解码: {path}")
        cap.release()
        cap = cv2.VideoCapture(str(path))
        indices = _cfr_indices(count, rate if rate > 0 else fps, fps, start, limit)
        frames = (cap.retrieve()[1] for _ in iter(cap.grab, False))
        return _selected_rgb(frames, indices, lambda bgr: cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                             int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()


def load_video_file_resampled(path: Path, target_fps: float = 24.0,
                              max_frames: int | None = None,
                              start_frame: int = 0) -> tuple[torch.Tensor, dict | None]:
    start = max(0, start_frame)
    try:
        import av

        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            indices = _video_indices(stream, video.demux(stream), target_fps, start, max_frames)
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            arr = _selected_rgb(video.decode(stream), indices, lambda f: f.to_ndarray(format="rgb24"),
                                stream.width, stream.height)
    except (ImportError, OSError, ValueError, IndexError):
        arr = _opencv_resampled(path, target_fps, start, max_frames)

    tensor = torch.from_numpy(arr).float().div_(255.0)
    if not len(arr):
        return tensor, None
    samples = (round(start / target_fps * 32000), round((start + len(arr)) / target_fps * 32000))
    return tensor, load_audio_file(path, sample_range=samples)


def load_audio_file(path: Path, sample_rate: int = 32000, *,
                    sample_range: tuple[int, int] | None = None) -> dict | None:
    ffmpeg = find_ffmpeg()
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-i", str(path), "-vn"]
    if sample_range is not None:
        start, end = sample_range
        cmd.extend(["-af", f"aresample={sample_rate},atrim=start_sample={start}:end_sample={end}"])
    cmd.extend(["-ac", "2", "-ar", str(sample_rate), "-f", "f32le", "pipe:1"])
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return None
    pcm = np.frombuffer(proc.stdout, dtype=np.float32)
    usable = (len(pcm) // 2) * 2
    if usable == 0:
        return None
    stereo = pcm[:usable].reshape(-1, 2).copy()
    tensor = torch.from_numpy(stereo).transpose(0, 1).unsqueeze(0).contiguous()
    return {"waveform": tensor, "sample_rate": sample_rate}


def audio_dict_to_pcm_f32(audio: dict) -> tuple[np.ndarray, int]:
    wf = audio["waveform"]
    if wf.ndim == 3:
        wf = wf[0]
    arr = wf.detach().cpu().transpose(0, 1).float().clamp(-1.0, 1.0).contiguous().numpy()
    return np.ascontiguousarray(arr, dtype=np.float32), int(audio["sample_rate"])


def join_audios(audios: list[dict | None], frame_counts: list[int], fps: float = 24.0) -> dict:
    valid = [a for a in audios if a is not None and a.get("waveform") is not None]
    if not valid:
        total_f = sum(frame_counts)
        sr = 32000
        samples = max(1, int(round((total_f / fps) * sr)))
        return {"waveform": torch.zeros((1, 2, samples), dtype=torch.float32), "sample_rate": sr}
    target_sr = int(valid[0]["sample_rate"])
    parts = []
    for a, fcount in zip(audios, frame_counts):
        want_samples = max(1, int(round((fcount / fps) * target_sr)))
        if a is None or a.get("waveform") is None:
            parts.append(torch.zeros((1, 2, want_samples), dtype=torch.float32))
            continue
        wf = a["waveform"].detach().cpu().float()
        if wf.ndim == 2:
            wf = wf.unsqueeze(0)
        if wf.shape[1] == 1:
            wf = wf.repeat(1, 2, 1)
        elif wf.shape[1] > 2:
            wf = wf[:, :2, :]
        cur_sr = int(a["sample_rate"])
        if cur_sr != target_sr and wf.shape[-1] > 1:
            new_len = max(1, int(round(wf.shape[-1] * target_sr / cur_sr)))
            wf = torch.nn.functional.interpolate(wf, size=new_len, mode="linear", align_corners=False)
        if wf.shape[-1] > want_samples:
            wf = wf[..., :want_samples]
        elif wf.shape[-1] < want_samples:
            pad = torch.zeros((wf.shape[0], wf.shape[1], want_samples - wf.shape[-1]), dtype=wf.dtype)
            wf = torch.cat([wf, pad], dim=-1)
        parts.append(wf)
    return {"waveform": torch.cat(parts, dim=-1).contiguous(), "sample_rate": target_sr}
