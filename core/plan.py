"""Timeline planning & validation for ComfyUI-Tela-Director-Pro (t2v / i2v / ref2v + optional pins character swap)."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
import re
from pathlib import Path

from .refmods import RefMod

FPS = 24
MIN_FRAMES = 5
DEFAULT_FRAMES = 73
MAX_FRAMES = 17 * ((14400 - 5) // 17) + 5
MAX_SEGMENTS = 32
MAX_REF_IMAGES = 9
MAX_REF_VIDEOS = 3
MAX_REF_AUDIOS = 3


@dataclass(frozen=True)
class TimelineLayout:
    width: int
    height: int
    ref_max_size: int
    frame_rate: float
    continuity_enabled: bool
    continuity_overlap: int
    continuity_mode: str  # tail_guide | last_frame


@dataclass(frozen=True)
class ShotSpec:
    index: int
    prompt: str
    negative_prompt: str
    frames: int
    continuity: bool
    task_type: str  # ref2v | i2v | t2v
    swap_enabled: bool = False  # 人物替换开关（启用时走 remake / pins 锁定逻辑）
    pins: str = ""              # 例如 "0" 或 "none,0"
    keyframe_until: float = 0.9
    audio_mode: str = "generate"  # generate | forced | none
    image_files: tuple[str, ...] = ()
    video_files: tuple[str, ...] = ()
    audio_files: tuple[str, ...] = ()
    first_frame_file: str = ""
    last_frame_file: str = ""
    # Optional in-memory tensors supplied by ShotGroup wiring
    image_tensors: tuple = ()
    video_inputs: tuple = ()
    audio_inputs: tuple = ()
    first_frame_tensor: object = None
    last_frame_tensor: object = None
    source_offset: int = 0
    duration_sec: float | None = None
    frame_pins: tuple[tuple[int, int], ...] = ()  # (1-based picture, 0-based frame)
    refmods: tuple[RefMod, ...] = ()

    @property
    def seconds(self) -> float:
        return self.duration_sec if self.duration_sec is not None else (self.frames / FPS)

    def pins_for_images(self, image_count: int) -> str:
        """Resolve after image batches have expanded and Remake has trimmed the clip."""
        if self.frame_pins:
            if self.task_type != "ref2v":
                raise ValueError(f"第 {self.index} 段使用了 Frame Pins，请将导演台的任务类型设为 Ref2V。")
            entries = ["none"] * image_count
            for picture, frame in self.frame_pins:
                if not 1 <= picture <= image_count:
                    raise ValueError(
                        f"第 {self.index} 段缺少第 {picture} 张参考图，实际有 {image_count} 张。"
                        f"请补图或将 picture_{picture} 设为 -1。"
                    )
                if not 0 <= frame < self.frames:
                    raise ValueError(
                        f"第 {self.index} 段 picture_{picture} 的帧号 {frame} 超出实际范围 0–{self.frames - 1}。"
                    )
                entries[picture - 1] = str(frame)
            return ",".join(entries)

        # The original Swap Pins node assigns a lone frame number to the last picture.
        pins = (self.pins or "").strip() if self.swap_enabled else ""
        if pins and image_count > 1 and "," not in pins and " " not in pins:
            pins = ",".join(["none"] * (image_count - 1) + [pins])
        return pins


def sampling_steps(sampler: str, steps: int, knots: str | None) -> int:
    """Match the worker's priority: explicit SIGMAS, fixed presets, then the steps widget."""
    if knots:
        return knots.count(",")
    return {"pika_6": 6, "lightx2v_8": 8}.get(sampler, steps)


@dataclass(frozen=True)
class SecondPass:
    mode: str
    upscaler: Path | None
    lowres_scale: float
    second_steps: int
    denoise: float
    spark_warmup: float = -1.0

    def plan(self, target: TimelineLayout, steps: int) -> tuple[TimelineLayout, str, str]:
        """Tela receives the first pass size. The Director always describes the final video."""
        first = target
        size = ""
        if self.mode != "same_size":
            w = max(64, snap_canvas(round(target.width * self.lowres_scale)))
            h = max(64, snap_canvas(round(target.height * self.lowres_scale)))
            if (w, h) == (target.width, target.height):
                raise ValueError("二采的起始尺寸与输出相同，请降低 lowres_scale 或使用 same_size。")
            first = replace(target, width=w, height=h)
            size = f":size={target.width}x{target.height}"

        if self.mode == "split":
            if self.second_steps >= steps:
                raise ValueError(f"分段二采的 second_steps 必须小于实际总步数 {steps}，请检查采样预设或 SIGMAS。")
            schedule = f"{steps - self.second_steps}+{self.second_steps}"
            detail = f"{schedule} 步"
        else:
            schedule = f"denoise={self.denoise:g}:steps={self.second_steps}"
            detail = f"{steps}+{self.second_steps} 步，denoise={self.denoise:g}"

        option = f"latent-upscaler={self.upscaler or 'none'}:{schedule}{size}"
        if self.spark_warmup >= 0:
            option += f":spark-warmup={self.spark_warmup:g}"
            detail += f"，Spark 预热 {self.spark_warmup:g}"
        note = (f"二采 {self.mode} · {first.width}×{first.height} → {target.width}×{target.height} · {detail}")
        if self.upscaler:
            note += f" · {self.upscaler.name}"
        return first, option, note


def snap_canvas(value: int, multiple: int = 32) -> int:
    return max(multiple, int(round(int(value) / multiple)) * multiple)


def snap_frames(frames: int, *, min_frames: int = MIN_FRAMES) -> int:
    req = max(min_frames, min(MAX_FRAMES, int(frames)))
    n = max(0, int(round((req - 5) / 17)))
    return max(min_frames, min(MAX_FRAMES, 17 * n + 5))


def frames_for_seconds(seconds: float, fps: float = FPS, *, min_frames: int = MIN_FRAMES) -> int:
    s = float(seconds)
    if not math.isfinite(s) or s <= 0:
        raise ValueError("片段时长必须是正数 / Duration must be positive.")
    req = int(round(s * fps))
    n = max(0, int(round((req - 5) / 17)))
    f = 17 * n + 5
    return max(min_frames, min(MAX_FRAMES, f))


def validate_frames(frames: int, *, min_frames: int = MIN_FRAMES) -> int:
    f = int(frames)
    if f < min_frames or f > MAX_FRAMES or (f - 5) % 17 != 0:
        raise ValueError(f"帧数必须是 17×n+5（{min_frames}..{MAX_FRAMES}），例如 22, 39, 73, 124, 243。")
    return f


def _media_name(ref, depth: int = 0) -> str:
    """Use the uploaded input path before an older workflow's display filename."""
    if isinstance(ref, str):
        return ref.strip().replace("\\", "/")
    if not isinstance(ref, dict) or depth > 3:
        return ""
    for key in ("imageFile", "videoFile", "audioFile"):
        name = _media_name(ref.get(key), depth + 1)
        if name:
            return name
    if ref.get("type") in ("output", "temp"):
        return ""
    for key in ("fileName", "filename", "file", "name"):
        name = _media_name(ref.get(key), depth + 1)
        if not name:
            continue
        folder = ref.get("subfolder")
        folder = folder.strip().replace("\\", "/").rstrip("/") if isinstance(folder, str) else ""
        if folder and "/" not in name:
            name = f"{folder}/{name}"
        # A new upload descriptor may only designate a file within input/.
        if (name.startswith("/") or (name[0].isalpha() and name[1:2] == ":") or ".." in name.split("/")
                or name.lower().endswith(("[output]", "[temp]")) or name == "[object Object]"):
            return ""
        return name
    return ""


def _collect_names(refs, limit: int) -> tuple[str, ...]:
    out: list[str] = []
    if not isinstance(refs, list):
        refs = [refs]
    for ref in refs:
        nm = _media_name(ref)
        if nm and nm not in out:
            out.append(nm)
        if len(out) >= limit:
            break
    return tuple(out)


def _merge_prompt(common: str, segment: str, widget_global: str = "") -> str:
    parts = [p.strip() for p in (widget_global, common, segment) if p and str(p).strip()]
    uniq: list[str] = []
    for p in parts:
        if p not in uniq:
            uniq.append(p)
    if not uniq:
        raise ValueError("提示词不能为空 / Prompt cannot be empty.")
    return "\n\n".join(uniq)


def _frame_count_from_dict(item: dict, fps: float) -> int:
    # Prefer seconds / durationSec when explicitly provided so custom fps & decimal seconds work cleanly
    if item.get("seconds") is not None:
        return frames_for_seconds(float(item["seconds"]), fps)
    if item.get("durationSec") is not None:
        return frames_for_seconds(float(item["durationSec"]), fps)
    for key in ("frames", "frameCount", "length"):
        if item.get(key):
            return validate_frames(int(item[key]))
    raise ValueError("分段条目缺少 seconds / durationSec / frames / frameCount / length。")


def _normalize_task_type(val: str, fallback: str = "ref2v") -> str:
    """Read a short task key or a Director combo label, never an unrelated media type."""
    low = str(val or "").strip().lower()
    key = re.split(r"[\s·—–,\-]", low, maxsplit=1)[0]
    if key == "t2v" or low.startswith("文生"):
        return "t2v"
    if key in ("i2v", "fl2v") or low.startswith(("图生", "首尾")):
        return "i2v"
    if key in ("ref2v", "r2v") or low.startswith("参考"):
        return "ref2v"
    return fallback


def parse_timeline_data(
    raw: str,
    *,
    task_type: str = "ref2v",
    global_prompt: str = "",
    width: int = 480,
    height: int = 864,
    ref_max_size: int = 864,
    frame_rate: float = 24.0,
    default_swap_enabled: bool = False,
    default_pins: str = "",
    default_frame_pins: tuple[tuple[int, int], ...] = (),
    default_keyframe_until: float = 0.9,
    default_audio_mode: str = "generate",
    override_swap_from_external: bool = False,
) -> tuple[list[ShotSpec], TimelineLayout]:
    text = (raw or "").strip()
    if not text:
        raise ValueError("时间轴为空且未接入外部 ShotGroup / Timeline is empty.")

    data = json.loads(text)
    if isinstance(data, list):
        data = {"segments": data}
    if not isinstance(data, dict):
        raise ValueError("timeline_data 必须是 JSON 对象或列表。")

    out_block = data.get("output") or {}
    eff_w = snap_canvas(int(out_block.get("width") or data.get("width") or width))
    eff_h = snap_canvas(int(out_block.get("height") or data.get("height") or height))
    eff_ref_max = snap_canvas(int(out_block.get("longEdge") or data.get("refMaxSize") or ref_max_size))
    eff_fps = float(frame_rate or data.get("frameRate") or FPS)
    default_task = _normalize_task_type(task_type)

    layout = TimelineLayout(
        width=eff_w,
        height=eff_h,
        ref_max_size=eff_ref_max,
        frame_rate=eff_fps,
        continuity_enabled=bool(out_block.get("continuityEnabled", False)),
        continuity_overlap=int(out_block.get("continuityOverlapFrames") or 22),
        continuity_mode=str(out_block.get("continuityMode") or "guide"),
    )

    g_block = data.get("global") or {}
    r2v_ws = (data.get("batchWorkspaces") or {}).get("r2v") or {}
    common_block = r2v_ws.get("globalCommon") or g_block
    common_enabled = bool(common_block.get("commonEnabled", g_block.get("commonEnabled", False)))
    common_prompt = str(common_block.get("prompt") or "") if common_enabled else ""
    common_imgs = _collect_names(common_block.get("refs"), MAX_REF_IMAGES) if common_enabled else ()
    common_vids = _collect_names(common_block.get("refVideos"), MAX_REF_VIDEOS) if common_enabled else ()
    common_auds = _collect_names(common_block.get("refAudios"), MAX_REF_AUDIOS) if common_enabled else ()

    raw_segs = data.get("segments") or r2v_ws.get("segments") or []
    if not raw_segs:
        raise ValueError("分段列表为空 / Segment list is empty.")
    if len(raw_segs) > MAX_SEGMENTS:
        raise ValueError(f"最多支持 {MAX_SEGMENTS} 个分段。")

    shots: list[ShotSpec] = []
    cursor = 0
    for seg in raw_segs:
        if seg.get("enabled") is False:
            continue
        override = seg.get("taskType") or seg.get("task_type") or seg.get("type") or seg.get("taskKey")
        task = _normalize_task_type(override, default_task)
        is_ref = task == "ref2v"
        fcount = _frame_count_from_dict(seg, eff_fps)
        # An editor can retain inactive media when switching modes. Only the
        # selected mode should load files or contribute reference conditions.
        merged_imgs = merged_vids = merged_auds = ()
        if is_ref:
            seg_imgs = _collect_names(seg.get("refs"), MAX_REF_IMAGES)
            seg_vids = _collect_names(seg.get("refVideos"), MAX_REF_VIDEOS)
            seg_auds = _collect_names(seg.get("refAudios"), MAX_REF_AUDIOS)
            merged_imgs = tuple(dict.fromkeys([*common_imgs, *seg_imgs]))[:MAX_REF_IMAGES]
            merged_vids = tuple(dict.fromkeys([*seg_vids, *common_vids]))[:MAX_REF_VIDEOS]
            merged_auds = tuple(dict.fromkeys([*seg_auds, *common_auds]))[:MAX_REF_AUDIOS]
        prompt = _merge_prompt(common_prompt, str(seg.get("prompt") or ""), global_prompt)
        offset = int(seg.get("sourceOffset") if seg.get("sourceOffset") is not None else cursor)
        # Only the external Frame Pins node can pin ordinary reference pictures.
        # Keep the legacy per-segment text and threshold for explicit character swaps.
        seg_swap = is_ref and bool(default_swap_enabled)
        raw_pins = default_pins or ""
        seg_ku = float(default_keyframe_until)
        if is_ref and not override_swap_from_external:
            seg_swap = bool(seg.get("swapEnabled", default_swap_enabled))
            if seg_swap and seg.get("pins") not in (None, ""):
                raw_pins = seg["pins"]
            if seg_swap and seg.get("keyframeUntil") is not None:
                seg_ku = float(seg["keyframeUntil"])
        seg_audio = str(seg.get("audioMode") or seg.get("audio_mode") or default_audio_mode).strip().lower()
        if seg_audio not in ("generate", "forced", "none"):
            seg_audio = default_audio_mode
        if not is_ref and seg_audio == "forced":
            seg_audio = "generate"

        shots.append(ShotSpec(
            index=len(shots) + 1,
            prompt=prompt,
            negative_prompt=str(seg.get("negativePrompt") or ""),
            frames=fcount,
            continuity=bool(seg.get("continuityFromPrev", seg.get("continuity", True))),
            task_type=task,
            swap_enabled=seg_swap,
            pins=str(raw_pins).strip() if seg_swap else "",
            frame_pins=default_frame_pins if is_ref else (),
            keyframe_until=seg_ku,
            audio_mode=seg_audio,
            image_files=merged_imgs,
            video_files=merged_vids,
            audio_files=merged_auds,
            first_frame_file=_media_name(seg.get("firstFrame")) if task == "i2v" else "",
            last_frame_file=_media_name(seg.get("lastFrame")) if task == "i2v" else "",
            source_offset=offset,
        ))
        cursor += fcount

    if not shots:
        raise ValueError("没有启用的分段。")
    return shots, layout
