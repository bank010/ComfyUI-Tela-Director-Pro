"""Build and validate H3 Spectral settings before launching the native worker."""

from __future__ import annotations

import re

# Tela uses std::from_chars, which rejects e.g. underscores and leading '+'.
_NUMBER = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def spectral_option(mode: str, delta: float, min_scale: float, schedule: str) -> str:
    if mode == "off":
        return mode
    if mode not in ("on", "speed"):
        raise ValueError("Spectral 模式只支持 off、on 或 speed。")
    schedule = schedule.strip()
    if schedule:
        if "@" not in schedule:
            raise ValueError("Spectral 固定步表需要指定步号，例如 0.65@0,1.0@2。")
        option = f"{mode}:{schedule}"
    elif (delta, min_scale) == (0.01, 0.0):
        return mode
    else:
        option = f"{mode}:{delta:.9g}:{min_scale:.9g}"
    validate_spectral(option)
    return option


def _schedule_stages(schedule: str) -> dict:
    stages = {}
    for item in schedule.split(","):
        size, _, step = item.partition("@")
        size, step = size.strip(), step.strip()
        if not re.fullmatch(r"[0-9]{1,10}", step) or int(step) > 2**31 - 1:
            raise ValueError(f"Spectral 固定步表中的步号无效：{item!r}，示例 0.65@0,1.0@2。")
        step = int(step)
        if step in stages:
            raise ValueError(f"Spectral 固定步表的第 {step} 步重复。")
        grid = re.fullmatch(r"([0-9]{1,3})\s*x\s*([0-9]{1,3})", size)
        if grid:
            dims = tuple(map(int, grid.groups()))
            if any(side % 2 or not 0 < side <= 512 for side in dims):
                raise ValueError("Spectral 的潜空间高和宽必须是 2 到 512 之间的偶数。")
            stages[step] = dims
        else:
            if not _NUMBER.fullmatch(size):
                raise ValueError(f"Spectral 尺寸 {size!r} 无效，请填比例或潜空间高x宽。")
            scale = float(size)
            if not 0 < scale <= 1:
                raise ValueError("Spectral 固定步表中的缩放比例必须大于 0 且不超过 1。")
            stages[step] = (scale,)
    if 0 not in stages:
        raise ValueError("Spectral 固定步表必须从第 0 步开始。")
    previous = stages[0]
    for step, size in sorted(stages.items()):
        # Tela resolves mixed scale/grid transitions using the actual latent shape.
        if len(previous) == len(size) and any(a > b for a, b in zip(previous, size)):
            raise ValueError(f"Spectral 固定步表的第 {step} 步不能缩小画面。")
        previous = size
    return stages


def _step_count(engine: dict, segment: dict) -> int:
    # Explicit SIGMAS override the fixed sampler presets. Zero means model default.
    knots = segment.get("knots") or engine.get("knots")
    if knots:
        return knots.count(",")
    sampler = segment.get("sampler") or engine.get("sampler")
    return {"pika_6": 6, "lightx2v_8": 8}.get(sampler, segment.get("steps") or engine.get("steps", 0))


def _validate_knots(knots: str) -> None:
    # These are the explicit knots passed to H3, including ComfyUI scheduler output.
    fields = [item.strip() for item in knots.split(",")]
    if len(fields) < 2 or not all(_NUMBER.fullmatch(item) for item in fields):
        raise ValueError("Spectral 的 SIGMAS 必须包含至少两个非负数。")
    values = [float(item) for item in fields]
    if not 0.999 <= values[0] <= 1:
        raise ValueError("Spectral 需要从纯噪声开始，请使用首项在 0.999 到 1 之间的 SIGMAS。")
    if any(a <= b for a, b in zip(values, values[1:])):
        raise ValueError("Spectral 的 SIGMAS 必须严格递减。")


def validate_spectral(spectral: str, engine: dict | None = None, segments: list[dict] | None = None) -> str:
    """Return the mode for version checks. Validate per-shot limits when available."""
    if spectral == "off":
        return spectral
    mode, sep, params = spectral.partition(":")
    if mode not in ("on", "speed"):
        raise ValueError("Spectral 模式只支持 off、on 或 speed。")
    stages = _schedule_stages(params) if "@" in params else {}
    if sep and not stages:
        delta, has_scale, scale = params.partition(":")
        if not _NUMBER.fullmatch(delta) or not 0 < float(delta) < 1:
            raise ValueError("Spectral 的 delta 必须大于 0 且小于 1。")
        if has_scale and (not _NUMBER.fullmatch(scale) or not 0 <= float(scale) <= 1):
            raise ValueError("Spectral 的 min_scale 须在 0 到 1 之间。")
    engine = engine or {}
    for seg in segments or ():
        sampler = seg.get("sampler") or engine.get("sampler")
        if sampler and sampler not in ("euler", "lcm", "pika_6", "lightx2v_8", "piflow", "res_multistep", "dpmpp_2m"):
            raise ValueError("当前采样器不支持 Spectral，请改用 euler、lcm、piflow、res_multistep 或 dpmpp_2m。")
        knots = seg.get("knots") or engine.get("knots")
        if knots:
            _validate_knots(knots)
        if seg.get("pins") and seg.get("keyframe_until", 0.9) > 0:
            raise ValueError("Spectral 与动态锁帧冲突，请将 keyframe_until 设为 0 或关闭 Spectral。")
        if not stages:
            continue
        steps = _step_count(engine, seg)
        if steps and max(stages) >= steps:
            raise ValueError(f"Spectral 步号 {max(stages)} 超出范围，本段可选 0 至 {steps - 1}。")
        if seg.get("height") and seg.get("width"):
            h, w = seg["height"] // 16, seg["width"] // 16
            for size in stages.values():
                if len(size) == 2 and (size[0] > h or size[1] > w):
                    raise ValueError(f"Spectral 步表中的潜空间尺寸不能超过 {h}x{w}（高x宽）。")
    return mode


def spectral_for_version(spectral: str, current: tuple[int, ...]) -> str:
    # v0.5.26 caps online delta. The scale in a fixed schedule is still allowed up to 1.
    params = spectral.partition(":")[2]
    if current >= (0, 5, 26) and params and "@" not in params and float(params.partition(":")[0]) > 0.25:
        raise ValueError(
            "Tela v0.5.26 起，Spectral 自动模式的 spectral_delta 不能超过 0.25。"
            "若希望从较小画面起步，请将 spectral_delta 设为 0.01，并调整 spectral_min_scale。"
        )
    # v0.5.24 moved fixed schedules under the on/speed prefixes.
    if current == (0, 5, 23) and spectral.startswith("on:") and "@" in spectral:
        return "fixed:" + spectral[3:]
    return spectral
