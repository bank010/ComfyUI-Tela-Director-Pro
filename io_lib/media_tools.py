"""Shared FFmpeg/FFprobe lookup and on-demand diagnostics for the runtime node."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess


def _executable(path: Path) -> bool:
    return path.is_absolute() and path.is_file() and os.access(path, os.X_OK)


def _media_tool(name: str) -> str | None:
    key = "TELA_" + name.upper()
    override = os.environ.get(key)
    if override:
        # Tela reads the override verbatim in a worker with a different cwd.
        if not _executable(Path(override)):
            raise FileNotFoundError(f"{key} 需要可执行文件的绝对路径，当前值为 {override}")
        return override
    # Never launch a program from a relative PATH entry or the current workflow directory.
    filename = name + (".exe" if os.name == "nt" else "")
    for entry in os.get_exec_path():
        candidate = Path(entry.strip('"')) / filename
        if _executable(candidate):
            return str(candidate)
    return None


def find_ffmpeg() -> str:
    exe = _media_tool("ffmpeg")
    if exe:
        return exe
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        candidate = get_ffmpeg_exe()
        if candidate and _executable(Path(candidate)):
            return candidate
    except (ImportError, OSError, RuntimeError):
        pass
    raise FileNotFoundError("未找到 ffmpeg。请安装完整 FFmpeg 并加入 PATH，或设置 TELA_FFMPEG。")


def find_ffprobe() -> str | None:
    exe = _media_tool("ffprobe")
    if exe:
        return exe
    try:
        ffmpeg = find_ffmpeg()
    except FileNotFoundError:
        return None
    sibling = Path(ffmpeg).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
    return str(sibling) if _executable(sibling) else None


def _version(exe: str, name: str) -> str:
    result = subprocess.run(
        [exe, "-version"], capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=4, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode:
        raise RuntimeError(f"退出码 {result.returncode}")
    parts = result.stdout.split(maxsplit=3)
    if len(parts) < 3 or parts[:2] != [name, "version"]:
        raise RuntimeError(f"未返回 {name} 版本")
    return parts[2]


def media_tool_status() -> str:
    """Diagnose optional tools independently without changing Tela readiness."""
    messages = []
    ffmpeg_ready = False
    for label, locate in (("FFmpeg", find_ffmpeg), ("FFprobe", find_ffprobe)):
        exe = None
        try:
            exe = locate()
            if not exe:
                fallback = "，可使用内置 Python 兼容脚本" if os.name != "nt" and ffmpeg_ready else ""
                messages.append(f"{label} 未找到{fallback}。请安装完整 FFmpeg 并加入 PATH，或设置 TELA_FFPROBE。")
                continue
            version = _version(exe, label.lower())
            messages.append(f"{label} {version} 可用 · {exe}")
            if label == "FFmpeg":
                ffmpeg_ready = True
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            detail = "检测超时" if isinstance(exc, subprocess.TimeoutExpired) else str(exc)
            if exe:
                detail = f"{exe}（{detail}）。请检查 PATH 或设置 TELA_{label.upper()}。"
            messages.append(f"{label} 不可用 · {detail}")
    return " | ".join(messages)
