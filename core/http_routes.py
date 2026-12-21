"""Backend HTTP routes for the Director's runtime status and media controls."""

from __future__ import annotations

import asyncio
from functools import lru_cache
import logging
import os
from pathlib import Path

from aiohttp import web

from ..io_lib.media_io import find_ffmpeg
from ..runtime.installer import find_executable, probe_abi_and_version

log = logging.getLogger("ComfyUI-Tela-Director-Pro.routes")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}

_REGISTERED = set()


@lru_cache(maxsize=1)
def _probe_version(executable: Path, mtime_ns: int) -> tuple[str, int]:
    # Include mtime in the key for in-place updates to TELA_EXECUTABLE.
    return probe_abi_and_version(executable)


def _runtime_version() -> tuple[str | None, int | None]:
    executable = find_executable()
    version, abi = _probe_version(executable, executable.stat().st_mtime_ns)
    return (None if version == "unknown" else version), abi


async def route_runtime_version(request: web.Request) -> web.Response:
    try:
        version, abi = await asyncio.to_thread(_runtime_version)
    except Exception as exc:
        log.debug("Tela version unavailable: %s", exc)
        version = abi = None
    return web.json_response(
        {"version": version, "abi_version": abi}, headers={"Cache-Control": "no-store"}
    )


def _input_dir() -> Path:
    import folder_paths
    return Path(folder_paths.get_input_directory()).resolve()


def _list_media(kind: str) -> list[str]:
    base = _input_dir()
    if not base.is_dir():
        return []
    if kind == "image":
        exts = IMAGE_EXTS
    elif kind == "video":
        exts = VIDEO_EXTS
    elif kind == "audio":
        exts = AUDIO_EXTS
    elif kind == "mask":
        exts = IMAGE_EXTS | VIDEO_EXTS
    else:
        exts = IMAGE_EXTS | VIDEO_EXTS | AUDIO_EXTS

    items: list[str] = []
    for p in base.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            items.append(p.relative_to(base).as_posix())
    items.sort()
    return items


async def route_list_media(request: web.Request) -> web.Response:
    kind = str(request.query.get("kind") or "all").strip().lower()
    try:
        items = _list_media(kind)
        return web.json_response({"items": items})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


async def route_probe_video(request: web.Request) -> web.Response:
    import cv2

    rel = str(request.query.get("file") or "").strip()
    if not rel:
        try:
            body = await request.json()
            rel = str(body.get("file") or "").strip()
        except Exception:
            pass
    if not rel:
        return web.json_response({"error": "missing file"}, status=400)
    base = _input_dir()
    target = (base / rel).resolve()
    if not str(target).startswith(str(base)) or not target.is_file():
        return web.json_response({"error": f"file not found: {rel}"}, status=404)

    cap = cv2.VideoCapture(str(target))
    if not cap.isOpened():
        return web.json_response({"error": "cannot open video"}, status=400)
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = (n / fps) if (fps > 0 and n > 0) else 0.0
        return web.json_response({"width": w, "height": h, "fps": fps, "frame_count": n, "duration": dur})
    finally:
        cap.release()


async def route_upload_media(request: web.Request) -> web.Response:
    reader = await request.multipart()
    field = await reader.next()
    if field is None:
        return web.json_response({"error": "empty multipart"}, status=400)
    filename = Path(field.filename or "upload.bin").name
    base = _input_dir()
    sub = base / "tela_pro_uploads"
    sub.mkdir(parents=True, exist_ok=True)
    dst = sub / filename
    stem, ext = dst.stem, dst.suffix
    idx = 1
    while dst.exists():
        dst = sub / f"{stem}_{idx}{ext}"
        idx += 1
    with open(dst, "wb") as fp:
        while True:
            chunk = await field.read_chunk(1024 * 1024)
            if not chunk:
                break
            fp.write(chunk)
    rel = dst.relative_to(base).as_posix()
    return web.json_response({"file": rel, "name": dst.name})


async def route_view_thumb(request: web.Request) -> web.Response:
    """Serve thumbnail JPEG for input image or video first frame."""
    import cv2

    rel = str(request.query.get("file") or "").strip()
    if not rel:
        return web.Response(status=400)
    base = _input_dir()
    target = (base / rel).resolve()
    if not str(target).startswith(str(base)) or not target.is_file():
        return web.Response(status=404)

    ext = target.suffix.lower()
    if ext in IMAGE_EXTS:
        img = cv2.imread(str(target))
    elif ext in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(target))
        ok, img = cap.read()
        cap.release()
        if not ok:
            img = None
    else:
        return web.Response(status=415)

    if img is None:
        return web.Response(status=404)
    h, w = img.shape[:2]
    scale = min(1.0, 240.0 / max(w, h, 1))
    if scale < 1.0:
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return web.Response(status=500)
    return web.Response(body=buf.tobytes(), content_type="image/jpeg")


async def route_view_media(request: web.Request) -> web.Response:
    """Serve raw input media (video/audio/image) with Range support for inline playback."""
    rel = str(request.query.get("file") or "").strip()
    if not rel:
        return web.Response(status=400)
    base = _input_dir()
    target = (base / rel).resolve()
    if not str(target).startswith(str(base)) or not target.is_file():
        return web.Response(status=404)
    return web.FileResponse(target)


async def route_probe_audio(request: web.Request) -> web.Response:
    """Return audio duration in seconds using ffmpeg/wave/cv2."""
    rel = str(request.query.get("file") or "").strip()
    if not rel:
        return web.json_response({"error": "missing file"}, status=400)
    base = _input_dir()
    target = (base / rel).resolve()
    if not str(target).startswith(str(base)) or not target.is_file():
        return web.json_response({"error": f"file not found: {rel}"}, status=404)
    import re, subprocess
    proc = subprocess.run([find_ffmpeg(), "-i", str(target)], capture_output=True, text=True, check=False)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr or "")
    dur = 0.0
    if m:
        dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    return web.json_response({"duration": dur})


def register_routes() -> bool:
    try:
        from server import PromptServer
    except Exception:
        return False
    inst = getattr(PromptServer, "instance", None)
    if inst is None or getattr(inst, "routes", None) is None:
        return False
    key = id(inst)
    if key in _REGISTERED:
        return True
    r = inst.routes
    r.get("/tela_pro/runtime_version")(route_runtime_version)
    r.get("/tela_pro/list_media")(route_list_media)
    r.get("/tela_pro/probe_video")(route_probe_video)
    r.post("/tela_pro/probe_video")(route_probe_video)
    r.get("/tela_pro/probe_audio")(route_probe_audio)
    r.post("/tela_pro/upload_media")(route_upload_media)
    r.get("/tela_pro/thumb")(route_view_thumb)
    r.get("/tela_pro/media")(route_view_media)
    _REGISTERED.add(key)
    return True
