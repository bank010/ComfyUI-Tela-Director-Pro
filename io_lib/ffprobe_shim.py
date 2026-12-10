"""Python-based ffprobe shim when only ffmpeg (e.g. imageio-ffmpeg) is installed."""

from __future__ import annotations

import os
import re
import subprocess
import sys


def _run_ffmpeg_info(path: str) -> str:
    ffmpeg = os.environ.get("TELA_PRO_FFMPEG_BIN") or "ffmpeg"
    p = subprocess.run([ffmpeg, "-hide_banner", "-i", path], capture_output=True, text=True, errors="replace")
    return p.stderr or ""


def _parse_streams(stderr: str) -> tuple[dict | None, dict | None]:
    vinfo = None
    ainfo = None
    for line in stderr.splitlines():
        if "Stream #" in line and "Video:" in line and vinfo is None:
            m_wh = re.search(r",\s*(\d{2,5})x(\d{2,5})\b", line)
            m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", line)
            m_tbr = re.search(r"(\d+(?:\.\d+)?)\s*tbr", line)
            fps = float(m_fps.group(1)) if m_fps else (float(m_tbr.group(1)) if m_tbr else 24.0)
            if m_wh:
                vinfo = {
                    "codec_type": "video",
                    "width": int(m_wh.group(1)),
                    "height": int(m_wh.group(2)),
                    "fps": fps,
                }
        elif "Stream #" in line and "Audio:" in line and ainfo is None:
            m_sr = re.search(r"(\d+)\s*Hz", line)
            ainfo = {
                "codec_type": "audio",
                "sample_rate": int(m_sr.group(1)) if m_sr else 48000,
            }
    return vinfo, ainfo


def main() -> int:
    args = sys.argv[1:]
    select = ""
    entries = ""
    fmt = "default"
    target = ""
    i = 0
    while i < len(args):
        a = args[i]
        if a == "-select_streams" and i + 1 < len(args):
            select = args[i + 1]
            i += 2
        elif a == "-show_entries" and i + 1 < len(args):
            entries = args[i + 1]
            i += 2
        elif a == "-of" and i + 1 < len(args):
            fmt = args[i + 1]
            i += 2
        elif a in ("-v", "-loglevel") and i + 1 < len(args):
            i += 2
        elif a.startswith("-"):
            i += 1
        else:
            target = a
            i += 1

    if not target:
        return 1
    vinfo, ainfo = _parse_streams(_run_ffmpeg_info(target))

    if fmt.startswith("csv"):
        if select.startswith("a"):
            if not ainfo:
                return 0
            if "codec_type" in entries:
                print("audio")
            elif "sample_rate" in entries:
                print(ainfo["sample_rate"])
            return 0
        if not vinfo:
            return 1
        if "width" in entries and "height" in entries:
            print(f"{vinfo['width']},{vinfo['height']}")
        elif "width" in entries:
            print(vinfo["width"])
        elif "height" in entries:
            print(vinfo["height"])
        return 0

    # default=noprint_wrappers=1
    if vinfo and (not select or select.startswith("v")):
        fps = vinfo["fps"]
        fps_num = int(round(fps * 1000))
        print("codec_type=video")
        print(f"width={vinfo['width']}")
        print(f"height={vinfo['height']}")
        print(f"r_frame_rate={fps_num}/1000")
        print(f"avg_frame_rate={fps_num}/1000")
    if ainfo and (not select or select.startswith("a")):
        print("codec_type=audio")
        print(f"sample_rate={ainfo['sample_rate']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
