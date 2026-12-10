"""Independent Tela runtime installer & locator (zero dependency on Mie-Tela)."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
import zipfile

REPO = "sfumato-ai/tela"
GITHUB_API_LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
GITHUB_DOWNLOAD_BASE = f"https://github.com/{REPO}/releases"

REQUIRED_COMMON_FILES = (
    "assets/qwen2-tokenizer/vocab.json",
    "assets/qwen2-tokenizer/merges.txt",
    "assets/h3-act-scales.safetensors",
    "presets/default.txt",
)
REQUIRED_WINDOWS_FILES = (
    "bin/tela.exe",
    "bin/h3.dll",
    "bin/tela.dll",
    *REQUIRED_COMMON_FILES,
)
REQUIRED_LINUX_FILES = (
    "bin/tela",
    "lib/libh3.so",
    *REQUIRED_COMMON_FILES,
)
SUPPORTED_ABIS = (4, 5)


def plugin_root() -> Path:
    return Path(__file__).resolve().parent.parent


def runtime_base_dir(root: Path | None = None) -> Path:
    return (root or plugin_root()) / ".runtime"


def detect_cuda_driver_version() -> tuple[int, int] | None:
    try:
        out = subprocess.check_output(["nvidia-smi"], stderr=subprocess.DEVNULL, text=True, timeout=6)
    except Exception:
        return None
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def choose_cuda_variant(requested: str | None = None) -> str:
    if requested in ("cu128", "cu134"):
        return requested
    ver = detect_cuda_driver_version()
    if ver and ver[0] >= 13:
        return "cu134"
    return "cu128"


def _required_files() -> tuple[str, ...]:
    return REQUIRED_WINDOWS_FILES if sys.platform == "win32" else REQUIRED_LINUX_FILES


def is_runtime_complete(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    return all((directory / rel).is_file() for rel in _required_files())


def find_executable_in_dir(directory: Path) -> Path | None:
    name = "tela.exe" if sys.platform == "win32" else "tela"
    exe = directory / "bin" / name
    return exe if exe.is_file() else None


def find_h3_library(executable: Path) -> Path:
    exe = executable.resolve()
    root = exe.parent.parent
    if sys.platform == "win32":
        candidates = [exe.parent / "h3.dll", root / "lib" / "h3.dll"]
    else:
        candidates = [root / "lib" / "libh3.so", exe.parent / "libh3.so"]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(f"libh3 not found next to {exe}")


def runtime_root_from_executable(executable: Path) -> Path:
    return executable.resolve().parent.parent


def subprocess_env(executable: Path, extra_bin_dirs: tuple[str, ...] = ()) -> dict[str, str]:
    env = dict(os.environ)
    if sys.platform != "linux":
        return env
    lib_dir = str(find_h3_library(executable).parent)
    ld_parts = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p and p != lib_dir]
    env["LD_LIBRARY_PATH"] = ":".join([lib_dir, *ld_parts])
    path_parts = [p for p in env.get("PATH", "").split(":") if p]
    for d in reversed(extra_bin_dirs):
        if d and d not in path_parts:
            path_parts.insert(0, d)
    exe_bin = str(executable.resolve().parent)
    if exe_bin not in path_parts:
        path_parts.insert(0, exe_bin)
    env["PATH"] = ":".join(path_parts)
    return env


def probe_abi_and_version(executable: Path) -> tuple[str, int]:
    env = subprocess_env(executable)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    res = subprocess.run(
        [str(executable), "--version"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        env=env, timeout=10, creationflags=flags,
    )
    txt = (res.stdout or "") + "\n" + (res.stderr or "")
    m = re.search(r"(\d+\.\d+\.\d+)\s*\(abi\s*v?(\d+)\)", txt, re.IGNORECASE)
    if m:
        return m.group(1), int(m.group(2))
    # Fallback: read h3_abi_version() directly from libh3
    lib_path = find_h3_library(executable)
    lib = ctypes.CDLL(str(lib_path))
    lib.h3_abi_version.restype = ctypes.c_uint32
    return "unknown", int(lib.h3_abi_version())


def _active_marker(base: Path) -> Path:
    return base / "tela-pro-active.json"


def _candidate_runtime_dirs(root: Path | None = None) -> list[Path]:
    root = root or plugin_root()
    base = runtime_base_dir(root)
    dirs: list[Path] = []
    marker = _active_marker(base)
    if marker.is_file():
        try:
            active_name = json.loads(marker.read_text(encoding="utf-8")).get("active")
            if active_name:
                p = base / active_name
                if is_runtime_complete(p):
                    dirs.append(p)
        except Exception:
            pass
    if base.is_dir():
        found = sorted(
            [p for p in base.iterdir() if p.is_dir() and is_runtime_complete(p)],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for p in found:
            if p not in dirs:
                dirs.append(p)
    # Optional fallback: reuse existing Mie-Tela .runtime if present on server (read-only fallback)
    custom_nodes = root.parent
    mie_rt = custom_nodes / "ComfyUI-Mie-Tela" / ".runtime"
    if mie_rt.is_dir():
        for p in sorted(mie_rt.iterdir(), key=lambda x: x.name, reverse=True):
            if p.is_dir() and is_runtime_complete(p) and p not in dirs:
                dirs.append(p)
    return dirs


def find_executable(root: Path | None = None) -> Path:
    env_exe = os.environ.get("TELA_EXECUTABLE")
    if env_exe:
        p = Path(env_exe).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"TELA_EXECUTABLE missing: {p}")
        return p

    for d in _candidate_runtime_dirs(root):
        exe = find_executable_in_dir(d)
        if exe is not None:
            return exe

    name = "tela.exe" if sys.platform == "win32" else "tela"
    on_path = shutil.which(name)
    if on_path:
        p = Path(on_path).resolve()
        try:
            find_h3_library(p)
            return p
        except FileNotFoundError:
            pass

    local_bin = Path.home() / ".local" / "bin" / name
    if local_bin.is_file():
        try:
            find_h3_library(local_bin)
            return local_bin.resolve()
        except FileNotFoundError:
            pass

    raise FileNotFoundError(
        "未找到 Tela 运行时。请点击节点「Tela Pro Check Runtime」自动下载安装，"
        "或把 tela-linux-x86_64-*.tar.gz（或 Windows zip）放到本插件目录后重启 ComfyUI，"
        "或设置环境变量 TELA_EXECUTABLE。"
    )


def _archive_asset_name(cuda_variant: str) -> str:
    if sys.platform == "win32":
        return f"tela-windows-x86_64-{cuda_variant}.zip"
    return f"tela-linux-x86_64-{cuda_variant}.tar.gz"


def _latest_release_tag() -> str:
    req = Request(GITHUB_API_LATEST, headers={"User-Agent": "ComfyUI-Tela-Director-Pro"})
    with urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    tag = data.get("tag_name")
    if not tag:
        raise RuntimeError("GitHub latest release tag not found")
    return str(tag)


def _download_file(url: str, dst: Path) -> None:
    if shutil.which("curl"):
        res = subprocess.run(
            ["curl", "-fL", "--retry", "4", "--retry-delay", "2", "--connect-timeout", "15", "-o", str(dst), url],
            capture_output=True, text=True, check=False,
        )
        if res.returncode == 0 and dst.is_file() and dst.stat().st_size > 0:
            return
    req = Request(url, headers={"User-Agent": "ComfyUI-Tela-Director-Pro"})
    with urlopen(req, timeout=180) as resp, open(dst, "wb") as fp:
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            fp.write(chunk)


def _safe_extract_tar(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            rel = PurePosixPath(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError(f"Unsafe archive path: {member.name}")
            target = (dest_resolved / str(rel)).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise RuntimeError(f"Archive path escapes destination: {member.name}")
        tf.extractall(dest_resolved)


def _safe_extract_zip(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(archive, "r") as zf:
        for info in zf.infolist():
            rel = PurePosixPath(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError(f"Unsafe zip path: {info.filename}")
        zf.extractall(dest_resolved)


def _find_offline_archives(root: Path) -> list[Path]:
    patterns = ("tela-windows-x86_64*.zip",) if sys.platform == "win32" else ("tela-linux-x86_64*.tar.gz",)
    found: list[Path] = []
    for pat in patterns:
        found.extend(sorted(root.glob(pat)))
    return found


def install_runtime(
    root: Path | None = None,
    *,
    version: str = "latest",
    cuda_variant: str | None = None,
    offline_only: bool = False,
) -> Path | None:
    """Install official sfumato-ai/tela binary + libh3 into .runtime/ without Mie-Tela."""
    root = root or plugin_root()
    base = runtime_base_dir(root)
    base.mkdir(parents=True, exist_ok=True)
    variant = choose_cuda_variant(cuda_variant)

    offline = _find_offline_archives(root)
    archive_to_use: Path | None = offline[0] if offline else None

    if archive_to_use is None:
        if offline_only:
            return None
        if platform.machine().lower() not in ("x86_64", "amd64"):
            raise RuntimeError(f"Tela 预编译包仅支持 x86_64/AMD64，当前架构为 {platform.machine()}")
        tag = _latest_release_tag() if version == "latest" else (version if version.startswith("v") else f"v{version}")
        asset = _archive_asset_name(variant)
        url = f"{GITHUB_DOWNLOAD_BASE}/download/{tag}/{asset}"
        dir_name = f"tela-{tag}-{'win64' if sys.platform == 'win32' else 'linux-x86_64'}-{variant}"
        dest = base / dir_name
        if is_runtime_complete(dest):
            _active_marker(base).write_text(json.dumps({"active": dir_name}), encoding="utf-8")
            return dest

        with TemporaryDirectory(prefix="tela-dl-", dir=base) as tmp:
            dl_path = Path(tmp) / asset
            _download_file(url, dl_path)
            return _extract_and_activate(dl_path, base, dir_name, delete_archive=False)

    tag_match = re.search(r"v\d+\.\d+\.\d+", archive_to_use.name)
    tag_part = tag_match.group(0) if tag_match else "offline"
    dir_name = f"tela-{tag_part}-{'win64' if sys.platform == 'win32' else 'linux-x86_64'}-{variant}"
    return _extract_and_activate(archive_to_use, base, dir_name, delete_archive=False)


def _extract_and_activate(archive: Path, base: Path, dir_name: str, *, delete_archive: bool) -> Path:
    dest = base / dir_name
    with TemporaryDirectory(prefix="tela-stage-", dir=base) as tmp:
        staged = Path(tmp) / "rt"
        staged.mkdir(parents=True, exist_ok=True)
        if archive.suffix == ".zip":
            _safe_extract_zip(archive, staged)
        else:
            _safe_extract_tar(archive, staged)
        # Handle archives that wrap everything in a single top-level directory
        if not is_runtime_complete(staged):
            subdirs = [p for p in staged.iterdir() if p.is_dir()]
            if len(subdirs) == 1 and is_runtime_complete(subdirs[0]):
                staged = subdirs[0]
        if not is_runtime_complete(staged):
            raise RuntimeError(f"归档缺少必需文件（bin/tela, lib/libh3.so, tokenizer）: {archive.name}")

        if sys.platform != "win32":
            tela_bin = staged / "bin" / "tela"
            tela_bin.chmod(tela_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(staged), str(dest))

    _active_marker(base).write_text(json.dumps({"active": dir_name}), encoding="utf-8")
    if delete_archive:
        archive.unlink(missing_ok=True)
    return dest


def check_runtime_status(root: Path | None = None, *, extra_bin_dirs: tuple[str, ...] = ()) -> dict:
    root = root or plugin_root()
    try:
        exe = find_executable(root)
    except FileNotFoundError as exc:
        return {"runtime_ready": False, "status": str(exc), "executable": "", "abi_version": None}

    env = subprocess_env(exe, extra_bin_dirs=extra_bin_dirs)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        res = subprocess.run(
            [str(exe), "doctor", "--json"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            env={**env, "NO_COLOR": "1"}, timeout=15, creationflags=flags,
        )
        report = json.loads(res.stdout)
    except Exception as exc:
        return {"runtime_ready": False, "status": f"tela doctor 失败: {exc}", "executable": str(exe), "abi_version": None}

    abi = report.get("abi_version")
    gpu = report.get("gpu") or {}
    gpu_ok = gpu.get("ok") is True
    ver, _ = probe_abi_and_version(exe)
    summary = (
        f"Tela v{ver} (ABI v{abi}) | GPU: {gpu.get('name', '?')} (cc={gpu.get('cc', '?')}) | "
        f"VRAM free={gpu.get('vram_free_mb', '?')}/{gpu.get('vram_total_mb', '?')} MB | "
        f"exe={exe}"
    )
    ready = isinstance(abi, int) and abi in SUPPORTED_ABIS and gpu_ok
    if not gpu_ok:
        summary += f" | GPU未就绪: {gpu.get('support', 'unsupported')}"
    elif abi not in SUPPORTED_ABIS:
        summary += f" | ABI不受支持(需要4或5)"
    return {
        "runtime_ready": ready,
        "status": summary,
        "executable": str(exe),
        "library": str(find_h3_library(exe)),
        "version": ver,
        "abi_version": abi,
        "gpu": gpu,
    }
