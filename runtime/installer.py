"""Independent Tela runtime installer & locator (zero dependency on Mie-Tela)."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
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
    m = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", out)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def choose_cuda_variant(requested: str | None = None) -> str:
    if not requested or requested == "auto":
        requested = os.environ.get("TELA_CUDA")
    if requested in ("cu128", "cu134"):
        return requested
    if requested:
        raise ValueError("CUDA 版本应为 cu128 或 cu134")
    ver = detect_cuda_driver_version()
    if ver and ver[0] >= 13:
        return "cu134"
    return "cu128"


def is_runtime_complete(directory: Path) -> bool:
    exe = find_executable_in_dir(directory)
    if exe is None or not all((directory / rel).is_file() for rel in REQUIRED_COMMON_FILES):
        return False
    try:
        find_h3_library(exe)
    except FileNotFoundError:
        return False
    return True


def find_executable_in_dir(directory: Path) -> Path | None:
    name = "tela.exe" if sys.platform == "win32" else "tela"
    exe = directory / "bin" / name
    return exe if exe.is_file() else None


def find_h3_library(executable: Path) -> Path:
    """Tela 0.5.20 renamed both the shared library and the C API from h3 to tela."""
    exe = executable.resolve()
    lib_dir = exe.parent.parent / "lib"
    if sys.platform == "win32":
        # 0.5.18/19 shipped tela.dll as an identical copy of h3.dll (h3_* exports).
        names, dirs = ("tela.dll", "h3.dll"), (exe.parent, lib_dir)
    else:
        names, dirs = ("libtela.so", "libh3.so"), (lib_dir, exe.parent)
    for name in names:
        for directory in dirs:
            candidate = directory / name
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(f"未找到 {' 或 '.join(names)}，请检查 Tela 安装目录：{exe}")


def runtime_root_from_executable(executable: Path) -> Path:
    return executable.resolve().parent.parent


def subprocess_env(executable: Path, extra_bin_dirs: tuple[str, ...] = ()) -> dict[str, str]:
    env = dict(os.environ)
    if sys.platform == "linux":
        lib_dir = str(find_h3_library(executable).parent)
        ld_parts = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p and p != lib_dir]
        env["LD_LIBRARY_PATH"] = ":".join([lib_dir, *ld_parts])
    # The worker needs the ffmpeg/ffprobe shim on Windows too.
    entries = [str(executable.resolve().parent), *extra_bin_dirs, *env.get("PATH", "").split(os.pathsep)]
    env["PATH"] = os.pathsep.join(dict.fromkeys(p for p in entries if p))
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
    from .c_abi import load_h3_library
    _, abi, *_ = load_h3_library(find_h3_library(executable))
    return "unknown", abi


def _active_marker(base: Path) -> Path:
    return base / "tela-pro-active.json"


def _activate(dest: Path) -> Path:
    # Remember files already present on activation. Comparing mtimes to the marker
    # can undo an upgrade on restart when a copied archive has a future timestamp.
    known = [_archive_id(p) for p in _local_archives(dest.parent.parent)]
    with NamedTemporaryFile("w", dir=dest.parent, delete=False, encoding="utf-8") as tmp:
        json.dump({"active": dest.name, "known_archives": known}, tmp)
    Path(tmp.name).replace(_active_marker(dest.parent))
    return dest


def _active_runtime(base: Path, *, seen_archive: Path | None = None) -> Path | None:
    try:
        marker = json.loads(_active_marker(base).read_text(encoding="utf-8"))
        name = marker["active"]
        if seen_archive and _archive_id(seen_archive) not in marker.get("known_archives", []):
            return None
        if isinstance(name, str) and name.startswith("tela-") and Path(name).name == name:
            dest = base / name
            if not dest.is_symlink() and is_runtime_complete(dest):
                return dest
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _candidate_runtime_dirs(root: Path | None = None) -> list[Path]:
    root = root or plugin_root()
    base = runtime_base_dir(root)
    dirs: list[Path] = []
    active = _active_runtime(base)
    if active:
        dirs.append(active)
    if base.is_dir():
        found = sorted(
            [p for p in base.iterdir() if not p.is_symlink() and p.is_dir() and is_runtime_complete(p)],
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


def _check_archive_name(name: str) -> None:
    # Treat both separators as paths, including in zip files made on Windows.
    path = PureWindowsPath(name)
    if path.anchor or ".." in path.parts or ":" in name:
        raise RuntimeError(f"Unsafe archive path: {name}")


def _safe_extract_tar(archive: Path, dest: Path) -> None:
    with tarfile.open(archive, "r|*") as tf:
        for member in tf:
            _check_archive_name(member.name)
            if member.issym():
                # Official Linux builds include sibling links to versioned libav*.so files.
                _check_archive_name(member.linkname)
                if PureWindowsPath(member.linkname).name != member.linkname or member.linkname == ".":
                    raise RuntimeError(f"Unsafe archive link: {member.linkname}")
            elif not (member.isfile() or member.isdir()):
                raise RuntimeError(f"Unsafe archive member: {member.name}")
            if hasattr(tarfile, "data_filter"):
                tf.extract(member, dest, filter="data")
            else:  # Python 3.10/3.11 before the extraction filters were backported.
                member.mode &= 0o755
                tf.extract(member, dest)


def _safe_extract_zip(archive: Path, dest: Path) -> None:
    with zipfile.ZipFile(archive, "r") as zf:
        for info in zf.infolist():
            _check_archive_name(info.filename)
        zf.extractall(dest)


def _local_archives(root: Path) -> list[Path]:
    pattern = "tela-windows-x86_64*.zip" if sys.platform == "win32" else "tela-linux-x86_64*.tar.gz"
    return [path for path in root.glob(pattern) if path.is_file()]


def _archive_id(archive: Path) -> str:
    info = archive.stat()
    return f"{archive.name}:{info.st_size}:{info.st_mtime_ns}"


def _offline_archive(root: Path, variant: str, tag: str | None, fallback: bool) -> tuple[Path, str] | None:
    candidates = []
    for archive in _local_archives(root):
        version = re.search(r"v\d+\.\d+\.\d+", archive.name)
        if tag and (not version or version.group() != tag):
            continue
        match = re.search(r"-cu(\d+)", archive.name)
        # Unsuffixed official archives alias cu128.
        cuda = f"cu{match[1]}" if match else "cu128"
        if cuda == variant or (fallback and cuda == "cu128"):
            candidates.append((archive, cuda))
    return max(candidates, key=lambda pair: (pair[1] == variant, pair[0].stat().st_mtime_ns), default=None)


def _release_tag(version: str) -> str:
    if not re.fullmatch(r"v?\d+\.\d+\.\d+", version):
        raise ValueError("Tela 版本应为 latest 或形如 v0.5.26 的版本号")
    return version if version.startswith("v") else f"v{version}"


def _verify_checksum(archive: Path, checksums: Path) -> None:
    expected = re.search(
        rf"^([0-9a-f]{{64}})\s+\*?{re.escape(archive.name)}$", checksums.read_text(encoding="utf-8"), re.M
    )
    if expected is None:
        raise RuntimeError(f"SHA256SUMS.txt 中缺少 {archive.name}")
    digest = hashlib.sha256()
    with archive.open("rb") as src:
        for chunk in iter(lambda: src.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected[1]:
        raise RuntimeError(f"Tela 安装包 SHA256 校验失败：{archive.name}")


def install_runtime(
    root: Path | None = None,
    *,
    version: str = "latest",
    cuda_variant: str | None = None,
    offline_only: bool = False,
    upgrade: bool = False,
) -> Path | None:
    """Install a matching offline archive, or request an official release on upgrade."""
    root = root or plugin_root()
    base = runtime_base_dir(root)
    if os.environ.get("TELA_EXECUTABLE"):
        if offline_only:
            return None
        raise RuntimeError("已设置 TELA_EXECUTABLE，请更新其指向的运行时或先取消该变量。")
    if sys.platform not in ("win32", "linux") or platform.machine().lower() not in ("x86_64", "amd64"):
        if offline_only:
            return None
        raise RuntimeError(f"Tela 预编译包仅支持 Linux/Windows x86_64，当前为 {sys.platform} {platform.machine()}")
    # ComfyUI imports the plugin on every start. Avoid launching nvidia-smi
    # if no offline archive could be installed.
    if offline_only and not _local_archives(root):
        return None
    tag = None if version == "latest" else _release_tag(version)
    variant = choose_cuda_variant(cuda_variant)
    target = "win64" if sys.platform == "win32" else "linux-x86_64"
    auto = cuda_variant in (None, "auto") and not os.environ.get("TELA_CUDA")
    offline = None if upgrade else _offline_archive(root, variant, tag, fallback=auto)
    if not offline and offline_only:
        return None
    base.mkdir(parents=True, exist_ok=True)
    if offline:
        archive, variant = offline
        active = _active_runtime(base, seen_archive=archive)
        if offline_only and not tag and active and (auto or active.name.endswith(f"-{variant}")):
            return active
        archive_id = hashlib.sha256(_archive_id(archive).encode()).hexdigest()[:16]
        dir_name = f"tela-offline-{archive_id}-{target}-{variant}"
        return _extract_and_activate(archive, base, dir_name, delete_archive=False)

    tag = tag or _release_tag(_latest_release_tag())
    dir_name = f"tela-{tag}-{target}-{variant}"
    dest = base / dir_name
    if not dest.is_symlink() and is_runtime_complete(dest):
        return _activate(dest)
    url = f"{GITHUB_DOWNLOAD_BASE}/download/{tag}"
    with TemporaryDirectory(prefix="tela-dl-", dir=base) as tmp:
        archive = Path(tmp) / _archive_asset_name(variant)
        sums = Path(tmp) / "SHA256SUMS.txt"
        _download_file(f"{url}/{sums.name}", sums)
        _download_file(f"{url}/{archive.name}", archive)
        _verify_checksum(archive, sums)
        return _extract_and_activate(archive, base, dir_name, delete_archive=False)


def _extract_and_activate(archive: Path, base: Path, dir_name: str, *, delete_archive: bool) -> Path:
    dest = base / dir_name
    if not dir_name.startswith("tela-") or Path(dir_name).name != dir_name or dest.is_symlink():
        raise ValueError(f"Unsafe runtime directory: {dir_name}")
    if is_runtime_complete(dest):
        return _activate(dest)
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
            raise RuntimeError(f"归档缺少 Tela 可执行文件、动态库、tokenizer 或预设：{archive.name}")

        if sys.platform != "win32":
            tela_bin = staged / "bin" / "tela"
            tela_bin.chmod(tela_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        if dest.exists():
            raise RuntimeError(f"安装目录不完整，请先移走该目录：{dest}")
        staged.rename(dest)

    if delete_archive:
        archive.unlink(missing_ok=True)
    return _activate(dest)


def check_runtime_status(root: Path | None = None, *, extra_bin_dirs: tuple[str, ...] = ()) -> dict:
    root = root or plugin_root()
    try:
        exe = find_executable(root)
    except FileNotFoundError as exc:
        return {"runtime_ready": False, "status": str(exc), "executable": "", "abi_version": None}

    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        library = find_h3_library(exe)
        env = subprocess_env(exe, extra_bin_dirs=extra_bin_dirs)
        res = subprocess.run(
            [str(exe), "doctor", "--json"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            env={**env, "NO_COLOR": "1"}, timeout=15, creationflags=flags,
        )
        if not res.stdout.strip():
            raise RuntimeError(res.stderr.strip()[:500] or f"exit {res.returncode}")
        report = json.loads(res.stdout)
        abi = report.get("abi_version")
        ver = report.get("version")
        if not ver or abi is None:
            ver, abi = probe_abi_and_version(exe)
        gpu = report.get("gpu") or {}
        toolkit = (report.get("build") or {}).get("cuda_toolkit", "?")
        if not isinstance(gpu, dict):
            raise ValueError("无效的 GPU 诊断信息")
    except Exception as exc:
        return {"runtime_ready": False, "status": f"tela doctor 失败: {exc}", "executable": str(exe), "abi_version": None}

    # doctor can exit 1 for missing standalone models. ComfyUI supplies those itself.
    gpu_ok = (
        gpu.get("ok") is True and gpu.get("kernel_image_ok", True) is True
        and gpu.get("support") not in ("unsupported", "no_kernel_image", "cuda_error")
    )
    summary = (
        f"Tela v{ver} (ABI v{abi}) | {library.name} | CUDA {toolkit} | "
        f"GPU: {gpu.get('name', '?')} (cc={gpu.get('cc', '?')}) | "
        f"VRAM free={gpu.get('vram_free_mb', '?')}/{gpu.get('vram_total_mb', '?')} MB | "
        f"exe={exe}"
    )
    ready = isinstance(abi, int) and abi in SUPPORTED_ABIS and gpu_ok
    if not gpu_ok:
        summary += f" | GPU未就绪: {gpu.get('kernel_image_error') or gpu.get('support', 'unsupported')}"
    elif abi not in SUPPORTED_ABIS:
        summary += f" | ABI不受支持(需要4或5)"
    return {
        "runtime_ready": ready,
        "status": summary,
        "executable": str(exe),
        "library": str(library),
        "cuda_toolkit": toolkit,
        "version": ver,
        "abi_version": abi,
        "gpu": gpu,
    }
