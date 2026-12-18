"""Chain local RefMod files and optional MiniMaxH3Mod loader outputs."""

from __future__ import annotations

from pathlib import Path

from ..core.refmods import RefMod
from ..io_lib.paths import list_models, resolve_model_path


def register_refmods():
    try:
        import folder_paths
    except ImportError:  # Allow tools outside ComfyUI to import the node package.
        return
    folder_paths.add_model_folder_path("refmods", str(Path(folder_paths.models_dir) / "refmods"))


def _files():
    return {name.replace("\\", "/"): name for name in list_models("refmods")
            if name.lower().endswith(".safetensors")}


def _path(selection: str) -> Path:
    name = _files().get(selection.replace("\\", "/"))
    if name is None:
        raise ValueError(f"找不到 RefMod {selection}，请在 models/refmods/ 中选择 .safetensors 文件。")
    return resolve_model_path("refmods", name)


def timeline_refmods(rows: list, index: int) -> tuple[RefMod, ...]:
    """Resolve only files exposed by the same model list as Tela Pro RefMod."""
    entries = []
    for i, row in enumerate(rows, 1):
        if row is None:
            continue
        label = f"第 {index} 段第 {i} 个 RefMod"
        if not isinstance(row, dict) or not isinstance(row.get("file", ""), str):
            raise ValueError(f"{label} 需要指定文件名。")
        name = row.get("file", "").strip()
        if name in ("", "none"):
            continue
        strength = row.get("strength", 1.0)
        if type(strength) in (int, float) and strength == 0:
            continue
        try:
            entries.append(RefMod(_path(name), strength, row.get("copies", 1)))
        except (ValueError, FileNotFoundError) as exc:
            raise ValueError(f"{label} 无法加载。{exc}") from exc
    return tuple(entries)


class TelaProRefMod:
    CATEGORY = "TelaDirectorPro"
    DESCRIPTION = "将预编码的图片、视频或声音用于 Ref2V，无需锁帧。可串联多份素材，或接入 MiniMaxH3Mod 的 mods。"
    FUNCTION = "build"
    RETURN_TYPES = ("TELA_PRO_REFMODS",)
    RETURN_NAMES = ("refmods",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "refmod": (["none", *_files()], {
                    "default": "none", "tooltip": "选择 models/refmods/ 中的文件。none 仅使用已连接的输入。",
                }),
                "strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "所选文件的参考强度。0 跳过该文件。外部加载器保留自己的强度。",
                }),
                "copies": ("INT", {
                    "default": 1, "min": 1, "max": 10,
                    "tooltip": "所选文件的副本数。增加副本会占用更多上下文和显存。",
                }),
            },
            "optional": {
                "previous": ("TELA_PRO_REFMODS", {"tooltip": "可串接上一个 Tela Pro RefMod 节点。"}),
                "mods": ("H3_REF_MODS", {"tooltip": "可选接入 Load H3 RefMods 或 Load H3 RefMod Axis 的 mods。"}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, refmod="none", strength=1.0, **kwargs):
        if refmod == "none" or not strength:
            return None
        stat = _path(refmod).stat()
        return stat.st_size, stat.st_mtime_ns

    def build(self, refmod="none", strength=1.0, copies=1, previous=None, mods=None):
        entries = list(previous or ())
        if mods is not None:
            if not isinstance(mods, (list, tuple)):
                raise ValueError("mods 需要 MiniMaxH3Mod 的 H3_REF_MODS 输出。")
            for item in mods:
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    raise ValueError("H3_REF_MODS 中每个成员应包含素材和强度。")
                entry = RefMod(*item)
                if entry.strength:
                    if not hasattr(entry.source, "latent") or not callable(getattr(entry.source, "metadata", None)):
                        raise ValueError("请将 MiniMaxH3Mod 加载器输出的 mods 接入 H3_REF_MODS。")
                    entries.append(entry)
        if refmod != "none" and strength != 0:
            entries.append(RefMod(_path(refmod), strength, copies))
        return (tuple(entries),)
