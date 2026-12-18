"""Prepare per-shot Tela RefMod options without serializing tensors into the job manifest."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class RefMod:
    source: object  # Resolved Path or a single H3_REF_MODS member.
    strength: float
    copies: int = 1

    def __post_init__(self):
        if type(self.strength) not in (int, float) or not 0 <= self.strength <= 1:
            raise ValueError("RefMod 强度 strength 应在 0 到 1 之间。")
        if type(self.copies) is not int or not 1 <= self.copies <= 10:
            raise ValueError("RefMod 副本数 copies 必须是 1 到 10 的整数。")


def _write_member(member, path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    # The loader may pick one component of a bundle, or create it in memory.
    # Passing its original file would unintentionally include the other members.
    latent = getattr(member, "latent", None)
    metadata = getattr(member, "metadata", None)
    if not isinstance(latent, torch.Tensor) or not callable(metadata):
        raise ValueError("H3_REF_MODS 成员缺少 latent 或 metadata()。")
    meta = metadata()
    if not isinstance(meta, dict):
        raise ValueError("H3_REF_MODS 成员的 metadata() 应返回字典。")
    shape = tuple(latent.shape)
    audio = len(shape) == 4 and shape[:3] == (1, 32, 2) and shape[3] > 0
    visual = (len(shape) == 5 and shape[:2] == (1, 24) and min(shape[2:]) > 0
              and shape[3] % 2 == 0 and shape[4] % 2 == 0)
    kind = meta.get("kind")
    if not ((audio and kind in (None, "audio")) or
            (visual and (kind in (None, "video") or (kind == "image" and shape[2] == 1)))):
        raise ValueError(f"H3_REF_MODS 的 {kind} 张量尺寸 {shape} 与 Tela 不兼容。")
    if latent.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError("H3_REF_MODS 仅支持 float32、float16 或 bfloat16。")
    save_file({"latent": latent.detach().cpu().contiguous()}, str(path),
              metadata={"refmod_meta": json.dumps(meta, ensure_ascii=False)})


def prepare_refmods(shots, work_dir: Path) -> dict[int, list[str]]:
    """Write shared loader members once per job. Keep per-shot order and repetitions."""
    paths: dict[int, Path] = {}
    by_shot = {}
    for shot in shots:
        specs = []
        for entry in shot.refmods:
            if not entry.strength:
                continue
            source = entry.source
            if isinstance(source, Path):
                path = source
                if not path.is_file():
                    raise FileNotFoundError(f"第 {shot.index} 段找不到 RefMod 文件 {path}")
            else:
                if id(source) not in paths:
                    path = work_dir / f"refmod_{len(paths):03d}.safetensors"
                    _write_member(source, path)
                    paths[id(source)] = path
                path = paths[id(source)]
            specs.append(f"{path}:{entry.strength:g}:{entry.copies}")
        if specs:
            by_shot[shot.index] = specs
    return by_shot
