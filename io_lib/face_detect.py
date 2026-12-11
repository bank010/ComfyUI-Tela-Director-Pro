"""Automatic lightweight face-mask builder (OpenCV YuNet) for Tela native --facefix."""

from __future__ import annotations

from pathlib import Path
import threading
import urllib.request

import cv2
import numpy as np
import torch

_YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
_YUNET_MIRROR = "https://hf-mirror.com/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
_LOCK = threading.Lock()


def _yunet_path() -> Path:
    from ..runtime.installer import plugin_root
    return plugin_root() / ".runtime" / "models" / "face_detection_yunet_2023mar.onnx"


def ensure_yunet_model() -> Path:
    dst = _yunet_path()
    if dst.is_file() and dst.stat().st_size > 100_000:
        return dst
    with _LOCK:
        if dst.is_file() and dst.stat().st_size > 100_000:
            return dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        last_err = None
        for url in (_YUNET_URL, _YUNET_MIRROR):
            try:
                tmp = dst.with_suffix(".tmp")
                req = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-Tela-Director-Pro/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp, open(tmp, "wb") as fp:
                    fp.write(resp.read())
                if tmp.stat().st_size > 100_000:
                    tmp.replace(dst)
                    return dst
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"无法下载 YuNet 人脸检测模型（也可手动接入 face_mask）: {last_err}")


def _pick_target_face(faces: np.ndarray | None, prev_center: tuple[float, float] | None) -> np.ndarray | None:
    if faces is None or len(faces) == 0:
        return None
    if prev_center is None or len(faces) == 1:
        # Pick highest-confidence / largest area face
        areas = faces[:, 2] * faces[:, 3]
        scores = faces[:, 14]
        idx = int(np.argmax(areas * np.maximum(scores, 0.1)))
        return faces[idx]
    px, py = prev_center
    best_idx = 0
    best_dist = float("inf")
    for i, f in enumerate(faces):
        cx = float(f[0] + f[2] * 0.5)
        cy = float(f[1] + f[3] * 0.5)
        d = (cx - px) ** 2 + (cy - py) ** 2
        if d < best_dist:
            best_dist = d
            best_idx = i
    return faces[best_idx]


def detect_face_mask_video(
    frames_bhwc: torch.Tensor,
    *,
    expand_scale: float = 1.45,
    score_threshold: float = 0.45,
) -> np.ndarray:
    """Detect the primary face across [F, H, W, 3] float tensor and return uint8 [F, H, W, 3] white-on-black mask."""
    model_path = ensure_yunet_model()
    arr = (frames_bhwc.detach().cpu().float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).numpy()
    f_count, h, w = arr.shape[:3]
    det = cv2.FaceDetectorYN.create(str(model_path), "", (w, h), float(score_threshold), 0.3, 5000)

    boxes: list[tuple[float, float, float, float] | None] = []
    prev_center: tuple[float, float] | None = None
    for i in range(f_count):
        bgr = cv2.cvtColor(arr[i], cv2.COLOR_RGB2BGR)
        _, faces = det.detect(bgr)
        picked = _pick_target_face(faces, prev_center)
        if picked is not None:
            x, y, bw, bh = float(picked[0]), float(picked[1]), float(picked[2]), float(picked[3])
            prev_center = (x + bw * 0.5, y + bh * 0.5)
            boxes.append((x, y, bw, bh))
        else:
            boxes.append(None)

    # Interpolate/fill missing frames smoothly from nearest detected box
    valid_idx = [i for i, b in enumerate(boxes) if b is not None]
    if not valid_idx:
        raise ValueError("未在输入视频中检测到清晰人脸，请手动接入 face_mask 遮罩或调低 score_threshold。")
    for i in range(f_count):
        if boxes[i] is None:
            nearest = min(valid_idx, key=lambda j: abs(j - i))
            boxes[i] = boxes[nearest]

    # Temporal smoothing (5-frame moving average) to avoid jittery crop edges
    sm = np.array(boxes, dtype=np.float32)
    if f_count >= 5:
        k = np.ones(5, dtype=np.float32) / 5.0
        for col in range(4):
            sm[:, col] = np.convolve(np.pad(sm[:, col], (2, 2), mode="edge"), k, mode="valid")

    masks = np.zeros((f_count, h, w, 3), dtype=np.uint8)
    for i in range(f_count):
        x, y, bw, bh = sm[i]
        cx = x + bw * 0.5
        cy = y + bh * 0.48
        rx = max(8, int(round(bw * 0.5 * expand_scale)))
        ry = max(8, int(round(bh * 0.5 * expand_scale)))
        plane = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(plane, (int(round(cx)), int(round(cy))), (rx, ry), 0, 0, 360, 255, -1)
        masks[i, ..., 0] = plane
        masks[i, ..., 1] = plane
        masks[i, ..., 2] = plane
    return masks
