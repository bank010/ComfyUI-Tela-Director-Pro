"""Per-picture frame controls shared by Ref2V, Shot Group and Director."""

from __future__ import annotations

from ..core.plan import MAX_FRAMES, MAX_REF_IMAGES


class TelaProFramePins:
    CATEGORY = "TelaDirectorPro"
    DESCRIPTION = (
        "按实际参考图顺序指定段内关键帧。图片批次逐张计数，RefMod 不占序号。"
        "接入 Ref2V、Shot Group 或 Director 的 pins_cfg。默认关闭人物替换。"
    )
    FUNCTION = "build"
    RETURN_TYPES = ("TELA_PRO_PINS",)
    RETURN_NAMES = ("pins_cfg",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "remake": ("BOOLEAN", {
                "default": False,
                "tooltip": "关闭时进行普通 Ref2V；开启时使用 Viggle Remake 换人，需要一路引导视频。",
            }),
            "keyframe_until": ("FLOAT", {
                "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "0 表示全程保留关键帧。若要后期释放，可设为 0.9。使用 Spectral 时请保持 0。",
            }),
            **{
                f"picture_{i}": ("INT", {
                    "default": -1, "min": -1, "max": MAX_FRAMES - 1, "step": 1,
                    "tooltip": f"第 {i} 张参考图对应的段内帧号。-1 不锁帧，0 为第一帧。各图不能锁在同一帧。",
                })
                for i in range(1, MAX_REF_IMAGES + 1)
            },
        }}

    def build(
        self, remake=False, keyframe_until=0.0,
        picture_1=-1, picture_2=-1, picture_3=-1, picture_4=-1, picture_5=-1,
        picture_6=-1, picture_7=-1, picture_8=-1, picture_9=-1,
    ):
        if not 0 <= keyframe_until <= 1:
            raise ValueError("keyframe_until 必须在 0 到 1 之间。")
        pictures = (picture_1, picture_2, picture_3, picture_4, picture_5,
                    picture_6, picture_7, picture_8, picture_9)
        pins = []
        seen = set()
        for i, frame in enumerate(pictures, 1):
            if type(frame) is not int or not -1 <= frame < MAX_FRAMES:
                raise ValueError(f"picture_{i} 的帧号必须是 -1 到 {MAX_FRAMES - 1} 的整数。")
            if frame == -1:
                continue
            if frame in seen:
                raise ValueError(f"第 {frame} 帧被重复锁定，请为每张参考图选择不同帧号。")
            seen.add(frame)
            pins.append((i, frame))
        return ({
            "enabled": bool(remake),
            "keyframe_until": float(keyframe_until),
            "frame_pins": tuple(pins),
        },)
