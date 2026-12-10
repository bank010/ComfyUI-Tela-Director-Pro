# ComfyUI-Tela-Director-Pro

精简、中英文双语、零外部插件依赖的 ComfyUI + [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) 长视频导演台与视频生成插件，全部模型直接接入 ComfyUI 官方标准节点（`UNETLoader` / `LoraLoaderModelOnly` / `CLIPLoader(type=minimax)` / `VAELoader`）。

## 只保留核心能力

1. **文生视频（T2V）**：纯提示词生成有声长视频。
2. **图生视频 / 首尾帧（I2V）**：支持首帧（`first_frame`）、尾帧（`last_frame`）或首尾帧过渡。
3. **参考生视频（Ref2V）**：支持参考图片（`<Picture 1..N>`）、参考视频（`<Video 1..3>`）、参考音频（`<Audio 1..3>`）。
4. **人物替换开关（Swap Pins）**：
   - 可在多段导演台每段里直接切换「禁用 / 启用」并填 `pins`（如 `0` 或 `none,0`）；
   - 也可以外接独立节点 `Tela Pro Swap Pins (人物替换开关)` 控制启用或禁用。

## 节点列表（一共 8 个，干净直白）

| 节点 | 用途 |
|---|---|
| `Tela Pro Director (多段导演台)` | 多段长视频主节点（对齐 `ComfyUI-Tela-Director` 思路）：支持 `ref2v / i2v / t2v`，内置可视化时间轴、中英文按钮切换、每段可开关 Pins 人物替换，也可外接 `shot_groups` |
| `Tela Pro Shot Group (分段积木)` | 纯接线模式积木，串联后接入 `Tela Pro Director.shot_groups` |
| `Tela Pro Ref2V (参考生视频)` | 单段参考生视频（图片/视频/音频 + 可选接 `Swap Pins`） |
| `Tela Pro I2V (图生视频/首尾帧)` | 单段图生视频 / 首尾帧 |
| `Tela Pro T2V (文生视频)` | 单段文生视频 |
| `Tela Pro Swap Pins (人物替换开关)` | 独立人物替换开关节点（`enabled=True/False`、`pins`、`keyframe_until`） |
| `Tela Pro Runtime Settings (高级设置)` | 可选节点：`spark`、显存预算、量化精度、shift |
| `Tela Pro Check Runtime (运行时检查)` | 检查 GPU 架构与 Tela ABI，支持一键下载安装官方运行时到 `.runtime/` |
