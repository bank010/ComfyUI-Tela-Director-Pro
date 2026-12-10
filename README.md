# ComfyUI-Tela-Director-Pro

精简、中英文双语、零外部插件依赖的 ComfyUI + [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) 长视频导演台与视频生成插件，全部模型直接接入 ComfyUI 官方标准节点（`UNETLoader` / `LoraLoaderModelOnly` / `CLIPLoader(type=minimax)` / `VAELoader`）。

## 节点列表（一共 8 个）

| 节点 | 用途 |
|---|---|
| `Tela Pro Director (多段导演台)` | 多段长视频主节点：支持 `ref2v` / `i2v` / `t2v`，内置可视化时间轴、中英文切换、小数秒数、自定义帧率、每段独立声音与 Pins 人物替换，也可外接 `shot_groups` |
| `Tela Pro Shot Group (分段积木)` | 纯接线模式积木，串联后接入 `Tela Pro Director.shot_groups` |
| `Tela Pro Ref2V (参考生视频)` | 单段参考生视频（图片 / 视频 / 音频 + 可选接 `Swap Pins`） |
| `Tela Pro I2V (图生视频/首尾帧)` | 单段图生视频 / 首尾帧 |
| `Tela Pro T2V (文生视频)` | 单段文生视频 |
| `Tela Pro Swap Pins (人物替换开关)` | 独立人物替换开关节点（`enabled=True/False`、`pins`、`keyframe_until`） |
| `Tela Pro Runtime Settings (高级设置)` | 可选节点：覆盖显存预算、量化精度（`W4A8` / `NVFP4` / `INT8`）与缓存阈值 |
| `Tela Pro Check Runtime (运行时检查)` | 检查 GPU 架构与 Tela ABI，支持一键下载安装官方运行时到 `.runtime/` |

---

## 参数说明（每个参数是干啥的）

### 1. 模型与任务输入
- **`model` / `clip` / `video_vae` / `audio_vae`**：全部直接接 ComfyUI 官方加载器。`Ref2V` 用 `ref2va` UNET，`I2V`/`T2V` 用 `fl2va` UNET；`CLIPLoader` 的 `type` 必须选 `minimax`；`audio_vae` 必须选 `minimax_h3_audio_vae_fp32`。
- **`task_type`**（导演台）：切换整条时间轴的任务类型：`ref2v`（参考生视频）、`i2v`（图生视频/首尾帧）、`t2v`（文生视频）。（`ref2v` 的共享提示词与共享参考素材直接在导演台下方的「公共参数」里启用即可）

### 2. 分辨率、帧率与时长
- **`width` / `height`**：输出宽高（像素，自动对齐为 32 倍数）。竖屏常用 `480×864`（快测）或 `736×1312`（高清），横屏对调即可。
- **`seconds` / `时长(秒)`**：视频时长（支持小数如 `1.5`、`3.2`），内部按当前 `frame_rate` 自动对齐到 MiniMax H3 所需的 `17k+5` 帧网格。
- **`frame_rate`（帧率）**：输出帧率（默认 `24.0`），控制秒数换算帧数及导出视频 `fps`。

### 3. 采样、调度与加速
- **`sampler`**：采样算法：`euler`（通用首选）、`lcm`（配合 Pika 等 LCM LoRA）、`pika_6`（Pika 6 步固定日程）、`lightx2v_8`（8 步固定日程）、`res_multistep`（高精度多步）、`piflow`（pi-H3 专用）。
- **`scheduler`**：噪声调度器：`default` 沿用 Tela/预设默认日程；选 `simple` / `karras` / `exponential` 等则会按 `video_shift` 计算对应 sigma 序列（`pika_6`/`lightx2v_8` 请保持 `default`）。
- **`sigmas`**（可选插口）：直接接入 `ManualSigmas` 等节点输出的 `SIGMAS`，接入后优先于 `scheduler` 与 `steps`。
- **`steps` / `cfg` / `seed`**：步数（4 步 LoRA 填 `4`，底模填 `25`）、提示词引导强度（加速 LoRA 填 `1.0`，底模 `4.5~5.0`）、随机种子。
- **`video_shift` / `audio_shift`**：视频流匹配 Shift（Ref2V 默认 `12.0`，I2V/T2V 默认 `6.0`）与音频 Shift（默认 `3.0`）。
- **`attention`**：`spark`（稀疏注意力，提速且稳背景，推荐）、`default`（跟随模型默认）、`dense`（全量密集注意力）。
- **`accel_mode`**：额外加速缓存方案：`ref_cache_auto`（DnA 参考 KV 复用，Ref2V 推荐）、`tea_cache`（多步 TeaCache 跳步，25 步底模推荐）、`tea+ref_cache`（双开）、`taylor` / `reuse`（预测或块复用）、`none`（关闭）。

### 4. 声音、衔接与人物替换
- **`audio_mode`（声音）**：`generate`（生成配音/音效；传入单条参考音频时作音色参考）、`forced`（原封不动保留参考视频或单条音频原声）、`none`（静音）。
- **`continuity` / `continuity_frames`**（导演台多段衔接）：`关闭`（各段独立）；`上一段末帧`（把上段末帧传给下段）；`上一段尾部引导`（截取上段末尾 `continuity_frames` 帧作为下段运动引导，默认 `22` 帧）。
- **`clear_vram_between_segments`**：每段生成完释放临时显存缓存，建议保持 `true`。
- **`Swap Pins`（人物替换开关）**：在导演台每段里可单独选 `启用 / 禁用` 并填锁帧索引（如 `0` 或 `none,0`）；若外部接入了 `Tela Pro Swap Pins` 到 `pins_cfg`，则会统一接管所有分段开关。
