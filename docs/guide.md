# 节点与参数参考

## 混排不同类型的片段

在同一个 **Tela Pro Director** 里，第一组选择 T2V 并填写提示词，第二组选择 I2V 并上传首帧或尾帧，第三组选择 Ref2V 并添加参考素材。各组共用模型和采样参数，包含参考段时建议使用 Ref2VA 和匹配的 LoRA。需要独立镜头时，取消该组的「衔接上一组」。

- 切换类型会保留原有素材。公共提示词适用于所有组，公共参考素材、换人和外接锁帧只在 Ref2V 组生效。
- 使用 `shot_groups` 时按每个积木的接线识别类型。首帧或尾帧优先使用 I2V，参考图、视频、音频或 RefMod 使用 Ref2V，只有提示词时使用 T2V。
- 通过 API 设置 `segments[].taskType`，取值为 `t2v`、`i2v` 或 `ref2v`。为兼容旧工作流，仍需传入 `task_type`，仅在某段未指定类型时生效。

## LoRA 高级控制

将 **Tela Pro LoRA Advanced** 串在 H3 模型加载器与导演台的 `model` 之间。每个节点选一个 LoRA，所有分段共用。也可用于 Tela Pro 的单段视频、H3 图像和 FaceFix。权重由 Tela 加载，仅对 Tela 节点生效。

- **普通用法** 保持 `sigma_min=0`、`sigma_max=1`，留空 `blocks`。只调 `strength_model` 即可。选择 `none` 或强度设为 `0` 可跳过该节点。
- **限制去噪阶段** 需要 Tela v0.6.3 或更新版本。采样通常从高噪声走向低噪声。下限设为 `0.7`、上限设为 `1` 时，只在 sigma 落入这个区间的采样步生效，包含两端。具体步数取决于采样日程。
- **限制层号** 同样需要 v0.6.3。H3 层号为 `0..49`，可填 `0..9,15,20..29`。限制 sigma 且层号留空时，自动选择全部 50 个块，跳过无法随采样步切换的块外权重。
- **搭配加速 LoRA** 建议用原生 `LoraLoaderModelOnly` 全程加载加速 LoRA，再串联高级节点调节风格或角色 LoRA。若想限制已加载的 LoRA，请把原节点换成高级节点，否则全程和限时权重会叠加。

限制 sigma 时，引擎会停用 LiteCa、参考缓存和块复用，生成可能变慢。可以从 `report` 输出核对实际传入的范围和层号。

## 视频选项与局部重绘

导演台读取可变帧率参考视频文件时，按时间戳选帧并同步裁切音轨。固定帧率素材沿用原有取帧规则。

下列选项可通过 `video_options` 串联，最后接入导演台、T2V、I2V 或 Ref2V。二采单独接导演台的 `second_pass`。

- **Extend** 接 `source_video` 或 `source_images`（可配 `source_audio`）。不接素材时，在导演台启用衔接并勾选“衔接上一组”。带声锁定至少需要 39 帧，搭配二采请选择 `soft`。
  - Tela v0.6.0 起，可选 `latent` 在多段导演台复用上段片尾的音画潜变量，跳过重新编码。若上段已裁掉续写重叠和补帧，改用实际输出的片尾锁定衔接，报告中会标明。
  - `locked` 和 `latent` 可设置 `prefix_noise_aug`（0–0.5）。默认 0 关闭，试用时可从 0.05 开始。该参数只给续写引导加噪，保留原片尾。
- **Second Pass** 的 `spark_warmup` 只控制二采阶段的 Spark 预热比例。默认 -1 沿用引擎设置。0 关闭预热，1 表示二采全程使用密集注意力。自定义值需要 Tela v0.6.0 或更高版本。
- **ControlNet** 将 H3 Fun ControlNet-Union 的 pruned 权重放入 `models/model_patches/`，选择对应的 INT8 或 BF16 底模。接 `control_image` 或 `control_video`，关闭二采。
  - Tela v0.6.2 起支持不同的 AdaLN 秩。ControlNet 权重需要与底模的秩一致。
- **Preview** 选 `linear` 即可预览，无需下载额外模型。
- **Negative Prompt** 在 CFG 大于 1 时填写负面词，已有的分段负面词优先。
- **Video Inpaint** 单独连接模型、CLIP、两路 VAE、`images` 和 `mask`。遮罩可用单张或逐帧输入，白色重绘，黑色保留。将源视频的 `fps` 接到 `frame_rate`，原声接到 `audio`。该节点的 `video_options` 仅支持预览和负面词。

使用续写、结构控制或局部重绘时，请关闭 Spectral 和 TaoMate-RefVSR。

## 参考素材与关键帧

可直接打开 [RefMod 与逐图锁帧示例](../example_workflows/tela_pro_refmod_pins.json)。把 Load Image 换成自己的首帧图，选择 Ref2VA 底模与对应的编码器、VAE。模板使用 73 帧、24 fps 和固定种子。首次可以将 RefMod 保持为 `none`，再选择一个文件对比结果。

### 通过独立节点复用预编码素材

1. 将 [Tela RefMod](https://github.com/sfumato-ai/tela/blob/v0.6.3/docs/cli.md#reusable-latent-modules-tela-refmod--refmod) 预编码的图片、视频或声音文件放到 `ComfyUI/models/refmods/`，刷新模型列表。支持单份和组合包格式的 `.safetensors`。普通图片和视频仍接原有输入。
2. 在 **Tela Pro RefMod** 中选文件。强度 `strength` 范围为 0–1，0 跳过该文件。`copies` 默认为 1，最多 10。更多副本会增加上下文和显存开销。多个文件可串接到下一个 RefMod 的 `previous`。选用 [MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod) 时，可将加载器的 `mods` 接入同名输入，沿用已选择的成员、强度和副本数。
3. 将 `refmods` 接到 **Ref2V** 或 **Shot Group**，仅作用于当前片段。相同素材重复连接会叠加。导演台任务选择 `ref2v`。Viggle Remake 可用视觉 RefMod 搭配一路引导视频。静音时引擎忽略声音参考。

### 按参考图指定关键帧

- 将 **Tela Pro Frame Pins** 接到 Ref2V、Shot Group 或 Director 的 `pins_cfg`。默认 `remake=false`，普通 Ref2V 也能锁帧。选择 `remake=true` 时请使用 Viggle Remake 模型和一路引导视频。原有 **Swap Pins** 仍按原方式工作。
- 图片按实际传入顺序编号，批量图片逐张计算。RefMod 和自动续接图不占锁帧编号。每张图默认 `-1` 表示不锁。73 帧片段可设置 `picture_1=0`、`picture_2=72` 控制首尾。帧号从每段的 0 重新计算，不能重复。导演台外接的 `pins_cfg` 会覆盖各段设置。
- `keyframe_until=0` 保留关键帧约束，设为 0.9 可在采样后期释放。启用 Spectral 时请保持 0。图片已达 9 张时优先保留用户参考图，无法再添加上一段末帧。

### Spectral 和媒体工具

**Runtime Settings** 中的 Spectral 自动模式从 Tela v0.5.26 起要求 `spectral_delta` 不超过 0.25。`spectral=on` 或 `speed` 时，自动模式可调整噪声阈值 `spectral_delta` 和最小边长比例 `spectral_min_scale`，后者为 0 时沿用引擎默认值。也可将 `spectral_schedule` 设为 `0.65@0,1.0@2`，让前两步以 65% 边长采样，从第 2 步起恢复全尺寸。固定步表会覆盖自动参数。普通模式兼容 Tela v0.5.23，`speed` 需 v0.5.24 或更新版本。

**Check Runtime** 分别显示 FFmpeg 和 FFprobe 的路径、版本及异常提示。缺少工具不会更改引擎的 `runtime_ready` 状态。节点只检测媒体工具，安装方式见下方说明。

## 引擎功能和使用限制

Tela v0.5.26 起，进度条按引擎提供的阶段权重显示采样和放大进度。多段衔接时每段占全片相同比例，完成一段后继续累计。

| 功能 | 在 ComfyUI 中如何使用 |
|---|---|
| **LiteCa** | 主节点选择 `accel_mode=liteca`，或接入高级设置并选 `step_cache=liteca`。推荐非蒸馏底模、Euler、25 步。[文生视频示例](../example_workflows/tela_pro_t2v_liteca.json) |
| **Spectral** | 高级设置中选 `on`，前几步先用较低分辨率采样。`speed` 还会缩小密集参考图和视频。默认 `off`。 |
| **TaoMate-RefVSR** | 高级设置中同时选择 `refvsr_upsampler` 和 `refvsr_adapter`。用于视频 2× 放大，默认 2 步细化，`refvsr_denoise=0.5`。 |
| **Ideogram 4.6 dev** | 使用独立节点，直接选模型、Qwen3-VL-8B 和 Flux.2 VAE。支持文生图、多图编辑、画布重绘及遮罩修复。[示例工作流](../example_workflows/tela_pro_ideogram.json) |
| **量化与 VAE** | 高级设置可选 `dit=w4a4`、`text=int4/w4a16/nvfp4` 和视频 VAE 编码、解码精度。FP16 解码需接入匹配的 FP16 权重。默认 `auto`。 |

**采样与加速。** 接入 `runtime_cfg` 后，以高级设置中的注意力和缓存选项为准。LiteCa 适用于至少 10 步的 `euler`、`dpmpp_2m`、`res_multistep` 或 `piflow`。步数不足、随机采样、动态关键帧或部分遮罩下，引擎会跳过 LiteCa。LiteCa 不使用 `step_cache_thresh`，生效时引擎会关闭参考缓存和块复用。

Spectral 可搭配上述四种采样器及 `lcm`，需要从纯噪声开始。它会停用步间缓存和参考缓存，不能与 Swap、FaceFix、画布重绘或潜空间放大同用。Tela v0.5.23–v0.5.24 在分块注意力下同时使用 Spark 与 Spectral 可能产生音频杂音。Pro 在这两个旧版本上对生成音频的片段使用 dense。v0.5.25 起可使用 Spark。详见 [上游修复 #458](https://github.com/sfumato-ai/tela/pull/458)。

**视频放大。** 推荐配合 Ref2VA 底模。将 [TaoMate-RefVSR](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR) 的 `upsampler.safetensors` 放到 `models/latent_upscale_models/`，`adapter.safetensors` 放到 `models/loras/`。插件会以 1.0 强度加载适配器，无需再挂同一个 LoRA。两项都设为 `none` 可关闭放大。

- 没有参考视频时，先生成再放大。接入单路参考视频时，Tela 会直接放大原片，跳过第一阶段生成。请将时长设为需要处理的片段长度，保留原声时建议 24 fps。
- 多段输出需要统一尺寸。请避免用上一段尾部视频作为引导，以免把引导片段当作待放大的原片。可用“上一段末帧”或关闭衔接。
- 使用 `images` 输出成片。直放时 `latent` 可能仍含引擎的空间补边和补帧。可将成片传给独立 FaceFix，给 FaceFix 使用关闭放大的设置。

**Ideogram 模型。** 从 [Ideogram 官方 Comfy 权重页](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) 获取授权和模型。将以下文件分别放入对应目录。

```text
models/diffusion_models/ideogram_4.6_int8_convrot.safetensors
models/text_encoders/qwen3vl_8b_int8_convrot.safetensors
models/vae/flux2-vae.safetensors
```

默认使用 12 步 Euler。宽高都为 0 时，文生图输出 1024×1024，编辑时按画布或首张参考图确定尺寸。参考图编辑可用 `snapback=on` 保持背景。局部重绘接入 `canvas_image` 和 `mask`，白色区域重绘。图片 FaceFix 也需同时接入这两项。


## 节点总览（共 20 个节点）

| 节点名 | 作用说明 |
|---|---|
| **`Tela Pro Director (多段导演台)`** | 在一条时间轴上混排文生、首尾帧图生和参考生视频，逐段设置类型、时长、声音与衔接，也可接入 `shot_groups` 积木链 |
| **`Tela Pro LoRA Advanced (LoRA 高级控制)`** | 串在 H3 模型与导演台之间，按噪声范围和层号控制单个 LoRA |
| **`Tela Pro Second Pass (二采)`** | 接入导演台 `second_pass`，选择分段采样、放大后细化或原尺寸二采 |
| **`Tela Pro Extend (音画续写)`** | 用已有视频或上一段的结尾续写，仅输出新增内容 |
| **`Tela Pro ControlNet (结构控制)`** | 用预处理好的姿态、深度或边缘图控制画面，支持逐帧输入 |
| **`Tela Pro Preview (实时预览)`** | 在 ComfyUI 采样过程中预览画面，默认使用 `linear` |
| **`Tela Pro Negative Prompt (负面提示词)`** | 为未填写负面词的片段提供共用负面提示词 |
| **`Tela Pro Video Inpaint (视频局部重绘)`** | 接入视频帧和遮罩，重绘白色区域，接入 `audio` 可保留原声 |
| **`Tela Pro Shot Group (分段积木)`** | 纯连线式多段积木：串联多个片段后接入导演台 `shot_groups`（适合接入上游动态图像/视频节点） |
| **`Tela Pro Ref2V (参考生视频)`** | 直连最多 9 张图片、3 段视频、3 条声音，支持 `refmods` 和 `pins_cfg` |
| **`Tela Pro I2V (图生视频/首尾帧)`** | 单段图生视频 / 首尾帧过渡 |
| **`Tela Pro T2V (文生视频)`** | 单段纯文本生成有声视频 |
| **`Tela Pro Image (关键帧/三视图生成)`** | MiniMax-H3 单帧生成、参考图融合与局部重绘 |
| **`Tela Pro Ideogram 4.6 (文生图/编辑)`** | 直接从文件加载 Ideogram 模型，多张参考图可批量接入 |
| **`Tela Pro FaceFix (视频人脸修复)`** | 第二步视频人脸高分修脸：支持自动 YuNet 人脸追踪遮罩或外接 `face_mask`，调用 Tela 原生 `--facefix` 裁切重绘人脸并羽化贴回，保留接入的音轨 |
| **`Tela Pro RefMod (复用参考素材)`** | 串联预编码素材，支持本地文件和外部 H3_REF_MODS |
| **`Tela Pro Frame Pins (逐图锁帧)`** | 逐图指定段内帧号，支持普通 Ref2V 与 Viggle Remake |
| **`Tela Pro Swap Pins (人物替换开关)`** | 独立人物替换开关（`enabled` 启用/禁用、`pins` 帧索引、`keyframe_until`）；接上导演台时统一接管各段开关，断开则恢复逐段控制 |
| **`Tela Pro Runtime Settings (高级设置)`** | 设置显存上限、量化精度、LiteCa、Spectral 和视频放大 |
| **`Tela Pro Check Runtime (运行时检查)`** | 检测 GPU、Tela C ABI、FFmpeg 和 FFprobe 状态，缺少运行时自动下载官方包至 `.runtime/` |

---

## 推荐模型搭配（基于 `sfumato-ai/tela` 官方清单）

将模型放入 ComfyUI 标准目录即可（无需单独迁移路径）：

| 用途 | 推荐模型（放入 ComfyUI 对应目录） | 适用说明 |
|---|---|---|
| **Viggle Remake 人物替换** (`diffusion_models/`) | `viggle-remake-swap-nvfp4.safetensors` *(RTX 50 Blackwell)*<br>`viggle-remake-swap-int4.safetensors` *(RTX 30/40/50 通用)* | 官方推荐人物替换专用权重，搭配 `Swap Pins` 启用 + `euler` + `steps=6` + `cfg=1.0` + `audio=forced`，**不需要**再挂加速 LoRA |
| **Ref2V 参考生视频 / 换人换景** (`diffusion_models/`) | `minimax-h3-ref2va-nvfp4.safetensors` *(RTX 50)*<br>`minimax-h3-ref2va-int4.safetensors` *(通用)*<br>或社区 `REF2VA` INT8/BF16 微调底模 | 搭配 4 步/6 步加速 LoRA（如 `pika_h3_flex_ref2va_v1_bf16` 或 `minimax_h3_ref2v_turbo_4step`），`video_shift=12.0` |
| **I2V / T2V 首尾帧与文生** (`diffusion_models/`) | `minimax-h3-fl2va-nvfp4.safetensors` *(RTX 50)*<br>`minimax-h3-fl2va-int4.safetensors` *(通用)* | 搭配 4/8 步 FL2V Turbo LoRA（`video_shift=6.0`）或 25 步底模 + `tea_cache` |
| **文本/视觉编码器** (`text_encoders/`) | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` *(RTX 50)*<br>`qwen3vl_32b_minimax_h3_int4.safetensors` *(通用)* | `CLIPLoader` 的 `type` **必须选 `minimax`** |
| **视频 & 音频 VAE** (`vae/`) | `minimax_h3_video_vae_int8_convrot.safetensors`<br>`minimax_h3_audio_vae_fp32.safetensors` | 两个 `VAELoader` 分别接入 `video_vae` 和 `audio_vae` |

> **注意**：官方 `sfumato-ai/tela` 的预量化权重（`-nvfp4.safetensors` / `-int4.safetensors`）由原生 C++ 引擎直接加载；如果是社区未经 Tela 校准的 `fp8_scaled` 模型或缺少 `adaln_t_table` 的旧版打包权重，Tela C++ 引擎会拒绝加载，建议使用官方发布的 `NVFP4` / `INT4` / `INT8-ConvRot` 或含标准 `adaln_t_table` 的 `Ref2VA`/`FL2VA` 权重。

---

## 人物替换（Viggle Remake / Ref2V Swap Pins）用法指南

本插件把人物替换拆成两种互补用法，均已实测验证：

### 方案 A：官方 `Viggle Remake` 专用模式（最稳、免 LoRA、原视频无需打码）
1. **`UNETLoader`**：选择 `viggle-remake-swap-nvfp4.safetensors`（50系）或 `viggle-remake-swap-int4.safetensors`（通用），**不要接 Ref2V Turbo LoRA**。
2. **`Tela Pro Director` 或 `Tela Pro Ref2V`**：
   - `sampler` 选 `euler`，`scheduler` 选 `default`，`cfg` 设 `1.0`（引擎自动注入官方 Remake 6 步 Sigma 日程：`1.0, 0.990476, 0.965243, 0.923077, 0.8, 0.631579, 0.0`）。
   - 素材上传顺序：**`图片1` 放人物三视图/正面照**，**`参考视频` 放源动作视频**；`声音 (audio_mode)` 选 **`原声 (forced)`** 保留源视频原声。
   - 打开 **`人物替换 (Pins)` = `启用`**：
     - **纯人物替换（最常用）**：`pins` 输入框**必须留空**（仅开启 `remake=on`）。不要把人物半身照直接写 `pins=0`，否则会把第 0 帧硬锁成证件照原图并导致后续帧跳回原视频。
     - **定妆帧锁定（Pinned Swap）**：仅当你另外准备了一张「已经P好背景和动作的第 0 帧成品图」作为 `图片2` 时，才在输入框填 **`none,0`**（表示 `图片1` 人物图不锁帧，`图片2` 定妆图锁定输出第 0 帧）。
   - **提示词写法（非常关键）**：在 `Viggle Remake` 模式下，Qwen3-VL **仅读取纯文本提示词**（不直接看参考图视觉 token，参考图靠 DiT 注入）。因此提示词里要用 **2–4 句具体英文**写清楚：替换后人物的发型/服装/特征，以及**要替换掉视频里哪个人**（例如多人物视频里写清楚 `replaces the man sitting in the chair`），不要写“去除/打码”等否定词。

### 方案 B：`Ref2VA` 通用参考换人（适合高分辨率、对口型或自定义背景/台词）
1. **`UNETLoader` + `LoraLoaderModelOnly`**：加载 `Ref2VA` 底模并串联 4 步 / 6 步加速 LoRA。
2. 保持 **`人物替换 (Pins)` = `禁用`**，打开 `accel_mode = ref_cache_auto`，`video_shift = 12.0`。
3. 提示词使用 MiniMax-H3 推荐的 `<Picture 1>`、`<Video 1>`、`<Audio 1>` 标签绑定身份与动作；如果保留原声将 `声音` 设为 **`原声 (forced)`**（此时不要写 `<d>` 台词标签）。

---

## 全参数详细说明

### 1. 模型与任务控制
- **`model` / `clip` / `video_vae` / `audio_vae`**：直连 ComfyUI 官方加载器。
- **类型** 在每个素材组里选择 `t2v`（文生）、`i2v`（首尾帧）或 `ref2v`（参考生视频）。旧工作流中没有单独指定类型的组会自动沿用原来的全局设置。

### 2. 尺寸、时长与帧率
- **`width` / `height`**：输出像素宽高，自动对齐到 32 的倍数。竖屏常用 `480×864`（快测）或 `736×1312`（高清），横屏对调即可。
- **`seconds` / `时长(秒)`**：支持小数（如 `1.5`、`3.2`），内部按当前 `frame_rate` 自动对齐到 MiniMax-H3 的 `17k + 5` 帧网格（`5, 22, 39, 56, 73, 90, 107, 124...`）。
- **`frame_rate`（帧率）**：支持 `1.0 ~ 120.0` 自定义（默认 `24.0`），控制秒数换算帧数及输出 `fps`；送入引擎的参考视频会自动重采样到 `24 fps` 以满足 H3 几何校验。

### 3. 采样、调度与加速
- **`sampler`**：`euler`（通用首选 / Remake 专用）、`lcm`（Pika 等 LCM 加速 LoRA）、`pika_6`（Pika 6 步固定日程）、`lightx2v_8`（8 步固定日程）、`res_multistep`（高精度多步）、`piflow`（pi-H3 专用），以及 `dpmpp_2m`、`res_2s`、`euler_ancestral`、`dpmpp_2m_sde`、`er_sde` 和 `dpmpp_3m_sde`。
- **`scheduler`**：`default`（使用 Tela / 预设默认日程）或 `simple`、`normal`、`karras`、`exponential`、`sgm_uniform`、`beta`、`linear_quadratic`、`kl_optimal`（由 ComfyUI `ModelSamplingDiscreteFlow` 按 `video_shift` 计算后转成 Tela `--knots`）。
- **`sigmas`**（可选插口）：接入外部 `SIGMAS`（如 `ManualSigmas`），优先级高于 `scheduler` 与 `steps`。
- **`steps` / `cfg` / `seed`**：步数（4 步 LoRA 填 `4`、Remake 填 `6`、无蒸馏底模填 `25–32`）、引导系数（蒸馏加速 LoRA / Remake 填 `1.0`、未蒸馏底模 `4.5–5.0`）、随机种子。
- **`video_shift` / `audio_shift`**：视频流匹配时间偏移（Ref2V 默认 `12.0`，I2V/T2V 默认 `6.0`）与音频时间偏移（默认 `3.0`）。
- **`attention`**：`spark`（稀疏注意力，提速且防背景闪烁，推荐）、`default`（交由引擎决定）、`dense`（全量密集注意力）。
- **`accel_mode`**：`liteca`（10 步以上确定性采样）、`ref_cache_auto`（DnA 参考 KV 复用，Ref2V 推荐）、`tea_cache`（多步 TeaCache 跳步，25 步底模推荐）、`tea+ref_cache`（双开）、`taylor` / `reuse`（预测或块复用）、`none`（关闭）。

### 4. 声音、多段衔接与显存管理
- **`audio_mode`（声音）**：`generate`（AI 生成配音与环境音，单条音频作音色参考）、`forced`（原封不动保留参考视频或单条音频原声）、`none`（静音）。
- **`continuity` / `continuity_frames`**：多段衔接方式：`关闭`（独立镜头）；`上一段末帧`（把上段末帧传给下一段）；`上一段尾部引导`（把上段末尾 `continuity_frames` 帧传给下一段作连续运动引导，默认 `22` 帧）。
- **`clear_vram_between_segments`**：每段生成完毕释放临时显存缓存，防止多段长视频 OOM（推荐 `true`）。
