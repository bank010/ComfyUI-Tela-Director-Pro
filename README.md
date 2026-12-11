# ComfyUI-Tela-Director-Pro

基于官方 C++ / CUDA 推理引擎 [**sfumato-ai/tela**](https://github.com/sfumato-ai/tela) 打造的独立 ComfyUI 插件，专为 **MiniMax-H3** 与 **Viggle Remake** 长视频生成、参考生视频与人物替换而设计。

> **核心特色**：
> - **零外部插件依赖**：不依赖 `ComfyUI-Mie-Tela` 或 `ComfyUI_MiniMaxH3_Director`，插件首次运行或通过检查节点即可自动下载官方 `sfumato-ai/tela` 运行时（支持 CUDA 12.8 / 13.4，直通 `libh3.so` ABI v5）。
> - **100% 接入 ComfyUI 官方模型生态**：`UNETLoader`、`LoraLoaderModelOnly`、`CLIPLoader(type=minimax)`、`VAELoader` 直接连线，自动解析权重路径与 LoRA 分支（`:branch`）。
> - **中英文双语导演台 UI**：内置多段可视化时间轴，支持小数秒数、自定义输出帧率、每段独立声音控制（生成/原声/静音）、每段独立人物替换开关（`Pins`）以及跨段连续性接力。

---

## 一、为什么选择 Tela 引擎？（Engine Capabilities）

本插件底层完整调用 `sfumato-ai/tela` 原生 `libh3.so`（`h3_open_ex` / `h3_set` / `h3_render` / `h3_free_vram`），带来纯 Python/PyTorch 方案难以同时兼顾的能力：

1. **原生低比特加速与量化支持（无需手动重导出）**
   - **RTX 50 系列（Blackwell `sm_120`/`sm_121`）**：原生支持 **NVFP4 / NVFP4A8** DiT 与 **FP4 / FP8 Attention**，单卡 24–32GB 显存即可高速运行 33B 规模 MiniMax-H3 与 Viggle Remake 模型。
   - **RTX 30 / 40 系列（Ampere `sm_86` / Ada `sm_89`）**：原生支持 **INT4 (`W4A8`)** 与 **INT8-ConvRot** 量化权重及块流式（`vram-budget`）显存调度，最低可在 6GB–12GB 显存上跑通长视频。
2. **Sparse Spark Attention & 步间/参考缓存加速**
   - **Spark Attention (`spark=on`)**：Tela 为 MiniMax-H3 定制的稀疏注意力算子，长视频计算提速明显且能有效稳住背景细节。
   - **DnA 参考 KV 复用 (`ref_cache=auto/dna`)**：在 `Ref2V` 多图/参考视频生成中缓存参考 token 的 KV 状态，减少重复编码与注意力开销。
   - **Step Caching (`TeaCache` / `Taylor` / `Reuse`)**：在 25–32 步无蒸馏底模上跳过冗余步数，显著缩短单段渲染耗时。
3. **官方核心任务与人物替换机制**
   - **T2V（文生视频）**：`FL2VA` / `T2VA` 底模直接同步生成画面 + 32kHz 立体声配音与音效。
   - **I2V / FL2V（图生视频 / 首尾帧）**：`FL2VA` 支持单首帧、单尾帧或首尾帧平滑过渡。
   - **Ref2V（多模态参考生视频）**：`Ref2VA` 支持最多 9 张 `<Picture>` + 3 段 `<Video>` + 3 条 `<Audio>`（ABI v5 独立音色绑定），同一节点内即可实现人物一致性控制、动作迁移、多说话人配音或换装换景。
   - **Viggle Remake 人物替换（`Swap Pins`）**：配合官方 `viggle-remake-swap-nvfp4` / `int4` 权重启用 `remake=on`、`6` 步官方 Remake Sigma 日程与 `--pins` 关键帧锁定（如 `0`、`none,0`、`keyframe-until=0.9`），保留原视频人物动作、镜头构图与原声，只将人物主体稳定替换为指定角色。
4. **多段长视频导演台（段间零重载 & 连续性接力）**
   - 同一个 `libh3.so` 引擎实例内通过 `h3_set` 连续切换分段、每段结束后自动 `h3_free_vram` 释放临时缓存，避免反复重载 12–27GB 模型权重。
   - 支持 **关闭**、**上一段末帧**、**上一段尾部引导（`tail_guide`）** 三种段间衔接模式。

---

## 二、节点总览（共 8 个模块化节点）

| 节点名 | 作用说明 |
|---|---|
| **`Tela Pro Director (多段导演台)`** | 长视频主控台：切换 `ref2v` / `i2v` / `t2v`，内置可视化时间轴（中英文 `ZH/EN` 切换、小数秒数、自定义帧率、每段声音与 `Pins` 开关），也支持接入 `shot_groups` 积木链 |
| **`Tela Pro Shot Group (分段积木)`** | 纯连线式多段积木：串联多个片段后接入导演台 `shot_groups`（适合接入上游动态图像/视频节点） |
| **`Tela Pro Ref2V (参考生视频)`** | 单段参考生视频：直连 `picture_1..3`、`video_1`、`audio_1..2`，可选接 `pins_cfg` 做人物替换 |
| **`Tela Pro I2V (图生视频/首尾帧)`** | 单段图生视频 / 首尾帧过渡 |
| **`Tela Pro T2V (文生视频)`** | 单段纯文本生成有声视频 |
| **`Tela Pro FaceFix (视频人脸修复)`** | 第二步视频人脸高分修脸：支持自动 YuNet 人脸追踪遮罩或外接 `face_mask`，调用 Tela 原生 `--facefix` 裁切重绘人脸并羽化贴回，背景和原声零损失 |
| **`Tela Pro Swap Pins (人物替换开关)`** | 独立人物替换开关（`enabled` 启用/禁用、`pins` 帧索引、`keyframe_until`）；接上导演台时统一接管各段开关，断开则恢复逐段控制 |
| **`Tela Pro Runtime Settings (高级设置)`** | 可选底层覆盖面板：`vram_budget` 显存上限、`quant_dit` / `quant_attn` / `quant_text` 精度与 `step_cache_thresh` |
| **`Tela Pro Check Runtime (运行时检查)`** | 检测 GPU 架构与 Tela C ABI 状态，缺少运行时自动下载官方包至 `.runtime/` |

---

## 三、推荐模型搭配（基于 `sfumato-ai/tela` 官方清单）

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

## 四、人物替换（Viggle Remake / Ref2V Swap Pins）用法指南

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

## 五、全参数详细说明

### 1. 模型与任务控制
- **`model` / `clip` / `video_vae` / `audio_vae`**：直连 ComfyUI 官方加载器。
- **`task_type`**（导演台）：`ref2v`（参考生视频）、`i2v`（图生视频/首尾帧过渡）、`t2v`（纯文生视频）。

### 2. 尺寸、时长与帧率
- **`width` / `height`**：输出像素宽高，自动对齐到 32 的倍数。竖屏常用 `480×864`（快测）或 `736×1312`（高清），横屏对调即可。
- **`seconds` / `时长(秒)`**：支持小数（如 `1.5`、`3.2`），内部按当前 `frame_rate` 自动对齐到 MiniMax-H3 的 `17k + 5` 帧网格（`5, 22, 39, 56, 73, 90, 107, 124...`）。
- **`frame_rate`（帧率）**：支持 `1.0 ~ 120.0` 自定义（默认 `24.0`），控制秒数换算帧数及输出 `fps`；送入引擎的参考视频会自动重采样到 `24 fps` 以满足 H3 几何校验。

### 3. 采样、调度与加速
- **`sampler`**：`euler`（通用首选 / Remake 专用）、`lcm`（Pika 等 LCM 加速 LoRA）、`pika_6`（Pika 6 步固定日程）、`lightx2v_8`（8 步固定日程）、`res_multistep`（高精度多步）、`piflow`（pi-H3 专用）。
- **`scheduler`**：`default`（使用 Tela / 预设默认日程）或 `simple`、`normal`、`karras`、`exponential`、`sgm_uniform`、`beta`、`linear_quadratic`、`kl_optimal`（由 ComfyUI `ModelSamplingDiscreteFlow` 按 `video_shift` 计算后转成 Tela `--knots`）。
- **`sigmas`**（可选插口）：接入外部 `SIGMAS`（如 `ManualSigmas`），优先级高于 `scheduler` 与 `steps`。
- **`steps` / `cfg` / `seed`**：步数（4 步 LoRA 填 `4`、Remake 填 `6`、无蒸馏底模填 `25–32`）、引导系数（蒸馏加速 LoRA / Remake 填 `1.0`、未蒸馏底模 `4.5–5.0`）、随机种子。
- **`video_shift` / `audio_shift`**：视频流匹配时间偏移（Ref2V 默认 `12.0`，I2V/T2V 默认 `6.0`）与音频时间偏移（默认 `3.0`）。
- **`attention`**：`spark`（稀疏注意力，提速且防背景闪烁，推荐）、`default`（交由引擎决定）、`dense`（全量密集注意力）。
- **`accel_mode`**：`ref_cache_auto`（DnA 参考 KV 复用，Ref2V 推荐）、`tea_cache`（多步 TeaCache 跳步，25 步底模推荐）、`tea+ref_cache`（双开）、`taylor` / `reuse`（预测或块复用）、`none`（关闭）。

### 4. 声音、多段衔接与显存管理
- **`audio_mode`（声音）**：`generate`（AI 生成配音与环境音，单条音频作音色参考）、`forced`（原封不动保留参考视频或单条音频原声）、`none`（静音）。
- **`continuity` / `continuity_frames`**：多段衔接方式：`关闭`（独立镜头）；`上一段末帧`（把上段末帧传给下一段）；`上一段尾部引导`（把上段末尾 `continuity_frames` 帧传给下一段作连续运动引导，默认 `22` 帧）。
- **`clear_vram_between_segments`**：每段生成完毕释放临时显存缓存，防止多段长视频 OOM（推荐 `true`）。

---

## 六、安装方式

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/bank010/ComfyUI-Tela-Director-Pro.git
pip install -r ComfyUI-Tela-Director-Pro/requirements.txt
```

重启 ComfyUI 后：
1. 拖出 `Tela Pro Check Runtime (运行时检查)` 运行一次（或直接运行任意生成节点，插件会在联网环境下自动将官方 `sfumato-ai/tela` 对应 CUDA 版本下载到 `.runtime/` 目录）。
2. 加载目录 [example_workflows/](example_workflows/) 内的工作流模板即可开始测试：
   - [tela_pro_r2v.json](example_workflows/tela_pro_r2v.json)：单段参考生视频工作流
   - [tela_pro_viggle_remake_swap.json](example_workflows/tela_pro_viggle_remake_swap.json)：Viggle Remake + Swap Pins 官方人物替换工作流
   - [tela_pro_director.json](example_workflows/tela_pro_director.json)：多段长视频导演台工作流

---

## 七、致谢与底层声明

- 核心推理引擎与模型规范：[**sfumato-ai/tela**](https://github.com/sfumato-ai/tela)
- 导演台交互设计参考：[**bank010/ComfyUI-Tela-Director**](https://github.com/bank010/ComfyUI-Tela-Director)
- 基础视频与人物替换模型：[**MiniMaxAI/MiniMax-H3**](https://huggingface.co/MiniMaxAI/MiniMax-H3) · [**Viggle/Viggle-Remake**](https://huggingface.co/Viggle/Viggle-Remake)
