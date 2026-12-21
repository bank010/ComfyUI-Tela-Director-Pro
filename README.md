# ComfyUI-Tela-Director-Pro

**Pro 0.3.4** 适配 [Tela v0.5.26](https://github.com/sfumato-ai/tela/releases/tag/v0.5.26)。在 ComfyUI 中用时间轴编排多段视频，也可单独生成图片或视频。

## 安装与升级

支持 Windows 和 Linux x86_64，需要 NVIDIA 显卡。用 ComfyUI 的 Python 环境执行以下命令。

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/bank010/ComfyUI-Tela-Director-Pro.git
python -m pip install -r ComfyUI-Tela-Director-Pro/requirements.txt
```

已有插件时，在插件目录执行 `git pull --ff-only` 即可。等队列空闲后重启 ComfyUI，强制刷新页面。

运行 **Tela Pro Check Runtime**，开启 `auto_install`，版本填 `v0.5.26`，CUDA 选 `auto`。升级已有引擎时开启 `upgrade`，确认显示 v0.5.26 后关闭。设置了 `TELA_EXECUTABLE` 时请手动更新该路径。

## 多段导演台

打开[导演台示例](example_workflows/tela_pro_director.json)，选择本地模型、编码器和音视频 VAE。参考生视频选 Ref2VA，首尾帧或文生视频选 FL2VA。

每组添加素材、填写提示词和时长即可。需要连续镜头时，选择“上一段末帧”，从第二组开始勾选“衔接上一组”。使用内置时间轴时请断开 `shot_groups`。

[更多工作流](example_workflows/) · [模型和参数说明](docs/guide.md) · [Tela 官方文档](https://github.com/sfumato-ai/tela/blob/v0.5.26/docs/cli.md)

致谢 [Tela](https://github.com/sfumato-ai/tela)、[Tela Director](https://github.com/bank010/ComfyUI-Tela-Director) 和 [Mie-Tela](https://github.com/MieMieeeee/ComfyUI-Mie-Tela)。
