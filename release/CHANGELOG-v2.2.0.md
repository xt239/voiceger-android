# Voiceger Android v2.2.0 更新日志

> **v2.2.0 全芯片一体离线版**在保持单 APK 开箱即用的基础上，新增 **TTS 自定义音色双路线（零样本声音克隆 + 本地直导 `.ckpt`/`.pth`）**、**RVC 导出 VOCALOID 标准人声 MIDI（自动测 BPM + Viterbi 去毛刺 + 节拍网格量化）**，以及 **折叠参数面板与非线性弹簧动效**。

## 1. TTS 自定义音色双路线（不再局限于内置俊达萌）
- **路线 2：零样本参考声音克隆（3~10 秒）**
  - 内置 `cnhubert_int8.onnx` 与纯 Kotlin 32kHz 2048 点 STFT 线性频谱提取，支持选取本地音频/视频或**现场麦克风录音**（最长 10s，带计时与试听）直接生成自定义参考音色。
  - 新增抗触屏点击噪音的静音自动裁剪（`trimSilenceRobust`，已建参考音色也会自动平滑升级）、`ref_text` 与目标句末尾标点补全、以及对齐官方的 `step < 11` 防早停 `EOS` 抑制，消除句首呼吸底噪与吞音问题。
- **路线 3：手机本地直导 GPT-SoVITS v2 角色（`.ckpt` / `.pth`）**
  - 无需电脑和 PyTorch，直接在手机端通过 `PyTorchZipReader.kt` 与 `GptSovitsToOnnxConverter.kt` 完成权重安全解析、流式动态 INT8 量化，以及 SoVITS V2 声码器亚像素模板组装，导入即享满血 NPU 加速并自动绑定默认参考音频。

## 2. RVC 新增 VOCALOID 标准人声 MIDI 导出
- **轻量化纯音高提取**：新增 `extractPitchForMidi16kF32`，跳过 ContentVec 与 HiFi-GAN 声码器，直接复用 NPU/CPU `rmvpe.onnx` 流式提取人声旋律，并支持联动 **UVR5 MDX-Net 自动去伴奏**（RVC 导出按钮上方新增「去伴奏」「自动测 BPM」快捷胶囊开关）。
- **全曲三频段流式自动测 BPM（默认开启）**：在分离人声前直接基于原曲低/中/高频段能量变化流式计算 100fps Onset Flux 与 `4/4` 梳状自相关（`65~200 BPM`），同时支持关闭后手动滑条与 **`÷2 半速` / `×2 倍速`** 微调。
- **V4 全局 Viterbi DP + `{2, 3, 4, 6, 8, 12, 16}` 节拍网格量化**：
  - 全曲 62 状态（`REST + C2..C7`）Viterbi 动态规划配合自适应响度滞回门限（`-24 dB / -30 dB`），消除前奏伴奏漏音、起音滑音阶梯、颤音碎点与孤立八度毛刺，同时保留真实快字头与同音重复咬字。
  - 自动对齐最佳节拍相位并量化到每拍 **二均分 `{0, 120, 240, 360, 480}`**（2/4/8/16 分音符）或 **三连音 `{0, 160, 320, 480}`**（3/6/12 分音符），输出严格单音 **SMF Format 1（`PPQ=480`）**（可选写入 ±2 半音 25Hz Pitch Bend 弯音曲线）。
  - 导出卡片直接展示音符数、音域与耗时，支持手机直接 **试听 / 保存到本地目录 / 系统分享（`audio/midi`）/ 删除**，可直接拖入 VOCALOID / Synthesizer V / OpenUtau 使用。

## 3. 界面、交互与动效优化
- 新增默认折叠卡片 `CollapsibleSectionCard` 收纳 TTS/RVC 采样参数及基础模型与词典清单，首屏更清爽。
- 选项卡切换、`AnimatedTabIcon`、折叠面板与 `SpringSlider` 接入非线性弹簧动画，并修复 Material 3 1.3 下滑条轨道与圆点之间的断层间隙问题。

---

## 安装包校验信息
- **文件名**：`Voiceger-Universal-v2.2.0.apk`
- **大小**：`1,290,100,723` 字节（约 `1.20 GiB`）
- **SHA-256**：`D6DAEF8EC21578D857A3B115B39E963D4969F81C97FE1B0C0CB5051AFA72F092`

## 开源与致谢
- **原项目仓库**：https://github.com/zunzun999/voiceger_v2
- **人声分离模型**：Ultimate Vocal Remover (UVR5 MDX-Net / `Kim_Vocal_2`, MIT)
- **日语前端**：OpenJTalk
- **Android 移植作者**：**xt & Gemini 4 Neon**
