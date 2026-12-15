# Voiceger Android

**中文** | [日本語](README_JA.md)

**Voiceger Android** 是开源项目 [zunzun999/voiceger_v2](https://github.com/zunzun999/voiceger_v2) 的全原生 Android（`arm64-v8a`）端侧移植版，将 **GPT-SoVITS v2 俊达萌多语言 TTS**、**RVC v2 实时级歌声/人声转换**、**手机本地 `.pth` 直导** 以及 **UVR5 MDX-Net 人声伴奏分离** 整合到单个离线 APK 中，完全本地运行、无需联网。

---

## 核心特性

### 1. TTS 文本转语音（俊达萌 GPT-SoVITS v2 & 自定义音色）
- **8 种官方情感预设**：Neutral / Sweet / Snippy / Sexy / Whispering / Murmuring / Exhausted / Sobbing，支持参考音色试听。
- **零样本参考声音克隆（3~10 秒）**：内置 `cnhubert_int8.onnx` 与纯 Kotlin 线性频谱提取，支持选取本地音频/视频或**现场麦克风录音**直接克隆任意新音色；具备抗触屏点击静音裁剪与句末防早停优化。
- **手机本地直导 GPT-SoVITS v2 模型（`.ckpt` / `.pth`）**：无需电脑与 PyTorch，直接在手机端解析权重、动态 INT8 量化并对 SoVITS V2 声码器执行亚像素重排，导入即可享 NPU 加速并自动绑定参考音色。
- **中日英三语自由混排**：内置原生 ARM64 OpenJTalk 日语前端、中文拼音 + RoBERTa-Large INT8 BERT 韵律提取与英文 CMU 词典。
- **混合最优调度**：T2S 静态 KV-Cache 零拷贝解码运行于 6 核 INT8 CPU（避免跨核搬运开销），无损拆分的亚像素纯卷积 SoVITS V2 声码器（`vits_dec_subpix_T48`，滑窗拼接信噪比 `118.17 dB`）运行于 **NPU**。

### 2. RVC 歌声翻唱 & 变声（支持手机直导 `.pth`）
- **多来源输入**：支持本地音频、**直接从 `MP4 / MKV / MOV / WEBM` 视频抽取音轨**、现场麦克风录音。
- **手机直接导入任意 RVC v2 `.pth`**：内置纯 Kotlin 安全 Pickle 解析器与 `48k / 40k / 32k` 外部权重 ONNX 空壳模板，无需电脑和 PyTorch，手机本地 **1~2 秒** 完成 `weight_norm` 融合与亚像素重排，导入即可跑满 NPU 加速并支持多角色切换/删除。
- **亚像素纯卷积声码器上 NPU**：等价改写大步长 `ConvTranspose1d`，绕开高通 Hexagon HTP 16 位空间维度 `1002` 编译上限，声码器较 CPU 提速 **40 倍以上**；骁龙 8 Elite Gen 5 实测 RVC 全流程达 **7.3x 实时**。
- **自动提取人声再变声（试验）+ 自动混回原伴奏**：集成 UVR5 MDX-Net（`Kim_Vocal_2`）与 C++ 7680 点混合基（$3 \times 5 \times 512$）立体声 STFT/ISTFT，骁龙 NPU 实测 **8.8x 实时**，支持一键生成 **48kHz 立体声完整翻唱**。
- **自动音高适配（试验）**：可选开启，自动检测源声音基频过低/过高并升降 `4~8` 半音贴合目标音域。
- **VOCALOID 标准人声 MIDI 导出**：跳过声码器直接轻量化提取 RMVPE 音高（支持联动 UVR5 MDX-Net 自动去伴奏），支持三频段全曲流式 **自动测 BPM**（可手动微调或 `÷2 / ×2`）；采用 **全局 Viterbi DP 去毛刺 + `{2, 3, 4, 6, 8, 12, 16}` 分音符节拍网格量化**（自动识别三连音），输出严格单音 `SMF Format 1 (PPQ=480)`（可选 ±2 半音弯音曲线），支持一键试听、保存本地与分享至 VOCALOID / SynthV / OpenUtau。
- **全链路流式零 OOM**：解码、人声分离、RVC 合成、立体声混音与 WAV 写出全部采用流式分块磁盘 I/O，Java 堆占用恒定 `< 35 MB`，支持超长视频稳定运行。

### 3. 全芯片 NPU 加速与自动识别
- **高通骁龙**（8 Gen 2 / 8 Gen 3 / 8 Elite / 8e5 / 7+ 等）：内置 Hexagon HTP V68~V81 DSP 驱动，首次启动自动启用 **骁龙 NPU（QNN HTP）**。
- **天玑 / 紫光展锐 / 三星 Exynos / Google Tensor / 麒麟**：自动启用 **通用 NPU（Android NNAPI）**，亦可随时一键切换 **ARM64 CPU（6 核）**。

### 4. 内置 AI 算力跑分 & 导出音频管理
- **AI 算力跑分**：固定标准负载（TTS 100 tok + 4.0s VITS、RVC 6.58s、MDX 5.92s），编译与纯推理分开计时，支持同机多后端对比进度条及一键复制/分享成绩单。
- **音频管理**：TTS/RVC 输出卡片支持播放、分享、随手删除，「模型设备」页提供全部已导出音频列表、空间统计与一键清空。

---

## 下载安装

打包好的全芯片一体离线 APK（`Voiceger-Universal-v2.2.0.apk`，约 1.20 GB，内置全部模型与骁龙/通用 NPU 驱动，安装即用）请在 [Releases](https://github.com/xt239/voiceger-android/releases) 页面下载。

---

## 目录结构

```text
voiceger-android/
├── android/                       # 原生 Android 工程（Kotlin + Jetpack Compose + C++ JNI）
│   └── app/src/main/
│       ├── cpp/                   # C++17 DSP（SOS 滤波、Lanczos 重采样、RMVPE Mel、7680 混合基 STFT/ISTFT、OpenJTalk JNI）
│       └── java/com/voiceger/android/
│           ├── audio/             # 流式 MediaCodec 解码、立体声混音、WAV 读写与 VOCALOID MIDI 导出（VocalMidiExporter）
│           ├── frontend/          # 中/日/英三语文本前端
│           ├── inference/         # TtsEngine、RvcEngine、VocalSeparatorEngine、TtsReferenceExtractor、GptSovitsToOnnxConverter、PthToOnnxConverter、PyTorchZipReader、OrtSessionFactory
│           ├── nativebridge/      # JNI 桥接声明
│           └── ui/                # Jetpack Compose 界面与 ViewModel（含非线性弹簧动效、折叠面板）
├── model_export/                  # Python 模型导出、量化、拆分、亚像素改写与模板生成脚本（含 export_cnhubert / export_tts_templates）
└── release/                       # 说明文档与更新日志（APK 发布于 Releases）
```

---

## 本地构建简介

1. 准备 Python 3.10 环境及上游仓库（`zunzun999/voiceger_v2`、`r9y9/open_jtalk`），依次运行 `model_export/` 下的导出脚本：
   - `download_weights.py` -> `export_all_onnx.py` -> `quantize_fast_models.py`
   - `export_t2s_static_npu.py` -> `export_vits_split.py` -> `export_cnhubert.py` -> `export_tts_templates.py` -> `export_rvc_fast.py` -> `export_rvc_templates.py` -> `prepare_mdx_vocal.py`
   - `pack_universal_models.py`（生成 `android/app/src/main/assets/Voiceger-Models-v2.zip`）
2. 配置 Android SDK 35、NDK 27、JDK 17、Gradle 8.10.2，并在 `android/keystore.properties` 配置签名信息（或设置环境变量 `VOICEGER_STORE_PASSWORD` / `VOICEGER_KEY_PASSWORD`）。
3. 在 `android/` 目录下执行 `gradle assembleRelease`。

---

## 开源与致谢

- **原项目仓库**：[zunzun999/voiceger_v2](https://github.com/zunzun999/voiceger_v2)
- **人声分离模型**：[Ultimate Vocal Remover (UVR5 MDX-Net / Kim_Vocal_2)](https://github.com/Anjok07/ultimatevocalremovergui)（MIT）
- **日语前端**：[OpenJTalk](https://github.com/r9y9/open_jtalk)
- **Android 移植作者**：**xt & Gemini 4 Neon**
- **音源规约**：使用俊达萌（ずんだもん）声音进行公开创作或分发时，请遵守东北俊子官方音源使用规约：[https://zunko.jp/con_ongen_kiyaku.html](https://zunko.jp/con_ongen_kiyaku.html)
