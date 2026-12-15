# Voiceger Android

[中文](README.md) | **日本語**

**Voiceger Android** は、オープンソースプロジェクト [zunzun999/voiceger_v2](https://github.com/zunzun999/voiceger_v2) を Android（`arm64-v8a`）向けに完全ネイティブ移植したオフライン音声合成・音声変換アプリです。**ずんだもん GPT-SoVITS v2 多言語 TTS**、**NPU 高速化 RVC v2 音声/歌声変換**、**端末ローカル `.pth` 直接インポート**、**UVR5 MDX-Net ボーカル分離**を 1 つの APK に統合し、インターネット接続不要で完全ローカル動作します。

---

## 主な機能

### 1. TTS テキスト読み上げ（ずんだもん GPT-SoVITS v2 ＆ カスタム声質）
- **8 種類の公式感情スタイル**：Neutral（ノーマル）/ Sweet（あまあま）/ Snippy（ツンツン）/ Sexy（セクシー）/ Whispering（ささやき）/ Murmuring（ヒソヒソ）/ Exhausted（ヘロヘロ）/ Sobbing（なみだめ）、リファレンス音声の試聴にも対応。
- **ゼロショット音声クローン（3〜10 秒）**：`cnhubert_int8.onnx` と純 Kotlin 線形スペクトログラム抽出を内蔵し、ローカル音声/動画ファイルや**その場のマイク録音**から任意の声を即座にクローン可能。無音自動トリミングと語尾句読点・早期 EOS 抑制により安定した発話を実現。
- **端末ローカルで GPT-SoVITS v2 モデル（`.ckpt` / `.pth`）を直接インポート**：PC や PyTorch 不要で、安全に重み解析・動的 INT8 量子化・SoVITS v2 ボコーダのサブピクセル変換を実行し、そのまま NPU 加速推論に対応します。
- **日・中・英の混在テキストに対応**：ARM64 ネイティブ版 OpenJTalk 日本語フロントエンド、中国語ピンイン + RoBERTa-Large INT8 BERT 韻律抽出、英語 CMU 辞書を内蔵。
- **ハイブリッド最適スケジューリング**：T2S 静的 KV-Cache ゼロコピーデコードは 6 コア INT8 CPU で高速実行し、ロスレス分割・サブピクセル純畳み込み化した SoVITS v2 ボコーダ（`vits_dec_subpix_T48`、オーバーラップ結合 SNR `118.17 dB`）は **NPU** で高速推論します。

### 2. RVC 歌声カバー・ボイスチェンジャー（端末で `.pth` 直接インポート対応）
- **多彩な入力ソース**：ローカル音声ファイル、**`MP4 / MKV / MOV / WEBM` 動画からの音声トラック直接抽出**、マイク録音に対応。
- **任意の RVC v2 `.pth` をスマホ単体で直接インポート**：純 Kotlin 製の安全な Pickle パーサーと `48k / 40k / 32k` 外部データ ONNX テンプレートを内蔵。PC や PyTorch なしで、端末上で **1〜2 秒** で `weight_norm` 融合とサブピクセル変換を完了し、そのまま NPU 加速で推論可能。複数キャラクターモデルの切替・削除にも対応します。
- **サブピクセル純畳み込みボコーダの NPU 最適化**：大ストライド `ConvTranspose1d` を等価書き換えすることで Qualcomm Hexagon HTP の 16-bit 空間次元コンパイル上限（エラー `1002`）を回避し、CPU 比で **40 倍以上** 高速化。Snapdragon 8 Elite Gen 5 実測で RVC 全工程 **7.3x リアルタイム** を達成。
- **ボーカル自動抽出 → RVC 変換（実験的）＋ 原曲伴奏との自動ミックス**：UVR5 MDX-Net（`Kim_Vocal_2`）と C++ 7680 点混合基数（$3 \times 5 \times 512$）ステレオ STFT/ISTFT を統合。Snapdragon NPU 実測 **8.8x リアルタイム** でボーカル分離し、ワンタップで **48kHz ステレオ完成カバー音源** を出力可能。
- **自動ピッチ調整（実験的）**：オンにすると入力音声の基本周波数が低すぎる／高すぎる場合に自動で `4〜8` 半音シフトしてターゲット音域に合わせます。
- **VOCALOID 対応ボーカル MIDI 書き出し**：ボコーダをスキップして RMVPE ピッチのみを軽量抽出（UVR5 MDX-Net ボーカル分離と連携可能）。3 バンド・ストリーミング **自動 BPM 検出**（手動調整・`÷2 / ×2` ボタン対応）と **大域 Viterbi DP ノイズ除去 ＋ `{2, 3, 4, 6, 8, 12, 16}` 拍グリッドクオンタイズ**（3 連符自動判定）により、厳密モノフォニックな `SMF Format 1 (PPQ=480)`（任意で ±2 半音 Pitch Bend 付き）を生成し、試聴・保存・VOCALOID / SynthV / OpenUtau への共有に対応します。
- **全工程ストリーミング処理・低メモリ設計**：デコード、ボーカル分離、RVC 推論、ステレオミックス、WAV 書き出しまで全てチャンク単位のディスクストリーミング I/O で処理。Java ヒープ使用量を常に `< 35 MB` に抑え、長尺動画でも OOM せず安定動作します。

### 3. 全 SoC 対応 NPU 加速 ＆ 自動判定
- **Qualcomm Snapdragon**（8 Gen 2 / 8 Gen 3 / 8 Elite / 8e5 / 7+ など）：Hexagon HTP V68〜V81 DSP ドライバを APK に内蔵し、初回起動時に自動で **Snapdragon NPU（QNN HTP）** を有効化。
- **MediaTek Dimensity / UNISOC / Samsung Exynos / Google Tensor / Kirin**：自動で **汎用 NPU（Android NNAPI）** を有効化。いつでもワンタップで **ARM64 CPU（6 コア）** へ切替可能。

### 4. 内蔵 AI ベンチマーク ＆ 出力音声管理
- **AI ベンチマーク**：固定ワークロード（TTS 100 tok + 4.0s VITS、RVC 6.58s、MDX 5.92s）でコンパイル時間と純推論時間を分けて計測。同一端末でのバックエンド比較バー表示や、スコアカードのワンタップコピー・共有に対応。
- **出力音声管理**：TTS / RVC 結果カードから再生・共有・個別削除が可能。「モデル・デバイス」タブで全出力音声の一覧、容量確認、一括削除も行えます。

---

## ダウンロード

ビルド済みのオールインワン APK（`Voiceger-Universal-v2.2.0.apk`、約 1.20 GB、全モデル・NPU ドライバ同梱）は [Releases](https://github.com/xt239/voiceger-android/releases) からダウンロードできます。

---

## ディレクトリ構成

```text
voiceger-android/
├── android/                       # ネイティブ Android プロジェクト（Kotlin + Jetpack Compose + C++ JNI）
│   └── app/src/main/
│       ├── cpp/                   # C++17 DSP（SOS フィルタ、Lanczos リサンプル、RMVPE Mel、7680 混合基数 STFT/ISTFT、OpenJTalk JNI）
│       └── java/com/voiceger/android/
│           ├── audio/             # ストリーミング MediaCodec デコード、ステレオミックス、WAV 入出力、VOCALOID MIDI 書き出し（VocalMidiExporter）
│           ├── frontend/          # 日・中・英テキストフロントエンド
│           ├── inference/         # TtsEngine、RvcEngine、VocalSeparatorEngine、TtsReferenceExtractor、GptSovitsToOnnxConverter、PthToOnnxConverter、PyTorchZipReader、OrtSessionFactory
│           ├── nativebridge/      # JNI ブリッジ定義
│           └── ui/                # Jetpack Compose UI・ViewModel（非線形スプリングアニメーション、折りたたみパネル）
├── model_export/                  # Python モデルエクスポート・量子化・分割・サブピクセル変換スクリプト（export_cnhubert / export_tts_templates 含む）
└── release/                       # ドキュメント・変更履歴（APK は Releases に配置）
```

---

## ビルド概要

1. Python 3.10 環境と上流リポジトリ（`zunzun999/voiceger_v2`、`r9y9/open_jtalk`）を用意し、`model_export/` 内のエクスポートスクリプトを順に実行します：
   - `download_weights.py` -> `export_all_onnx.py` -> `quantize_fast_models.py`
   - `export_t2s_static_npu.py` -> `export_vits_split.py` -> `export_cnhubert.py` -> `export_tts_templates.py` -> `export_rvc_fast.py` -> `export_rvc_templates.py` -> `prepare_mdx_vocal.py`
   - `pack_universal_models.py`（`android/app/src/main/assets/Voiceger-Models-v2.zip` を生成）
2. Android SDK 35、NDK 27、JDK 17、Gradle 8.10.2 を用意し、`android/keystore.properties`（または環境変数 `VOICEGER_STORE_PASSWORD` / `VOICEGER_KEY_PASSWORD`）に署名情報を設定します。
3. `android/` ディレクトリで `gradle assembleRelease` を実行します。

---

## クレジット・利用規約

- **オリジナルプロジェクト**：[zunzun999/voiceger_v2](https://github.com/zunzun999/voiceger_v2)
- **ボーカル分離モデル**：[Ultimate Vocal Remover (UVR5 MDX-Net / Kim_Vocal_2)](https://github.com/Anjok07/ultimatevocalremovergui)（MIT）
- **日本語フロントエンド**：[OpenJTalk](https://github.com/r9y9/open_jtalk)
- **Android 移植作者**：**xt & Gemini 4 Neon**
- **キャラクター・音源利用規約**：ずんだもんの音声を公開作品や配布物に利用する際は、東北ずん子・ずんだもん公式利用規約を遵守してください：[https://zunko.jp/con_ongen_kiyaku.html](https://zunko.jp/con_ongen_kiyaku.html)
