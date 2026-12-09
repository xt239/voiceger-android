#!/usr/bin/env python3
"""
Download ONLY the minimal inference weights required for Voiceger v2
(Zundamon GPT-SoVITS v2 TTS + Zundamon RVC v2 Voice Conversion)
directly onto D:\\antigravity\\scratch\\voiceger-android\\weights.
"""
import os
import sys
import zipfile
import urllib.request
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(r"D:\antigravity\scratch\voiceger-android")
WEIGHTS = ROOT / "weights"
CACHE = ROOT / ".cache" / "hf"

os.environ["HF_HOME"] = str(CACHE)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(CACHE / "hub")

WEIGHTS.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)


def download_file(repo_id: str, filename: str, local_dir: Path, desc: str) -> Path:
    print(f"[Download] {desc}: {repo_id}/{filename}")
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        cache_dir=str(CACHE / "hub"),
    )
    print(f"  -> {path}")
    return Path(path)


def download_url(url: str, dest: Path, desc: str) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[Skip] {desc} already exists: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Download] {desc}: {url}")
    urllib.request.urlretrieve(url, str(dest))
    print(f"  -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def main():
    # 1. Zundamon GPT-SoVITS v2 fine-tuned weights
    tts_dir = WEIGHTS / "zundamon_tts"
    download_file(
        "zunzunpj/zundamon_GPT-SoVITS",
        "GPT_weights_v2/zudamon_style_1-e15.ckpt",
        tts_dir,
        "Zundamon GPT v2 checkpoint",
    )
    download_file(
        "zunzunpj/zundamon_GPT-SoVITS",
        "SoVITS_weights_v2/zudamon_style_1_e8_s96.pth",
        tts_dir,
        "Zundamon SoVITS v2 checkpoint",
    )

    # 2. GPT-SoVITS pretrained chinese-hubert-base & chinese-roberta-wwm-ext-large
    pretrained_dir = WEIGHTS / "pretrained_models"
    print("[Download] chinese-hubert-base (from lj1995/GPT-SoVITS)...")
    snapshot_download(
        repo_id="lj1995/GPT-SoVITS",
        allow_patterns=[
            "chinese-hubert-base/*",
            "chinese-roberta-wwm-ext-large/*",
        ],
        local_dir=str(pretrained_dir),
        local_dir_use_symlinks=False,
        cache_dir=str(CACHE / "hub"),
    )

    # 3. G2PWModel (contains g2pW.onnx + polyphonic dict for Chinese)
    g2pw_dir = WEIGHTS / "G2PWModel"
    if not (g2pw_dir / "g2pW.onnx").exists():
        zip_path = None
        for repo_id, fname in [
            ("XXXXRT/GPT-SoVITS-Pretrained", "G2PWModel.zip"),
            ("L-jasmine/GPT_Sovits", "G2PWModel_1.1.zip"),
        ]:
            try:
                zip_path = download_file(repo_id, fname, WEIGHTS, "G2PWModel (Chinese polyphone ONNX)")
                break
            except Exception as e:
                print(f"  Mirror {repo_id}/{fname} failed: {e}")
        if zip_path is None:
            raise RuntimeError("Failed to download G2PWModel from all mirrors")
        print(f"[Extract] {zip_path.name}...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(WEIGHTS)
        for cand in [WEIGHTS / "G2PWModel_1.1", WEIGHTS / "G2PWModel"]:
            if cand.exists() and cand != g2pw_dir and not g2pw_dir.exists():
                cand.rename(g2pw_dir)
        zip_path.unlink(missing_ok=True)
    else:
        print(f"[Skip] G2PWModel already extracted at {g2pw_dir}")

    # 4. Zundamon RVC v2 fine-tuned weights
    rvc_dir = WEIGHTS / "zundamon_rvc"
    download_file(
        "zunzunpj/zundamon_RVC",
        "zumdaon_rvc_indices_weights/train-0814-2.pth",
        rvc_dir,
        "Zundamon RVC v2 weights",
    )

    # 5. RVC RMVPE ONNX (pre-exported upstream!)
    download_file(
        "lj1995/VoiceConversionWebUI",
        "rmvpe.onnx",
        rvc_dir,
        "RMVPE pitch extraction ONNX",
    )

    # 6. RVC ContentVec / HuBERT layer 12 ONNX (pre-exported upstream!)
    try:
        download_file(
            "ozada/onnx_rvc",
            "vec-768-layer-12.onnx",
            rvc_dir,
            "ContentVec vec-768-layer-12 ONNX",
        )
    except Exception as e:
        print(f"Fallback mirror for vec-768-layer-12.onnx ({e})...")
        download_file(
            "NaruseMioShirakana/MoeSS-SUBModel",
            "vec-768-layer-12.onnx",
            rvc_dir,
            "ContentVec vec-768-layer-12 ONNX (mirror)",
        )

    print("\n=== All required inference weights downloaded successfully! ===")


if __name__ == "__main__":
    main()
