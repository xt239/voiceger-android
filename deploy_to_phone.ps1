# One-click deploy script for Voiceger Android (Snapdragon / arm64-v8a)
# Usage: Connect phone with USB Debugging enabled, then run:
#   powershell -ExecutionPolicy Bypass -File D:\antigravity\scratch\voiceger-android\deploy_to_phone.ps1

$ErrorActionPreference = "Stop"
$Root = "D:\antigravity\scratch\voiceger-android"
$Apk = "$Root\android\app\build\outputs\apk\debug\app-debug.apk"
$Models = "$Root\exported_models"
$RemoteModelsDir = "/sdcard/Android/data/com.voiceger.android/files/models"

Write-Host "=== 1. Checking ADB device connection ===" -ForegroundColor Cyan
$devices = adb devices | Select-String "\tdevice$"
if (-not $devices) {
    Write-Error "未检测到已授权的 Android 设备！请连接手机、打开开发者选项中的 USB 调试，并在手机上点击允许调试。"
    exit 1
}
adb shell getprop ro.product.model
adb shell getprop ro.soc.model

Write-Host "`n=== 2. Installing Voiceger APK ===" -ForegroundColor Cyan
if (-not (Test-Path $Apk)) {
    Write-Error "APK 未找到: $Apk"
    exit 1
}
adb install -r $Apk

Write-Host "`n=== 3. Launching once so App owns all model subdirectories ===" -ForegroundColor Cyan
adb shell am force-stop com.voiceger.android
adb shell am start -n com.voiceger.android/.MainActivity | Out-Null
Start-Sleep -Seconds 2

Write-Host "`n=== 4. Pushing exported ONNX models & dictionaries into App-owned folders ===" -ForegroundColor Cyan
if (-not (Test-Path "$Models\manifest.json")) {
    Write-Error "导出模型目录不完整: $Models"
    exit 1
}
adb push "$Models\manifest.json" "$RemoteModelsDir/manifest.json"
adb push "$Models\rvc\." "$RemoteModelsDir/rvc/"
adb push "$Models\tts\t2s_encoder.onnx" "$RemoteModelsDir/tts/"
adb push "$Models\tts\t2s_fsdec.onnx" "$RemoteModelsDir/tts/"
adb push "$Models\tts\t2s_sdec.onnx" "$RemoteModelsDir/tts/"
adb push "$Models\tts\vits.onnx" "$RemoteModelsDir/tts/"
adb push "$Models\tts\bert_zh_int8.onnx" "$RemoteModelsDir/tts/"
adb push "$Models\tts\presets\." "$RemoteModelsDir/tts/presets/"
adb push "$Models\tts\g2pw\." "$RemoteModelsDir/tts/g2pw/"
adb push "$Models\tts\frontend\symbols_v2.json" "$RemoteModelsDir/tts/frontend/"
adb push "$Models\tts\frontend\zh_pinyin_dict.json" "$RemoteModelsDir/tts/frontend/"
adb push "$Models\tts\frontend\opencpop-strict.txt" "$RemoteModelsDir/tts/frontend/"
adb push "$Models\tts\frontend\en_cmudict.json" "$RemoteModelsDir/tts/frontend/"
adb push "$Models\tts\frontend\bert_vocab.txt" "$RemoteModelsDir/tts/frontend/"
adb push "$Models\tts\frontend\open_jtalk_dic\." "$RemoteModelsDir/tts/frontend/open_jtalk_dic/"

Write-Host "`n=== 5. Restarting Voiceger 8e5 ===" -ForegroundColor Green
adb shell am force-stop com.voiceger.android
adb shell am start -n com.voiceger.android/.MainActivity | Out-Null
Write-Host "部署完成！可在手机上查看「模型与设备」页确认全部打勾，并开始 TTS / RVC 推理。" -ForegroundColor Green
