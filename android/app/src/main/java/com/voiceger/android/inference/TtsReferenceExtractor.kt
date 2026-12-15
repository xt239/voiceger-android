package com.voiceger.android.inference

import ai.onnxruntime.OnnxTensor
import android.content.Context
import android.net.Uri
import android.util.Log
import com.voiceger.android.audio.AudioIO
import com.voiceger.android.frontend.TargetLanguage
import com.voiceger.android.nativebridge.NativeBridge
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

data class CustomTtsRef(
    val id: String,
    val name: String,
    val refText: String,
    val refLanguage: TargetLanguage,
    val previewWavFile: File,
    val sslFile: File,
    val sslShape: LongArray,
    val referSpecFile: File,
    val referSpecShape: LongArray,
    val refDir: File,
    val trimVersion: Int = 1
)

/**
 * Route 2: Zero-shot GPT-SoVITS v2 reference extractor (3-10s audio/video clip).
 *   1. Streams up to 10s of audio/video via AudioIO (O(1) RAM even on large videos).
 *   2. Resamples to 16kHz (+ 0.3s trailing silence) and runs cnhubert_int8.onnx -> ssl_content [1, 768, T_ssl].
 *   3. Resamples to 32kHz and computes 2048-pt periodic Hann STFT in pure Kotlin -> refer_spec [1, 704, T_spec].
 *   4. Saves artifacts to models/tts/custom_refs/<id>/ and closes CNHubert immediately to save RAM.
 */
object TtsReferenceExtractor {
    private const val TAG = "VoicegerRef"
    private const val N_FFT = 2048
    private const val HOP = 640
    private const val WIN = 2048
    private const val SPEC_BINS = 704
    const val CURRENT_TRIM_VERSION = 2
    private const val MAX_DECODE_SEC = 12.0
    private const val MAX_REF_SEC = 8.0
    private const val MIN_REF_SEC = 0.5

    suspend fun createCustomReference(
        context: Context,
        audioUri: Uri,
        refName: String,
        refText: String,
        refLang: TargetLanguage,
        modelsRoot: File,
        onProgress: (String) -> Unit
    ): CustomTtsRef = withContext(Dispatchers.IO) {
        val cleanText = refText.trim()
        require(cleanText.isNotEmpty()) { "请输入该参考音频对应的准确文本内容" }

        val hubertFile = File(modelsRoot, "tts/cnhubert_int8.onnx")
        require(hubertFile.exists() && hubertFile.length() > 1024) {
            "缺少 cnhubert_int8.onnx，请等待模型初始化完成"
        }

        val tmpPcm = File(context.cacheDir, "tts_ref_${System.currentTimeMillis()}.pcm")
        try {
            onProgress("正在解码参考音频（最多截取前 12 秒并自动裁剪静音）...")
            val pcm = AudioIO.decodeUriToPcmFile(context, audioUri, tmpPcm)
            val maxFrames = (pcm.sampleRate * MAX_DECODE_SEC).toLong()
            val framesToRead = min(pcm.totalFrames, maxFrames).toInt()
            val durSec = framesToRead.toDouble() / pcm.sampleRate.coerceAtLeast(1)
            require(durSec >= MIN_REF_SEC) { "参考音频过短（${"%.2f".format(durSec)}s），至少需要 0.5 秒" }

            val rawMono = readFirstMonoFrames(pcm.file, pcm.channels, framesToRead)
            tmpPcm.delete()

            val mono = trimSilenceRobust(rawMono, pcm.sampleRate)
            val trimmedDurSec = mono.size.toDouble() / pcm.sampleRate.coerceAtLeast(1)
            require(trimmedDurSec >= MIN_REF_SEC) { "有效人声片段过短（${"%.2f".format(trimmedDurSec)}s），请重新录制或选择更清晰的音频" }

            // Gentle peak normalization so STFT and CNHubert stay well-scaled
            var peak = 0f
            for (v in mono) {
                val a = kotlin.math.abs(v)
                if (a.isFinite() && a > peak) peak = a
            }
            if (peak > 1.0f) {
                val inv = 0.99f / peak
                for (i in mono.indices) mono[i] *= inv
            } else if (peak in 0.005f..0.15f) {
                val gain = 0.45f / peak
                for (i in mono.indices) mono[i] *= gain
            }

            onProgress("正在重采样并计算 32kHz 线性频谱 (STFT)...")
            val wav16k = if (pcm.sampleRate == 16000) mono else NativeBridge.resampleAudio(mono, pcm.sampleRate, 16000)
            val wav32k = if (pcm.sampleRate == 32000) mono else NativeBridge.resampleAudio(mono, pcm.sampleRate, 32000)

            // Match GPT-SoVITS inference_webui.py: append 0.3s trailing silence at 16kHz
            val padZeros = 4800 // 0.3s * 16000
            val wav16kPadded = FloatArray(wav16k.size + padZeros)
            System.arraycopy(wav16k, 0, wav16kPadded, 0, wav16k.size)

            val (specFloats, specShape) = computeReferSpec32k(wav32k)

            onProgress("正在加载 CNHubert 并提取音色语义特征...")
            val (sslFloats, sslShape) = runCnHubert(context, hubertFile, wav16kPadded)

            val cleanName = refName.trim().ifEmpty { "自定义参考" }
            val safeId = "ref_${System.currentTimeMillis()}_${cleanName.hashCode().toUInt().toString(16)}"
            val refDir = File(modelsRoot, "tts/custom_refs/$safeId").apply { mkdirs() }

            try {
                val sslFile = File(refDir, "ssl.bin")
                val specFile = File(refDir, "spec.bin")
                val previewWav = File(refDir, "preview.wav")

                writeFloatBin(sslFile, sslFloats)
                writeFloatBin(specFile, specFloats)
                AudioIO.writeWav16(previewWav, wav32k, 32000)

                val meta = JSONObject().apply {
                    put("id", safeId)
                    put("name", cleanName)
                    put("ref_text", cleanText)
                    put("ref_lang", refLang.name)
                    put("ssl_shape", JSONArray(sslShape.toList()))
                    put("spec_shape", JSONArray(specShape.toList()))
                    put("duration_sec", trimmedDurSec)
                    put("trim_version", CURRENT_TRIM_VERSION)
                    put("created_at", System.currentTimeMillis())
                }
                File(refDir, "ref.json").writeText(meta.toString(2))

                Log.i(TAG, "Created custom TTS ref '$cleanName' (${"%.2f".format(trimmedDurSec)}s): ssl=${sslShape.contentToString()}, spec=${specShape.contentToString()}")
                return@withContext CustomTtsRef(
                    id = safeId,
                    name = cleanName,
                    refText = cleanText,
                    refLanguage = refLang,
                    previewWavFile = previewWav,
                    sslFile = sslFile,
                    sslShape = sslShape,
                    referSpecFile = specFile,
                    referSpecShape = specShape,
                    refDir = refDir,
                    trimVersion = CURRENT_TRIM_VERSION
                )
            } catch (e: Throwable) {
                refDir.deleteRecursively()
                throw e
            }
        } finally {
            tmpPcm.delete()
        }
    }

    /**
     * Automatically trims leading/trailing silence & screen-tap clicks on legacy (v1) custom references
     * and recomputes ssl.bin / spec.bin once, upgrading ref.json to CURRENT_TRIM_VERSION.
     */
    suspend fun ensureRefTrimmed(
        context: Context,
        ref: CustomTtsRef,
        modelsRoot: File,
        onProgress: (String) -> Unit
    ): CustomTtsRef = withContext(Dispatchers.IO) {
        if (ref.trimVersion >= CURRENT_TRIM_VERSION || !ref.previewWavFile.exists()) {
            return@withContext ref
        }
        val hubertFile = File(modelsRoot, "tts/cnhubert_int8.onnx")
        if (!hubertFile.exists() || hubertFile.length() <= 1024) {
            Log.w(TAG, "Skipping trim upgrade for '${ref.name}': missing cnhubert_int8.onnx")
            return@withContext ref
        }
        val tmpPcm = File(context.cacheDir, "tts_retrim_${System.currentTimeMillis()}.pcm")
        return@withContext runCatching {
            onProgress("正在自动优化参考音频「${ref.name}」静音边界...")
            val pcm = AudioIO.decodeUriToPcmFile(context, Uri.fromFile(ref.previewWavFile), tmpPcm)
            val rawMono = readFirstMonoFrames(pcm.file, pcm.channels, pcm.totalFrames.toInt())
            tmpPcm.delete()

            val trimmed = trimSilenceRobust(rawMono, pcm.sampleRate)
            var peak = 0f
            for (v in trimmed) {
                val a = kotlin.math.abs(v)
                if (a.isFinite() && a > peak) peak = a
            }
            if (peak > 1.0f) {
                val inv = 0.99f / peak
                for (i in trimmed.indices) trimmed[i] *= inv
            } else if (peak in 0.005f..0.15f) {
                val gain = 0.45f / peak
                for (i in trimmed.indices) trimmed[i] *= gain
            }

            val wav16k = if (pcm.sampleRate == 16000) trimmed else NativeBridge.resampleAudio(trimmed, pcm.sampleRate, 16000)
            val wav32k = if (pcm.sampleRate == 32000) trimmed else NativeBridge.resampleAudio(trimmed, pcm.sampleRate, 32000)
            val wav16kPadded = FloatArray(wav16k.size + 4800)
            System.arraycopy(wav16k, 0, wav16kPadded, 0, wav16k.size)

            val (specFloats, specShape) = computeReferSpec32k(wav32k)
            val (sslFloats, sslShape) = runCnHubert(context, hubertFile, wav16kPadded)

            writeFloatBin(ref.sslFile, sslFloats)
            writeFloatBin(ref.referSpecFile, specFloats)
            AudioIO.writeWav16(ref.previewWavFile, wav32k, 32000)

            val trimmedDurSec = wav32k.size.toDouble() / 32000.0
            val metaFile = File(ref.refDir, "ref.json")
            val meta = if (metaFile.exists()) JSONObject(metaFile.readText()) else JSONObject()
            meta.put("ssl_shape", JSONArray(sslShape.toList()))
            meta.put("spec_shape", JSONArray(specShape.toList()))
            meta.put("duration_sec", trimmedDurSec)
            meta.put("trim_version", CURRENT_TRIM_VERSION)
            metaFile.writeText(meta.toString(2))

            Log.i(TAG, "Upgraded ref '${ref.name}' to trim v$CURRENT_TRIM_VERSION (${"%.2f".format(trimmedDurSec)}s)")
            ref.copy(
                sslShape = sslShape,
                referSpecShape = specShape,
                trimVersion = CURRENT_TRIM_VERSION
            )
        }.onFailure { err ->
            Log.w(TAG, "Failed to upgrade ref '${ref.name}', using existing features: ${err.message}")
        }.getOrDefault(ref).also {
            tmpPcm.delete()
        }
    }

    /**
     * Smooths 20ms RMS with a 100ms window and requires >= 80ms contiguous speech so brief
     * screen-tap clicks (e.g. pressing "停止录音") don't prevent leading/trailing silence trimming.
     */
    fun trimSilenceRobust(samples: FloatArray, sampleRate: Int): FloatArray {
        val sr = sampleRate.coerceAtLeast(1)
        val frame = (sr / 50).coerceAtLeast(1) // 20ms
        val nFrames = samples.size / frame
        if (nFrames < 10) return samples

        val rms = FloatArray(nFrames)
        for (i in 0 until nFrames) {
            var sumSq = 0.0
            val base = i * frame
            for (j in 0 until frame) {
                val v = samples[base + j].toDouble()
                sumSq += v * v
            }
            rms[i] = sqrt(sumSq / frame).toFloat()
        }

        val smooth = FloatArray(nFrames)
        for (i in 0 until nFrames) {
            val lo = (i - 2).coerceAtLeast(0)
            val hi = (i + 2).coerceAtMost(nFrames - 1)
            var sum = 0f
            for (k in lo..hi) sum += rms[k]
            smooth[i] = sum / (hi - lo + 1)
        }

        val sorted = smooth.copyOf().also { it.sort() }
        val noise = sorted[(nFrames * 0.10).toInt().coerceIn(0, nFrames - 1)]
        val peak = sorted[(nFrames * 0.95).toInt().coerceIn(0, nFrames - 1)]
        val thr = maxOf(0.015f, noise * 3.0f, peak * 0.14f).coerceAtMost(maxOf(0.012f, peak * 0.35f))

        var firstStart = -1
        var lastEnd = -1
        var i = 0
        while (i < nFrames) {
            if (smooth[i] >= thr) {
                var j = i
                while (j < nFrames && smooth[j] >= thr) j++
                if (j - i >= 4) {
                    if (firstStart < 0) firstStart = i
                    lastEnd = j
                }
                i = j
            } else {
                i++
            }
        }
        if (firstStart < 0 || lastEnd <= firstStart) return samples

        val start = (firstStart * frame - (0.04 * sr).toInt()).coerceAtLeast(0)
        val end = (lastEnd * frame + (0.05 * sr).toInt()).coerceAtMost(samples.size)
        if (end - start < (MIN_REF_SEC * sr).toInt()) return samples

        val maxTrimSamples = (MAX_REF_SEC * sr).toInt()
        val outLen = min(end - start, maxTrimSamples)
        val out = samples.copyOfRange(start, start + outLen)

        val fade = min((0.02 * sr).toInt(), out.size / 4)
        if (fade > 1) {
            for (k in 0 until fade) {
                val w = k.toFloat() / fade
                out[k] *= w
                out[out.size - 1 - k] *= w
            }
        }
        Log.i(
            TAG,
            "trimSilenceRobust: ${"%.2f".format(samples.size.toDouble() / sr)}s -> " +
                "${"%.2f".format(out.size.toDouble() / sr)}s (noise=${"%.4f".format(noise)}, peak=${"%.4f".format(peak)}, thr=${"%.4f".format(thr)})"
        )
        return out
    }

    private fun runCnHubert(
        context: Context,
        hubertFile: File,
        wav16kPadded: FloatArray
    ): Pair<FloatArray, LongArray> {
        val env = OrtSessionFactory.env
        val loaded = OrtSessionFactory.createSession(
            context = context,
            modelFile = hubertFile,
            preferredBackend = ComputeBackend.CPU,
            cpuThreads = 6,
            useXnnpack = false
        )
        try {
            val shape = longArrayOf(1L, wav16kPadded.size.toLong())
            OnnxTensor.createTensor(env, FloatBuffer.wrap(wav16kPadded), shape).use { tWav ->
                loaded.session.run(mapOf("wav_16k_padded" to tWav)).use { out ->
                    val tensor = out[0] as OnnxTensor
                    val outShape = tensor.info.shape
                    val fb = tensor.floatBuffer
                    fb.rewind()
                    val floats = FloatArray(fb.remaining())
                    fb.get(floats)
                    return floats to outShape
                }
            }
        } finally {
            runCatching { loaded.session.close() }
        }
    }

    /**
     * Exact parity with PyTorch spectrogram_torch(n_fft=2048, hop_size=640, win_size=2048, center=False)[:, :704, :].
     */
    fun computeReferSpec32k(wav32k: FloatArray): Pair<FloatArray, LongArray> {
        require(wav32k.size >= 640) { "32kHz 参考音频长度不足" }
        val pad = (N_FFT - HOP) / 2 // 704
        val paddedLen = wav32k.size + 2 * pad
        val padded = FloatArray(paddedLen) { i ->
            wav32k[reflectIndex(i - pad, wav32k.size)]
        }

        val window = FloatArray(WIN) { n ->
            (0.5 * (1.0 - cos(2.0 * PI * n / WIN))).toFloat()
        }
        val nFrames = 1 + (paddedLen - WIN) / HOP
        val out = FloatArray(SPEC_BINS * nFrames)

        val fft = Radix2Fft(N_FFT)
        val re = DoubleArray(N_FFT)
        val im = DoubleArray(N_FFT)

        for (t in 0 until nFrames) {
            val start = t * HOP
            for (i in 0 until N_FFT) {
                re[i] = (padded[start + i] * window[i]).toDouble()
                im[i] = 0.0
            }
            fft.transform(re, im)
            for (b in 0 until SPEC_BINS) {
                val mag = sqrt(re[b] * re[b] + im[b] * im[b] + 1e-6).toFloat()
                out[b * nFrames + t] = mag
            }
        }
        return out to longArrayOf(1L, SPEC_BINS.toLong(), nFrames.toLong())
    }

    private fun reflectIndex(idx: Int, len: Int): Int {
        if (len <= 1) return 0
        var i = idx
        while (i < 0 || i >= len) {
            if (i < 0) i = -i
            if (i >= len) i = 2 * len - 2 - i
        }
        return i
    }

    private fun readFirstMonoFrames(pcmFile: File, channels: Int, frames: Int): FloatArray {
        val ch = channels.coerceAtLeast(1)
        val totalBytes = frames * ch * 2
        val raw = ByteArray(totalBytes)
        BufferedInputStream(FileInputStream(pcmFile), 64 * 1024).use { bis ->
            val got = AudioIO.readFully(bis, raw, 0, totalBytes)
            val actualFrames = got / (ch * 2)
            val bb = ByteBuffer.wrap(raw, 0, actualFrames * ch * 2).order(ByteOrder.LITTLE_ENDIAN)
            val mono = FloatArray(actualFrames)
            if (ch == 1) {
                for (i in 0 until actualFrames) mono[i] = bb.short / 32768.0f
            } else {
                val inv = 1.0f / (ch * 32768.0f)
                for (i in 0 until actualFrames) {
                    var sum = 0f
                    for (c in 0 until ch) sum += bb.short
                    mono[i] = sum * inv
                }
            }
            return mono
        }
    }

    private fun writeFloatBin(file: File, data: FloatArray) {
        val bb = ByteBuffer.allocate(data.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        bb.asFloatBuffer().put(data)
        file.writeBytes(bb.array())
    }

    private class Radix2Fft(private val n: Int) {
        private val bitRev = IntArray(n)
        private val cosTable = DoubleArray(n / 2)
        private val sinTable = DoubleArray(n / 2)

        init {
            val bits = Integer.numberOfTrailingZeros(n)
            for (i in 0 until n) {
                bitRev[i] = Integer.reverse(i) ushr (32 - bits)
            }
            for (i in 0 until n / 2) {
                val angle = -2.0 * PI * i / n
                cosTable[i] = cos(angle)
                sinTable[i] = sin(angle)
            }
        }

        fun transform(re: DoubleArray, im: DoubleArray) {
            for (i in 0 until n) {
                val j = bitRev[i]
                if (i < j) {
                    val tr = re[i]; re[i] = re[j]; re[j] = tr
                    val ti = im[i]; im[i] = im[j]; im[j] = ti
                }
            }
            var size = 2
            while (size <= n) {
                val half = size ushr 1
                val step = n / size
                var i = 0
                while (i < n) {
                    var k = 0
                    for (j in 0 until half) {
                        val a = i + j
                        val b = a + half
                        val c = cosTable[k]
                        val s = sinTable[k]
                        val tRe = re[b] * c - im[b] * s
                        val tIm = re[b] * s + im[b] * c
                        re[b] = re[a] - tRe
                        im[b] = im[a] - tIm
                        re[a] += tRe
                        im[a] += tIm
                        k += step
                    }
                    i += size
                }
                size = size shl 1
            }
        }
    }
}
