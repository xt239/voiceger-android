package com.voiceger.android.inference

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import com.voiceger.android.audio.AudioIO
import com.voiceger.android.nativebridge.NativeBridge
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.Random
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

data class RvcParams(
    val f0UpKey: Int = 0,
    val autoPitchShift: Boolean = false, // Experimental: auto shift +/-4..8 semitones if source too low/high
    val protect: Float = 0.33f,
    val rmsMixRate: Float = 0.25f,
    val filterRadius: Int = 3,
    val rmvpeThreshold: Float = 0.03f
)

data class RvcResult(
    val samples: FloatArray,
    val sampleRate: Int,
    val elapsedMs: Long,
    val backendSummary: String
)

data class StreamingRvcResult(
    val outF32File: File,
    val totalSamples: Long,
    val sampleRate: Int,
    val rmsOut: Float,
    val peakAbs: Float,
    val elapsedMs: Long,
    val backendSummary: String
)

data class MidiPitchExtractionResult(
    val f0Hz: FloatArray,
    val rms100fps: FloatArray,
    val effectiveUpKey: Int,
    val autoPitchNote: String,
    val elapsedMs: Long,
    val rmvpeBackendNote: String
)

/**
 * High-speed NPU-accelerated RVC v2 pipeline:
 *  - Outer context window = 500 frames (5.0s = 4.0s core + 2x0.5s context) for ContentVec, RMVPE, and rvc_pre.
 *    ContentVec INT8 (CPU) and RMVPE (NPU) run concurrently in Pass 1.
 *  - Sub-pixel pure-Conv HiFi-GAN vocoder (rvc_dec_subpix_T{N}.onnx, N=64 or 128) keeps all spatial dimensions
 *    within Hexagon HTP 16-bit limits (< 32768 / 65535) with zero ConvTranspose ops, sliding across the 400
 *    core latent frames with 8-frame receptive-field context on each side (>100 dB stitch SNR) while pipelined
 *    with rvc_pre on CPU.
 */
class RvcEngine(
    private val context: Context,
    private val modelsRoot: File,
    private val qnnSkelDir: File
) {
    companion object {
        private const val TAG = "VoicegerRVC"
        private const val HUBERT_SR = 16000
        private const val HOP_16K = 160
        private const val ENC_FRAMES = 500       // 5.0s outer window
        private const val PAD_FRAMES = 50        // 0.5s left + 0.5s right outer pad -> 4.0s (400 frames) core
        private const val RMVPE_FRAMES = 512L    // ceil((500 + 1) / 32) * 32
        private const val DEC_RF_PAD = 8         // Exact HiFi-GAN receptive field margin in 100fps z-frames

        val CANDIDATE_DECODERS = listOf(
            "rvc_dec_subpix_T64.onnx" to 64,
            "rvc_dec_subpix_T128.onnx" to 128,
            "rvc_dec_T64.onnx" to 64
        )

        // Zundamon sweet-spot F0 target (~295 Hz, D4) for experimental auto pitch shift
        private const val AUTO_PITCH_LOW_HZ = 200.0
        private const val AUTO_PITCH_HIGH_HZ = 430.0
        private const val AUTO_PITCH_TARGET_HZ = 295.0
    }

    private var vecSession: LoadedOrtSession? = null
    private var rmvpeSession: LoadedOrtSession? = null
    private var preSession: LoadedOrtSession? = null
    private var decSession: LoadedOrtSession? = null
    private var tgtSr = 48000
    private var upp = 480
    private var loadedBackend: ComputeBackend? = null
    private var loadedRmvpeBackend: ComputeBackend? = null
    private var loadedVoiceId: String = ""
    private var loadedVoiceName: String = "俊达萌"
    private var decFrames: Int = 64

    val isLoaded: Boolean
        get() = vecSession != null && rmvpeSession != null && preSession != null && decSession != null

    private val rvcDir: File get() = File(modelsRoot, "rvc")

    private fun defaultVoice(): RvcVoiceProfile = RvcVoiceProfile(
        id = "zundamon",
        name = "俊达萌 (内置)",
        preModelFile = File(rvcDir, "rvc_pre.onnx"),
        decModelFile = File(rvcDir, "rvc_dec_subpix_T64.onnx"),
        samplingRate = 48000,
        isBuiltin = true
    )

    suspend fun load(
        backend: ComputeBackend,
        voice: RvcVoiceProfile = defaultVoice(),
        onStatus: (String) -> Unit = {}
    ) = withContext(Dispatchers.IO) {
        if (isLoaded && loadedBackend == backend && loadedVoiceId == voice.id) {
            return@withContext
        }
        val needBaseReload = vecSession == null || rmvpeSession == null || loadedBackend != backend
        if (needBaseReload) {
            release()
        } else {
            // Keep Vec + RMVPE resident when only switching RVC character voice!
            preSession?.session?.close(); preSession = null
            decSession?.session?.close(); decSession = null
        }

        tgtSr = voice.samplingRate
        upp = tgtSr / 100
        decFrames = 64

        val useStatic = (backend == ComputeBackend.QNN_HTP || backend == ComputeBackend.NNAPI)

        if (needBaseReload) {
            if (vecSession == null || loadedBackend != backend) {
                onStatus("加载 ContentVec INT8 (6核)...")
                vecSession?.session?.close()
                vecSession = OrtSessionFactory.createSession(
                    context = context,
                    modelFile = File(rvcDir, "vec-768-layer-12.onnx"),
                    preferredBackend = ComputeBackend.CPU,
                    cpuThreads = 6,
                    useXnnpack = false
                )
            }
            if (rmvpeSession == null || loadedRmvpeBackend != backend) {
                ensureRmvpeLoaded(backend, onStatus)
            }
        }

        onStatus("加载角色「${voice.name}」编码器 (CPU 4核)...")
        preSession = OrtSessionFactory.createSession(
            context = context,
            modelFile = voice.preModelFile,
            preferredBackend = ComputeBackend.CPU,
            cpuThreads = 4,
            useXnnpack = false
        )

        val cacheTag = if (voice.isBuiltin) "" else voice.id
        onStatus("加载角色「${voice.name}」声码器 (${backend.shortLabel})...")
        decSession = OrtSessionFactory.createSession(
            context = context,
            modelFile = voice.decModelFile,
            preferredBackend = backend,
            enableFp16OnHtp = true,
            cpuThreads = 6,
            isStaticGraph = true,
            useXnnpack = true,
            qnnSkelDir = qnnSkelDir,
            requireFullNpu = true,
            cacheTag = cacheTag
        )

        loadedBackend = backend
        loadedVoiceId = voice.id
        loadedVoiceName = voice.name
        Log.i(TAG, "RVC loaded (voice=${voice.name}, sr=$tgtSr, decT=$decFrames): ${backendSummary()}")
    }

    suspend fun ensureRmvpeLoaded(
        backend: ComputeBackend,
        onStatus: (String) -> Unit = {}
    ) = withContext(Dispatchers.IO) {
        if (rmvpeSession != null && loadedRmvpeBackend == backend) return@withContext
        rmvpeSession?.session?.close()
        rmvpeSession = null
        loadedRmvpeBackend = null
        val useStatic = (backend == ComputeBackend.QNN_HTP || backend == ComputeBackend.NNAPI)
        onStatus("加载 RMVPE 音高提取器 (${backend.shortLabel})...")
        rmvpeSession = OrtSessionFactory.createSession(
            context = context,
            modelFile = File(rvcDir, "rmvpe.onnx"),
            preferredBackend = backend,
            symbolicDims = if (useStatic) mapOf("time" to RMVPE_FRAMES) else emptyMap(),
            qnnSkelDir = qnnSkelDir
        )
        loadedRmvpeBackend = backend
    }

    /**
     * Lightweight RMVPE-only streaming pitch + 100fps RMS extractor for VOCALOID MIDI export
     * (skips ContentVec and HiFi-GAN vocoder for fast extraction & low RAM).
     */
    suspend fun extractPitchForMidi16kF32(
        in16kF32File: File,
        total16kSamples: Long,
        inputPeakAbs: Float,
        params: RvcParams,
        backend: ComputeBackend,
        onProgress: (String) -> Unit = {}
    ): MidiPitchExtractionResult = withContext(Dispatchers.Default) {
        val startMs = System.currentTimeMillis()
        ensureRmvpeLoaded(backend, onProgress)
        require(total16kSamples > 0L) { "输入音频为空" }

        val chunkSamples = ENC_FRAMES * HOP_16K            // 80,000 samples (5.0s @ 16kHz)
        val padSamples = PAD_FRAMES * HOP_16K              // 8,000 samples (0.5s)
        val coreMaxSamples = chunkSamples - 2 * padSamples // 64,000 samples (4.0s)
        val numChunks = maxOf(1, ((total16kSamples + coreMaxSamples - 1L) / coreMaxSamples).toInt())
        val normScale = if (inputPeakAbs > 0.95f) 0.95f / inputPeakAbs else 1.0f
        val rawChunkBytes = ByteArray(chunkSamples * 4)

        val totalFrames = ((total16kSamples + HOP_16K - 1L) / HOP_16K).toInt().coerceAtLeast(1)
        val allF0 = FloatArray(totalFrames)
        val allRms = FloatArray(totalFrames)

        RandomAccessFile(in16kF32File, "r").use { raf ->
            val voicedForAuto = if (params.autoPitchShift) ArrayList<Float>() else null
            for (c in 0 until numChunks) {
                onProgress("提取 MIDI 人声音高第 ${c + 1}/$numChunks 段...")
                val coreStart = c.toLong() * coreMaxSamples
                val coreEnd = min(total16kSamples, coreStart + coreMaxSamples)
                val coreLen16k = (coreEnd - coreStart).toInt()

                val windowStart = coreStart - padSamples
                val validSrcStart = max(0L, windowStart)
                val validSrcEnd = min(total16kSamples, windowStart + chunkSamples)
                val readCount = (validSrcEnd - validSrcStart).toInt()

                val padded = FloatArray(chunkSamples)
                if (readCount > 0) {
                    raf.seek(validSrcStart * 4L)
                    raf.readFully(rawChunkBytes, 0, readCount * 4)
                    val bb = ByteBuffer.wrap(rawChunkBytes, 0, readCount * 4).order(ByteOrder.LITTLE_ENDIAN)
                    val dstOff = (validSrcStart - windowStart).toInt()
                    for (i in 0 until readCount) {
                        val v = bb.float
                        padded[dstOff + i] = if (v.isFinite()) v * normScale else 0f
                    }
                    if (dstOff > 0) {
                        val firstVal = padded[dstOff]
                        for (i in 0 until dstOff) padded[i] = firstVal
                    }
                }
                val hp = NativeBridge.highpass48Hz16k(padded)
                val midiThreshold = maxOf(params.rmvpeThreshold, 0.05f)
                val f0Chunk = extractRmvpeF0(hp, midiThreshold)

                val frameOffset = c * (ENC_FRAMES - 2 * PAD_FRAMES)
                val coreFrames = min(ENC_FRAMES - 2 * PAD_FRAMES, (coreLen16k + HOP_16K - 1) / HOP_16K)
                for (i in 0 until coreFrames) {
                    val dstFrame = frameOffset + i
                    if (dstFrame >= totalFrames) break
                    val srcFrame = PAD_FRAMES + i
                    val hz = if (srcFrame < f0Chunk.size) f0Chunk[srcFrame] else 0f
                    allF0[dstFrame] = hz
                    if (voicedForAuto != null && hz in 55.0f..1000.0f) {
                        voicedForAuto.add(hz)
                    }

                    val sampleStart = padSamples + i * HOP_16K
                    var sumSq = 0.0
                    var cnt = 0
                    for (s in 0 until HOP_16K) {
                        val idx = sampleStart + s
                        if (idx < hp.size) {
                            val v = hp[idx].toDouble()
                            sumSq += v * v
                            cnt++
                        }
                    }
                    allRms[dstFrame] = if (cnt > 0) sqrt(sumSq / cnt).toFloat() else 0f
                }
            }

            var autoDelta = 0
            var autoPitchNote = ""
            if (voicedForAuto != null && voicedForAuto.size >= 10) {
                voicedForAuto.sort()
                val medianF0 = voicedForAuto[voicedForAuto.size / 2].toDouble()
                val ideal = (12.0 * ln(AUTO_PITCH_TARGET_HZ / medianF0) / ln(2.0)).roundToInt()
                autoDelta = when {
                    medianF0 < AUTO_PITCH_LOW_HZ -> ideal.coerceIn(4, 8)
                    medianF0 > AUTO_PITCH_HIGH_HZ -> ideal.coerceIn(-8, -4)
                    else -> 0
                }
                val sign = if (autoDelta > 0) "+$autoDelta" else "$autoDelta"
                autoPitchNote = " | 自动音高: ${sign}半音(源${medianF0.roundToInt()}Hz)"
            }
            val effectiveUpKey = (params.f0UpKey + autoDelta).coerceIn(-12, 12)
            val elapsed = System.currentTimeMillis() - startMs
            return@withContext MidiPitchExtractionResult(
                f0Hz = allF0,
                rms100fps = allRms,
                effectiveUpKey = effectiveUpKey,
                autoPitchNote = autoPitchNote,
                elapsedMs = elapsed,
                rmvpeBackendNote = rmvpeSession?.note ?: backend.shortLabel
            )
        }
    }

    fun backendSummary(): String {
        val v = vecSession?.note ?: "-"
        val r = rmvpeSession?.note ?: "-"
        val p = preSession?.note ?: "-"
        val g = decSession?.let { "${it.note}[T=$decFrames]" } ?: "-"
        return "角色:$loadedVoiceName(${tgtSr / 1000}k) | Vec:$v | RMVPE:$r | Enc:$p | Dec:$g"
    }

    private class VecFeats(val data: FloatArray, val frames: Int, val channels: Int)
    private class PreLatents(val z: FloatArray, val har: FloatArray) // z: [192 * ENC_FRAMES], har: [ENC_FRAMES * upp]

    suspend fun convert(
        inputSamples: FloatArray,
        inputSampleRate: Int,
        params: RvcParams,
        backend: ComputeBackend,
        voice: RvcVoiceProfile = defaultVoice(),
        onProgress: (String) -> Unit = {}
    ): RvcResult = withContext(Dispatchers.Default) {
        val startMs = System.currentTimeMillis()
        load(backend, voice, onProgress)

        val chunkSamples = ENC_FRAMES * HOP_16K           // 80,000 samples (5.0s @ 16kHz)
        val padSamples = PAD_FRAMES * HOP_16K             // 8,000 samples (0.5s)
        val coreMaxSamples = chunkSamples - 2 * padSamples // 64,000 samples (4.0s)

        onProgress("音频重采样至 16kHz 与 48Hz 高通滤波...")
        val audio16kRaw = if (inputSampleRate == HUBERT_SR) {
            inputSamples.copyOf()
        } else {
            NativeBridge.resampleAudio(inputSamples, inputSampleRate, HUBERT_SR)
        }

        var maxAbs = 0f
        for (v in audio16kRaw) {
            val a = abs(v)
            if (a > maxAbs) maxAbs = a
        }
        val audioMax = maxAbs / 0.95f
        if (audioMax > 1.0f) {
            for (i in audio16kRaw.indices) audio16kRaw[i] /= audioMax
        }

        val audio16k = NativeBridge.highpass48Hz16k(audio16kRaw)
        val total16k = audio16k.size
        require(total16k > 0) { "输入音频为空" }

        val numChunks = maxOf(1, (total16k + coreMaxSamples - 1) / coreMaxSamples)
        val paddedChunks = ArrayList<FloatArray>(numChunks)
        val coreLens16k = IntArray(numChunks)

        for (c in 0 until numChunks) {
            val coreStart = c * coreMaxSamples
            val coreEnd = min(total16k, coreStart + coreMaxSamples)
            val coreLen16k = coreEnd - coreStart
            coreLens16k[c] = coreLen16k

            val padded16k = FloatArray(chunkSamples)
            for (i in 0 until padSamples) {
                val srcIdx = (coreStart - padSamples + i).coerceIn(0, total16k - 1)
                padded16k[i] = audio16k[srcIdx]
            }
            System.arraycopy(audio16k, coreStart, padded16k, padSamples, coreLen16k)
            val rightStart = padSamples + coreLen16k
            for (i in rightStart until chunkSamples) {
                val srcPos = coreEnd + (i - rightStart)
                padded16k[i] = if (srcPos < total16k) audio16k[srcPos] else 0.0f
            }
            paddedChunks.add(padded16k)
        }

        val stageMs = LongArray(4) // [vec, rmvpe, enc, dec]

        // ---------- Pass 1: RMVPE (NPU) and ContentVec (CPU) concurrently ----------
        val pass1Start = System.currentTimeMillis()
        val rawF0List = arrayOfNulls<FloatArray>(numChunks)
        val vecList = arrayOfNulls<VecFeats>(numChunks)
        coroutineScope {
            val f0Job = async(Dispatchers.Default) {
                for (c in 0 until numChunks) {
                    val t1 = System.currentTimeMillis()
                    rawF0List[c] = extractRmvpeF0(paddedChunks[c], params.rmvpeThreshold)
                    stageMs[1] += System.currentTimeMillis() - t1
                }
            }
            val vecJob = async(Dispatchers.Default) {
                for (c in 0 until numChunks) {
                    onProgress("提取音色特征与音高 ${c + 1}/$numChunks 段...")
                    val t0 = System.currentTimeMillis()
                    vecList[c] = runVec(paddedChunks[c])
                    stageMs[0] += System.currentTimeMillis() - t0
                }
            }
            f0Job.await()
            vecJob.await()
        }
        val pass1Ms = System.currentTimeMillis() - pass1Start

        // Experimental Auto Pitch Shift
        var autoDelta = 0
        var autoPitchNote = ""
        if (params.autoPitchShift) {
            val voiced = ArrayList<Float>()
            for (f0Arr in rawF0List) {
                for (hz in f0Arr!!) {
                    if (hz in 55.0f..1000.0f) voiced.add(hz)
                }
            }
            if (voiced.size >= 10) {
                voiced.sort()
                val medianF0 = voiced[voiced.size / 2].toDouble()
                val ideal = (12.0 * ln(AUTO_PITCH_TARGET_HZ / medianF0) / ln(2.0)).roundToInt()
                autoDelta = when {
                    medianF0 < AUTO_PITCH_LOW_HZ -> ideal.coerceIn(4, 8)
                    medianF0 > AUTO_PITCH_HIGH_HZ -> ideal.coerceIn(-8, -4)
                    else -> 0
                }
                val sign = if (autoDelta > 0) "+$autoDelta" else "$autoDelta"
                autoPitchNote = " | 自动音高(试验): ${sign}半音(源${medianF0.roundToInt()}Hz)"
                Log.i(TAG, "AutoPitchShift: medianF0=${medianF0}Hz -> delta=$autoDelta semitones")
            }
        }
        val effectiveUpKey = (params.f0UpKey + autoDelta).coerceIn(-12, 12)

        // ---------- Pass 2: Encoder (CPU) pipelined with Sliding HiFi-GAN Decoder (NPU/CPU) ----------
        val pass2Start = System.currentTimeMillis()
        val outChunks = ArrayList<FloatArray>(numChunks)
        coroutineScope {
            var nextPre = async(Dispatchers.Default) {
                runPre(vecList[0]!!, rawF0List[0]!!, effectiveUpKey, params.filterRadius, stageMs)
            }
            for (c in 0 until numChunks) {
                onProgress("RVC 变声合成第 ${c + 1}/$numChunks 段...")
                val preLatents = nextPre.await()
                if (c + 1 < numChunks) {
                    val n = c + 1
                    nextPre = async(Dispatchers.Default) {
                        runPre(vecList[n]!!, rawF0List[n]!!, effectiveUpKey, params.filterRadius, stageMs)
                    }
                }
                val expectedCoreTgt = (coreLens16k[c].toLong() * tgtSr / HUBERT_SR).toInt()
                val coreFramesNeeded = min(ENC_FRAMES - 2 * PAD_FRAMES, (coreLens16k[c] + HOP_16K - 1) / HOP_16K)
                val coreWave = runDecSliding(preLatents, coreFramesNeeded, expectedCoreTgt, stageMs)
                vecList[c] = null
                outChunks.add(coreWave)
            }
        }
        val pass2Ms = System.currentTimeMillis() - pass2Start

        val totalOut = outChunks.sumOf { it.size }
        val merged = FloatArray(totalOut)
        var off = 0
        for (ch in outChunks) {
            System.arraycopy(ch, 0, merged, off, ch.size)
            off += ch.size
        }

        if (params.rmsMixRate < 0.999f) {
            onProgress("RMS 音量包络融合...")
            NativeBridge.mixRmsEnvelope(audio16k, HUBERT_SR, merged, tgtSr, params.rmsMixRate)
        }

        val elapsed = System.currentTimeMillis() - startMs
        val detailSummary = "${backendSummary()}$autoPitchNote\n" +
            "特征阶段 ${pass1Ms}ms (Vec=${stageMs[0]} ∥ RMVPE=${stageMs[1]}) | " +
            "合成阶段 ${pass2Ms}ms (Enc=${stageMs[2]} ∥ Dec=${stageMs[3]})"
        Log.i(TAG, "RVC finished: outLen=${merged.size}, rmsOut=${rms(merged)}, elapsed=${elapsed}ms, $detailSummary")
        RvcResult(
            samples = merged,
            sampleRate = tgtSr,
            elapsedMs = elapsed,
            backendSummary = detailSummary
        )
    }

    /**
     * O(1)-memory streaming RVC conversion directly from a 16kHz mono float32 raw file on disk
     * to a target-sample-rate (48k/40k/32k) float32 raw file on disk.
     * Uses < 15 MB JVM heap regardless of audio/video length (safe even for 1-hour+ files!).
     */
    suspend fun convert16kF32FileStreaming(
        in16kF32File: File,
        total16kSamples: Long,
        inputPeakAbs: Float,
        outF32File: File,
        params: RvcParams,
        backend: ComputeBackend,
        voice: RvcVoiceProfile = defaultVoice(),
        onProgress: (String) -> Unit = {}
    ): StreamingRvcResult = withContext(Dispatchers.Default) {
        val startMs = System.currentTimeMillis()
        load(backend, voice, onProgress)
        require(total16kSamples > 0L) { "输入音频为空" }

        val chunkSamples = ENC_FRAMES * HOP_16K            // 80,000 samples (5.0s @ 16kHz)
        val padSamples = PAD_FRAMES * HOP_16K              // 8,000 samples (0.5s)
        val coreMaxSamples = chunkSamples - 2 * padSamples // 64,000 samples (4.0s)
        val numChunks = maxOf(1, ((total16kSamples + coreMaxSamples - 1L) / coreMaxSamples).toInt())
        val normScale = if (inputPeakAbs > 0.95f) 0.95f / inputPeakAbs else 1.0f

        val stageMs = LongArray(4) // [vec, rmvpe, enc, dec]
        val rawChunkBytes = ByteArray(chunkSamples * 4)

        fun readPadded16kChunk(raf: RandomAccessFile, c: Int): Pair<FloatArray, Int> {
            val coreStart = c.toLong() * coreMaxSamples
            val coreEnd = min(total16kSamples, coreStart + coreMaxSamples)
            val coreLen = (coreEnd - coreStart).toInt()

            val windowStart = coreStart - padSamples
            val validSrcStart = max(0L, windowStart)
            val validSrcEnd = min(total16kSamples, windowStart + chunkSamples)
            val readCount = (validSrcEnd - validSrcStart).toInt()

            val padded = FloatArray(chunkSamples)
            if (readCount > 0) {
                raf.seek(validSrcStart * 4L)
                raf.readFully(rawChunkBytes, 0, readCount * 4)
                val bb = ByteBuffer.wrap(rawChunkBytes, 0, readCount * 4).order(ByteOrder.LITTLE_ENDIAN)
                val dstOff = (validSrcStart - windowStart).toInt()
                for (i in 0 until readCount) {
                    val v = bb.float
                    padded[dstOff + i] = if (v.isFinite()) v * normScale else 0f
                }
                // Fill left boundary with edge sample (matching clamp behavior)
                if (dstOff > 0) {
                    val firstVal = padded[dstOff]
                    for (i in 0 until dstOff) padded[i] = firstVal
                }
            }
            val hp = NativeBridge.highpass48Hz16k(padded)
            return hp to coreLen
        }

        var autoDelta = 0
        var autoPitchNote = ""
        val cachedF0: Array<FloatArray?>? = if (params.autoPitchShift) arrayOfNulls(numChunks) else null

        RandomAccessFile(in16kF32File, "r").use { raf ->
            // Optional lightweight Pass 1 (RMVPE only, ~2 KB/chunk) when experimental auto pitch shift is ON
            if (params.autoPitchShift) {
                val voiced = ArrayList<Float>()
                for (c in 0 until numChunks) {
                    onProgress("分析全局音高第 ${c + 1}/$numChunks 段...")
                    val (padded16k, _) = readPadded16kChunk(raf, c)
                    val t1 = System.currentTimeMillis()
                    val f0 = extractRmvpeF0(padded16k, params.rmvpeThreshold)
                    stageMs[1] += System.currentTimeMillis() - t1
                    cachedF0!![c] = f0
                    for (hz in f0) {
                        if (hz in 55.0f..1000.0f) voiced.add(hz)
                    }
                }
                if (voiced.size >= 10) {
                    voiced.sort()
                    val medianF0 = voiced[voiced.size / 2].toDouble()
                    val ideal = (12.0 * ln(AUTO_PITCH_TARGET_HZ / medianF0) / ln(2.0)).roundToInt()
                    autoDelta = when {
                        medianF0 < AUTO_PITCH_LOW_HZ -> ideal.coerceIn(4, 8)
                        medianF0 > AUTO_PITCH_HIGH_HZ -> ideal.coerceIn(-8, -4)
                        else -> 0
                    }
                    val sign = if (autoDelta > 0) "+$autoDelta" else "$autoDelta"
                    autoPitchNote = " | 自动音高(试验): ${sign}半音(源${medianF0.roundToInt()}Hz)"
                }
            }
            val effectiveUpKey = (params.f0UpKey + autoDelta).coerceIn(-12, 12)

            // Streaming chunk-by-chunk synthesis: only 1 chunk (~3 MB) alive at a time!
            var totalOutSamples = 0L
            var outSumSq = 0.0
            var outPeakAbs = 0f

            BufferedOutputStream(FileOutputStream(outF32File), 64 * 1024).use { bos ->
                for (c in 0 until numChunks) {
                    onProgress("流式 RVC 变声第 ${c + 1}/$numChunks 段...")
                    val (padded16k, coreLen16k) = readPadded16kChunk(raf, c)

                    val (vecFeats, f0Hz) = coroutineScope {
                        val vJob = async(Dispatchers.Default) {
                            val t0 = System.currentTimeMillis()
                            val v = runVec(padded16k)
                            stageMs[0] += System.currentTimeMillis() - t0
                            v
                        }
                        val fJob = async(Dispatchers.Default) {
                            val pre = cachedF0?.get(c)
                            if (pre != null) {
                                cachedF0[c] = null
                                pre
                            } else {
                                val t1 = System.currentTimeMillis()
                                val f = extractRmvpeF0(padded16k, params.rmvpeThreshold)
                                stageMs[1] += System.currentTimeMillis() - t1
                                f
                            }
                        }
                        vJob.await() to fJob.await()
                    }

                    val preLatents = runPre(vecFeats, f0Hz, effectiveUpKey, params.filterRadius, stageMs)
                    val expectedCoreTgt = (coreLen16k.toLong() * tgtSr / HUBERT_SR).toInt()
                    val coreFramesNeeded = min(ENC_FRAMES - 2 * PAD_FRAMES, (coreLen16k + HOP_16K - 1) / HOP_16K)
                    val coreWave = runDecSliding(preLatents, coreFramesNeeded, expectedCoreTgt, stageMs)

                    if (params.rmsMixRate < 0.999f && coreLen16k > 0) {
                        val srcCore = padded16k.copyOfRange(padSamples, padSamples + coreLen16k)
                        NativeBridge.mixRmsEnvelope(srcCore, HUBERT_SR, coreWave, tgtSr, params.rmsMixRate)
                    }

                    for (s in coreWave) {
                        if (s.isFinite()) {
                            outSumSq += s.toDouble() * s.toDouble()
                            val a = abs(s)
                            if (a > outPeakAbs) outPeakAbs = a
                        }
                    }
                    AudioIO.writeFloatArrayLE(bos, coreWave, 0, coreWave.size)
                    totalOutSamples += coreWave.size
                }
            }

            val rmsOut = if (totalOutSamples > 0) sqrt(outSumSq / totalOutSamples).toFloat() else 0f
            val elapsed = System.currentTimeMillis() - startMs
            val detailSummary = "${backendSummary()}$autoPitchNote\n" +
                "流式分块 ${numChunks}段 | Vec=${stageMs[0]}ms | RMVPE=${stageMs[1]}ms | Enc=${stageMs[2]}ms | Dec=${stageMs[3]}ms"
            Log.i(TAG, "Streaming RVC finished: outSamples=$totalOutSamples, rmsOut=$rmsOut, elapsed=${elapsed}ms, $detailSummary")
            StreamingRvcResult(
                outF32File = outF32File,
                totalSamples = totalOutSamples,
                sampleRate = tgtSr,
                rmsOut = rmsOut,
                peakAbs = outPeakAbs,
                elapsedMs = elapsed,
                backendSummary = detailSummary
            )
        }
    }

    private fun extractRmvpeF0(audio16k: FloatArray, threshold: Float): FloatArray {
        val env = OrtSessionFactory.env
        val rmvpe = rmvpeSession!!.session
        val melDims = IntArray(2)
        val mel = NativeBridge.computeRmvpeMel(audio16k, melDims)
        val origFrames = melDims[0]
        val paddedFrames = melDims[1]

        val rmvpeInName = rmvpe.inputNames.first()
        val salience = OnnxTensor.createTensor(
            env, FloatBuffer.wrap(mel), longArrayOf(1, 128, paddedFrames.toLong())
        ).use { tMel ->
            rmvpe.run(mapOf(rmvpeInName to tMel)).use { out ->
                val fb = (out[0] as OnnxTensor).floatBuffer
                fb.rewind()
                val arr = FloatArray(origFrames * 360)
                fb.get(arr, 0, min(arr.size, fb.remaining()))
                arr
            }
        }
        return NativeBridge.decodeRmvpeF0(salience, origFrames, threshold)
    }

    private fun runVec(audio16k: FloatArray): VecFeats {
        val env = OrtSessionFactory.env
        val vec = vecSession!!.session
        val vecInName = vec.inputNames.first()
        return OnnxTensor.createTensor(
            env, FloatBuffer.wrap(audio16k), longArrayOf(1, 1, audio16k.size.toLong())
        ).use { tAudio ->
            vec.run(mapOf(vecInName to tAudio)).use { out ->
                val t = out[0] as OnnxTensor
                val shape = t.info.shape
                val fb = t.floatBuffer
                fb.rewind()
                val arr = FloatArray(fb.remaining())
                fb.get(arr)
                if (shape.size == 3 && shape[1] == 768L && shape[2] != 768L) {
                    val tLen = shape[2].toInt()
                    val transposed = FloatArray(tLen * 768)
                    for (ch in 0 until 768) {
                        for (ti in 0 until tLen) {
                            transposed[ti * 768 + ch] = arr[ch * tLen + ti]
                        }
                    }
                    VecFeats(transposed, tLen, 768)
                } else {
                    VecFeats(arr, shape[1].toInt(), shape[2].toInt())
                }
            }
        }
    }

    private fun runPre(
        vecFeats: VecFeats,
        f0Hz: FloatArray,
        effectiveUpKey: Int,
        filterRadius: Int,
        stageMs: LongArray
    ): PreLatents {
        val env = OrtSessionFactory.env
        val pre = preSession!!.session
        val pLen = ENC_FRAMES
        val channels = vecFeats.channels
        val halfFrames = vecFeats.frames

        val feats = FloatArray(pLen * channels)
        for (i in 0 until pLen) {
            val srcFrame = min(i / 2, halfFrames - 1)
            System.arraycopy(vecFeats.data, srcFrame * channels, feats, i * channels, channels)
        }

        val coarsePitch = LongArray(pLen)
        val pitchF = FloatArray(pLen)
        NativeBridge.postprocessF0(f0Hz, pLen, effectiveUpKey, filterRadius, coarsePitch, pitchF)

        val t0 = System.currentTimeMillis()
        val rng = Random()
        val rnd = FloatArray(192 * pLen) { rng.nextGaussian().toFloat() }

        val latents = OnnxTensor.createTensor(env, FloatBuffer.wrap(feats), longArrayOf(1, pLen.toLong(), channels.toLong())).use { tPhone ->
            OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(pLen.toLong())), longArrayOf(1)).use { tLen ->
                OnnxTensor.createTensor(env, LongBuffer.wrap(coarsePitch), longArrayOf(1, pLen.toLong())).use { tPitch ->
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(pitchF), longArrayOf(1, pLen.toLong())).use { tPitchF ->
                        OnnxTensor.createTensor(env, FloatBuffer.wrap(rnd), longArrayOf(1, 192, pLen.toLong())).use { tRnd ->
                            pre.run(
                                mapOf(
                                    "phone" to tPhone,
                                    "phone_lengths" to tLen,
                                    "pitch" to tPitch,
                                    "pitchf" to tPitchF,
                                    "rnd" to tRnd
                                )
                            ).use { res ->
                                val zBuf = (res.get("z").get() as OnnxTensor).floatBuffer
                                zBuf.rewind()
                                val zArr = FloatArray(zBuf.remaining())
                                zBuf.get(zArr)

                                val hBuf = (res.get("har").get() as OnnxTensor).floatBuffer
                                hBuf.rewind()
                                val hArr = FloatArray(hBuf.remaining())
                                hBuf.get(hArr)

                                PreLatents(zArr, hArr)
                            }
                        }
                    }
                }
            }
        }
        synchronized(stageMs) { stageMs[2] += System.currentTimeMillis() - t0 }
        return latents
    }

    /**
     * Decodes core frames [PAD_FRAMES .. PAD_FRAMES + coreFramesNeeded) from the 500-frame latent
     * by sliding a static decFrames window (e.g. T=64 or T=128) with DEC_RF_PAD=8 context frames on each side.
     * Since PAD_FRAMES=50 >> DEC_RF_PAD=8, every window has 100% genuine latent & phase-continuous harmonic context!
     */
    private fun runDecSliding(
        latents: PreLatents,
        coreFramesNeeded: Int,
        expectedCoreSamples: Int,
        stageMs: LongArray
    ): FloatArray {
        val env = OrtSessionFactory.env
        val dec = decSession!!.session
        val winT = decFrames
        val outWave = FloatArray(expectedCoreSamples)
        if (coreFramesNeeded <= 0 || expectedCoreSamples <= 0) return outWave

        val t0 = System.currentTimeMillis()
        if (winT >= ENC_FRAMES) {
            // Single full-window call (T=500)
            val zShape = longArrayOf(1, 192, ENC_FRAMES.toLong())
            val hShape = longArrayOf(1, 1, (ENC_FRAMES * upp).toLong())
            OnnxTensor.createTensor(env, FloatBuffer.wrap(latents.z), zShape).use { tz ->
                OnnxTensor.createTensor(env, FloatBuffer.wrap(latents.har), hShape).use { th ->
                    dec.run(mapOf("z" to tz, "har" to th)).use { out ->
                        val fb = (out[0] as OnnxTensor).floatBuffer
                        fb.position(PAD_FRAMES * upp)
                        fb.get(outWave, 0, min(expectedCoreSamples, fb.remaining()))
                    }
                }
            }
        } else {
            val coreStep = winT - 2 * DEC_RF_PAD // e.g. 48 for T=64, 112 for T=128
            val zWin = FloatArray(192 * winT)
            val hWin = FloatArray(winT * upp)
            val winOut = FloatArray(winT * upp)
            val zShape = longArrayOf(1, 192, winT.toLong())
            val hShape = longArrayOf(1, 1, (winT * upp).toLong())

            var corePos = 0
            var outSamplesWritten = 0
            while (corePos < coreFramesNeeded && outSamplesWritten < expectedCoreSamples) {
                val validFrames = min(coreStep, coreFramesNeeded - corePos)
                // Window start in [0..ENC_FRAMES); clamp so [winStart .. winStart + winT) always fits inside 500
                val idealStart = PAD_FRAMES + corePos - DEC_RF_PAD
                val winStart = idealStart.coerceIn(0, ENC_FRAMES - winT)
                val trimLeftFrames = (PAD_FRAMES + corePos) - winStart

                // Slice z [192, ENC_FRAMES] -> zWin [192, winT]
                for (ch in 0 until 192) {
                    System.arraycopy(latents.z, ch * ENC_FRAMES + winStart, zWin, ch * winT, winT)
                }
                // Slice har [ENC_FRAMES * upp] -> hWin [winT * upp]
                System.arraycopy(latents.har, winStart * upp, hWin, 0, winT * upp)

                OnnxTensor.createTensor(env, FloatBuffer.wrap(zWin), zShape).use { tz ->
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(hWin), hShape).use { th ->
                        dec.run(mapOf("z" to tz, "har" to th)).use { out ->
                            val fb = (out[0] as OnnxTensor).floatBuffer
                            fb.rewind()
                            fb.get(winOut, 0, min(winOut.size, fb.remaining()))
                        }
                    }
                }

                val srcSampleOff = trimLeftFrames * upp
                val copySamples = min(validFrames * upp, expectedCoreSamples - outSamplesWritten)
                System.arraycopy(winOut, srcSampleOff, outWave, outSamplesWritten, copySamples)
                outSamplesWritten += copySamples
                corePos += validFrames
            }
        }
        synchronized(stageMs) { stageMs[3] += System.currentTimeMillis() - t0 }
        return outWave
    }

    private fun rms(arr: FloatArray): Float {
        if (arr.isEmpty()) return 0f
        var sum = 0.0
        for (v in arr) sum += v.toDouble() * v.toDouble()
        return sqrt(sum / arr.size).toFloat()
    }

    fun release() {
        vecSession?.session?.close(); vecSession = null
        rmvpeSession?.session?.close(); rmvpeSession = null
        preSession?.session?.close(); preSession = null
        decSession?.session?.close(); decSession = null
        loadedBackend = null
        loadedRmvpeBackend = null
        loadedVoiceId = ""
    }
}
