package com.voiceger.android.inference

import ai.onnxruntime.OnnxTensor
import android.content.Context
import android.util.Log
import com.voiceger.android.audio.AudioIO
import com.voiceger.android.audio.DecodedPcmFile
import com.voiceger.android.nativebridge.NativeBridge
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class VocalSeparationResult(
    val vocalsLeft: FloatArray,
    val vocalsRight: FloatArray,
    val instLeft: FloatArray,
    val instRight: FloatArray,
    val sampleRate: Int,
    val loadMs: Long,
    val inferMs: Long,
    val elapsedMs: Long,
    val backendNote: String
)

data class StreamingVocalSepResult(
    val vocal16kF32File: File,
    val vocal16kSamples: Long,
    val vocalPeakAbs: Float,
    val vocalRms: Float,
    val inst44kS16File: File?,
    val inst44kFrames: Long,
    val loadMs: Long,
    val inferMs: Long,
    val elapsedMs: Long,
    val backendNote: String
)

/**
 * UVR5 MDX-Net (Kim_Vocal_2) vocal separator running on ONNX Runtime.
 * Operates at 44.1 kHz stereo (n_fft=7680, hop=1024, dim_f=3072, dim_t=256, compensate=1.009).
 * Supports O(1)-memory streaming file processing (~28 MB heap even for 1-hour+ videos).
 */
class VocalSeparatorEngine(
    private val context: Context,
    private val modelsRoot: File,
    private val qnnSkelDir: File
) {
    companion object {
        private const val TAG = "VoicegerMDX"
        const val MDX_SR = 44100
        private const val DIM_F = 3072
        private const val DIM_T = 256
        private const val HOP = 1024
        private const val CHUNK_SIZE = HOP * (DIM_T - 1) // 261,120 samples (~5.92s)
        private const val SPEC_SIZE = 4 * DIM_F * DIM_T  // 3,145,728 floats
        private const val OVERLAP = 32768                // ~0.74s smooth crossfade
        private const val STEP = CHUNK_SIZE - OVERLAP    // 228,352 samples (~5.18s)
        private const val EDGE_PAD = 3840                // n_fft / 2
        private const val COMPENSATE = 1.009f
    }

    /**
     * O(1)-memory streaming vocal separation directly from a decoded PCM file on disk.
     * Writes 16kHz mono float32 vocals to `vocal16kF32File` and (optionally) 44.1kHz stereo int16 instrumental
     * to `inst44kS16File`. Constant ~28 MB JVM heap regardless of audio/video length!
     */
    suspend fun separatePcmFileStreaming(
        pcm: DecodedPcmFile,
        workDir: File,
        keepInstrumental: Boolean,
        backend: ComputeBackend,
        onProgress: (String) -> Unit = {}
    ): StreamingVocalSepResult = withContext(Dispatchers.Default) {
        val startMs = System.currentTimeMillis()
        val modelFile = File(modelsRoot, "rvc/mdx_vocal.onnx")
        require(modelFile.exists() && modelFile.length() > 0) {
            "未找到人声分离模型 (rvc/mdx_vocal.onnx)"
        }

        // Step 1: Ensure we have a 44.1kHz stereo 16-bit interleaved PCM file on disk (streamed in 6s blocks)
        val temp44kFile = File(workDir, "mdx_in_44k_stereo.s16")
        val (in44kFile, origLen, createdTemp44k) = if (pcm.sampleRate == MDX_SR && pcm.channels == 2) {
            Triple(pcm.file, pcm.totalFrames, false)
        } else {
            onProgress("流式重采样至 44.1kHz 立体声...")
            val frames44k = streamConvertTo44kStereoS16(pcm, temp44kFile)
            Triple(temp44kFile, frames44k, true)
        }
        require(origLen > 0L) { "输入音频为空" }

        onProgress("加载人声分离模型 Kim_Vocal_2 (${backend.shortLabel})...")
        val tLoad0 = System.currentTimeMillis()
        val loaded = OrtSessionFactory.createSession(
            context = context,
            modelFile = modelFile,
            preferredBackend = backend,
            enableFp16OnHtp = true,
            cpuThreads = 6,
            isStaticGraph = true,
            useXnnpack = true,
            qnnSkelDir = qnnSkelDir
        )
        val loadMs = System.currentTimeMillis() - tLoad0
        val tInfer0 = System.currentTimeMillis()

        val vocal16kFile = File(workDir, "mdx_vocals_16k.f32")
        val inst44kFile = if (keepInstrumental) File(workDir, "mdx_inst_44k_stereo.s16") else null

        try {
            val session = loaded.session
            val env = OrtSessionFactory.env
            val inName = session.inputNames.first()

            val paddedLen = origLen + 2L * EDGE_PAD
            val starts = ArrayList<Long>()
            var pos = 0L
            while (true) {
                starts.add(pos)
                if (pos + CHUNK_SIZE >= paddedLen) break
                pos += STEP
            }
            val numChunks = starts.size

            // Constant-size working buffers (~28 MB total regardless of track duration!)
            val chunkL = FloatArray(CHUNK_SIZE)
            val chunkR = FloatArray(CHUNK_SIZE)
            val estL = FloatArray(CHUNK_SIZE)
            val estR = FloatArray(CHUNK_SIZE)
            val prevTailL = FloatArray(OVERLAP)
            val prevTailR = FloatArray(OVERLAP)
            val specIn = FloatArray(SPEC_SIZE)
            val specOut = FloatArray(SPEC_SIZE)
            val readRawBuf = ByteArray(CHUNK_SIZE * 4) // 2ch * 2bytes

            val fadeIn = FloatArray(OVERLAP) { i ->
                (0.5 * (1.0 - cos(PI * i / OVERLAP.toDouble()))).toFloat()
            }
            val fadeOut = FloatArray(OVERLAP) { i ->
                (0.5 * (1.0 + cos(PI * i / OVERLAP.toDouble()))).toFloat()
            }
            val specShape = longArrayOf(1L, 4L, DIM_F.toLong(), DIM_T.toLong())

            var vocal16kSamples = 0L
            var vocalPeakAbs = 0f
            var vocalSumSq = 0.0
            var vocalCount44k = 0L
            var inst44kFrames = 0L

            RandomAccessFile(in44kFile, "r").use { raf ->
                BufferedOutputStream(FileOutputStream(vocal16kFile), 64 * 1024).use { vocBos ->
                    val instBos = inst44kFile?.let { BufferedOutputStream(FileOutputStream(it), 64 * 1024) }
                    try {
                        for (c in 0 until numChunks) {
                            onProgress("流式人声分离第 ${c + 1}/$numChunks 段 (${loaded.note})...")
                            val start = starts[c]
                            chunkL.fill(0f)
                            chunkR.fill(0f)

                            // Fill valid intersection of [start .. start+CHUNK_SIZE) with real audio [EDGE_PAD .. EDGE_PAD+origLen)
                            val realStartInChunk = max(0L, EDGE_PAD - start).toInt()
                            val realEndInChunk = min(CHUNK_SIZE.toLong(), EDGE_PAD + origLen - start).toInt()
                            if (realEndInChunk > realStartInChunk) {
                                val srcFrameStart = (start + realStartInChunk) - EDGE_PAD
                                val nFrames = realEndInChunk - realStartInChunk
                                val byteCount = nFrames * 4
                                raf.seek(srcFrameStart * 4L)
                                raf.readFully(readRawBuf, 0, byteCount)
                                val bb = ByteBuffer.wrap(readRawBuf, 0, byteCount).order(ByteOrder.LITTLE_ENDIAN)
                                for (k in 0 until nFrames) {
                                    chunkL[realStartInChunk + k] = bb.short / 32768.0f
                                    chunkR[realStartInChunk + k] = bb.short / 32768.0f
                                }
                            }

                            NativeBridge.mdxStft7680(chunkL, chunkR, specIn)

                            OnnxTensor.createTensor(env, FloatBuffer.wrap(specIn), specShape).use { tIn ->
                                session.run(mapOf(inName to tIn)).use { res ->
                                    val fb = (res[0] as OnnxTensor).floatBuffer
                                    fb.rewind()
                                    fb.get(specOut, 0, min(SPEC_SIZE, fb.remaining()))
                                }
                            }

                            NativeBridge.mdxIstft7680(specOut, COMPENSATE, estL, estR)

                            // Overlap-add blend with previous chunk tail (exact unity gain: fadeIn + fadeOut = 1)
                            if (c > 0) {
                                for (i in 0 until OVERLAP) {
                                    estL[i] = estL[i] * fadeIn[i] + prevTailL[i] * fadeOut[i]
                                    estR[i] = estR[i] * fadeIn[i] + prevTailR[i] * fadeOut[i]
                                }
                            }

                            val isLast = (c == numChunks - 1)
                            val emitCount = if (isLast) {
                                min(CHUNK_SIZE.toLong(), paddedLen - start).toInt()
                            } else {
                                System.arraycopy(estL, STEP, prevTailL, 0, OVERLAP)
                                System.arraycopy(estR, STEP, prevTailR, 0, OVERLAP)
                                STEP
                            }

                            // Trim emitted range to real audio region [EDGE_PAD .. EDGE_PAD+origLen)
                            val vStart = max(0L, EDGE_PAD - start).toInt()
                            val vEnd = min(emitCount.toLong(), EDGE_PAD + origLen - start).toInt()
                            if (vEnd > vStart) {
                                val n = vEnd - vStart
                                val vMono44k = FloatArray(n)
                                for (k in 0 until n) {
                                    val vm = 0.5f * (estL[vStart + k] + estR[vStart + k])
                                    vMono44k[k] = vm
                                    if (vm.isFinite()) vocalSumSq += vm.toDouble() * vm.toDouble()
                                }
                                vocalCount44k += n

                                val v16k = NativeBridge.resampleAudio(vMono44k, MDX_SR, 16000)
                                for (v in v16k) {
                                    val a = abs(v)
                                    if (a.isFinite() && a > vocalPeakAbs) vocalPeakAbs = a
                                }
                                AudioIO.writeFloatArrayLE(vocBos, v16k, 0, v16k.size)
                                vocal16kSamples += v16k.size

                                if (instBos != null) {
                                    val outBytes = n * 4
                                    val ibb = ByteBuffer.wrap(readRawBuf, 0, outBytes).order(ByteOrder.LITTLE_ENDIAN)
                                    for (k in 0 until n) {
                                        val il = (chunkL[vStart + k] - estL[vStart + k]).coerceIn(-1f, 1f)
                                        val ir = (chunkR[vStart + k] - estR[vStart + k]).coerceIn(-1f, 1f)
                                        ibb.putShort((il * 32767.0f).toInt().coerceIn(-32768, 32767).toShort())
                                        ibb.putShort((ir * 32767.0f).toInt().coerceIn(-32768, 32767).toShort())
                                    }
                                    instBos.write(readRawBuf, 0, outBytes)
                                    inst44kFrames += n
                                }
                            }
                        }
                    } finally {
                        instBos?.close()
                    }
                }
            }

            val vocalRms = if (vocalCount44k > 0) sqrt(vocalSumSq / vocalCount44k).toFloat() else 0f
            val inferMs = (System.currentTimeMillis() - tInfer0).coerceAtLeast(1L)
            val elapsed = System.currentTimeMillis() - startMs
            Log.i(TAG, "Streaming MDX done: frames44k=$origLen (${origLen / 44100.0}s), chunks=$numChunks, load=${loadMs}ms, infer=${inferMs}ms, backend=${loaded.note}")
            StreamingVocalSepResult(
                vocal16kF32File = vocal16kFile,
                vocal16kSamples = vocal16kSamples,
                vocalPeakAbs = vocalPeakAbs,
                vocalRms = vocalRms,
                inst44kS16File = inst44kFile,
                inst44kFrames = inst44kFrames,
                loadMs = loadMs,
                inferMs = inferMs,
                elapsedMs = elapsed,
                backendNote = loaded.note
            )
        } finally {
            runCatching { loaded.session.close() }
            if (createdTemp44k) temp44kFile.delete()
        }
    }

    private fun streamConvertTo44kStereoS16(pcm: DecodedPcmFile, destFile: File): Long {
        val ch = pcm.channels
        val frameBytes = ch * 2
        val blockFrames = pcm.sampleRate * 6
        val inBuf = ByteArray(blockFrames * frameBytes)
        var totalOutFrames = 0L

        BufferedInputStream(FileInputStream(pcm.file), 64 * 1024).use { bis ->
            BufferedOutputStream(FileOutputStream(destFile), 64 * 1024).use { bos ->
                var outBuf = ByteArray(0)
                while (true) {
                    val got = AudioIO.readFully(bis, inBuf, 0, inBuf.size)
                    if (got < frameBytes) break
                    val frames = got / frameBytes
                    val bb = ByteBuffer.wrap(inBuf, 0, frames * frameBytes).order(ByteOrder.LITTLE_ENDIAN)
                    val l = FloatArray(frames)
                    val r = FloatArray(frames)
                    when (ch) {
                        1 -> for (i in 0 until frames) {
                            val s = bb.short / 32768.0f; l[i] = s; r[i] = s
                        }
                        2 -> for (i in 0 until frames) {
                            l[i] = bb.short / 32768.0f; r[i] = bb.short / 32768.0f
                        }
                        else -> for (i in 0 until frames) {
                            l[i] = bb.short / 32768.0f; r[i] = bb.short / 32768.0f
                            for (c in 2 until ch) bb.short
                        }
                    }
                    val l44 = if (pcm.sampleRate == MDX_SR) l else NativeBridge.resampleAudio(l, pcm.sampleRate, MDX_SR)
                    val r44 = if (pcm.sampleRate == MDX_SR) r else NativeBridge.resampleAudio(r, pcm.sampleRate, MDX_SR)
                    val n = min(l44.size, r44.size)
                    val bytesNeed = n * 4
                    if (outBuf.size < bytesNeed) outBuf = ByteArray(bytesNeed)
                    val obb = ByteBuffer.wrap(outBuf, 0, bytesNeed).order(ByteOrder.LITTLE_ENDIAN)
                    for (i in 0 until n) {
                        obb.putShort((l44[i].coerceIn(-1f, 1f) * 32767.0f).toInt().coerceIn(-32768, 32767).toShort())
                        obb.putShort((r44[i].coerceIn(-1f, 1f) * 32767.0f).toInt().coerceIn(-32768, 32767).toShort())
                    }
                    bos.write(outBuf, 0, bytesNeed)
                    totalOutFrames += n
                }
            }
        }
        return totalOutFrames
    }

    /**
     * In-memory separation for short clips (used by the fixed 5.92s AI Benchmark).
     */
    suspend fun separate(
        inputLeft: FloatArray,
        inputRight: FloatArray,
        inputSampleRate: Int,
        backend: ComputeBackend,
        onProgress: (String) -> Unit = {}
    ): VocalSeparationResult = withContext(Dispatchers.Default) {
        val startMs = System.currentTimeMillis()
        val modelFile = File(modelsRoot, "rvc/mdx_vocal.onnx")
        require(modelFile.exists() && modelFile.length() > 0) {
            "未找到人声分离模型 (rvc/mdx_vocal.onnx)"
        }

        onProgress("准备 44.1kHz 立体声音轨...")
        val left44 = if (inputSampleRate == MDX_SR) inputLeft else NativeBridge.resampleAudio(inputLeft, inputSampleRate, MDX_SR)
        val right44 = if (inputSampleRate == MDX_SR) inputRight else NativeBridge.resampleAudio(inputRight, inputSampleRate, MDX_SR)
        val origLen = min(left44.size, right44.size)
        require(origLen > 0) { "输入音频为空" }

        onProgress("加载人声分离模型 Kim_Vocal_2 (${backend.shortLabel})...")
        val tLoad0 = System.currentTimeMillis()
        val loaded = OrtSessionFactory.createSession(
            context = context,
            modelFile = modelFile,
            preferredBackend = backend,
            enableFp16OnHtp = true,
            cpuThreads = 6,
            isStaticGraph = true,
            useXnnpack = true,
            qnnSkelDir = qnnSkelDir
        )
        val loadMs = System.currentTimeMillis() - tLoad0
        val tInfer0 = System.currentTimeMillis()

        try {
            val session = loaded.session
            val env = OrtSessionFactory.env
            val inName = session.inputNames.first()

            val paddedLen = origLen + 2 * EDGE_PAD
            val paddedL = FloatArray(paddedLen)
            val paddedR = FloatArray(paddedLen)
            System.arraycopy(left44, 0, paddedL, EDGE_PAD, origLen)
            System.arraycopy(right44, 0, paddedR, EDGE_PAD, origLen)

            val outAccL = FloatArray(paddedLen)
            val outAccR = FloatArray(paddedLen)
            val weightSum = FloatArray(paddedLen)

            val starts = ArrayList<Int>()
            var pos = 0
            while (true) {
                starts.add(pos)
                if (pos + CHUNK_SIZE >= paddedLen) break
                pos += STEP
            }

            val chunkL = FloatArray(CHUNK_SIZE)
            val chunkR = FloatArray(CHUNK_SIZE)
            val specIn = FloatArray(SPEC_SIZE)
            val specOut = FloatArray(SPEC_SIZE)
            val estL = FloatArray(CHUNK_SIZE)
            val estR = FloatArray(CHUNK_SIZE)

            val fadeIn = FloatArray(OVERLAP) { i -> (0.5 * (1.0 - cos(PI * i / OVERLAP.toDouble()))).toFloat() }
            val fadeOut = FloatArray(OVERLAP) { i -> (0.5 * (1.0 + cos(PI * i / OVERLAP.toDouble()))).toFloat() }
            val specShape = longArrayOf(1L, 4L, DIM_F.toLong(), DIM_T.toLong())
            val numChunks = starts.size

            for (c in 0 until numChunks) {
                onProgress("人声分离第 ${c + 1}/$numChunks 段 (${loaded.note})...")
                val start = starts[c]
                val copyLen = min(CHUNK_SIZE, paddedLen - start)
                System.arraycopy(paddedL, start, chunkL, 0, copyLen)
                System.arraycopy(paddedR, start, chunkR, 0, copyLen)
                if (copyLen < CHUNK_SIZE) {
                    chunkL.fill(0f, copyLen, CHUNK_SIZE)
                    chunkR.fill(0f, copyLen, CHUNK_SIZE)
                }

                NativeBridge.mdxStft7680(chunkL, chunkR, specIn)
                OnnxTensor.createTensor(env, FloatBuffer.wrap(specIn), specShape).use { tIn ->
                    session.run(mapOf(inName to tIn)).use { res ->
                        val fb = (res[0] as OnnxTensor).floatBuffer
                        fb.rewind()
                        fb.get(specOut, 0, min(SPEC_SIZE, fb.remaining()))
                    }
                }
                NativeBridge.mdxIstft7680(specOut, COMPENSATE, estL, estR)

                val hasPrev = c > 0
                val hasNext = c < numChunks - 1
                for (i in 0 until copyLen) {
                    var w = 1.0f
                    if (hasPrev && i < OVERLAP) w = fadeIn[i]
                    else if (hasNext && i >= CHUNK_SIZE - OVERLAP) w = fadeOut[i - (CHUNK_SIZE - OVERLAP)]
                    val dst = start + i
                    outAccL[dst] += estL[i] * w
                    outAccR[dst] += estR[i] * w
                    weightSum[dst] += w
                }
            }

            val vocalsL = FloatArray(origLen)
            val vocalsR = FloatArray(origLen)
            val instL = FloatArray(origLen)
            val instR = FloatArray(origLen)
            for (i in 0 until origLen) {
                val p = EDGE_PAD + i
                val w = weightSum[p]
                val vl = if (w > 1e-6f) outAccL[p] / w else 0f
                val vr = if (w > 1e-6f) outAccR[p] / w else 0f
                vocalsL[i] = vl
                vocalsR[i] = vr
                instL[i] = left44[i] - vl
                instR[i] = right44[i] - vr
            }

            val inferMs = (System.currentTimeMillis() - tInfer0).coerceAtLeast(1L)
            val elapsed = System.currentTimeMillis() - startMs
            VocalSeparationResult(
                vocalsLeft = vocalsL,
                vocalsRight = vocalsR,
                instLeft = instL,
                instRight = instR,
                sampleRate = MDX_SR,
                loadMs = loadMs,
                inferMs = inferMs,
                elapsedMs = elapsed,
                backendNote = loaded.note
            )
        } finally {
            runCatching { loaded.session.close() }
        }
    }
}
