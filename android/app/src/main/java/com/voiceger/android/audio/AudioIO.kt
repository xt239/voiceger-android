package com.voiceger.android.audio

import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaRecorder
import android.net.Uri
import com.voiceger.android.nativebridge.NativeBridge
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.tanh

data class DecodedAudio(
    val samples: FloatArray,
    val sampleRate: Int
)

data class DecodedStereoAudio(
    val left: FloatArray,
    val right: FloatArray,
    val sampleRate: Int
)

data class DecodedPcmFile(
    val file: File,
    val sampleRate: Int,
    val channels: Int,
    val totalFrames: Long
)

object AudioIO {

    private data class RawDecodedPcm(
        val bytes: ByteArray,
        val sampleRate: Int,
        val channels: Int
    )

    /**
     * Streams any Android-supported audio/video file (WAV, MP3, M4A, FLAC, OGG, MP4, MKV, MOV, WEBM)
     * directly to a temporary raw 16-bit interleaved PCM file on disk using O(1) JVM heap (~64 KB),
     * preventing OOM even on 1-hour+ videos.
     */
    suspend fun decodeUriToPcmFile(
        context: Context,
        uri: Uri,
        destFile: File
    ): DecodedPcmFile = withContext(Dispatchers.IO) {
        destFile.parentFile?.mkdirs()
        val extractor = MediaExtractor()
        extractor.setDataSource(context, uri, null)

        var audioTrackIndex = -1
        var format: MediaFormat? = null
        for (i in 0 until extractor.trackCount) {
            val trackFormat = extractor.getTrackFormat(i)
            val mime = trackFormat.getString(MediaFormat.KEY_MIME) ?: continue
            if (mime.startsWith("audio/")) {
                audioTrackIndex = i
                format = trackFormat
                break
            }
        }
        require(audioTrackIndex >= 0 && format != null) { "未在文件中找到音频轨" }

        extractor.selectTrack(audioTrackIndex)
        val mime = format.getString(MediaFormat.KEY_MIME)!!
        var sampleRate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
        var channels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)

        val codec = MediaCodec.createDecoderByType(mime)
        codec.configure(format, null, null, 0)
        codec.start()

        val bufferInfo = MediaCodec.BufferInfo()
        var inputDone = false
        var outputDone = false
        var totalBytes = 0L
        var copyBuf = ByteArray(64 * 1024)

        try {
            BufferedOutputStream(FileOutputStream(destFile), 64 * 1024).use { bos ->
                while (!outputDone) {
                    if (!inputDone) {
                        val inIdx = codec.dequeueInputBuffer(10_000)
                        if (inIdx >= 0) {
                            val inBuf = codec.getInputBuffer(inIdx)!!
                            val sampleSize = extractor.readSampleData(inBuf, 0)
                            if (sampleSize < 0) {
                                codec.queueInputBuffer(
                                    inIdx, 0, 0, 0L,
                                    MediaCodec.BUFFER_FLAG_END_OF_STREAM
                                )
                                inputDone = true
                            } else {
                                codec.queueInputBuffer(
                                    inIdx, 0, sampleSize, extractor.sampleTime, 0
                                )
                                extractor.advance()
                            }
                        }
                    }

                    val outIdx = codec.dequeueOutputBuffer(bufferInfo, 10_000)
                    when {
                        outIdx >= 0 -> {
                            val outBuf = codec.getOutputBuffer(outIdx)!!
                            val sz = bufferInfo.size
                            if (sz > 0) {
                                if (copyBuf.size < sz) copyBuf = ByteArray(sz)
                                outBuf.position(bufferInfo.offset)
                                outBuf.get(copyBuf, 0, sz)
                                bos.write(copyBuf, 0, sz)
                                totalBytes += sz
                            }
                            codec.releaseOutputBuffer(outIdx, false)
                            if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                                outputDone = true
                            }
                        }
                        outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            val outFmt = codec.outputFormat
                            if (outFmt.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                                sampleRate = outFmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                            }
                            if (outFmt.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                                channels = outFmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                            }
                        }
                    }
                }
            }
        } finally {
            codec.stop()
            codec.release()
            extractor.release()
        }

        val ch = max(1, channels)
        val totalFrames = (totalBytes / 2L) / ch
        DecodedPcmFile(destFile, sampleRate, ch, totalFrames)
    }

    /**
     * Streams a raw 16-bit interleaved PCM file to a 16kHz mono float32 raw file (little-endian)
     * in 8-second blocks using O(1) RAM, returning total 16kHz sample count and global peak amplitude.
     */
    suspend fun pcmFileToMono16kF32(
        pcm: DecodedPcmFile,
        destF32: File
    ): Pair<Long, Float> = withContext(Dispatchers.IO) {
        val ch = pcm.channels
        val frameBytes = ch * 2
        val blockFrames = pcm.sampleRate * 8 // 8s block (~1.4 MB max)
        val rawBuf = ByteArray(blockFrames * frameBytes)
        var totalOutSamples = 0L
        var peakAbs = 0f

        BufferedInputStream(FileInputStream(pcm.file), 64 * 1024).use { bis ->
            BufferedOutputStream(FileOutputStream(destF32), 64 * 1024).use { bos ->
                while (true) {
                    val readBytes = readFully(bis, rawBuf, 0, rawBuf.size)
                    if (readBytes <= 0) break
                    val frames = readBytes / frameBytes
                    if (frames <= 0) break

                    val bb = ByteBuffer.wrap(rawBuf, 0, frames * frameBytes).order(ByteOrder.LITTLE_ENDIAN)
                    val mono = FloatArray(frames)
                    if (ch == 1) {
                        for (i in 0 until frames) mono[i] = bb.short / 32768.0f
                    } else {
                        val inv = 1.0f / (ch * 32768.0f)
                        for (i in 0 until frames) {
                            var s = 0f
                            for (c in 0 until ch) s += bb.short
                            mono[i] = s * inv
                        }
                    }

                    val mono16k = if (pcm.sampleRate == 16000) {
                        mono
                    } else {
                        NativeBridge.resampleAudio(mono, pcm.sampleRate, 16000)
                    }
                    for (v in mono16k) {
                        val a = abs(v)
                        if (a.isFinite() && a > peakAbs) peakAbs = a
                    }
                    writeFloatArrayLE(bos, mono16k, 0, mono16k.size)
                    totalOutSamples += mono16k.size
                }
            }
        }
        totalOutSamples to peakAbs
    }

    /**
     * Streams a raw mono float32 file to a standard 16-bit mono WAV file using O(1) RAM (64 KB buffer).
     */
    fun writeMonoF32FileToWav16(
        f32File: File,
        totalSamples: Long,
        sampleRate: Int,
        peakAbs: Float,
        outWav: File
    ) {
        outWav.parentFile?.mkdirs()
        val scale = if (peakAbs > 0.99f) 0.99f / peakAbs else 1.0f
        val dataSizeLong = totalSamples * 2L
        val dataSize = dataSizeLong.coerceAtMost(Int.MAX_VALUE.toLong() - 44L).toInt()
        val header = buildWavHeader(channels = 1, sampleRate = sampleRate, dataSize = dataSize)

        val chunkFloats = 32768
        val inBytes = ByteArray(chunkFloats * 4)
        val outBytes = ByteArray(chunkFloats * 2)

        BufferedInputStream(FileInputStream(f32File), 64 * 1024).use { bis ->
            BufferedOutputStream(FileOutputStream(outWav), 64 * 1024).use { bos ->
                bos.write(header)
                var remaining = dataSize / 2
                while (remaining > 0) {
                    val toReadFloats = min(chunkFloats, remaining)
                    val got = readFully(bis, inBytes, 0, toReadFloats * 4)
                    if (got < 4) break
                    val n = got / 4
                    val inBb = ByteBuffer.wrap(inBytes, 0, n * 4).order(ByteOrder.LITTLE_ENDIAN)
                    val outBb = ByteBuffer.wrap(outBytes, 0, n * 2).order(ByteOrder.LITTLE_ENDIAN)
                    for (i in 0 until n) {
                        val s = inBb.float
                        val safe = if (s.isFinite()) s else 0f
                        outBb.putShort((safe * scale * 32767.0f).toInt().coerceIn(-32768, 32767).toShort())
                    }
                    bos.write(outBytes, 0, n * 2)
                    remaining -= n
                }
            }
        }
    }

    /**
     * Streams converted mono vocal (float32 @ vocalSr) + stereo instrumental (int16 interleaved @ instSr)
     * in 4-second blocks into a 16-bit stereo WAV file using O(1) RAM (~4 MB peak), with smooth soft-limiting.
     */
    fun writeStereoRemixToWav16(
        vocalF32File: File,
        vocalSamples: Long,
        vocalSr: Int,
        vocalGain: Float,
        instS16File: File,
        instSr: Int,
        outWav: File
    ) {
        outWav.parentFile?.mkdirs()
        // Write placeholder header first, then patch exact written dataSize at the end
        val placeholderHeader = buildWavHeader(channels = 2, sampleRate = vocalSr, dataSize = 0)
        val instBlockFrames = instSr * 4 // 4 seconds of instrumental per block
        val instRawBuf = ByteArray(instBlockFrames * 4) // 2ch * 2bytes

        var totalWrittenFrames = 0L

        BufferedInputStream(FileInputStream(instS16File), 64 * 1024).use { instBis ->
            BufferedInputStream(FileInputStream(vocalF32File), 64 * 1024).use { vocBis ->
                BufferedOutputStream(FileOutputStream(outWav), 64 * 1024).use { bos ->
                    bos.write(placeholderHeader)
                    var vocRemaining = vocalSamples
                    var vocRawBuf = ByteArray(0)
                    var outPcmBuf = ByteArray(0)

                    while (vocRemaining > 0) {
                        val instRead = readFully(instBis, instRawBuf, 0, instRawBuf.size)
                        if (instRead < 4) break
                        val iFrames = instRead / 4
                        val ibb = ByteBuffer.wrap(instRawBuf, 0, iFrames * 4).order(ByteOrder.LITTLE_ENDIAN)
                        val iL = FloatArray(iFrames)
                        val iR = FloatArray(iFrames)
                        for (i in 0 until iFrames) {
                            iL[i] = ibb.short / 32768.0f
                            iR[i] = ibb.short / 32768.0f
                        }

                        val rL = if (instSr == vocalSr) iL else NativeBridge.resampleAudio(iL, instSr, vocalSr)
                        val rR = if (instSr == vocalSr) iR else NativeBridge.resampleAudio(iR, instSr, vocalSr)
                        val mixFrames = min(min(rL.size, rR.size).toLong(), vocRemaining).toInt()
                        if (mixFrames <= 0) break

                        val vocBytesNeed = mixFrames * 4
                        if (vocRawBuf.size < vocBytesNeed) vocRawBuf = ByteArray(vocBytesNeed)
                        val vocGot = readFully(vocBis, vocRawBuf, 0, vocBytesNeed)
                        val actualFrames = min(mixFrames, vocGot / 4)
                        if (actualFrames <= 0) break

                        val vbb = ByteBuffer.wrap(vocRawBuf, 0, actualFrames * 4).order(ByteOrder.LITTLE_ENDIAN)
                        val outBytesNeed = actualFrames * 4
                        if (outPcmBuf.size < outBytesNeed) outPcmBuf = ByteArray(outBytesNeed)
                        val obb = ByteBuffer.wrap(outPcmBuf, 0, outBytesNeed).order(ByteOrder.LITTLE_ENDIAN)

                        for (i in 0 until actualFrames) {
                            val v = vbb.float
                            val safeV = if (v.isFinite()) v * vocalGain else 0f
                            val l = softLimit(rL[i] + safeV)
                            val r = softLimit(rR[i] + safeV)
                            obb.putShort((l * 32767.0f).toInt().coerceIn(-32768, 32767).toShort())
                            obb.putShort((r * 32767.0f).toInt().coerceIn(-32768, 32767).toShort())
                        }
                        bos.write(outPcmBuf, 0, outBytesNeed)
                        totalWrittenFrames += actualFrames
                        vocRemaining -= actualFrames
                    }
                }
            }
        }

        val dataSize = (totalWrittenFrames * 4L).coerceAtMost(Int.MAX_VALUE.toLong() - 44L).toInt()
        RandomAccessFile(outWav, "rw").use { raf ->
            raf.seek(0L)
            raf.write(buildWavHeader(channels = 2, sampleRate = vocalSr, dataSize = dataSize))
        }
    }

    private fun softLimit(x: Float): Float {
        if (!x.isFinite()) return 0f
        return if (abs(x) <= 0.92f) x else (0.92 + 0.07 * tanh(((abs(x) - 0.92) / 0.07))).toFloat() * if (x >= 0f) 1f else -1f
    }

    fun writeFloatArrayLE(bos: BufferedOutputStream, data: FloatArray, offset: Int, count: Int) {
        if (count <= 0) return
        val bb = ByteBuffer.allocate(count * 4).order(ByteOrder.LITTLE_ENDIAN)
        bb.asFloatBuffer().put(data, offset, count)
        bos.write(bb.array())
    }

    fun readFully(ins: BufferedInputStream, dst: ByteArray, offset: Int, len: Int): Int {
        var total = 0
        while (total < len) {
            val r = ins.read(dst, offset + total, len - total)
            if (r <= 0) break
            total += r
        }
        return total
    }

    private fun buildWavHeader(channels: Int, sampleRate: Int, dataSize: Int): ByteArray {
        val blockAlign = channels * 2
        return ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("RIFF".toByteArray(Charsets.US_ASCII))
            putInt(36 + dataSize)
            put("WAVE".toByteArray(Charsets.US_ASCII))
            put("fmt ".toByteArray(Charsets.US_ASCII))
            putInt(16)
            putShort(1) // PCM
            putShort(channels.toShort())
            putInt(sampleRate)
            putInt(sampleRate * blockAlign)
            putShort(blockAlign.toShort())
            putShort(16)
            put("data".toByteArray(Charsets.US_ASCII))
            putInt(dataSize)
        }.array()
    }

    private suspend fun decodeUriToRawPcm(context: Context, uri: Uri): RawDecodedPcm =
        withContext(Dispatchers.IO) {
            val tmp = File(context.cacheDir, "_short_dec_${System.currentTimeMillis()}.pcm")
            try {
                val pcm = decodeUriToPcmFile(context, uri, tmp)
                RawDecodedPcm(tmp.readBytes(), pcm.sampleRate, pcm.channels)
            } finally {
                tmp.delete()
            }
        }

    /**
     * Decodes a short audio/video file into mono float32 PCM (used for short benchmark clips).
     */
    suspend fun decodeUriToMonoFloat(context: Context, uri: Uri): DecodedAudio =
        withContext(Dispatchers.IO) {
            val raw = decodeUriToRawPcm(context, uri)
            val totalShorts = raw.bytes.size / 2
            val bb = ByteBuffer.wrap(raw.bytes).order(ByteOrder.LITTLE_ENDIAN)
            val frames = totalShorts / raw.channels
            val mono = FloatArray(frames)
            if (raw.channels <= 1) {
                for (i in 0 until frames) {
                    mono[i] = bb.short / 32768.0f
                }
            } else {
                val invCh = 1.0f / (raw.channels * 32768.0f)
                for (i in 0 until frames) {
                    var sum = 0.0f
                    for (c in 0 until raw.channels) {
                        sum += bb.short
                    }
                    mono[i] = sum * invCh
                }
            }
            DecodedAudio(mono, raw.sampleRate)
        }

    /**
     * Decodes a short audio/video file into stereo float32 PCM (used for short benchmark clips).
     */
    suspend fun decodeUriToStereoFloat(context: Context, uri: Uri): DecodedStereoAudio =
        withContext(Dispatchers.IO) {
            val raw = decodeUriToRawPcm(context, uri)
            val totalShorts = raw.bytes.size / 2
            val bb = ByteBuffer.wrap(raw.bytes).order(ByteOrder.LITTLE_ENDIAN)
            val frames = totalShorts / raw.channels
            val left = FloatArray(frames)
            val right = FloatArray(frames)
            when (raw.channels) {
                1 -> {
                    for (i in 0 until frames) {
                        val s = bb.short / 32768.0f
                        left[i] = s
                        right[i] = s
                    }
                }
                2 -> {
                    for (i in 0 until frames) {
                        left[i] = bb.short / 32768.0f
                        right[i] = bb.short / 32768.0f
                    }
                }
                else -> {
                    for (i in 0 until frames) {
                        left[i] = bb.short / 32768.0f
                        right[i] = bb.short / 32768.0f
                        for (c in 2 until raw.channels) bb.short
                    }
                }
            }
            DecodedStereoAudio(left, right, raw.sampleRate)
        }

    /**
     * Writes float32 PCM [-1, 1] as standard 16-bit mono WAV file (streamed in 64 KB blocks).
     */
    fun writeWav16(file: File, samples: FloatArray, sampleRate: Int) {
        file.parentFile?.mkdirs()
        var peak = 0.0f
        for (s in samples) {
            if (!s.isFinite()) continue
            val a = abs(s)
            if (a > peak) peak = a
        }
        val scale = if (peak > 0.99f) 0.99f / peak else 1.0f
        val dataSize = samples.size * 2
        val header = buildWavHeader(channels = 1, sampleRate = sampleRate, dataSize = dataSize)

        val block = 32768
        val outBuf = ByteArray(block * 2)
        BufferedOutputStream(FileOutputStream(file), 64 * 1024).use { bos ->
            bos.write(header)
            var idx = 0
            while (idx < samples.size) {
                val n = min(block, samples.size - idx)
                val bb = ByteBuffer.wrap(outBuf, 0, n * 2).order(ByteOrder.LITTLE_ENDIAN)
                for (i in 0 until n) {
                    val s = samples[idx + i]
                    val safe = if (s.isFinite()) s else 0.0f
                    bb.putShort((safe * scale * 32767.0f).toInt().coerceIn(-32768, 32767).toShort())
                }
                bos.write(outBuf, 0, n * 2)
                idx += n
            }
        }
    }
}

class SimpleMicRecorder {
    @Volatile
    private var recording = false
    private var thread: Thread? = null
    private val pcmStream = ByteArrayOutputStream()

    fun start(sampleRate: Int = 16000): Boolean {
        if (recording) return false
        pcmStream.reset()
        val minBuf = AudioRecord.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        val rec = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            max(minBuf * 2, 4096)
        )
        if (rec.state != AudioRecord.STATE_INITIALIZED) {
            rec.release()
            return false
        }
        recording = true
        rec.startRecording()
        thread = Thread {
            val buf = ByteArray(4096)
            try {
                while (recording) {
                    val read = rec.read(buf, 0, buf.size)
                    if (read > 0) {
                        synchronized(pcmStream) {
                            pcmStream.write(buf, 0, read)
                        }
                    }
                }
            } finally {
                runCatching { rec.stop() }
                rec.release()
            }
        }.apply { start() }
        return true
    }

    fun stopAndSaveWav(destFile: File, sampleRate: Int = 16000): File? {
        if (!recording) return null
        recording = false
        thread?.join(2000)
        thread = null
        val raw = synchronized(pcmStream) { pcmStream.toByteArray() }
        if (raw.size < 320) return null
        val n = raw.size / 2
        val bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
        val floats = FloatArray(n) { bb.short / 32768.0f }
        AudioIO.writeWav16(destFile, floats, sampleRate)
        return destFile
    }
}
