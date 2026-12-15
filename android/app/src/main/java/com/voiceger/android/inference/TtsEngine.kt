package com.voiceger.android.inference

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Half
import android.util.Log
import com.voiceger.android.frontend.FrontendSegment
import com.voiceger.android.frontend.TargetLanguage
import com.voiceger.android.frontend.TextFrontend
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.Locale
import java.util.Random
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

data class EmotionPreset(
    val id: String,
    val nameEn: String,
    val nameJa: String,
    val refText: String,
    val refSeq: LongArray,
    val previewWavFile: File,
    val sslFile: File,
    val sslShape: LongArray,
    val referSpecFile: File,
    val referSpecShape: LongArray
)

data class TtsParams(
    val emotionId: String = "neutral",
    val customRef: CustomTtsRef? = null,
    val language: TargetLanguage = TargetLanguage.AUTO,
    val temperature: Float = 1.0f,
    val topK: Int = 15,
    val topP: Float = 1.0f,
    val repetitionPenalty: Float = 1.35f,
    val maxTokensPerSentence: Int = 340
)

data class TtsResult(
    val samples: FloatArray,
    val sampleRate: Int,
    val totalTokens: Int,
    val elapsedMs: Long,
    val backendSummary: String
)

data class TtsBenchmarkResult(
    val loadMs: Long,
    val t2sTokens: Int,
    val t2sDecMs: Long,
    val t2sTokPerSec: Double,
    val vitsAudioSec: Double,
    val vitsPreMs: Long,
    val vitsDecMs: Long,
    val vitsRealtimeX: Double,
    val totalInferMs: Long,
    val backendSummary: String
)

class TtsEngine(
    private val context: Context,
    private val modelsRoot: File,
    private val qnnSkelDir: File
) {
    companion object {
        private const val TAG = "VoicegerTTS"
        private const val BERT_DIM = 1024
        private const val NUM_LAYERS = 24
        private const val EMBED_DIM = 512
        private const val DEFAULT_MAX_CACHE = 512
        private const val MASK_NEG = -10000.0f
        private const val VITS_WIN_T = 48
        private const val VITS_RF_PAD = 10 // 118.17 dB SNR (2.3e-6 max diff vs monolithic VITS)
        private const val VITS_CORE_T = VITS_WIN_T - 2 * VITS_RF_PAD // 28 frames (0.56s per NPU call)
        private const val VITS_UPP = 640   // 32kHz / 50Hz
    }

    private val frontend = TextFrontend(modelsRoot)
    private var encSession: LoadedOrtSession? = null
    private var fsDecSession: LoadedOrtSession? = null
    private var sDecSession: LoadedOrtSession? = null
    private var vitsPreSession: LoadedOrtSession? = null
    private var vitsDecSession: LoadedOrtSession? = null
    private var bertSession: LoadedOrtSession? = null

    private var audioEmbTable: FloatArray = FloatArray(0)
    private var posPeTable: FloatArray = FloatArray(0)
    private var maxCache = DEFAULT_MAX_CACHE
    private var useFp16StaticKv = false

    private var samplingRate = 32000
    private var eosToken = 1024
    private var loadedBackend: ComputeBackend? = null
    private var loadedVoiceId: String? = null
    private var loadedVoiceName: String = "俊达萌"

    val presets = ArrayList<EmotionPreset>()

    val isLoaded: Boolean
        get() = encSession != null && fsDecSession != null && sDecSession != null &&
            vitsPreSession != null && vitsDecSession != null

    fun loadPresetsOnly(): List<EmotionPreset> {
        if (presets.isNotEmpty()) return presets
        val presetsDir = File(modelsRoot, "tts/presets")
        val jsonFile = File(presetsDir, "presets.json")
        if (!jsonFile.exists()) return emptyList()

        val arr = JSONArray(jsonFile.readText())
        for (i in 0 until arr.length()) {
            val obj = arr.getJSONObject(i)
            val seqArr = obj.getJSONArray("ref_seq")
            val refSeq = LongArray(seqArr.length()) { seqArr.getLong(it) }
            val sslObj = obj.getJSONObject("ssl")
            val sslShapeArr = sslObj.getJSONArray("shape")
            val specObj = obj.getJSONObject("refer_spec")
            val specShapeArr = specObj.getJSONArray("shape")
            presets.add(
                EmotionPreset(
                    id = obj.getString("id"),
                    nameEn = obj.getString("name_en"),
                    nameJa = obj.getString("name_ja"),
                    refText = obj.getString("ref_text"),
                    refSeq = refSeq,
                    previewWavFile = File(presetsDir, obj.getString("preview_wav")),
                    sslFile = File(presetsDir, sslObj.getString("file")),
                    sslShape = LongArray(sslShapeArr.length()) { sslShapeArr.getLong(it) },
                    referSpecFile = File(presetsDir, specObj.getString("file")),
                    referSpecShape = LongArray(specShapeArr.length()) { specShapeArr.getLong(it) }
                )
            )
        }
        return presets
    }

    suspend fun load(
        backend: ComputeBackend,
        voice: TtsVoiceProfile? = null,
        onStatus: (String) -> Unit = {}
    ) =
        withContext(Dispatchers.IO) {
            val targetVoiceId = voice?.id ?: "zundamon"
            if (isLoaded && loadedBackend == backend && loadedVoiceId == targetVoiceId) return@withContext
            release()

            val ttsDir = voice?.ttsDir ?: File(modelsRoot, "tts")
            val manifestFile = File(modelsRoot, "manifest.json")
            if (manifestFile.exists()) {
                val ttsMeta = JSONObject(manifestFile.readText()).optJSONObject("tts")
                if (ttsMeta != null) {
                    samplingRate = ttsMeta.optInt("sampling_rate", 32000)
                    eosToken = ttsMeta.optInt("eos_token", 1024)
                    maxCache = ttsMeta.optInt("static_kv_max_cache", DEFAULT_MAX_CACHE)
                }
            }

            onStatus("加载中日英文本前端与 OpenJTalk 词典...")
            require(frontend.init()) { "文本前端资源缺失，请检查模型目录" }
            loadPresetsOnly()
            require(presets.isNotEmpty()) { "未找到情感预设 presets.json" }

            audioEmbTable = readFloatBin(File(ttsDir, "t2s_audio_emb.bin"))
            posPeTable = readFloatBin(File(ttsDir, "t2s_pos_pe.bin"))

            val voiceTag = if (voice != null && !voice.isBuiltin) "[${voice.name}] " else ""
            onStatus("${voiceTag}加载 T2S Encoder...")
            encSession = OrtSessionFactory.createSession(
                context = context,
                modelFile = File(ttsDir, "t2s_encoder.onnx"),
                preferredBackend = ComputeBackend.CPU,
                cpuThreads = 6,
                useXnnpack = true
            )

            onStatus("${voiceTag}加载 T2S Prefill Decoder (INT8 6核)...")
            fsDecSession = OrtSessionFactory.createSession(
                context = context,
                modelFile = File(ttsDir, "t2s_fsdec.onnx"),
                preferredBackend = ComputeBackend.CPU,
                cpuThreads = 6,
                useXnnpack = false
            )

            onStatus("${voiceTag}加载静态 KV-Cache INT8 解码器 (CPU 6核零拷贝)...")
            sDecSession = OrtSessionFactory.createSession(
                context = context,
                modelFile = File(ttsDir, "t2s_sdec_static_int8.onnx"),
                preferredBackend = ComputeBackend.CPU,
                cpuThreads = 6,
                useXnnpack = false
            )
            useFp16StaticKv = false

            onStatus("${voiceTag}加载 SoVITS V2 编码器 (CPU 6核)...")
            vitsPreSession = OrtSessionFactory.createSession(
                context = context,
                modelFile = File(ttsDir, "vits_pre.onnx"),
                preferredBackend = ComputeBackend.CPU,
                cpuThreads = 6,
                useXnnpack = true
            )

            onStatus("${voiceTag}加载 SoVITS V2 亚像素声码器 (${backend.shortLabel})...")
            vitsDecSession = OrtSessionFactory.createSession(
                context = context,
                modelFile = File(ttsDir, "vits_dec_subpix_T48.onnx"),
                preferredBackend = backend,
                enableFp16OnHtp = true,
                cpuThreads = 6,
                isStaticGraph = true,
                useXnnpack = true,
                qnnSkelDir = qnnSkelDir,
                requireFullNpu = true,
                cacheTag = if (targetVoiceId == "zundamon") "" else targetVoiceId
            )

            loadedBackend = backend
            loadedVoiceId = targetVoiceId
            loadedVoiceName = voice?.name ?: "俊达萌"
            Log.i(TAG, "TTS loaded (voice=$targetVoiceId, fp16Kv=$useFp16StaticKv, maxCache=$maxCache): ${backendSummary()}")
        }

    private fun ensureChineseBertLoaded() {
        if (bertSession != null) return
        val bertFile = File(modelsRoot, "tts/bert_zh_int8.onnx")
        if (bertFile.exists()) {
            bertSession = OrtSessionFactory.createSession(
                context = context,
                modelFile = bertFile,
                preferredBackend = ComputeBackend.CPU,
                cpuThreads = 6,
                useXnnpack = false
            )
        }
    }

    fun backendSummary(): String {
        val dec = sDecSession?.note ?: "-"
        val vits = vitsDecSession?.let { "${it.note}[T=$VITS_WIN_T]" } ?: "-"
        return "角色:$loadedVoiceName | T2S:$dec | VITS:$vits"
    }

    suspend fun synthesize(
        text: String,
        params: TtsParams,
        backend: ComputeBackend,
        voice: TtsVoiceProfile? = null,
        onProgress: (String) -> Unit = {}
    ): TtsResult = withContext(Dispatchers.Default) {
        val startMs = System.currentTimeMillis()
        val targetVoiceId = voice?.id ?: "zundamon"
        if (!isLoaded || loadedBackend != backend || loadedVoiceId != targetVoiceId) {
            load(backend, voice, onProgress)
        }

        val activeRef = if (params.customRef != null) {
            TtsReferenceExtractor.ensureRefTrimmed(context, params.customRef, modelsRoot, onProgress)
        } else {
            null
        }
        val maxSentenceChars = if (activeRef != null) 38 else 60
        val sentences = frontend.splitSentences(text, maxSentenceChars)
        require(sentences.isNotEmpty()) { "请输入要合成的文本" }

        val refSeq: LongArray
        val refBert: FloatArray
        val sslFloats: FloatArray
        val sslShape: LongArray
        val referSpecFloats: FloatArray
        val referSpecShape: LongArray

        if (activeRef != null) {
            onProgress("准备自定义参考音频「${activeRef.name}」音素特征...")
            val normRefText = ensureTrailingPunctuation(activeRef.refText, activeRef.refLanguage)
            val refSegs = frontend.processSentence(normRefText, activeRef.refLanguage)
            val (rSeq, rBert) = buildTextAndBert(refSegs)
            require(rSeq.isNotEmpty()) { "自定义参考文本未解析出有效音素，请检查参考文本" }
            refSeq = rSeq
            refBert = rBert
            sslFloats = readFloatBin(activeRef.sslFile)
            sslShape = activeRef.sslShape
            referSpecFloats = readFloatBin(activeRef.referSpecFile)
            referSpecShape = activeRef.referSpecShape
        } else {
            val preset = presets.firstOrNull { it.id == params.emotionId } ?: presets.first()
            refSeq = preset.refSeq
            refBert = FloatArray(refSeq.size * BERT_DIM)
            sslFloats = readFloatBin(preset.sslFile)
            sslShape = preset.sslShape
            referSpecFloats = readFloatBin(preset.referSpecFile)
            referSpecShape = preset.referSpecShape
        }

        val allAudioChunks = ArrayList<FloatArray>()
        var totalTokens = 0
        val stageMs = LongArray(5) // [enc, pre, dec, vitsPre, vitsDec]
        val pauseSamples = FloatArray((samplingRate * 0.18f).toInt())

        for ((idx, sentence) in sentences.withIndex()) {
            onProgress("合成第 ${idx + 1}/${sentences.size} 句...")
            val t0 = System.currentTimeMillis()
            val normSentence = ensureTrailingPunctuation(sentence, params.language)
            val segments = frontend.processSentence(normSentence, params.language)
            if (segments.isEmpty()) continue

            val (textSeq, textBert) = buildTextAndBert(segments)
            if (textSeq.isEmpty()) continue
            stageMs[0] += System.currentTimeMillis() - t0

            val (chunkAudio, tokenCount) = runSingleSentenceStatic(
                refSeq = refSeq,
                refBert = refBert,
                sslFloats = sslFloats,
                sslShape = sslShape,
                referSpecFloats = referSpecFloats,
                referSpecShape = referSpecShape,
                textSeq = textSeq,
                textBert = textBert,
                params = params,
                stageMs = stageMs,
                onTokenProgress = { step ->
                    if (step % 25 == 0) {
                        onProgress("第 ${idx + 1}/${sentences.size} 句：解码 $step tokens...")
                    }
                }
            )
            totalTokens += tokenCount
            allAudioChunks.add(chunkAudio)
            if (idx < sentences.lastIndex) {
                allAudioChunks.add(pauseSamples)
            }
        }

        val totalLen = allAudioChunks.sumOf { it.size }
        val merged = FloatArray(totalLen)
        var offset = 0
        for (c in allAudioChunks) {
            System.arraycopy(c, 0, merged, offset, c.size)
            offset += c.size
        }

        val elapsed = System.currentTimeMillis() - startMs
        val tokPerSec = if (stageMs[2] > 0) totalTokens * 1000.0 / stageMs[2] else 0.0
        val detail = String.format(
            Locale.US,
            "%s\n分阶段: Enc=%dms | Pre=%dms | Dec=%dms (%.1f tok/s) | VITS=%dms (Pre=%d+NPU=%d)",
            backendSummary(), stageMs[0], stageMs[1], stageMs[2], tokPerSec,
            stageMs[3] + stageMs[4], stageMs[3], stageMs[4]
        )
        Log.i(TAG, "TTS finished: dur=${merged.size.toFloat() / samplingRate}s, elapsed=${elapsed}ms, $detail")
        TtsResult(
            samples = merged,
            sampleRate = samplingRate,
            totalTokens = totalTokens,
            elapsedMs = elapsed,
            backendSummary = detail
        )
    }

    private fun ensureTrailingPunctuation(text: String, lang: TargetLanguage): String {
        val t = text.trim()
        if (t.isEmpty()) return t
        val endPunct = setOf('。', '.', '！', '!', '？', '?', '，', ',', '…', '—', '-', ';', '；')
        return if (t.last() in endPunct) t else t + if (lang == TargetLanguage.ENGLISH) "." else "。"
    }

    private fun buildTextAndBert(segments: List<FrontendSegment>): Pair<LongArray, FloatArray> {
        val totalPhones = segments.sumOf { it.phonemeIds.size }
        val textSeq = LongArray(totalPhones)
        val textBert = FloatArray(totalPhones * BERT_DIM)

        var phOffset = 0
        for (seg in segments) {
            System.arraycopy(seg.phonemeIds, 0, textSeq, phOffset, seg.phonemeIds.size)
            if (seg.language == "zh" && seg.bertText.isNotEmpty() && seg.word2ph.size == seg.bertText.length) {
                ensureChineseBertLoaded()
                val bSess = bertSession?.session
                if (bSess != null) {
                    val bertFeats = runChineseBert(bSess, seg.bertText, seg.word2ph)
                    val copyFloats = minOf(bertFeats.size, seg.phonemeIds.size * BERT_DIM)
                    System.arraycopy(bertFeats, 0, textBert, phOffset * BERT_DIM, copyFloats)
                }
            }
            phOffset += seg.phonemeIds.size
        }
        return textSeq to textBert
    }

    private fun runChineseBert(session: OrtSession, normText: String, word2ph: IntArray): FloatArray {
        val env = OrtSessionFactory.env
        val (ids, mask, typeIds) = frontend.tokenizeChineseForBert(normText)
        val shape = longArrayOf(1L, ids.size.toLong())

        OnnxTensor.createTensor(env, LongBuffer.wrap(ids), shape).use { tIds ->
            OnnxTensor.createTensor(env, LongBuffer.wrap(mask), shape).use { tMask ->
                OnnxTensor.createTensor(env, LongBuffer.wrap(typeIds), shape).use { tType ->
                    session.run(
                        mapOf(
                            "input_ids" to tIds,
                            "attention_mask" to tMask,
                            "token_type_ids" to tType
                        )
                    ).use { res ->
                        val hiddenBuf = (res[0] as OnnxTensor).floatBuffer
                        val seqLen = ids.size
                        val totalOutPhones = word2ph.sum()
                        val out = FloatArray(totalOutPhones * BERT_DIM)
                        var outIdx = 0
                        for (charIdx in word2ph.indices) {
                            val tokenPos = charIdx + 1
                            if (tokenPos >= seqLen - 1) break
                            val srcBase = tokenPos * BERT_DIM
                            repeat(word2ph[charIdx]) {
                                hiddenBuf.position(srcBase)
                                hiddenBuf.get(out, outIdx * BERT_DIM, BERT_DIM)
                                outIdx++
                            }
                        }
                        return out
                    }
                }
            }
        }
    }

    private fun runSingleSentenceStatic(
        refSeq: LongArray,
        refBert: FloatArray,
        sslFloats: FloatArray,
        sslShape: LongArray,
        referSpecFloats: FloatArray,
        referSpecShape: LongArray,
        textSeq: LongArray,
        textBert: FloatArray,
        params: TtsParams,
        stageMs: LongArray,
        onTokenProgress: (Int) -> Unit
    ): Pair<FloatArray, Int> {
        val env = OrtSessionFactory.env
        val enc = encSession!!.session
        val fsDec = fsDecSession!!.session
        val sDec = sDecSession!!.session
        val vitsPre = vitsPreSession!!.session
        val vitsDec = vitsDecSession!!.session

        // 1. T2S Encoder
        val tEnc = System.currentTimeMillis()
        var xArr = FloatArray(0)
        var xShape = longArrayOf()
        var promptsArr = LongArray(0)
        var promptsShape = longArrayOf()

        OnnxTensor.createTensor(env, LongBuffer.wrap(refSeq), longArrayOf(1, refSeq.size.toLong())).use { tRefSeq ->
            OnnxTensor.createTensor(env, LongBuffer.wrap(textSeq), longArrayOf(1, textSeq.size.toLong())).use { tTextSeq ->
                OnnxTensor.createTensor(env, FloatBuffer.wrap(refBert), longArrayOf(refSeq.size.toLong(), BERT_DIM.toLong())).use { tRefBert ->
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(textBert), longArrayOf(textSeq.size.toLong(), BERT_DIM.toLong())).use { tTextBert ->
                        OnnxTensor.createTensor(env, FloatBuffer.wrap(sslFloats), sslShape).use { tSsl ->
                            enc.run(
                                mapOf(
                                    "ref_seq" to tRefSeq,
                                    "text_seq" to tTextSeq,
                                    "ref_bert" to tRefBert,
                                    "text_bert" to tTextBert,
                                    "ssl_content" to tSsl
                                )
                            ).use { encOut ->
                                val tx = encOut[0] as OnnxTensor
                                val tp = encOut[1] as OnnxTensor
                                xShape = tx.info.shape
                                xArr = extractFloatArray(tx)
                                promptsShape = tp.info.shape
                                val lb = tp.longBuffer
                                lb.rewind()
                                promptsArr = LongArray(lb.remaining())
                                lb.get(promptsArr)
                            }
                        }
                    }
                }
            }
        }
        stageMs[0] += System.currentTimeMillis() - tEnc

        // 2. First-Stage Prefill
        val tPre = System.currentTimeMillis()
        val promptHistory = ArrayList<Int>(promptsArr.size + 256)
        for (p in promptsArr) promptHistory.add(p.toInt())

        var firstLogits = FloatArray(0)
        var initLen = 0
        var k0Arr = FloatArray(0)
        var v0Arr = FloatArray(0)

        OnnxTensor.createTensor(env, FloatBuffer.wrap(xArr), xShape).use { tX ->
            OnnxTensor.createTensor(env, LongBuffer.wrap(promptsArr), promptsShape).use { tP ->
                fsDec.run(mapOf("x" to tX, "prompts" to tP)).use { fsOut ->
                    firstLogits = extractFloatArray(fsOut[0] as OnnxTensor)
                    val k0Tensor = fsOut[1] as OnnxTensor
                    val v0Tensor = fsOut[2] as OnnxTensor
                    initLen = k0Tensor.info.shape[1].toInt()
                    k0Arr = extractFloatArray(k0Tensor)
                    v0Arr = extractFloatArray(v0Tensor)
                }
            }
        }
        stageMs[1] += System.currentTimeMillis() - tPre

        // 3. Direct ByteBuffer Zero-Copy Static KV-Cache Decode Loop (FP16 for NPU / FP32 for INT8 CPU)
        val tDec = System.currentTimeMillis()
        val curLenStart = min(initLen, maxCache - 1)
        val generated = if (useFp16StaticKv) {
            decodeStaticFp16Direct(
                sDec, firstLogits, k0Arr, v0Arr, initLen, curLenStart,
                promptsArr.size, promptHistory, params, onTokenProgress
            )
        } else {
            decodeStaticFp32Direct(
                sDec, firstLogits, k0Arr, v0Arr, initLen, curLenStart,
                promptsArr.size, promptHistory, params, onTokenProgress
            )
        }
        stageMs[2] += System.currentTimeMillis() - tDec

        // 4. Split VITS Synthesizer: vits_pre (CPU dynamic) + vits_dec_subpix_T48 (NPU static sliding window)
        val tVitsPre = System.currentTimeMillis()
        val rng = Random()
        if (generated.isEmpty()) generated.add(0L)
        val predSem = generated.toLongArray()
        val rndLen = predSem.size * 2
        val rnd = FloatArray(192 * rndLen) { rng.nextGaussian().toFloat() }

        var zArr = FloatArray(0)
        var totalZ = 0
        var gCondArr = FloatArray(0)

        OnnxTensor.createTensor(env, LongBuffer.wrap(textSeq), longArrayOf(1, textSeq.size.toLong())).use { tText ->
            OnnxTensor.createTensor(env, LongBuffer.wrap(predSem), longArrayOf(1, 1, predSem.size.toLong())).use { tSem ->
                OnnxTensor.createTensor(env, FloatBuffer.wrap(referSpecFloats), referSpecShape).use { tSpec ->
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(rnd), longArrayOf(1, 192, rndLen.toLong())).use { tRnd ->
                        vitsPre.run(
                            mapOf(
                                "text_seq" to tText,
                                "pred_semantic" to tSem,
                                "refer_spec" to tSpec,
                                "rnd" to tRnd
                            )
                        ).use { preOut ->
                            val tz = preOut[0] as OnnxTensor
                            totalZ = tz.info.shape[2].toInt()
                            zArr = extractFloatArray(tz)
                            gCondArr = extractFloatArray(preOut[1] as OnnxTensor)
                        }
                    }
                }
            }
        }
        stageMs[3] += System.currentTimeMillis() - tVitsPre

        val tVitsDec = System.currentTimeMillis()
        val audio = runVitsDecSliding(vitsDec, zArr, totalZ, gCondArr)
        stageMs[4] += System.currentTimeMillis() - tVitsDec
        return audio to generated.size
    }

    /**
     * Slides static T=48 sub-pixel HiFi-GAN vocoder (30,720 samples < 32,768 HTP 16-bit VTCM limit)
     * over z [1, 192, totalZ] using clamped real-context windows (PAD=10, CORE=28 -> 118.17 dB SNR).
     */
    private fun runVitsDecSliding(
        vitsDec: OrtSession,
        zArr: FloatArray,
        totalZ: Int,
        gCondArr: FloatArray
    ): FloatArray {
        if (totalZ <= 0) return FloatArray(0)
        val env = OrtSessionFactory.env
        val expectedSamples = totalZ * VITS_UPP
        val outWave = FloatArray(expectedSamples)
        val zWin = FloatArray(192 * VITS_WIN_T)
        val winOut = FloatArray(VITS_WIN_T * VITS_UPP)
        val zShape = longArrayOf(1L, 192L, VITS_WIN_T.toLong())
        val gShape = longArrayOf(1L, 512L, 1L)

        OnnxTensor.createTensor(env, FloatBuffer.wrap(gCondArr), gShape).use { tGCond ->
            if (totalZ < VITS_WIN_T) {
                // Short utterance (< 0.96s): pad right to 48 frames, decode once, trim to totalZ * 640
                for (ch in 0 until 192) {
                    val srcBase = ch * totalZ
                    val dstBase = ch * VITS_WIN_T
                    System.arraycopy(zArr, srcBase, zWin, dstBase, totalZ)
                    val tailVal = zArr[srcBase + totalZ - 1]
                    for (t in totalZ until VITS_WIN_T) {
                        zWin[dstBase + t] = tailVal
                    }
                }
                OnnxTensor.createTensor(env, FloatBuffer.wrap(zWin), zShape).use { tz ->
                    vitsDec.run(mapOf("z" to tz, "g_cond" to tGCond)).use { out ->
                        val fb = (out[0] as OnnxTensor).floatBuffer
                        fb.rewind()
                        fb.get(outWave, 0, min(expectedSamples, fb.remaining()))
                    }
                }
            } else {
                var pos = 0
                var written = 0
                while (pos < totalZ && written < expectedSamples) {
                    val validFrames = min(VITS_CORE_T, totalZ - pos)
                    val winStart = (pos - VITS_RF_PAD).coerceIn(0, totalZ - VITS_WIN_T)
                    val trimLeftFrames = pos - winStart

                    for (ch in 0 until 192) {
                        System.arraycopy(zArr, ch * totalZ + winStart, zWin, ch * VITS_WIN_T, VITS_WIN_T)
                    }

                    OnnxTensor.createTensor(env, FloatBuffer.wrap(zWin), zShape).use { tz ->
                        vitsDec.run(mapOf("z" to tz, "g_cond" to tGCond)).use { out ->
                            val fb = (out[0] as OnnxTensor).floatBuffer
                            fb.rewind()
                            fb.get(winOut, 0, min(winOut.size, fb.remaining()))
                        }
                    }

                    val srcOff = trimLeftFrames * VITS_UPP
                    val copyLen = min(validFrames * VITS_UPP, expectedSamples - written)
                    System.arraycopy(winOut, srcOff, outWave, written, copyLen)
                    written += copyLen
                    pos += validFrames
                }
            }
        }
        return outWave
    }

    /**
     * Ultra-fast zero-copy FP16 Direct ByteBuffer decode loop for Snapdragon Hexagon HTP NPU:
     * Reuses the EXACT SAME Direct ByteBuffer OnnxTensors across all steps (24 MB FP16 total, ZERO JNI copy!).
     */
    private fun decodeStaticFp16Direct(
        sDec: OrtSession,
        firstLogits: FloatArray,
        k0Arr: FloatArray,
        v0Arr: FloatArray,
        initLen: Int,
        curLenStart: Int,
        yLenStart: Int,
        promptHistory: ArrayList<Int>,
        params: TtsParams,
        onTokenProgress: (Int) -> Unit
    ): ArrayList<Long> {
        val env = OrtSessionFactory.env
        val generated = ArrayList<Long>(256)
        val rng = Random()

        var nextTok = sampleLogits(
            firstLogits, promptHistory,
            params.temperature, params.topK, params.topP, params.repetitionPenalty, rng,
            allowEos = false
        )
        val maxSteps = min(params.maxTokensPerSentence, maxCache - curLenStart - 1)
        if (maxSteps <= 0) return generated

        val kvElems = NUM_LAYERS * maxCache * EMBED_DIM
        val kDirect = ByteBuffer.allocateDirect(kvElems * 2).order(ByteOrder.nativeOrder())
        val vDirect = ByteBuffer.allocateDirect(kvElems * 2).order(ByteOrder.nativeOrder())
        val curXDirect = ByteBuffer.allocateDirect(EMBED_DIM * 2).order(ByteOrder.nativeOrder())
        val maskDirect = ByteBuffer.allocateDirect((maxCache + 1) * 2).order(ByteOrder.nativeOrder())

        val kShort = kDirect.asShortBuffer()
        val vShort = vDirect.asShortBuffer()
        val curXShort = curXDirect.asShortBuffer()
        val maskShort = maskDirect.asShortBuffer()

        // Fill initial KV cache once (converting FP32 -> FP16)
        val srcStride = initLen * EMBED_DIM
        val dstStride = maxCache * EMBED_DIM
        val copyElems = curLenStart * EMBED_DIM
        for (layer in 0 until NUM_LAYERS) {
            val sBase = layer * srcStride
            val dBase = layer * dstStride
            for (i in 0 until copyElems) {
                kShort.put(dBase + i, Half.toHalf(k0Arr[sBase + i]))
                vShort.put(dBase + i, Half.toHalf(v0Arr[sBase + i]))
            }
        }

        val negHalf = Half.toHalf(MASK_NEG)
        val zeroHalf = Half.toHalf(0.0f)
        for (i in 0 until maxCache) maskShort.put(i, if (i < curLenStart) zeroHalf else negHalf)
        maskShort.put(maxCache, zeroHalf)

        val kShape = longArrayOf(NUM_LAYERS.toLong(), maxCache.toLong(), EMBED_DIM.toLong())
        val xShape = longArrayOf(1L, 1L, EMBED_DIM.toLong())
        val mShape = longArrayOf(1L, 1L, 1L, (maxCache + 1).toLong())
        val kNewRow = ShortArray(NUM_LAYERS * EMBED_DIM)
        val vNewRow = ShortArray(NUM_LAYERS * EMBED_DIM)

        var curLen = curLenStart
        var yLen = yLenStart
        generated.add(nextTok.toLong())
        promptHistory.add(nextTok)

        // Create direct zero-copy OnnxTensors ONCE and mutate underlying native ByteBuffers in-place!
        OnnxTensor.createTensor(env, curXDirect, xShape, OnnxJavaType.FLOAT16).use { tCurX ->
            OnnxTensor.createTensor(env, kDirect, kShape, OnnxJavaType.FLOAT16).use { tK ->
                OnnxTensor.createTensor(env, vDirect, kShape, OnnxJavaType.FLOAT16).use { tV ->
                    OnnxTensor.createTensor(env, maskDirect, mShape, OnnxJavaType.FLOAT16).use { tMask ->
                        val inputs = mapOf(
                            "cur_x" to tCurX,
                            "k_cache" to tK,
                            "v_cache" to tV,
                            "attn_mask" to tMask
                        )
                        for (step in 1..maxSteps) {
                            onTokenProgress(step)
                            val embBase = nextTok.coerceIn(0, 1024) * EMBED_DIM
                            val peBase = yLen.coerceIn(0, 1023) * EMBED_DIM
                            for (j in 0 until EMBED_DIM) {
                                curXShort.put(j, Half.toHalf(audioEmbTable[embBase + j] + posPeTable[peBase + j]))
                            }

                            var stepLogits: FloatArray
                            sDec.run(inputs).use { sdOut ->
                                stepLogits = extractFloatArray(sdOut[0] as OnnxTensor)
                                val kb = (sdOut[1] as OnnxTensor).shortBuffer
                                val vb = (sdOut[2] as OnnxTensor).shortBuffer
                                kb.rewind(); kb.get(kNewRow)
                                vb.rewind(); vb.get(vNewRow)
                            }

                            // Pure 24 KB native scatter directly into FP16 KV-cache (0.005 ms!)
                            val slotOffset = curLen * EMBED_DIM
                            for (layer in 0 until NUM_LAYERS) {
                                val dstPos = layer * dstStride + slotOffset
                                val srcPos = layer * EMBED_DIM
                                kShort.position(dstPos)
                                kShort.put(kNewRow, srcPos, EMBED_DIM)
                                vShort.position(dstPos)
                                vShort.put(vNewRow, srcPos, EMBED_DIM)
                            }
                            maskShort.put(curLen, zeroHalf)
                            curLen++
                            yLen++

                            val allowEos = step >= 11
                            val argmaxTok = if (allowEos) argmax(stepLogits) else -1
                            nextTok = sampleLogits(
                                stepLogits, promptHistory,
                                params.temperature, params.topK, params.topP, params.repetitionPenalty, rng,
                                allowEos = allowEos
                            )
                            if (allowEos && (nextTok == eosToken || argmaxTok == eosToken)) break
                            generated.add(nextTok.toLong())
                            promptHistory.add(nextTok)
                        }
                    }
                }
            }
        }
        return generated
    }

    /**
     * Zero-copy FP32 Direct ByteBuffer decode loop for 6-core INT8 MLAS CPU & NNAPI.
     */
    private fun decodeStaticFp32Direct(
        sDec: OrtSession,
        firstLogits: FloatArray,
        k0Arr: FloatArray,
        v0Arr: FloatArray,
        initLen: Int,
        curLenStart: Int,
        yLenStart: Int,
        promptHistory: ArrayList<Int>,
        params: TtsParams,
        onTokenProgress: (Int) -> Unit
    ): ArrayList<Long> {
        val env = OrtSessionFactory.env
        val generated = ArrayList<Long>(256)
        val rng = Random()

        var nextTok = sampleLogits(
            firstLogits, promptHistory,
            params.temperature, params.topK, params.topP, params.repetitionPenalty, rng,
            allowEos = false
        )
        val maxSteps = min(params.maxTokensPerSentence, maxCache - curLenStart - 1)
        if (maxSteps <= 0) return generated

        val kvElems = NUM_LAYERS * maxCache * EMBED_DIM
        val kDirect = ByteBuffer.allocateDirect(kvElems * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val vDirect = ByteBuffer.allocateDirect(kvElems * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val curXDirect = ByteBuffer.allocateDirect(EMBED_DIM * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val maskDirect = ByteBuffer.allocateDirect((maxCache + 1) * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()

        val srcStride = initLen * EMBED_DIM
        val dstStride = maxCache * EMBED_DIM
        val copyElems = curLenStart * EMBED_DIM
        for (layer in 0 until NUM_LAYERS) {
            kDirect.position(layer * dstStride)
            kDirect.put(k0Arr, layer * srcStride, copyElems)
            vDirect.position(layer * dstStride)
            vDirect.put(v0Arr, layer * srcStride, copyElems)
        }
        kDirect.rewind()
        vDirect.rewind()

        for (i in 0 until maxCache) maskDirect.put(i, if (i < curLenStart) 0f else MASK_NEG)
        maskDirect.put(maxCache, 0f)
        maskDirect.rewind()

        val kShape = longArrayOf(NUM_LAYERS.toLong(), maxCache.toLong(), EMBED_DIM.toLong())
        val xShape = longArrayOf(1L, 1L, EMBED_DIM.toLong())
        val mShape = longArrayOf(1L, 1L, 1L, (maxCache + 1).toLong())
        val kNewRow = FloatArray(NUM_LAYERS * EMBED_DIM)
        val vNewRow = FloatArray(NUM_LAYERS * EMBED_DIM)

        var curLen = curLenStart
        var yLen = yLenStart
        generated.add(nextTok.toLong())
        promptHistory.add(nextTok)

        OnnxTensor.createTensor(env, curXDirect, xShape).use { tCurX ->
            OnnxTensor.createTensor(env, kDirect, kShape).use { tK ->
                OnnxTensor.createTensor(env, vDirect, kShape).use { tV ->
                    OnnxTensor.createTensor(env, maskDirect, mShape).use { tMask ->
                        val inputs = mapOf(
                            "cur_x" to tCurX,
                            "k_cache" to tK,
                            "v_cache" to tV,
                            "attn_mask" to tMask
                        )
                        for (step in 1..maxSteps) {
                            onTokenProgress(step)
                            val embBase = nextTok.coerceIn(0, 1024) * EMBED_DIM
                            val peBase = yLen.coerceIn(0, 1023) * EMBED_DIM
                            for (j in 0 until EMBED_DIM) {
                                curXDirect.put(j, audioEmbTable[embBase + j] + posPeTable[peBase + j])
                            }

                            var stepLogits: FloatArray
                            sDec.run(inputs).use { sdOut ->
                                stepLogits = extractFloatArray(sdOut[0] as OnnxTensor)
                                val kb = (sdOut[1] as OnnxTensor).floatBuffer
                                val vb = (sdOut[2] as OnnxTensor).floatBuffer
                                kb.rewind(); kb.get(kNewRow)
                                vb.rewind(); vb.get(vNewRow)
                            }

                            val slotOffset = curLen * EMBED_DIM
                            for (layer in 0 until NUM_LAYERS) {
                                val dstPos = layer * dstStride + slotOffset
                                val srcPos = layer * EMBED_DIM
                                kDirect.position(dstPos)
                                kDirect.put(kNewRow, srcPos, EMBED_DIM)
                                vDirect.position(dstPos)
                                vDirect.put(vNewRow, srcPos, EMBED_DIM)
                            }
                            maskDirect.put(curLen, 0f)
                            curLen++
                            yLen++

                            val allowEos = step >= 11
                            val argmaxTok = if (allowEos) argmax(stepLogits) else -1
                            nextTok = sampleLogits(
                                stepLogits, promptHistory,
                                params.temperature, params.topK, params.topP, params.repetitionPenalty, rng,
                                allowEos = allowEos
                            )
                            if (allowEos && (nextTok == eosToken || argmaxTok == eosToken)) break
                            generated.add(nextTok.toLong())
                            promptHistory.add(nextTok)
                        }
                    }
                }
            }
        }
        return generated
    }

    private fun sampleLogits(
        rawLogits: FloatArray,
        prevTokens: List<Int>,
        temperature: Float,
        topK: Int,
        topP: Float,
        repetitionPenalty: Float,
        rng: Random,
        allowEos: Boolean = true
    ): Int {
        val n = rawLogits.size
        val logits = DoubleArray(n) { rawLogits[it].toDouble() }

        if (!allowEos && eosToken in 0 until n) {
            logits[eosToken] = -1e9
        }

        if (repetitionPenalty != 1.0f && prevTokens.isNotEmpty()) {
            val seen = HashSet<Int>(prevTokens.size)
            for (t in prevTokens) {
                if (t in 0 until n && (allowEos || t != eosToken) && seen.add(t)) {
                    logits[t] = if (logits[t] < 0.0) logits[t] * repetitionPenalty else logits[t] / repetitionPenalty
                }
            }
        }

        val invTemp = 1.0 / max(temperature.toDouble(), 1e-5)
        for (i in 0 until n) logits[i] *= invTemp

        val order = (0 until n).sortedByDescending { logits[it] }
        val kLimit = if (topK in 1 until n) topK else n

        val maxLogit = logits[order[0]]
        val probs = DoubleArray(kLimit)
        var sum = 0.0
        for (i in 0 until kLimit) {
            val p = exp(logits[order[i]] - maxLogit)
            probs[i] = p
            sum += p
        }
        for (i in 0 until kLimit) probs[i] /= sum

        var finalCount = kLimit
        if (topP < 1.0f) {
            var cum = 0.0
            for (i in 0 until kLimit) {
                cum += probs[i]
                if (cum > topP && i > 0) {
                    finalCount = i + 1
                    break
                }
            }
            var reSum = 0.0
            for (i in 0 until finalCount) reSum += probs[i]
            for (i in 0 until finalCount) probs[i] /= reSum
        }

        val r = rng.nextDouble()
        var acc = 0.0
        for (i in 0 until finalCount) {
            acc += probs[i]
            if (r <= acc) return order[i]
        }
        return order[finalCount - 1]
    }

    private fun argmax(arr: FloatArray): Int {
        var best = 0
        var bestVal = arr[0]
        for (i in 1 until arr.size) {
            if (arr[i] > bestVal) {
                bestVal = arr[i]
                best = i
            }
        }
        return best
    }

    private fun readFloatBin(file: File): FloatArray {
        val bytes = file.readBytes()
        val fb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        val arr = FloatArray(fb.remaining())
        fb.get(arr)
        return arr
    }

    private fun extractFloatArray(tensor: OnnxTensor): FloatArray {
        val fb = tensor.floatBuffer
        fb.rewind()
        val out = FloatArray(fb.remaining())
        fb.get(out)
        return out
    }

    fun release() {
        encSession?.session?.close(); encSession = null
        fsDecSession?.session?.close(); fsDecSession = null
        sDecSession?.session?.close(); sDecSession = null
        vitsPreSession?.session?.close(); vitsPreSession = null
        vitsDecSession?.session?.close(); vitsDecSession = null
        bertSession?.session?.close(); bertSession = null
        frontend.release()
        loadedBackend = null
        loadedVoiceId = null
        loadedVoiceName = "俊达萌"
    }

    /**
     * Deterministic fixed-workload TTS benchmark (exact fixed token count + exact 4.0s VITS synthesis)
     * so scores are reproducible and comparable across different phones and backends.
     */
    suspend fun benchmarkFixed(
        backend: ComputeBackend,
        targetTokens: Int = 100,
        onProgress: (String) -> Unit = {}
    ): TtsBenchmarkResult = withContext(Dispatchers.Default) {
        val tLoad0 = System.currentTimeMillis()
        if (!isLoaded || loadedBackend != backend || loadedVoiceId != "zundamon") {
            load(backend, null, onProgress)
        }
        val loadMs = System.currentTimeMillis() - tLoad0

        val env = OrtSessionFactory.env
        val preset = presets.firstOrNull { it.id == "neutral" } ?: presets.first()
        val sslFloats = readFloatBin(preset.sslFile)
        val referSpecFloats = readFloatBin(preset.referSpecFile)

        onProgress("跑分 [TTS]: 准备固定测试句...")
        val segments = frontend.processSentence("こんにちは、ずんだもんなのだ！", TargetLanguage.AUTO)
        val (textSeq, textBert) = buildTextAndBert(segments)
        val refSeq = preset.refSeq
        val refBert = FloatArray(refSeq.size * BERT_DIM)

        val enc = encSession!!.session
        val fsDec = fsDecSession!!.session
        val sDec = sDecSession!!.session
        val vitsPre = vitsPreSession!!.session
        val vitsDec = vitsDecSession!!.session

        val tInferStart = System.currentTimeMillis()

        // 1. Encoder + Prefill
        var xArr = FloatArray(0)
        var xShape = longArrayOf()
        var promptsArr = LongArray(0)
        var promptsShape = longArrayOf()
        OnnxTensor.createTensor(env, LongBuffer.wrap(refSeq), longArrayOf(1, refSeq.size.toLong())).use { tRefSeq ->
            OnnxTensor.createTensor(env, LongBuffer.wrap(textSeq), longArrayOf(1, textSeq.size.toLong())).use { tTextSeq ->
                OnnxTensor.createTensor(env, FloatBuffer.wrap(refBert), longArrayOf(refSeq.size.toLong(), BERT_DIM.toLong())).use { tRefBert ->
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(textBert), longArrayOf(textSeq.size.toLong(), BERT_DIM.toLong())).use { tTextBert ->
                        OnnxTensor.createTensor(env, FloatBuffer.wrap(sslFloats), preset.sslShape).use { tSsl ->
                            enc.run(
                                mapOf(
                                    "ref_seq" to tRefSeq,
                                    "text_seq" to tTextSeq,
                                    "ref_bert" to tRefBert,
                                    "text_bert" to tTextBert,
                                    "ssl_content" to tSsl
                                )
                            ).use { encOut ->
                                val tx = encOut[0] as OnnxTensor
                                val tp = encOut[1] as OnnxTensor
                                xShape = tx.info.shape
                                xArr = extractFloatArray(tx)
                                promptsShape = tp.info.shape
                                val lb = tp.longBuffer
                                lb.rewind()
                                promptsArr = LongArray(lb.remaining())
                                lb.get(promptsArr)
                            }
                        }
                    }
                }
            }
        }

        var firstLogits = FloatArray(0)
        var initLen = 0
        var k0Arr = FloatArray(0)
        var v0Arr = FloatArray(0)
        OnnxTensor.createTensor(env, FloatBuffer.wrap(xArr), xShape).use { tX ->
            OnnxTensor.createTensor(env, LongBuffer.wrap(promptsArr), promptsShape).use { tP ->
                fsDec.run(mapOf("x" to tX, "prompts" to tP)).use { fsOut ->
                    firstLogits = extractFloatArray(fsOut[0] as OnnxTensor)
                    val k0Tensor = fsOut[1] as OnnxTensor
                    val v0Tensor = fsOut[2] as OnnxTensor
                    initLen = k0Tensor.info.shape[1].toInt()
                    k0Arr = extractFloatArray(k0Tensor)
                    v0Arr = extractFloatArray(v0Tensor)
                }
            }
        }

        // 2. Fixed-step T2S decode (exact `steps` iterations, ignoring EOS for strict cross-device fairness)
        val curLenStart = min(initLen, maxCache - 1)
        val steps = min(targetTokens, maxCache - curLenStart - 1).coerceAtLeast(1)
        val predSem = LongArray(steps)
        val tDec0 = System.currentTimeMillis()
        runFixedDecodeSteps(
            sDec = sDec,
            firstLogits = firstLogits,
            k0Arr = k0Arr,
            v0Arr = v0Arr,
            initLen = initLen,
            curLenStart = curLenStart,
            yLenStart = promptsArr.size,
            steps = steps,
            outTokens = predSem,
            onProgress = { s ->
                if (s % 20 == 0 || s == steps) onProgress("跑分 [TTS]: T2S 解码 $s/$steps tokens...")
            }
        )
        val t2sDecMs = (System.currentTimeMillis() - tDec0).coerceAtLeast(1L)

        // 3. Fixed-length VITS Pre + Sub-Pixel Sliding Vocoder (steps*2 frames = 4.0s @ 32kHz for 100 tokens)
        onProgress("跑分 [TTS]: SoVITS V2 声码器合成中...")
        val rng = Random(42L)
        val rndLen = steps * 2
        val rnd = FloatArray(192 * rndLen) { rng.nextGaussian().toFloat() }
        var zArr = FloatArray(0)
        var totalZ = 0
        var gCondArr = FloatArray(0)

        val tVitsPre0 = System.currentTimeMillis()
        OnnxTensor.createTensor(env, LongBuffer.wrap(textSeq), longArrayOf(1, textSeq.size.toLong())).use { tText ->
            OnnxTensor.createTensor(env, LongBuffer.wrap(predSem), longArrayOf(1, 1, predSem.size.toLong())).use { tSem ->
                OnnxTensor.createTensor(env, FloatBuffer.wrap(referSpecFloats), preset.referSpecShape).use { tSpec ->
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(rnd), longArrayOf(1, 192, rndLen.toLong())).use { tRnd ->
                        vitsPre.run(
                            mapOf(
                                "text_seq" to tText,
                                "pred_semantic" to tSem,
                                "refer_spec" to tSpec,
                                "rnd" to tRnd
                            )
                        ).use { preOut ->
                            val tz = preOut[0] as OnnxTensor
                            totalZ = tz.info.shape[2].toInt()
                            zArr = extractFloatArray(tz)
                            gCondArr = extractFloatArray(preOut[1] as OnnxTensor)
                        }
                    }
                }
            }
        }
        val vitsPreMs = System.currentTimeMillis() - tVitsPre0

        val tVitsDec0 = System.currentTimeMillis()
        val audio = runVitsDecSliding(vitsDec, zArr, totalZ, gCondArr)
        val vitsDecMs = (System.currentTimeMillis() - tVitsDec0).coerceAtLeast(1L)

        val totalInferMs = (System.currentTimeMillis() - tInferStart).coerceAtLeast(1L)
        val audioSec = audio.size.toDouble() / samplingRate.toDouble()
        val vitsTotalMs = (vitsPreMs + vitsDecMs).coerceAtLeast(1L)
        TtsBenchmarkResult(
            loadMs = loadMs,
            t2sTokens = steps,
            t2sDecMs = t2sDecMs,
            t2sTokPerSec = steps * 1000.0 / t2sDecMs,
            vitsAudioSec = audioSec,
            vitsPreMs = vitsPreMs,
            vitsDecMs = vitsDecMs,
            vitsRealtimeX = audioSec / (vitsTotalMs / 1000.0),
            totalInferMs = totalInferMs,
            backendSummary = backendSummary()
        )
    }

    private fun runFixedDecodeSteps(
        sDec: OrtSession,
        firstLogits: FloatArray,
        k0Arr: FloatArray,
        v0Arr: FloatArray,
        initLen: Int,
        curLenStart: Int,
        yLenStart: Int,
        steps: Int,
        outTokens: LongArray,
        onProgress: (Int) -> Unit
    ) {
        val env = OrtSessionFactory.env
        val kvElems = NUM_LAYERS * maxCache * EMBED_DIM
        val srcStride = initLen * EMBED_DIM
        val dstStride = maxCache * EMBED_DIM
        val copyElems = curLenStart * EMBED_DIM
        val kShape = longArrayOf(NUM_LAYERS.toLong(), maxCache.toLong(), EMBED_DIM.toLong())
        val xShape = longArrayOf(1L, 1L, EMBED_DIM.toLong())
        val mShape = longArrayOf(1L, 1L, 1L, (maxCache + 1).toLong())

        var nextTok = argmax(firstLogits).coerceIn(0, 1023)
        var curLen = curLenStart
        var yLen = yLenStart

        if (useFp16StaticKv) {
            val kDirect = ByteBuffer.allocateDirect(kvElems * 2).order(ByteOrder.nativeOrder())
            val vDirect = ByteBuffer.allocateDirect(kvElems * 2).order(ByteOrder.nativeOrder())
            val curXDirect = ByteBuffer.allocateDirect(EMBED_DIM * 2).order(ByteOrder.nativeOrder())
            val maskDirect = ByteBuffer.allocateDirect((maxCache + 1) * 2).order(ByteOrder.nativeOrder())
            val kShorts = kDirect.asShortBuffer()
            val vShorts = vDirect.asShortBuffer()
            val curXShorts = curXDirect.asShortBuffer()
            val maskShorts = maskDirect.asShortBuffer()
            val maskNegHalf = Half.toHalf(MASK_NEG)
            val zeroHalf = Half.toHalf(0.0f)

            for (layer in 0 until NUM_LAYERS) {
                val srcBase = layer * srcStride
                val dstBase = layer * dstStride
                for (i in 0 until copyElems) {
                    kShorts.put(dstBase + i, Half.toHalf(k0Arr[srcBase + i]))
                    vShorts.put(dstBase + i, Half.toHalf(v0Arr[srcBase + i]))
                }
            }
            for (i in 0 until maxCache) maskShorts.put(i, if (i < curLenStart) zeroHalf else maskNegHalf)
            maskShorts.put(maxCache, zeroHalf)

            val kNewRow = ShortArray(NUM_LAYERS * EMBED_DIM)
            val vNewRow = ShortArray(NUM_LAYERS * EMBED_DIM)

            OnnxTensor.createTensor(env, curXDirect, xShape, OnnxJavaType.FLOAT16).use { tCurX ->
                OnnxTensor.createTensor(env, kDirect, kShape, OnnxJavaType.FLOAT16).use { tK ->
                    OnnxTensor.createTensor(env, vDirect, kShape, OnnxJavaType.FLOAT16).use { tV ->
                        OnnxTensor.createTensor(env, maskDirect, mShape, OnnxJavaType.FLOAT16).use { tMask ->
                            val inputs = mapOf("cur_x" to tCurX, "k_cache" to tK, "v_cache" to tV, "attn_mask" to tMask)
                            for (step in 0 until steps) {
                                onProgress(step + 1)
                                outTokens[step] = nextTok.toLong()
                                val embBase = nextTok * EMBED_DIM
                                val peBase = yLen.coerceIn(0, 1023) * EMBED_DIM
                                for (j in 0 until EMBED_DIM) {
                                    curXShorts.put(j, Half.toHalf(audioEmbTable[embBase + j] + posPeTable[peBase + j]))
                                }
                                var stepLogits: FloatArray
                                sDec.run(inputs).use { sdOut ->
                                    stepLogits = extractFloatArray(sdOut[0] as OnnxTensor)
                                    val kb = (sdOut[1] as OnnxTensor).shortBuffer
                                    val vb = (sdOut[2] as OnnxTensor).shortBuffer
                                    kb.rewind(); kb.get(kNewRow)
                                    vb.rewind(); vb.get(vNewRow)
                                }
                                val slotOffset = curLen * EMBED_DIM
                                for (layer in 0 until NUM_LAYERS) {
                                    val dstPos = layer * dstStride + slotOffset
                                    val srcPos = layer * EMBED_DIM
                                    kShorts.position(dstPos); kShorts.put(kNewRow, srcPos, EMBED_DIM)
                                    vShorts.position(dstPos); vShorts.put(vNewRow, srcPos, EMBED_DIM)
                                }
                                maskShorts.put(curLen, zeroHalf)
                                curLen++
                                yLen++
                                nextTok = argmax(stepLogits).coerceIn(0, 1023)
                            }
                        }
                    }
                }
            }
        } else {
            val kDirect = ByteBuffer.allocateDirect(kvElems * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
            val vDirect = ByteBuffer.allocateDirect(kvElems * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
            val curXDirect = ByteBuffer.allocateDirect(EMBED_DIM * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
            val maskDirect = ByteBuffer.allocateDirect((maxCache + 1) * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()

            for (layer in 0 until NUM_LAYERS) {
                kDirect.position(layer * dstStride); kDirect.put(k0Arr, layer * srcStride, copyElems)
                vDirect.position(layer * dstStride); vDirect.put(v0Arr, layer * srcStride, copyElems)
            }
            kDirect.rewind(); vDirect.rewind()
            for (i in 0 until maxCache) maskDirect.put(i, if (i < curLenStart) 0f else MASK_NEG)
            maskDirect.put(maxCache, 0f); maskDirect.rewind()

            val kNewRow = FloatArray(NUM_LAYERS * EMBED_DIM)
            val vNewRow = FloatArray(NUM_LAYERS * EMBED_DIM)

            OnnxTensor.createTensor(env, curXDirect, xShape).use { tCurX ->
                OnnxTensor.createTensor(env, kDirect, kShape).use { tK ->
                    OnnxTensor.createTensor(env, vDirect, kShape).use { tV ->
                        OnnxTensor.createTensor(env, maskDirect, mShape).use { tMask ->
                            val inputs = mapOf("cur_x" to tCurX, "k_cache" to tK, "v_cache" to tV, "attn_mask" to tMask)
                            for (step in 0 until steps) {
                                onProgress(step + 1)
                                outTokens[step] = nextTok.toLong()
                                val embBase = nextTok * EMBED_DIM
                                val peBase = yLen.coerceIn(0, 1023) * EMBED_DIM
                                for (j in 0 until EMBED_DIM) {
                                    curXDirect.put(j, audioEmbTable[embBase + j] + posPeTable[peBase + j])
                                }
                                var stepLogits: FloatArray
                                sDec.run(inputs).use { sdOut ->
                                    stepLogits = extractFloatArray(sdOut[0] as OnnxTensor)
                                    val kb = (sdOut[1] as OnnxTensor).floatBuffer
                                    val vb = (sdOut[2] as OnnxTensor).floatBuffer
                                    kb.rewind(); kb.get(kNewRow)
                                    vb.rewind(); vb.get(vNewRow)
                                }
                                val slotOffset = curLen * EMBED_DIM
                                for (layer in 0 until NUM_LAYERS) {
                                    val dstPos = layer * dstStride + slotOffset
                                    val srcPos = layer * EMBED_DIM
                                    kDirect.position(dstPos); kDirect.put(kNewRow, srcPos, EMBED_DIM)
                                    vDirect.position(dstPos); vDirect.put(vNewRow, srcPos, EMBED_DIM)
                                }
                                maskDirect.put(curLen, 0f)
                                curLen++
                                yLen++
                                nextTok = argmax(stepLogits).coerceIn(0, 1023)
                            }
                        }
                    }
                }
            }
        }
    }
}
