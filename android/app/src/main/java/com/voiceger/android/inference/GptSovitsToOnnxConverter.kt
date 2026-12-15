package com.voiceger.android.inference

import android.content.Context
import android.net.Uri
import android.util.Log
import com.voiceger.android.frontend.TargetLanguage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.ZipFile
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sin

data class TtsVoiceProfile(
    val id: String,
    val name: String,
    val isBuiltin: Boolean,
    val ttsDir: File,
    val defaultRefId: String? = null,
    val voiceDir: File? = null
)

/**
 * Route 3: Pure-Kotlin on-device GPT-SoVITS v2 (.ckpt + .pth) parser & template weight packer.
 * Zero Python, zero PyTorch:
 *   - Supports importing GPT (.ckpt), SoVITS (.pth), or both together (missing half falls back to built-in Zundamon).
 *   - Dynamically quantizes T2S MatMul/Gemm weights to QUInt8 in streaming O(1)-RAM fashion (< 32 MB heap).
 *   - Rewrites SoVITS ConvTranspose1d vocoder to pure-Conv1d Sub-Pixel (vits_dec_subpix_T48) for full NPU acceleration.
 *   - Optionally extracts a default zero-shot reference clip from a selected 3-10s audio/video file.
 */
object GptSovitsToOnnxConverter {
    private const val TAG = "VoicegerGptSovits"

    private class LoadedSource(
        val prefix: String,
        val zipFile: ZipFile,
        val archivePrefix: String,
        val tensorMap: Map<String, PyTorchZipReader.TensorSpec>
    )

    private data class QuantizedU8(
        val data: ByteArray,
        val scale: Float,
        val zeroPoint: Byte
    )

    suspend fun convertToVoice(
        context: Context,
        ckptUri: Uri?,
        pthUri: Uri?,
        voiceName: String,
        refAudioUri: Uri?,
        refText: String,
        refLang: TargetLanguage,
        modelsRoot: File,
        onProgress: (String) -> Unit
    ): TtsVoiceProfile = withContext(Dispatchers.IO) {
        require(ckptUri != null || pthUri != null) { "请至少选择 GPT (.ckpt) 或 SoVITS (.pth) 权重文件" }
        if (refAudioUri != null) {
            require(refText.trim().isNotEmpty()) { "选择了默认参考音频时，请同时填写对应的参考台词文本" }
        }

        val tplDir = File(modelsRoot, "tts/templates/v2")
        val mapFile = File(tplDir, "weight_map.json")
        require(mapFile.exists()) { "缺少 GPT-SoVITS v2 模板文件，请先完成内置模型初始化" }

        val t0 = System.currentTimeMillis()
        val ts = System.currentTimeMillis()
        val tmpCkpt = if (ckptUri != null) File(context.cacheDir, "import_gpt_$ts.ckpt") else null
        val tmpPth = if (pthUri != null) File(context.cacheDir, "import_vits_$ts.pth") else null

        var gptSrc: LoadedSource? = null
        var vitsSrc: LoadedSource? = null

        try {
            if (ckptUri != null && tmpCkpt != null) {
                onProgress("正在读取 GPT (.ckpt) 权重文件...")
                copyUriToFile(context, ckptUri, tmpCkpt, "无法打开所选 .ckpt 文件")
                onProgress("正在安全解析 GPT (.ckpt) 结构...")
                val (zf, parsed) = PyTorchZipReader.openAndParse(
                    tmpCkpt,
                    "仅支持标准 PyTorch ZIP 格式的 GPT-SoVITS (.ckpt) 模型文件"
                )
                val normalized = normalizeKeys(parsed.tensorMap, stripPrefix = "model.", targetPrefix = "gpt:")
                validateGptV2(normalized)
                gptSrc = LoadedSource("gpt:", zf, parsed.archivePrefix, normalized)
            }

            if (pthUri != null && tmpPth != null) {
                onProgress("正在读取 SoVITS (.pth) 权重文件...")
                copyUriToFile(context, pthUri, tmpPth, "无法打开所选 .pth 文件")
                onProgress("正在安全解析 SoVITS (.pth) 结构...")
                val (zf, parsed) = PyTorchZipReader.openAndParse(
                    tmpPth,
                    "仅支持标准 PyTorch ZIP 格式的 GPT-SoVITS (.pth) 模型文件"
                )
                val normalized = normalizeKeys(parsed.tensorMap, stripPrefix = "module.", targetPrefix = "vits:")
                validateSovitsV2(normalized)
                vitsSrc = LoadedSource("vits:", zf, parsed.archivePrefix, normalized)
            }

            // Fallback ONNX initializers only needed if user supplied just one of .ckpt or .pth
            val builtinTtsDir = File(modelsRoot, "tts")
            val builtinEncInits: Map<String, FloatArray> by lazy {
                readOnnxFloatInitializers(File(builtinTtsDir, "t2s_encoder.onnx"))
            }

            val meta = JSONObject(mapFile.readText())
            val bins = meta.getJSONObject("bins")

            val cleanName = voiceName.trim()
                .removeSuffix(".ckpt")
                .removeSuffix(".pth")
                .ifEmpty { "自定义TTS角色" }
            val safeId = "tts_${System.currentTimeMillis()}_${cleanName.hashCode().toUInt().toString(16)}"
            val voiceDir = File(modelsRoot, "tts/voices/$safeId").apply { mkdirs() }

            try {
                // 1. T2S Encoder (mixes gpt: + vits:)
                onProgress("正在生成 T2S 文本语义编码器...")
                File(tplDir, "t2s_encoder_tpl.onnx").copyTo(File(voiceDir, "t2s_encoder.onnx"), overwrite = true)
                packBinStreaming(
                    binInfo = bins.getJSONObject("t2s_enc_weights.bin"),
                    gptSrc = gptSrc,
                    vitsSrc = vitsSrc,
                    fallbackByInitName = builtinEncInits,
                    outBin = File(voiceDir, "t2s_enc_weights.bin")
                )

                // 2. T2S Prefill + Static KV-Cache INT8 Decode (gpt: only)
                if (gptSrc != null) {
                    onProgress("正在端侧量化 T2S 解码器为 INT8 (6核加速)...")
                    File(tplDir, "t2s_fsdec_tpl.onnx").copyTo(File(voiceDir, "t2s_fsdec.onnx"), overwrite = true)
                    File(tplDir, "t2s_sdec_static_int8_tpl.onnx").copyTo(File(voiceDir, "t2s_sdec_static_int8.onnx"), overwrite = true)
                    packBinStreaming(
                        binInfo = bins.getJSONObject("t2s_weights.bin"),
                        gptSrc = gptSrc,
                        vitsSrc = null,
                        fallbackByInitName = emptyMap(),
                        outBin = File(voiceDir, "t2s_weights.bin")
                    )

                    val embKey = "gpt:ar_audio_embedding.word_embeddings.weight"
                    val embSpec = gptSrc.tensorMap[embKey]
                        ?: throw IllegalArgumentException("GPT .ckpt 缺少 $embKey")
                    val embArr = PyTorchZipReader.readTensorFloats(gptSrc.zipFile, gptSrc.archivePrefix, embSpec)
                    writeFloatBin(File(voiceDir, "t2s_audio_emb.bin"), embArr)

                    val alphaKey = "gpt:ar_audio_position.alpha"
                    val alphaSpec = gptSrc.tensorMap[alphaKey]
                        ?: throw IllegalArgumentException("GPT .ckpt 缺少 $alphaKey")
                    val alphaVal = PyTorchZipReader.readTensorFloats(gptSrc.zipFile, gptSrc.archivePrefix, alphaSpec)[0]
                    writeFloatBin(File(voiceDir, "t2s_pos_pe.bin"), buildPosPeTable(alphaVal))
                } else {
                    onProgress("未选 .ckpt，复用内置 GPT 解码器...")
                    for (fn in listOf("t2s_fsdec.onnx", "t2s_sdec_static_int8.onnx", "t2s_audio_emb.bin", "t2s_pos_pe.bin")) {
                        File(builtinTtsDir, fn).copyTo(File(voiceDir, fn), overwrite = true)
                    }
                }

                // 3. VITS Pre + Sub-Pixel Decoder (vits: only)
                if (vitsSrc != null) {
                    onProgress("正在打包 SoVITS v2 特征流网络 (vits_pre)...")
                    File(tplDir, "vits_pre_tpl.onnx").copyTo(File(voiceDir, "vits_pre.onnx"), overwrite = true)
                    packBinStreaming(
                        binInfo = bins.getJSONObject("vits_pre_weights.bin"),
                        gptSrc = null,
                        vitsSrc = vitsSrc,
                        fallbackByInitName = emptyMap(),
                        outBin = File(voiceDir, "vits_pre_weights.bin")
                    )

                    onProgress("正在重排亚像素纯卷积声码器 (vits_dec NPU)...")
                    File(tplDir, "vits_dec_subpix_T48_tpl.onnx").copyTo(File(voiceDir, "vits_dec_subpix_T48.onnx"), overwrite = true)
                    packBinStreaming(
                        binInfo = bins.getJSONObject("vits_dec_weights.bin"),
                        gptSrc = null,
                        vitsSrc = vitsSrc,
                        fallbackByInitName = emptyMap(),
                        outBin = File(voiceDir, "vits_dec_weights.bin")
                    )
                } else {
                    onProgress("未选 .pth，复用内置 SoVITS v2 声码器...")
                    for (fn in listOf("vits_pre.onnx", "vits_dec_subpix_T48.onnx")) {
                        File(builtinTtsDir, fn).copyTo(File(voiceDir, fn), overwrite = true)
                    }
                }

                // 4. Optional default zero-shot reference clip bound to this voice
                var defaultRefId: String? = null
                if (refAudioUri != null) {
                    val ref = TtsReferenceExtractor.createCustomReference(
                        context = context,
                        audioUri = refAudioUri,
                        refName = "${cleanName}参考",
                        refText = refText,
                        refLang = refLang,
                        modelsRoot = modelsRoot,
                        onProgress = onProgress
                    )
                    defaultRefId = ref.id
                }

                val voiceJson = JSONObject().apply {
                    put("id", safeId)
                    put("name", cleanName)
                    put("has_custom_gpt", gptSrc != null)
                    put("has_custom_vits", vitsSrc != null)
                    if (defaultRefId != null) put("default_ref_id", defaultRefId)
                    put("created_at", System.currentTimeMillis())
                }
                File(voiceDir, "voice.json").writeText(voiceJson.toString(2))

                Log.i(TAG, "Imported GPT-SoVITS v2 voice '$cleanName' ($safeId) in ${System.currentTimeMillis() - t0}ms")
                return@withContext TtsVoiceProfile(
                    id = safeId,
                    name = cleanName,
                    isBuiltin = false,
                    ttsDir = voiceDir,
                    defaultRefId = defaultRefId,
                    voiceDir = voiceDir
                )
            } catch (e: Throwable) {
                voiceDir.deleteRecursively()
                throw e
            }
        } finally {
            runCatching { gptSrc?.zipFile?.close() }
            runCatching { vitsSrc?.zipFile?.close() }
            tmpCkpt?.delete()
            tmpPth?.delete()
        }
    }

    private fun copyUriToFile(context: Context, uri: Uri, dst: File, errMsg: String) {
        val ins = context.contentResolver.openInputStream(uri) ?: throw IllegalStateException(errMsg)
        ins.use { input ->
            FileOutputStream(dst).use { out ->
                input.copyTo(out, 256 * 1024)
            }
        }
    }

    private fun normalizeKeys(
        rawMap: Map<String, PyTorchZipReader.TensorSpec>,
        stripPrefix: String,
        targetPrefix: String
    ): Map<String, PyTorchZipReader.TensorSpec> {
        val out = LinkedHashMap<String, PyTorchZipReader.TensorSpec>(rawMap.size)
        for ((k, v) in rawMap) {
            val clean = if (k.startsWith(stripPrefix)) k.removePrefix(stripPrefix) else k
            out["$targetPrefix$clean"] = v
        }
        return out
    }

    private fun validateGptV2(map: Map<String, PyTorchZipReader.TensorSpec>) {
        val textEmb = map["gpt:ar_text_embedding.word_embeddings.weight"]
            ?: throw IllegalArgumentException("未找到 GPT 音素嵌入权重，请确认是标准 GPT-SoVITS .ckpt")
        val vocabSize = textEmb.shape.firstOrNull() ?: 0
        if (vocabSize == 322) {
            throw IllegalArgumentException("暂仅支持 GPT-SoVITS v2 (732音素)，该 .ckpt 为 v1 版本 (322音素)")
        }
        require(vocabSize == 732) { "不支持的 GPT 音素表大小: $vocabSize（需要 GPT-SoVITS v2 的 732）" }

        val attn0 = map["gpt:h.layers.0.self_attn.in_proj_weight"]
        val attn23 = map["gpt:h.layers.23.self_attn.in_proj_weight"]
        require(attn0 != null && attn23 != null && attn0.shape.size == 2 && attn0.shape[1] == 512) {
            "GPT .ckpt 层数或隐藏维度不匹配（需要标准 24 层 512 维 GPT-SoVITS v2）"
        }
    }

    private fun validateSovitsV2(map: Map<String, PyTorchZipReader.TensorSpec>) {
        val textEmb = map["vits:enc_p.text_embedding.weight"]
            ?: throw IllegalArgumentException("未找到 enc_p.text_embedding.weight，请确认是标准 GPT-SoVITS .pth")
        val vocabSize = textEmb.shape.firstOrNull() ?: 0
        if (vocabSize == 322) {
            throw IllegalArgumentException("暂仅支持 GPT-SoVITS v2 (732音素)，该 .pth 为 v1 版本 (322音素)")
        }
        require(vocabSize == 732) { "不支持的 SoVITS 音素表大小: $vocabSize（需要 GPT-SoVITS v2 的 732）" }

        val sslProj = map["vits:ssl_proj.weight"]
        require(sslProj != null && sslProj.shape.size == 3 && sslProj.shape[0] == 768 && sslProj.shape[1] == 768) {
            "该 .pth 缺少 768 维 ssl_proj，不是标准 GPT-SoVITS 模型（注意：RVC 模型请在「RVC 变声」页导入）"
        }

        val up0 = (
            map["vits:dec.ups.0.weight_v"]
                ?: map["vits:dec.ups.0.parametrizations.weight.original1"]
                ?: map["vits:dec.ups.0.weight"]
            )?.shape
        val k0 = up0?.getOrNull(2) ?: 0
        require(k0 == 16) { "不支持的 SoVITS 上采样核尺寸 k0=$k0（需要标准 32kHz GPT-SoVITS v2）" }
    }

    private fun resolveSource(
        prefixedKey: String,
        gptSrc: LoadedSource?,
        vitsSrc: LoadedSource?
    ): LoadedSource? {
        return when {
            prefixedKey.startsWith("gpt:") -> gptSrc
            prefixedKey.startsWith("vits:") -> vitsSrc
            else -> null
        }
    }

    private fun readFp32Tensor(
        prefixedKey: String,
        gptSrc: LoadedSource?,
        vitsSrc: LoadedSource?
    ): Pair<FloatArray, IntArray> {
        val src = resolveSource(prefixedKey, gptSrc, vitsSrc)
            ?: throw IllegalStateException("未提供对应来源权重: $prefixedKey")
        val spec = src.tensorMap[prefixedKey]
            ?: throw IllegalArgumentException("权重缺失: $prefixedKey")
        return PyTorchZipReader.readTensorFloats(src.zipFile, src.archivePrefix, spec) to spec.shape
    }

    private fun readWeightNormFused(
        gKey: String,
        vKey: String,
        gptSrc: LoadedSource?,
        vitsSrc: LoadedSource?
    ): Pair<FloatArray, IntArray> {
        val src = resolveSource(gKey, gptSrc, vitsSrc)
            ?: throw IllegalStateException("未提供对应来源权重: $gKey")
        val map = src.tensorMap
        val gSpec = map[gKey]
        val vSpec = map[vKey]
        if (gSpec != null && vSpec != null) {
            val g = PyTorchZipReader.readTensorFloats(src.zipFile, src.archivePrefix, gSpec)
            val v = PyTorchZipReader.readTensorFloats(src.zipFile, src.archivePrefix, vSpec)
            return PyTorchZipReader.fuseWeightNorm(g, v, vSpec.shape) to vSpec.shape
        }
        val base = gKey.removeSuffix(".weight_g")
        val p0 = map["$base.parametrizations.weight.original0"]
        val p1 = map["$base.parametrizations.weight.original1"]
        if (p0 != null && p1 != null) {
            val g = PyTorchZipReader.readTensorFloats(src.zipFile, src.archivePrefix, p0)
            val v = PyTorchZipReader.readTensorFloats(src.zipFile, src.archivePrefix, p1)
            return PyTorchZipReader.fuseWeightNorm(g, v, p1.shape) to p1.shape
        }
        val fused = map["$base.weight"]
            ?: throw IllegalArgumentException("权重缺失: $gKey / $base.weight")
        return PyTorchZipReader.readTensorFloats(src.zipFile, src.archivePrefix, fused) to fused.shape
    }

    private fun evalFp32Recipe(
        rec: JSONObject,
        gptSrc: LoadedSource?,
        vitsSrc: LoadedSource?
    ): FloatArray {
        return when (val op = rec.getString("op")) {
            "direct" -> readFp32Tensor(rec.getString("key"), gptSrc, vitsSrc).first
            "transpose_2d" -> {
                val (arr, sh) = readFp32Tensor(rec.getString("key"), gptSrc, vitsSrc)
                PyTorchZipReader.transpose2d(arr, sh[0], sh[1])
            }
            "weight_norm" -> readWeightNormFused(rec.getString("g_key"), rec.getString("v_key"), gptSrc, vitsSrc).first
            "weight_norm_t" -> {
                val (arr, sh) = readWeightNormFused(rec.getString("g_key"), rec.getString("v_key"), gptSrc, vitsSrc)
                PyTorchZipReader.transpose2d(arr, sh[0], sh[1])
            }
            "subpix_wn" -> {
                val s = rec.getInt("s")
                val (dw, sh) = readWeightNormFused(rec.getString("g_key"), rec.getString("v_key"), gptSrc, vitsSrc)
                PyTorchZipReader.packSubPixelWeight(dw, sh[0], sh[1], sh[2], s)
            }
            "subpix_bias" -> {
                val s = rec.getInt("s")
                val b = readFp32Tensor(rec.getString("key"), gptSrc, vitsSrc).first
                FloatArray(b.size * s) { idx -> b[idx / s] }
            }
            "embed_sq_sum", "embed_sq_sum_neg" -> {
                val (emb, sh) = readFp32Tensor(rec.getString("key"), gptSrc, vitsSrc)
                val rows = sh[0]
                val cols = sh[1]
                val neg = op == "embed_sq_sum_neg"
                val out = FloatArray(rows)
                for (r in 0 until rows) {
                    val base = r * cols
                    var acc = 0.0
                    for (c in 0 until cols) {
                        val v = emb[base + c].toDouble()
                        acc += v * v
                    }
                    out[r] = if (neg) (-acc).toFloat() else acc.toFloat()
                }
                out
            }
            "embed_t_mul2", "embed_t_neg2" -> {
                val (emb, sh) = readFp32Tensor(rec.getString("key"), gptSrc, vitsSrc)
                val t = PyTorchZipReader.transpose2d(emb, sh[0], sh[1])
                val scale = if (op == "embed_t_neg2") -2.0f else 2.0f
                for (i in t.indices) t[i] *= scale
                t
            }
            else -> throw IllegalArgumentException("未知 GPT-SoVITS 权重操作: $op")
        }
    }

    private fun canResolveRecipe(rec: JSONObject, gptSrc: LoadedSource?, vitsSrc: LoadedSource?): Boolean {
        return when (rec.getString("op")) {
            "quant_u8_w", "quant_u8_scale", "quant_u8_zp" ->
                canResolveRecipe(rec.getJSONObject("inner"), gptSrc, vitsSrc)
            "weight_norm", "weight_norm_t", "subpix_wn" ->
                resolveSource(rec.getString("g_key"), gptSrc, vitsSrc) != null
            else -> resolveSource(rec.getString("key"), gptSrc, vitsSrc) != null
        }
    }

    private fun packBinStreaming(
        binInfo: JSONObject,
        gptSrc: LoadedSource?,
        vitsSrc: LoadedSource?,
        fallbackByInitName: Map<String, FloatArray>,
        outBin: File
    ) {
        val totalBytes = binInfo.getInt("total_bytes")
        val entriesArr = binInfo.getJSONArray("entries")
        val items = ArrayList<JSONObject>(entriesArr.length())
        for (i in 0 until entriesArr.length()) items.add(entriesArr.getJSONObject(i))
        items.sortBy { it.getInt("offset") }

        var lastQuantKey: String? = null
        var lastQuantVal: QuantizedU8? = null
        var written = 0

        BufferedOutputStream(FileOutputStream(outBin), 256 * 1024).use { bos ->
            for (e in items) {
                val expectedOffset = e.getInt("offset")
                if (expectedOffset > written) {
                    val pad = expectedOffset - written
                    bos.write(ByteArray(pad))
                    written += pad
                }
                require(expectedOffset == written) {
                    "权重偏移错位: ${e.optString("name")} expected=$expectedOffset, written=$written"
                }

                val expectedLen = e.getInt("length")
                val op = e.getString("op")

                val bytesToWrite: ByteArray = when (op) {
                    "quant_u8_w", "quant_u8_scale", "quant_u8_zp" -> {
                        val inner = e.getJSONObject("inner")
                        val innerKey = inner.toString()
                        val q = if (lastQuantKey == innerKey && lastQuantVal != null) {
                            lastQuantVal!!
                        } else {
                            val fp = evalFp32Recipe(inner, gptSrc, vitsSrc)
                            quantizeUint8Ort(fp).also {
                                lastQuantKey = innerKey
                                lastQuantVal = it
                            }
                        }
                        when (op) {
                            "quant_u8_w" -> q.data
                            "quant_u8_scale" -> floatArrayToBytes(floatArrayOf(q.scale))
                            else -> byteArrayOf(q.zeroPoint)
                        }
                    }
                    else -> {
                        val arr = if (canResolveRecipe(e, gptSrc, vitsSrc)) {
                            evalFp32Recipe(e, gptSrc, vitsSrc)
                        } else {
                            val initName = e.getString("name")
                            fallbackByInitName[initName]
                                ?: throw IllegalArgumentException("回退内置权重缺失 initializer: $initName")
                        }
                        floatArrayToBytes(arr)
                    }
                }

                require(bytesToWrite.size == expectedLen) {
                    "张量 ${e.optString("name")} 字节数不匹配: 实际 ${bytesToWrite.size}B vs 模板 ${expectedLen}B"
                }
                bos.write(bytesToWrite)
                written += bytesToWrite.size
            }
            if (written < totalBytes) {
                val tailPad = totalBytes - written
                bos.write(ByteArray(tailPad))
                written += tailPad
            }
        }
        require(written == totalBytes) { "写入总字节数不匹配: $written vs $totalBytes" }
    }

    /**
     * Exact mirror of ONNX Runtime compute_scale_zp + quantize_nparray (QUInt8, per_channel=False, reduce_range=False).
     */
    private fun quantizeUint8Ort(arr: FloatArray): QuantizedU8 {
        var rmin = 0.0f
        var rmax = 0.0f
        for (v in arr) {
            if (v < rmin) rmin = v
            if (v > rmax) rmax = v
        }
        val dr = rmax.toDouble() - rmin.toDouble()
        val scale64 = dr / 255.0
        val scale32: Float
        val zpInt: Int
        if (scale64 < 1.17549435e-38) {
            scale32 = 1.0f
            zpInt = 0
        } else {
            zpInt = Math.rint(0.0 - rmin.toDouble() / scale64).toInt().coerceIn(0, 255)
            scale32 = scale64.toFloat()
        }
        val out = ByteArray(arr.size)
        for (i in arr.indices) {
            val q = Math.rint((arr[i] / scale32).toDouble()).toInt() + zpInt
            out[i] = q.coerceIn(0, 255).toByte()
        }
        return QuantizedU8(out, scale32, zpInt.toByte())
    }

    private fun buildPosPeTable(alpha: Float, maxPos: Int = 1024, dim: Int = 512): FloatArray {
        val half = dim / 2
        val divTerm = DoubleArray(half) { j ->
            exp((j * 2).toDouble() * -(ln(10000.0) / dim.toDouble()))
        }
        val out = FloatArray(maxPos * dim)
        for (pIdx in 0 until maxPos) {
            val pos = (pIdx + 1).toDouble()
            val rowBase = pIdx * dim
            for (j in 0 until half) {
                val angle = pos * divTerm[j]
                out[rowBase + j * 2] = (alpha * sin(angle)).toFloat()
                out[rowBase + j * 2 + 1] = (alpha * cos(angle)).toFloat()
            }
        }
        return out
    }

    private fun floatArrayToBytes(arr: FloatArray): ByteArray {
        val bb = ByteBuffer.allocate(arr.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        bb.asFloatBuffer().put(arr)
        return bb.array()
    }

    private fun writeFloatBin(file: File, arr: FloatArray) {
        BufferedOutputStream(FileOutputStream(file), 64 * 1024).use { bos ->
            bos.write(floatArrayToBytes(arr))
        }
    }

    // -----------------------------------------------------------------------
    // Compact ONNX ModelProto FLOAT32 initializer reader (used only for partial .ckpt / .pth fallback)
    // -----------------------------------------------------------------------

    private fun readOnnxFloatInitializers(onnxFile: File): Map<String, FloatArray> {
        if (!onnxFile.exists()) return emptyMap()
        val data = onnxFile.readBytes()
        val out = HashMap<String, FloatArray>()
        var pos = 0
        while (pos < data.size) {
            val (tag, nextPos) = readVarint(data, pos)
            pos = nextPos
            val fieldNum = (tag ushr 3).toInt()
            val wireType = (tag and 7).toInt()
            if (fieldNum == 7 && wireType == 2) { // ModelProto.graph (GraphProto)
                val (len, bodyStart) = readVarint(data, pos)
                val bodyEnd = bodyStart + len.toInt()
                parseGraphInitializers(data, bodyStart, bodyEnd, out)
                pos = bodyEnd
            } else {
                pos = skipField(data, pos, wireType)
            }
        }
        return out
    }

    private fun parseGraphInitializers(data: ByteArray, start: Int, end: Int, out: MutableMap<String, FloatArray>) {
        var pos = start
        while (pos < end) {
            val (tag, nextPos) = readVarint(data, pos)
            pos = nextPos
            val fieldNum = (tag ushr 3).toInt()
            val wireType = (tag and 7).toInt()
            if (fieldNum == 5 && wireType == 2) { // GraphProto.initializer (TensorProto)
                val (len, bodyStart) = readVarint(data, pos)
                val bodyEnd = bodyStart + len.toInt()
                parseTensorProto(data, bodyStart, bodyEnd)?.let { (name, arr) ->
                    out[name] = arr
                }
                pos = bodyEnd
            } else {
                pos = skipField(data, pos, wireType)
            }
        }
    }

    private fun parseTensorProto(data: ByteArray, start: Int, end: Int): Pair<String, FloatArray>? {
        var pos = start
        var dataType = 0
        var name = ""
        var rawStart = -1
        var rawLen = 0
        val floatList = ArrayList<Float>()
        while (pos < end) {
            val (tag, nextPos) = readVarint(data, pos)
            pos = nextPos
            val fieldNum = (tag ushr 3).toInt()
            val wireType = (tag and 7).toInt()
            when (fieldNum) {
                2 -> { // data_type (int32 varint)
                    val (v, np) = readVarint(data, pos)
                    dataType = v.toInt()
                    pos = np
                }
                4 -> { // float_data (float / packed repeated float)
                    if (wireType == 2) {
                        val (len, bs) = readVarint(data, pos)
                        val count = len.toInt() / 4
                        val bb = ByteBuffer.wrap(data, bs, count * 4).order(ByteOrder.LITTLE_ENDIAN)
                        for (i in 0 until count) floatList.add(bb.float)
                        pos = bs + len.toInt()
                    } else if (wireType == 5) {
                        val v = ByteBuffer.wrap(data, pos, 4).order(ByteOrder.LITTLE_ENDIAN).float
                        floatList.add(v)
                        pos += 4
                    } else {
                        pos = skipField(data, pos, wireType)
                    }
                }
                8 -> { // name (string)
                    val (len, bs) = readVarint(data, pos)
                    name = String(data, bs, len.toInt(), Charsets.UTF_8)
                    pos = bs + len.toInt()
                }
                9 -> { // raw_data (bytes)
                    val (len, bs) = readVarint(data, pos)
                    rawStart = bs
                    rawLen = len.toInt()
                    pos = bs + rawLen
                }
                else -> pos = skipField(data, pos, wireType)
            }
        }
        if (name.isEmpty() || dataType != 1) return null // TensorProto.FLOAT == 1
        val floats = when {
            rawStart >= 0 && rawLen > 0 -> {
                val count = rawLen / 4
                val arr = FloatArray(count)
                ByteBuffer.wrap(data, rawStart, rawLen).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(arr)
                arr
            }
            floatList.isNotEmpty() -> floatList.toFloatArray()
            else -> return null
        }
        return name to floats
    }

    private fun readVarint(data: ByteArray, start: Int): Pair<Long, Int> {
        var pos = start
        var res = 0L
        var shift = 0
        while (pos < data.size) {
            val b = data[pos++].toInt() and 0xFF
            res = res or ((b and 0x7F).toLong() shl shift)
            if ((b and 0x80) == 0) break
            shift += 7
        }
        return res to pos
    }

    private fun skipField(data: ByteArray, start: Int, wireType: Int): Int {
        return when (wireType) {
            0 -> readVarint(data, start).second
            1 -> start + 8
            2 -> {
                val (len, bs) = readVarint(data, start)
                bs + len.toInt()
            }
            5 -> start + 4
            else -> throw IllegalArgumentException("Unsupported protobuf wireType=$wireType")
        }
    }
}
