package com.voiceger.android.inference

import android.content.Context
import android.net.Uri
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.zip.ZipFile

data class RvcVoiceProfile(
    val id: String,
    val name: String,
    val preModelFile: File,
    val decModelFile: File,
    val samplingRate: Int,
    val isBuiltin: Boolean,
    val voiceDir: File? = null
)

/**
 * Pure-Kotlin safe PyTorch RVC v2 (.pth) parser and on-device NPU external-data ONNX weight packer.
 * Zero Python, zero PyTorch, zero arbitrary code execution:
 *   1. Parses the ZIP + pickle metadata (via PyTorchZipReader) to locate all tensor blobs (FP16/FP32/BF16).
 *   2. Validates standard RVC v2 (768-dim, f0=1, 48k/40k/32k).
 *   3. Fuses weight_norm + GeneralSubPixelUpsample1d permutation + g_emb/g_cond into pre_weights.bin & dec_weights.bin
 *      alongside the tiny ~590 KB template ONNX graphs so the imported voice runs 100% on Snapdragon HTP NPU / NNAPI / CPU!
 */
object PthToOnnxConverter {
    private const val TAG = "VoicegerPth"

    suspend fun convertUriToVoice(
        context: Context,
        uri: Uri,
        displayName: String,
        modelsRoot: File,
        onProgress: (String) -> Unit
    ): RvcVoiceProfile = withContext(Dispatchers.IO) {
        val t0 = System.currentTimeMillis()
        onProgress("正在读取 .pth 权重文件...")
        val tmpPth = File(context.cacheDir, "import_rvc_${System.currentTimeMillis()}.pth")
        try {
            val ins = context.contentResolver.openInputStream(uri)
                ?: throw IllegalStateException("无法打开所选 .pth 文件")
            ins.use { input ->
                FileOutputStream(tmpPth).use { out ->
                    input.copyTo(out, 256 * 1024)
                }
            }
            val voice = convertPthFileToVoice(tmpPth, displayName, modelsRoot, onProgress)
            Log.i(TAG, "Imported RVC voice '${voice.name}' (${voice.samplingRate}Hz) in ${System.currentTimeMillis() - t0}ms")
            voice
        } finally {
            tmpPth.delete()
        }
    }

    fun convertPthFileToVoice(
        pthFile: File,
        rawDisplayName: String,
        modelsRoot: File,
        onProgress: (String) -> Unit = {}
    ): RvcVoiceProfile {
        require(pthFile.exists() && pthFile.length() > 1024) { "所选 .pth 文件无效或为空" }

        onProgress("正在安全解析 .pth 模型结构...")
        val (zf, parsed) = PyTorchZipReader.openAndParse(
            pthFile,
            "仅支持标准 PyTorch ZIP 格式的 RVC v2 .pth 模型文件"
        )

        zf.use {
            val ckpt = parsed.rootMap
            val tensorMap = parsed.tensorMap
            val archivePrefix = parsed.archivePrefix

            // 1. Validate RVC v2 (768-dim) & f0=1
            val embPhone = tensorMap["enc_p.emb_phone.weight"]
                ?: throw IllegalArgumentException("未找到 enc_p.emb_phone.weight，该 .pth 不是标准 RVC 模型")
            val vecDim = if (embPhone.shape.size >= 2) embPhone.shape[1] else 0
            if (vecDim == 256) {
                throw IllegalArgumentException("暂仅支持 RVC v2 (768维) 模型，该文件为旧版 RVC v1 (256维)")
            }
            require(vecDim == 768) { "不支持的输入特征维度: $vecDim（需要 RVC v2 768 维）" }

            val hasF0 = tensorMap.containsKey("dec.m_source.l_linear.weight")
            require(hasF0) { "暂仅支持带音高 (f0=1) 的 RVC v2 模型" }

            // 2. Detect sampling rate (48k / 40k / 32k) from config / sr / dec.ups.0 kernel shape
            val srTag = detectSrTag(ckpt, tensorMap)
            val tplDir = File(modelsRoot, "rvc/templates/$srTag")
            val mapFile = File(tplDir, "weight_map.json")
            require(mapFile.exists()) { "缺少 RVC v2 $srTag 模板文件，请重新初始化模型包" }

            val meta = JSONObject(mapFile.readText())
            val samplingRate = meta.getInt("sampling_rate")

            // Validate required source keys exist in .pth (supporting both weight_norm g/v pairs and pre-fused .weight)
            val preList = meta.getJSONArray("pre_weights")
            val decList = meta.getJSONArray("dec_weights")
            val neededKeys = HashSet<String>()
            val missing = ArrayList<String>()
            for (arr in listOf(preList, decList)) {
                for (i in 0 until arr.length()) {
                    val o = arr.getJSONObject(i)
                    val op = o.getString("op")
                    if (op == "weight_norm" || op == "subpix_wn") {
                        val gk = o.getString("g_key")
                        val vk = o.getString("v_key")
                        val fusedKey = gk.removeSuffix("_g")
                        if (tensorMap.containsKey(gk) && tensorMap.containsKey(vk)) {
                            neededKeys.add(gk); neededKeys.add(vk)
                        } else if (tensorMap.containsKey(fusedKey)) {
                            neededKeys.add(fusedKey)
                        } else {
                            missing.add(gk)
                        }
                    } else {
                        for (field in listOf("key", "emb_key", "w_key", "b_key")) {
                            if (o.has(field)) {
                                val k = o.getString(field)
                                if (tensorMap.containsKey(k)) neededKeys.add(k) else missing.add(k)
                            }
                        }
                    }
                }
            }
            require(missing.isEmpty()) {
                "该 .pth 与标准 RVC v2 ($srTag) 结构不完全一致，缺少权重: ${missing.take(3).joinToString(", ")}"
            }

            // 3. Load only required tensors from ZIP data blobs into float32
            onProgress("正在解压 ${neededKeys.size} 个权重张量 ($srTag)...")
            val loadedFloats = HashMap<String, FloatArray>(neededKeys.size)
            val loadedShapes = HashMap<String, IntArray>(neededKeys.size)
            for (k in neededKeys) {
                val spec = tensorMap[k]!!
                loadedFloats[k] = PyTorchZipReader.readTensorFloats(zf, archivePrefix, spec)
                loadedShapes[k] = spec.shape
            }

            // 4. Create voice directory and pack pre_weights.bin + dec_weights.bin
            val cleanName = rawDisplayName
                .substringAfterLast('/')
                .removeSuffix(".pth")
                .removeSuffix(".PTH")
                .trim()
                .ifEmpty { "RVC角色" }
            val safeId = "v_${System.currentTimeMillis()}_${cleanName.hashCode().toUInt().toString(16)}"
            val voiceDir = File(modelsRoot, "rvc/voices/$safeId").apply { mkdirs() }

            try {
                onProgress("正在生成编码器权重 (rvc_pre)...")
                File(tplDir, "rvc_pre_tpl.onnx").copyTo(File(voiceDir, "rvc_pre_tpl.onnx"), overwrite = true)
                packBin(
                    entries = preList,
                    totalBytes = meta.getInt("pre_total_bytes"),
                    floats = loadedFloats,
                    shapes = loadedShapes,
                    outBin = File(voiceDir, "pre_weights.bin")
                )

                onProgress("正在融合 weight_norm 与亚像素卷积 (rvc_dec NPU)...")
                File(tplDir, "rvc_dec_subpix_T64_tpl.onnx").copyTo(File(voiceDir, "rvc_dec_subpix_T64_tpl.onnx"), overwrite = true)
                packBin(
                    entries = decList,
                    totalBytes = meta.getInt("dec_total_bytes"),
                    floats = loadedFloats,
                    shapes = loadedShapes,
                    outBin = File(voiceDir, "dec_weights.bin")
                )

                val voiceJson = JSONObject().apply {
                    put("id", safeId)
                    put("name", cleanName)
                    put("sr_tag", srTag)
                    put("sampling_rate", samplingRate)
                    put("created_at", System.currentTimeMillis())
                }
                File(voiceDir, "voice.json").writeText(voiceJson.toString(2))

                return RvcVoiceProfile(
                    id = safeId,
                    name = cleanName,
                    preModelFile = File(voiceDir, "rvc_pre_tpl.onnx"),
                    decModelFile = File(voiceDir, "rvc_dec_subpix_T64_tpl.onnx"),
                    samplingRate = samplingRate,
                    isBuiltin = false,
                    voiceDir = voiceDir
                )
            } catch (e: Throwable) {
                voiceDir.deleteRecursively()
                throw e
            }
        }
    }

    private fun detectSrTag(
        ckpt: Map<Any?, Any?>,
        tensorMap: Map<String, PyTorchZipReader.TensorSpec>
    ): String {
        val srObj = ckpt["sr"]
        if (srObj is String) {
            val s = srObj.lowercase(Locale.US)
            if (s.contains("48")) return "48k"
            if (s.contains("40")) return "40k"
            if (s.contains("32")) return "32k"
        }
        val cfg = ckpt["config"] as? List<*>
        if (cfg != null && cfg.isNotEmpty()) {
            val last = cfg.last()
            val srInt = when (last) {
                is Number -> last.toInt()
                is String -> last.replace("k", "000").toIntOrNull() ?: 0
                else -> 0
            }
            when (srInt) {
                48000 -> return "48k"
                40000 -> return "40k"
                32000 -> return "32k"
            }
        }
        // Fallback: inspect dec.ups.0.weight_v (or fused weight) kernel size (48k -> 24, 40k -> 16, 32k -> 20)
        val up0 = (tensorMap["dec.ups.0.weight_v"] ?: tensorMap["dec.ups.0.weight"])?.shape
        val k0 = if (up0 != null && up0.size >= 3) up0[2] else 24
        return when (k0) {
            24 -> "48k"
            16 -> "40k"
            20 -> "32k"
            else -> throw IllegalArgumentException("不支持的 RVC 上采样核尺寸 k0=$k0（仅支持标准 48k / 40k / 32k RVC v2）")
        }
    }

    private fun packBin(
        entries: org.json.JSONArray,
        totalBytes: Int,
        floats: Map<String, FloatArray>,
        shapes: Map<String, IntArray>,
        outBin: File
    ) {
        val items = ArrayList<JSONObject>(entries.length())
        for (i in 0 until entries.length()) items.add(entries.getJSONObject(i))
        items.sortBy { it.getInt("offset") }

        var written = 0
        BufferedOutputStream(FileOutputStream(outBin), 256 * 1024).use { bos ->
            for (e in items) {
                val expectedOffset = e.getInt("offset")
                require(expectedOffset == written) { "权重偏移不连续: expected=$expectedOffset, written=$written" }
                val expectedLength = e.getInt("length")
                val arr: FloatArray = when (val op = e.getString("op")) {
                    "direct" -> floats[e.getString("key")]!!
                    "transpose_2d" -> {
                        val key = e.getString("key")
                        val sh = shapes[key]!!
                        PyTorchZipReader.transpose2d(floats[key]!!, sh[0], sh[1])
                    }
                    "weight_norm" -> {
                        val gk = e.getString("g_key")
                        val vk = e.getString("v_key")
                        val fusedKey = gk.removeSuffix("_g")
                        if (floats.containsKey(gk) && floats.containsKey(vk)) {
                            PyTorchZipReader.fuseWeightNorm(floats[gk]!!, floats[vk]!!, shapes[vk]!!)
                        } else {
                            floats[fusedKey]!!
                        }
                    }
                    "subpix_wn" -> {
                        val gk = e.getString("g_key")
                        val vk = e.getString("v_key")
                        val fusedKey = gk.removeSuffix("_g")
                        val s = e.getInt("s")
                        if (floats.containsKey(gk) && floats.containsKey(vk)) {
                            val vShape = shapes[vk]!!
                            val dw = PyTorchZipReader.fuseWeightNorm(floats[gk]!!, floats[vk]!!, vShape)
                            PyTorchZipReader.packSubPixelWeight(dw, vShape[0], vShape[1], vShape[2], s)
                        } else {
                            val wShape = shapes[fusedKey]!!
                            PyTorchZipReader.packSubPixelWeight(floats[fusedKey]!!, wShape[0], wShape[1], wShape[2], s)
                        }
                    }
                    "subpix_bias" -> {
                        val b = floats[e.getString("key")]!!
                        val s = e.getInt("s")
                        FloatArray(b.size * s) { idx -> b[idx / s] }
                    }
                    "g_emb_row0" -> {
                        val key = e.getString("key")
                        val emb = floats[key]!!
                        val sh = shapes[key]!!
                        val dim = sh[1]
                        emb.copyOfRange(0, dim)
                    }
                    "g_cond" -> {
                        val embKey = e.getString("emb_key")
                        val wKey = e.getString("w_key")
                        val bKey = e.getString("b_key")
                        val emb = floats[embKey]!!
                        val ginDim = shapes[embKey]!![1]
                        val cw = floats[wKey]!!
                        val cb = floats[bKey]!!
                        val outCh = shapes[wKey]!![0]
                        val res = FloatArray(outCh)
                        for (o in 0 until outCh) {
                            var acc = cb[o].toDouble()
                            val rowBase = o * ginDim
                            for (i in 0 until ginDim) {
                                acc += cw[rowBase + i].toDouble() * emb[i].toDouble()
                            }
                            res[o] = acc.toFloat()
                        }
                        res
                    }
                    else -> throw IllegalArgumentException("未知权重映射操作: $op")
                }

                require(arr.size * 4 == expectedLength) {
                    "张量 ${e.getString("name")} 尺寸不匹配: 实际 ${arr.size * 4}B vs 模板 ${expectedLength}B"
                }

                val bb = ByteBuffer.allocate(expectedLength).order(ByteOrder.LITTLE_ENDIAN)
                bb.asFloatBuffer().put(arr)
                bos.write(bb.array())
                written += expectedLength
            }
        }
        require(written == totalBytes) { "写入总字节数不匹配: $written vs $totalBytes" }
    }
}
