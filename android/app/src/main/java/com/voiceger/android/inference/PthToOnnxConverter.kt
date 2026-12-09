package com.voiceger.android.inference

import android.content.Context
import android.net.Uri
import android.util.Half
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.zip.ZipFile
import kotlin.math.sqrt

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
 *   1. Parses the ZIP + pickle metadata (safe opcode whitelist) to locate all tensor blobs (FP16/FP32/BF16).
 *   2. Validates standard RVC v2 (768-dim, f0=1, 48k/40k/32k).
 *   3. Fuses weight_norm + GeneralSubPixelUpsample1d permutation + g_emb/g_cond into pre_weights.bin & dec_weights.bin
 *      alongside the tiny ~590 KB template ONNX graphs so the imported voice runs 100% on Snapdragon HTP NPU / NNAPI / CPU!
 */
object PthToOnnxConverter {
    private const val TAG = "VoicegerPth"

    private data class StorageRef(
        val storageType: String, // "HalfStorage", "FloatStorage", "BFloat16Storage", etc.
        val key: String,         // entry name under data/<key>
        val numel: Long
    )

    private data class TensorSpec(
        val storage: StorageRef,
        val storageOffset: Int,
        val shape: IntArray
    )

    private class OrderedMapStub : LinkedHashMap<Any?, Any?>()
    private data class GlobalRef(val module: String, val name: String)
    private object MarkObj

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

        val zip = try {
            ZipFile(pthFile)
        } catch (e: Throwable) {
            throw IllegalArgumentException("仅支持标准 PyTorch ZIP 格式的 RVC v2 .pth 模型文件")
        }

        zip.use { zf ->
            val entries = zf.entries().toList()
            val pklEntry = entries.firstOrNull { it.name.endsWith("data.pkl") }
                ?: throw IllegalArgumentException(".pth 压缩包内缺少 data.pkl，不是标准 PyTorch 权重文件")
            val archivePrefix = pklEntry.name.removeSuffix("data.pkl")

            onProgress("正在安全解析 .pth 模型结构...")
            val pklBytes = zf.getInputStream(pklEntry).use { it.readBytes() }
            val rootObj = SafePickleParser(pklBytes).parse()
            @Suppress("UNCHECKED_CAST")
            val ckpt = rootObj as? Map<Any?, Any?>
                ?: throw IllegalArgumentException(".pth 顶层结构不是字典，无法识别为 RVC 权重")

            @Suppress("UNCHECKED_CAST")
            val weights = (ckpt["weight"] ?: ckpt["model"] ?: ckpt) as? Map<Any?, Any?>
                ?: throw IllegalArgumentException(".pth 中未找到 weight 权重表")

            val tensorMap = HashMap<String, TensorSpec>(weights.size)
            for ((k, v) in weights) {
                if (k is String && v is TensorSpec) {
                    tensorMap[k] = v
                }
            }
            require(tensorMap.isNotEmpty()) { ".pth 中未解析到任何张量权重" }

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
                loadedFloats[k] = readTensorFloats(zf, archivePrefix, spec)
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

    private fun detectSrTag(ckpt: Map<Any?, Any?>, tensorMap: Map<String, TensorSpec>): String {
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

    private fun readTensorFloats(zf: ZipFile, archivePrefix: String, spec: TensorSpec): FloatArray {
        val entry = zf.getEntry("${archivePrefix}data/${spec.storage.key}")
            ?: zf.getEntry("data/${spec.storage.key}")
            ?: throw IllegalArgumentException("无法读取权重块 data/${spec.storage.key}")
        val raw = zf.getInputStream(entry).use { it.readBytes() }
        val bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
        var numel = 1
        for (d in spec.shape) numel *= d
        val out = FloatArray(numel)
        when (spec.storage.storageType) {
            "HalfStorage" -> {
                bb.position(spec.storageOffset * 2)
                for (i in 0 until numel) {
                    out[i] = Half.toFloat(bb.short)
                }
            }
            "FloatStorage" -> {
                bb.position(spec.storageOffset * 4)
                for (i in 0 until numel) {
                    out[i] = bb.float
                }
            }
            "BFloat16Storage" -> {
                bb.position(spec.storageOffset * 2)
                for (i in 0 until numel) {
                    val bits = (bb.short.toInt() and 0xFFFF) shl 16
                    out[i] = java.lang.Float.intBitsToFloat(bits)
                }
            }
            "DoubleStorage" -> {
                bb.position(spec.storageOffset * 8)
                for (i in 0 until numel) {
                    out[i] = bb.double.toFloat()
                }
            }
            else -> throw IllegalArgumentException("不支持的张量存储类型: ${spec.storage.storageType}")
        }
        return out
    }

    private fun packBin(
        entries: org.json.JSONArray,
        totalBytes: Int,
        floats: Map<String, FloatArray>,
        shapes: Map<String, IntArray>,
        outBin: File
    ) {
        // Entries are sorted by ascending offset in weight_map.json; write sequentially via BufferedOutputStream
        // to avoid holding a 62 MB byte array in JVM heap.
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
                        val src = floats[key]!!
                        val sh = shapes[key]!!
                        val rows = sh[0]
                        val cols = sh[1]
                        val dst = FloatArray(rows * cols)
                        for (r in 0 until rows) {
                            for (c in 0 until cols) {
                                dst[c * rows + r] = src[r * cols + c]
                            }
                        }
                        dst
                    }
                    "weight_norm" -> {
                        val gk = e.getString("g_key")
                        val vk = e.getString("v_key")
                        val fusedKey = gk.removeSuffix("_g")
                        if (floats.containsKey(gk) && floats.containsKey(vk)) {
                            fuseWeightNorm(floats[gk]!!, floats[vk]!!, shapes[vk]!!)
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
                            val dw = fuseWeightNorm(floats[gk]!!, floats[vk]!!, vShape)
                            packSubPixelWeight(dw, vShape[0], vShape[1], vShape[2], s)
                        } else {
                            val wShape = shapes[fusedKey]!!
                            packSubPixelWeight(floats[fusedKey]!!, wShape[0], wShape[1], wShape[2], s)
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

    /** PyTorch weight_norm(dim=0): w[d0, ...] = g[d0] * v[d0, ...] / sqrt(sum(v[d0, ...]^2)) */
    private fun fuseWeightNorm(g: FloatArray, v: FloatArray, vShape: IntArray): FloatArray {
        val d0 = vShape[0]
        val inner = v.size / d0
        val out = FloatArray(v.size)
        for (i in 0 until d0) {
            val base = i * inner
            var sumSq = 0.0
            for (j in 0 until inner) {
                val x = v[base + j].toDouble()
                sumSq += x * x
            }
            val scale = g[i].toDouble() / sqrt(sumSq + 1e-12)
            for (j in 0 until inner) {
                out[base + j] = (v[base + j].toDouble() * scale).toFloat()
            }
        }
        return out
    }

    /** Exact GeneralSubPixelUpsample1d weight pack matching export_rvc_templates.py */
    private fun packSubPixelWeight(dw: FloatArray, cIn: Int, cOut: Int, k: Int, s: Int): FloatArray {
        val m = (k + s - 1) / s
        val out = FloatArray(cOut * s * cIn * m)
        // dw is [cIn, cOut, k]; target is [cOut, s, cIn, m]
        for (co in 0 until cOut) {
            for (r in 0 until s) {
                val rowIdx = co * s + r
                for (ci in 0 until cIn) {
                    val dstBase = (rowIdx * cIn + ci) * m
                    val srcBase = (ci * cOut + co) * k
                    for (j in 0 until m) {
                        val tap = j * s + r
                        val v = if (tap < k) dw[srcBase + tap] else 0f
                        out[dstBase + (m - 1 - j)] = v
                    }
                }
            }
        }
        return out
    }

    /**
     * Minimal, sandboxed Python Pickle parser (Protocol 2–4) supporting ONLY pure data structures and
     * PyTorch storage/tensor descriptors (NEVER executes arbitrary Python callables).
     */
    private class SafePickleParser(private val data: ByteArray) {
        private var pos = 0
        private val stack = ArrayList<Any?>()
        private val memo = HashMap<Int, Any?>()

        fun parse(): Any? {
            while (pos < data.size) {
                val op = readU8()
                when (op) {
                    0x80 -> readU8() // PROTO
                    0x95 -> readI64LE() // FRAME (skip 8-byte frame length)
                    0x2E -> return stack.lastOrNull() // '.' STOP
                    0x28 -> stack.add(MarkObj) // '(' MARK
                    0x7D -> stack.add(LinkedHashMap<Any?, Any?>()) // '}' EMPTY_DICT
                    0x5D -> stack.add(ArrayList<Any?>()) // ']' EMPTY_LIST
                    0x29 -> stack.add(emptyList<Any?>()) // ')' EMPTY_TUPLE
                    0x4E -> stack.add(null) // 'N' NONE
                    0x88 -> stack.add(true) // NEWTRUE
                    0x89 -> stack.add(false) // NEWFALSE
                    0x4B -> stack.add(readU8()) // 'K' BININT1
                    0x4D -> stack.add(readU16LE()) // 'M' BININT2
                    0x4A -> stack.add(readI32LE()) // 'J' BININT
                    0x8A -> { // LONG1
                        val n = readU8()
                        stack.add(readSignedBigIntLE(n))
                    }
                    0x8B -> { // LONG4
                        val n = readI32LE()
                        stack.add(readSignedBigIntLE(n))
                    }
                    0x47 -> stack.add(readF64BE()) // 'G' BINFLOAT
                    0x58 -> { // 'X' BINUNICODE
                        val len = readI32LE()
                        stack.add(readUtf8(len))
                    }
                    0x8C -> { // SHORT_BINUNICODE
                        val len = readU8()
                        stack.add(readUtf8(len))
                    }
                    0x54 -> { // 'T' BINSTRING
                        val len = readI32LE()
                        stack.add(readUtf8(len))
                    }
                    0x55 -> { // 'U' SHORT_BINSTRING
                        val len = readU8()
                        stack.add(readUtf8(len))
                    }
                    0x42 -> { // 'B' BINBYTES
                        val len = readI32LE()
                        stack.add(readBytes(len))
                    }
                    0x43 -> { // 'C' SHORT_BINBYTES
                        val len = readU8()
                        stack.add(readBytes(len))
                    }
                    0x85 -> stack.add(listOf(pop())) // TUPLE1
                    0x86 -> { // TUPLE2
                        val b = pop(); val a = pop()
                        stack.add(listOf(a, b))
                    }
                    0x87 -> { // TUPLE3
                        val c = pop(); val b = pop(); val a = pop()
                        stack.add(listOf(a, b, c))
                    }
                    0x74 -> stack.add(popToMark()) // 't' TUPLE
                    0x6C -> stack.add(ArrayList(popToMark())) // 'l' LIST
                    0x64 -> { // 'd' DICT
                        val items = popToMark()
                        val map = LinkedHashMap<Any?, Any?>()
                        var i = 0
                        while (i + 1 < items.size) {
                            map[items[i]] = items[i + 1]
                            i += 2
                        }
                        stack.add(map)
                    }
                    0x71 -> memo[readU8()] = stack.lastOrNull() // 'q' BINPUT
                    0x72 -> memo[readI32LE()] = stack.lastOrNull() // 'r' LONG_BINPUT
                    0x94 -> memo[memo.size] = stack.lastOrNull() // MEMOIZE
                    0x68 -> stack.add(memo[readU8()]) // 'h' BINGET
                    0x6A -> stack.add(memo[readI32LE()]) // 'j' LONG_BINGET
                    0x61 -> { // 'a' APPEND
                        val v = pop()
                        @Suppress("UNCHECKED_CAST")
                        (stack.last() as MutableList<Any?>).add(v)
                    }
                    0x65 -> { // 'e' APPENDS
                        val items = popToMark()
                        @Suppress("UNCHECKED_CAST")
                        (stack.last() as MutableList<Any?>).addAll(items)
                    }
                    0x73 -> { // 's' SETITEM
                        val v = pop(); val k = pop()
                        @Suppress("UNCHECKED_CAST")
                        (stack.last() as MutableMap<Any?, Any?>)[k] = v
                    }
                    0x75 -> { // 'u' SETITEMS
                        val items = popToMark()
                        @Suppress("UNCHECKED_CAST")
                        val m = stack.last() as MutableMap<Any?, Any?>
                        var i = 0
                        while (i + 1 < items.size) {
                            m[items[i]] = items[i + 1]
                            i += 2
                        }
                    }
                    0x63 -> { // 'c' GLOBAL
                        val mod = readLineAscii()
                        val name = readLineAscii()
                        stack.add(GlobalRef(mod, name))
                    }
                    0x93 -> { // STACK_GLOBAL
                        val name = pop().toString()
                        val mod = pop().toString()
                        stack.add(GlobalRef(mod, name))
                    }
                    0x51 -> { // 'Q' BINPERSID -> PyTorch persistent_load tuple: ("storage", GlobalRef("torch", "HalfStorage"), "0", "cpu", 12345)
                        val pid = pop()
                        stack.add(resolvePersistentId(pid))
                    }
                    0x52 -> { // 'R' REDUCE
                        val args = pop() as? List<*> ?: emptyList<Any?>()
                        val callable = pop()
                        stack.add(safeReduce(callable, args))
                    }
                    0x62 -> { // 'b' BUILD
                        pop() // ignore state dict for stubbed non-tensor objects
                    }
                    0x30 -> pop() // '0' POP
                    0x31 -> popToMark() // '1' POP_MARK
                    0x32 -> stack.add(stack.last()) // '2' DUP
                    else -> throw IllegalArgumentException("遇到未支持的 Pickle 操作码: 0x${op.toString(16)} @ pos=${pos - 1}")
                }
            }
            return stack.lastOrNull()
        }

        private fun resolvePersistentId(pid: Any?): Any? {
            val list = pid as? List<*> ?: return pid
            if (list.size >= 5 && list[0] == "storage") {
                val typeRef = list[1]
                val typeName = when (typeRef) {
                    is GlobalRef -> typeRef.name
                    else -> typeRef?.toString() ?: "FloatStorage"
                }
                val key = list[2].toString()
                val numel = (list[4] as? Number)?.toLong() ?: 0L
                return StorageRef(typeName, key, numel)
            }
            return pid
        }

        private fun safeReduce(callable: Any?, args: List<*>): Any? {
            val ref = callable as? GlobalRef ?: return null
            return when {
                ref.module == "collections" && ref.name == "OrderedDict" -> {
                    val m = OrderedMapStub()
                    val initItems = args.firstOrNull() as? List<*>
                    if (initItems != null) {
                        for (pair in initItems) {
                            val p = pair as? List<*>
                            if (p != null && p.size >= 2) m[p[0]] = p[1]
                        }
                    }
                    m
                }
                ref.module == "torch._utils" && (ref.name == "_rebuild_tensor_v2" || ref.name == "_rebuild_tensor") -> {
                    val storage = args.getOrNull(0) as? StorageRef ?: return null
                    val offset = (args.getOrNull(1) as? Number)?.toInt() ?: 0
                    val sizeList = args.getOrNull(2) as? List<*> ?: emptyList<Any?>()
                    val shape = IntArray(sizeList.size) { i -> (sizeList[i] as Number).toInt() }
                    TensorSpec(storage, offset, shape)
                }
                else -> null
            }
        }

        private fun pop(): Any? = stack.removeAt(stack.size - 1)

        private fun popToMark(): List<Any?> {
            var idx = stack.size - 1
            while (idx >= 0 && stack[idx] !== MarkObj) idx--
            require(idx >= 0) { "Pickle 栈缺少 MARK 标记" }
            val result = ArrayList<Any?>(stack.size - idx - 1)
            for (i in idx + 1 until stack.size) result.add(stack[i])
            while (stack.size > idx) stack.removeAt(stack.size - 1)
            return result
        }

        private fun readU8(): Int = data[pos++].toInt() and 0xFF
        private fun readU16LE(): Int {
            val v = (data[pos].toInt() and 0xFF) or ((data[pos + 1].toInt() and 0xFF) shl 8)
            pos += 2
            return v
        }
        private fun readI32LE(): Int {
            val v = ByteBuffer.wrap(data, pos, 4).order(ByteOrder.LITTLE_ENDIAN).int
            pos += 4
            return v
        }
        private fun readI64LE(): Long {
            val v = ByteBuffer.wrap(data, pos, 8).order(ByteOrder.LITTLE_ENDIAN).long
            pos += 8
            return v
        }
        private fun readF64BE(): Double {
            val v = ByteBuffer.wrap(data, pos, 8).order(ByteOrder.BIG_ENDIAN).double
            pos += 8
            return v
        }
        private fun readSignedBigIntLE(n: Int): Long {
            if (n == 0) return 0L
            var res = 0L
            for (i in 0 until n) {
                res = res or ((data[pos + i].toLong() and 0xFFL) shl (8 * i))
            }
            if ((data[pos + n - 1].toInt() and 0x80) != 0 && n < 8) {
                res = res or (-1L shl (8 * n))
            }
            pos += n
            return res
        }
        private fun readUtf8(len: Int): String {
            val s = String(data, pos, len, Charsets.UTF_8)
            pos += len
            return s
        }
        private fun readBytes(len: Int): ByteArray {
            val out = data.copyOfRange(pos, pos + len)
            pos += len
            return out
        }
        private fun readLineAscii(): String {
            val start = pos
            while (pos < data.size && data[pos].toInt() != 0x0A) pos++
            val end = if (pos > start && data[pos - 1].toInt() == 0x0D) pos - 1 else pos
            val s = String(data, start, end - start, Charsets.US_ASCII)
            if (pos < data.size && data[pos].toInt() == 0x0A) pos++
            return s
        }
    }
}
