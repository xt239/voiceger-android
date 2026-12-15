package com.voiceger.android.inference

import android.util.Half
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.ZipFile
import kotlin.math.sqrt

/**
 * Sandboxed PyTorch ZIP/Pickle tensor reader + shared weight_norm / sub-pixel helpers
 * for on-device RVC (.pth) and GPT-SoVITS (.ckpt / .pth) conversion without Python/PyTorch.
 */
object PyTorchZipReader {

    data class StorageRef(
        val storageType: String, // "HalfStorage", "FloatStorage", "BFloat16Storage", etc.
        val key: String,         // entry name under data/<key>
        val numel: Long
    )

    data class TensorSpec(
        val storage: StorageRef,
        val storageOffset: Int,
        val shape: IntArray
    )

    private class OrderedMapStub : LinkedHashMap<Any?, Any?>()
    private class GenericObjectStub : LinkedHashMap<Any?, Any?>()
    private data class GlobalRef(val module: String, val name: String)
    private object MarkObj

    data class ParsedCheckpoint(
        val rootMap: Map<Any?, Any?>,
        val tensorMap: Map<String, TensorSpec>,
        val archivePrefix: String
    )

    fun openAndParse(
        file: File,
        invalidZipMessage: String = "仅支持标准 PyTorch ZIP 格式模型文件"
    ): Pair<ZipFile, ParsedCheckpoint> {
        val zip = try {
            ZipFile(file)
        } catch (_: Throwable) {
            throw IllegalArgumentException(invalidZipMessage)
        }
        try {
            val entries = zip.entries().toList()
            val pklEntry = entries.firstOrNull { it.name.endsWith("data.pkl") }
                ?: throw IllegalArgumentException("压缩包内缺少 data.pkl，不是标准 PyTorch 权重文件")
            val archivePrefix = pklEntry.name.removeSuffix("data.pkl")
            val pklBytes = zip.getInputStream(pklEntry).use { it.readBytes() }
            val rootObj = SafePickleParser(pklBytes).parse()
            @Suppress("UNCHECKED_CAST")
            val rootMap = rootObj as? Map<Any?, Any?>
                ?: throw IllegalArgumentException("模型顶层结构不是字典，无法识别为 PyTorch 权重")

            val tensorMap = extractTensorMap(rootMap)
            require(tensorMap.isNotEmpty()) { "未解析到任何张量权重" }
            return zip to ParsedCheckpoint(rootMap, tensorMap, archivePrefix)
        } catch (e: Throwable) {
            runCatching { zip.close() }
            throw e
        }
    }

    /**
     * Collects TensorSpecs from ckpt["weight"], ckpt["state_dict"], ckpt["model"], or top-level dict.
     */
    fun extractTensorMap(rootMap: Map<Any?, Any?>): MutableMap<String, TensorSpec> {
        val candidate = (rootMap["weight"] ?: rootMap["state_dict"] ?: rootMap["model"] ?: rootMap) as? Map<Any?, Any?>
            ?: rootMap
        val out = LinkedHashMap<String, TensorSpec>(candidate.size)
        for ((k, v) in candidate) {
            if (k is String && v is TensorSpec) {
                out[k] = v
            }
        }
        if (out.isEmpty() && candidate !== rootMap) {
            for ((k, v) in rootMap) {
                if (k is String && v is TensorSpec) {
                    out[k] = v
                }
            }
        }
        return out
    }

    fun readTensorFloats(zf: ZipFile, archivePrefix: String, spec: TensorSpec): FloatArray {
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

    fun transpose2d(src: FloatArray, rows: Int, cols: Int): FloatArray {
        val dst = FloatArray(rows * cols)
        for (r in 0 until rows) {
            val rOff = r * cols
            for (c in 0 until cols) {
                dst[c * rows + r] = src[rOff + c]
            }
        }
        return dst
    }

    /** PyTorch weight_norm(dim=0): w[d0, ...] = g[d0] * v[d0, ...] / sqrt(sum(v[d0, ...]^2)) */
    fun fuseWeightNorm(g: FloatArray, v: FloatArray, vShape: IntArray): FloatArray {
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
            val gVal = if (g.size == 1) g[0].toDouble() else g[i].toDouble()
            val scale = gVal / sqrt(sumSq + 1e-12)
            for (j in 0 until inner) {
                out[base + j] = (v[base + j].toDouble() * scale).toFloat()
            }
        }
        return out
    }

    /** Exact GeneralSubPixelUpsample1d weight pack matching export_rvc_templates.py / export_tts_templates.py */
    fun packSubPixelWeight(dw: FloatArray, cIn: Int, cOut: Int, k: Int, s: Int): FloatArray {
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
     * Minimal, sandboxed Python Pickle parser (Protocol 2-5) supporting ONLY pure data structures and
     * PyTorch storage/tensor descriptors (NEVER executes arbitrary Python callables).
     */
    class SafePickleParser(private val data: ByteArray) {
        private var pos = 0
        private val stack = ArrayList<Any?>()
        private val memo = HashMap<Int, Any?>()

        fun parse(): Any? {
            while (pos < data.size) {
                val op = readU8()
                when (op) {
                    0x80 -> readU8() // PROTO
                    0x95 -> readI64LE() // FRAME
                    0x2E -> return stack.lastOrNull() // '.' STOP
                    0x28 -> stack.add(MarkObj) // '(' MARK
                    0x7D -> stack.add(LinkedHashMap<Any?, Any?>()) // '}' EMPTY_DICT
                    0x5D -> stack.add(ArrayList<Any?>()) // ']' EMPTY_LIST
                    0x29 -> stack.add(emptyList<Any?>()) // ')' EMPTY_TUPLE
                    0x8F -> stack.add(LinkedHashSet<Any?>()) // EMPTY_SET
                    0x91 -> stack.add(popToMark().toSet()) // FROZENSET
                    0x4E -> stack.add(null) // 'N' NONE
                    0x88 -> stack.add(true) // NEWTRUE
                    0x89 -> stack.add(false) // NEWFALSE
                    0x4B -> stack.add(readU8()) // 'K' BININT1
                    0x4D -> stack.add(readU16LE()) // 'M' BININT2
                    0x4A -> stack.add(readI32LE()) // 'J' BININT
                    0x49 -> { // 'I' INT (text line, incl. 00/01 for bool in proto 0/1)
                        val line = readLineAscii().trim()
                        val v: Any = when (line) {
                            "00" -> false
                            "01" -> true
                            else -> line.toLongOrNull() ?: 0L
                        }
                        stack.add(v)
                    }
                    0x46 -> stack.add(readLineAscii().trim().toDoubleOrNull() ?: 0.0) // 'F' FLOAT
                    0x4C -> stack.add(readLineAscii().trimEnd('L', 'l').trim().toLongOrNull() ?: 0L) // 'L' LONG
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
                    0x8E -> { // BINUNICODE8
                        val len = readI64LE().toInt()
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
                    0x53 -> { // 'S' STRING
                        val raw = readLineAscii()
                        stack.add(raw.trim('\'', '"'))
                    }
                    0x56 -> stack.add(readLineAscii()) // 'V' UNICODE
                    0x42 -> { // 'B' BINBYTES
                        val len = readI32LE()
                        stack.add(readBytes(len))
                    }
                    0x43 -> { // 'C' SHORT_BINBYTES
                        val len = readU8()
                        stack.add(readBytes(len))
                    }
                    0x8D, 0x96 -> { // BINBYTES8 / BYTEARRAY8
                        val len = readI64LE().toInt()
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
                        (stack.lastOrNull() as? MutableList<Any?>)?.add(v)
                    }
                    0x65 -> { // 'e' APPENDS
                        val items = popToMark()
                        @Suppress("UNCHECKED_CAST")
                        (stack.lastOrNull() as? MutableList<Any?>)?.addAll(items)
                    }
                    0x90 -> { // ADDITEMS
                        val items = popToMark()
                        @Suppress("UNCHECKED_CAST")
                        (stack.lastOrNull() as? MutableSet<Any?>)?.addAll(items)
                    }
                    0x73 -> { // 's' SETITEM
                        val v = pop(); val k = pop()
                        @Suppress("UNCHECKED_CAST")
                        (stack.lastOrNull() as? MutableMap<Any?, Any?>)?.set(k, v)
                    }
                    0x75 -> { // 'u' SETITEMS
                        val items = popToMark()
                        @Suppress("UNCHECKED_CAST")
                        val m = stack.lastOrNull() as? MutableMap<Any?, Any?>
                        if (m != null) {
                            var i = 0
                            while (i + 1 < items.size) {
                                m[items[i]] = items[i + 1]
                                i += 2
                            }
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
                    0x51 -> { // 'Q' BINPERSID
                        val pid = pop()
                        stack.add(resolvePersistentId(pid))
                    }
                    0x52 -> { // 'R' REDUCE
                        val args = pop() as? List<*> ?: emptyList<Any?>()
                        val callable = pop()
                        stack.add(safeReduce(callable, args))
                    }
                    0x81 -> { // NEWOBJ
                        val args = pop() as? List<*> ?: emptyList<Any?>()
                        val cls = pop()
                        stack.add(safeNewObj(cls, args))
                    }
                    0x92 -> { // NEWOBJ_EX
                        pop() // kwargs
                        val args = pop() as? List<*> ?: emptyList<Any?>()
                        val cls = pop()
                        stack.add(safeNewObj(cls, args))
                    }
                    0x6F, 0x69 -> { // 'o' OBJ / 'i' INST
                        if (op == 0x69) {
                            readLineAscii(); readLineAscii()
                        }
                        popToMark()
                        stack.add(GenericObjectStub())
                    }
                    0x62 -> { // 'b' BUILD
                        val state = pop()
                        val target = stack.lastOrNull()
                        if (target is MutableMap<*, *> && state is Map<*, *>) {
                            @Suppress("UNCHECKED_CAST")
                            (target as MutableMap<Any?, Any?>).putAll(state)
                        }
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

        private fun safeNewObj(cls: Any?, args: List<*>): Any? {
            val ref = cls as? GlobalRef ?: return GenericObjectStub()
            return when {
                ref.module == "collections" && ref.name == "OrderedDict" -> OrderedMapStub()
                ref.module == "torch" && ref.name == "Size" -> args.firstOrNull() ?: emptyList<Any?>()
                else -> GenericObjectStub()
            }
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
                ref.module == "torch._utils" && (
                    ref.name == "_rebuild_tensor_v2" ||
                        ref.name == "_rebuild_tensor" ||
                        ref.name == "_rebuild_tensor_v3"
                    ) -> {
                    val storage = args.getOrNull(0) as? StorageRef ?: return null
                    val offset = (args.getOrNull(1) as? Number)?.toInt() ?: 0
                    val sizeList = args.getOrNull(2) as? List<*> ?: emptyList<Any?>()
                    val shape = IntArray(sizeList.size) { i -> (sizeList[i] as Number).toInt() }
                    TensorSpec(storage, offset, shape)
                }
                ref.module == "torch._utils" && (
                    ref.name == "_rebuild_parameter" ||
                        ref.name == "_rebuild_parameter_with_state"
                    ) -> {
                    args.getOrNull(0)
                }
                ref.module == "torch" && ref.name == "Size" -> {
                    args.firstOrNull() ?: emptyList<Any?>()
                }
                (ref.module == "builtins" || ref.module == "__builtin__") && (ref.name == "set" || ref.name == "frozenset") -> {
                    (args.firstOrNull() as? Iterable<*>)?.toSet() ?: emptySet<Any?>()
                }
                (ref.module == "builtins" || ref.module == "__builtin__") && ref.name == "slice" -> {
                    args
                }
                else -> GenericObjectStub()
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
