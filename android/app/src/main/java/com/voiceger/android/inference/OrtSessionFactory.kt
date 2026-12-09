package com.voiceger.android.inference

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtLoggingLevel
import ai.onnxruntime.OrtSession
import ai.onnxruntime.providers.NNAPIFlags
import android.content.Context
import android.system.Os
import android.util.Log
import java.io.File
import java.util.EnumSet

enum class ComputeBackend(val label: String, val shortLabel: String) {
    NNAPI("通用 NPU (NNAPI)", "NNAPI"),
    CPU("ARM64 CPU (6核)", "CPU"),
    QNN_HTP("骁龙 NPU (QNN HTP)", "骁龙NPU")
}

data class LoadedOrtSession(
    val session: OrtSession,
    val activeBackend: ComputeBackend,
    val note: String
)

object OrtSessionFactory {
    private const val TAG = "VoicegerORT"

    @Volatile
    private var adspConfiguredDir: String? = null

    val env: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }

    /**
     * Points ADSP_LIBRARY_PATH to the imported Snapdragon NPU Skel folder first,
     * followed by nativeLibraryDir and system vendor paths so FastRPC fopen() finds
     * the matching QAIRT 2.45.0 libQnnHtpV*Skel.so cleanly on Android 10-16.
     */
    private fun ensureAdspLibraryPath(context: Context, extraSkelDir: File?) {
        val skelPath = extraSkelDir?.takeIf { it.exists() }?.absolutePath ?: ""
        if (adspConfiguredDir == skelPath && adspConfiguredDir != null) return
        synchronized(this) {
            if (adspConfiguredDir == skelPath && adspConfiguredDir != null) return
            val nativeLibDir = context.applicationInfo.nativeLibraryDir
            val parts = ArrayList<String>()
            if (skelPath.isNotEmpty()) parts.add(skelPath)
            parts.add(nativeLibDir)
            parts.add("/vendor/dsp/cdsp")
            parts.add("/vendor/lib/rfsa/adsp")
            parts.add("/system/lib/rfsa/adsp")
            parts.add("/dsp")
            val adspPath = parts.joinToString(";")
            try {
                Os.setenv("ADSP_LIBRARY_PATH", adspPath, true)
                Log.i(TAG, "Set ADSP_LIBRARY_PATH=$adspPath")
            } catch (e: Throwable) {
                Log.e(TAG, "Failed to set ADSP_LIBRARY_PATH: ${e.message}")
            }
            adspConfiguredDir = skelPath
        }
    }

    fun createSession(
        context: Context,
        modelFile: File,
        preferredBackend: ComputeBackend,
        enableFp16OnHtp: Boolean = true,
        cpuThreads: Int = 6,
        symbolicDims: Map<String, Long> = emptyMap(),
        isStaticGraph: Boolean = false,
        useXnnpack: Boolean = true,
        qnnSkelDir: File? = null,
        requireFullNpu: Boolean = false,
        cacheTag: String = ""
    ): LoadedOrtSession {
        require(modelFile.exists()) { "模型文件不存在: ${modelFile.absolutePath}" }

        // 1. Snapdragon QNN HTP NPU (requires imported Snapdragon NPU Pack or bundled Skels)
        if (preferredBackend == ComputeBackend.QNN_HTP && (isStaticGraph || symbolicDims.isNotEmpty())) {
            ensureAdspLibraryPath(context, qnnSkelDir)
            val cacheDir = File(context.cacheDir, "qnn_htp_cache").apply { mkdirs() }
            val cacheKey = if (symbolicDims.isNotEmpty()) {
                symbolicDims.entries.sortedBy { it.key }.joinToString("_") { "${it.key}_${it.value}" }
            } else {
                "static_v21"
            }
            val tagPart = if (cacheTag.isNotEmpty()) "_$cacheTag" else ""
            val ctxCacheFile = File(cacheDir, "${modelFile.nameWithoutExtension}${tagPart}_${cacheKey}_ctx.onnx")
            val failMarkerFile = File(cacheDir, "${modelFile.nameWithoutExtension}${tagPart}_${cacheKey}.failed")

            if (!failMarkerFile.exists()) {
                try {
                    val nativeLibDir = context.applicationInfo.nativeLibraryDir
                    val htpLib = File(nativeLibDir, "libQnnHtp.so").absolutePath

                    val loadTarget = if (ctxCacheFile.exists() && ctxCacheFile.length() > 0) {
                        Log.i(TAG, "Loading precompiled QNN HTP context cache: ${ctxCacheFile.name}")
                        ctxCacheFile
                    } else {
                        modelFile
                    }

                    val opts = OrtSession.SessionOptions().apply {
                        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                        setSessionLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_INFO)
                        setIntraOpNumThreads(cpuThreads)
                        setInterOpNumThreads(1)

                        for ((dimName, dimVal) in symbolicDims) {
                            setSymbolicDimensionValue(dimName, dimVal)
                        }

                        if (requireFullNpu) {
                            // Fail loudly instead of silently running unsupported nodes on CPU
                            addConfigEntry("session.disable_cpu_ep_fallback", "1")
                        }

                        if (loadTarget == modelFile) {
                            addConfigEntry("ep.context_enable", "1")
                            addConfigEntry("ep.context_file_path", ctxCacheFile.absolutePath)
                        }

                        val qnnOptions = HashMap<String, String>().apply {
                            put("backend_path", htpLib)
                            put("htp_performance_mode", "burst")
                            put("htp_graph_finalization_optimization_mode", "2")
                            if (enableFp16OnHtp) {
                                put("enable_htp_fp16_precision", "1")
                            }
                            put("qnn_context_priority", "high")
                        }
                        addQnn(qnnOptions)
                    }

                    val session = env.createSession(loadTarget.absolutePath, opts)
                    val note = if (loadTarget == ctxCacheFile) "骁龙 HTP(已缓存)" else "骁龙 HTP NPU"
                    Log.i(TAG, "Loaded ${modelFile.name} -> $note")
                    return LoadedOrtSession(session, ComputeBackend.QNN_HTP, note)
                } catch (e: Throwable) {
                    Log.w(TAG, "QNN HTP failed for ${modelFile.name}, caching fallback marker: ${e.message}")
                    runCatching {
                        ctxCacheFile.delete()
                        failMarkerFile.writeText(e.message ?: "failed")
                    }
                }
            } else {
                Log.i(TAG, "Skipping QNN HTP for ${modelFile.name} (cached fallback marker)")
            }
        }

        // 2. Universal Android NNAPI NPU (Dimensity / UNISOC / Exynos / Tensor / Snapdragon)
        if (preferredBackend == ComputeBackend.NNAPI && (isStaticGraph || symbolicDims.isNotEmpty())) {
            try {
                val nnapiOpts = OrtSession.SessionOptions().apply {
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    setIntraOpNumThreads(cpuThreads)
                    setInterOpNumThreads(1)
                    for ((dimName, dimVal) in symbolicDims) {
                        setSymbolicDimensionValue(dimName, dimVal)
                    }
                    if (requireFullNpu) {
                        addConfigEntry("session.disable_cpu_ep_fallback", "1")
                    }
                    addNnapi(EnumSet.of(NNAPIFlags.USE_FP16))
                }
                val session = env.createSession(modelFile.absolutePath, nnapiOpts)
                Log.i(TAG, "Loaded ${modelFile.name} -> 通用 NPU (NNAPI FP16)")
                return LoadedOrtSession(session, ComputeBackend.NNAPI, "通用 NPU(NNAPI)")
            } catch (e: Throwable) {
                Log.w(TAG, "NNAPI failed for ${modelFile.name}, falling back to CPU: ${e.message}")
            }
        }

        // 3. Multi-threaded ARM64 CPU (MLAS INT8 6-core or XNNPACK FP32 6-core)
        val cpuOpts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setInterOpNumThreads(1)
            setMemoryPatternOptimization(true)
            setCPUArenaAllocator(true)
            if (useXnnpack) {
                val xnnOk = runCatching {
                    setIntraOpNumThreads(4)
                    addXnnpack(mapOf("intra_op_num_threads" to cpuThreads.toString()))
                    true
                }.getOrDefault(false)
                if (!xnnOk) setIntraOpNumThreads(cpuThreads)
            } else {
                setIntraOpNumThreads(cpuThreads)
            }
        }
        val session = env.createSession(modelFile.absolutePath, cpuOpts)
        val isInt8Model = modelFile.name.contains("int8", ignoreCase = true) || modelFile.name.startsWith("vec-")
        val note = when {
            useXnnpack -> "CPU XNNPACK(${cpuThreads}核)"
            isInt8Model -> "CPU INT8(${cpuThreads}核)"
            else -> "CPU(${cpuThreads}核)"
        }
        Log.i(TAG, "Loaded ${modelFile.name} -> $note")
        return LoadedOrtSession(session, ComputeBackend.CPU, note)
    }
}
