package com.voiceger.android.inference

import android.app.ActivityManager
import android.content.Context
import android.net.Uri
import android.os.Build
import com.voiceger.android.frontend.TargetLanguage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.util.zip.ZipInputStream

data class ModelFileStatus(
    val relativePath: String,
    val category: String,
    val exists: Boolean,
    val sizeBytes: Long
)

data class DeviceMemoryInfo(
    val totalMb: Long,
    val availMb: Long,
    val appUsedMb: Long,
    val socInfo: String
)

data class OutputAudioItem(
    val file: File,
    val name: String,
    val sizeBytes: Long,
    val lastModified: Long
)

class ModelManager(private val context: Context) {

    companion object {
        const val BUNDLED_ZIP_NAME = "Voiceger-Models-v2.zip"
    }

    val modelsRoot: File
        get() = File(context.getExternalFilesDir(null) ?: context.filesDir, "models").apply {
            mkdirs()
            File(this, "rvc").mkdirs()
            File(this, "tts/presets").mkdirs()
            File(this, "tts/voices").mkdirs()
            File(this, "tts/custom_refs").mkdirs()
            File(this, "tts/frontend/open_jtalk_dic").mkdirs()
        }

    /**
     * Internal app storage directory for Qualcomm Hexagon DSP Skel libraries (read by FastRPC fopen).
     */
    val qnnSkelDir: File
        get() = File(context.filesDir, "qnn_skels").apply { mkdirs() }

    val outputRoot: File
        get() = File(context.getExternalFilesDir(null) ?: context.filesDir, "outputs").apply {
            mkdirs()
        }

    val requiredFiles: List<Pair<String, String>> = listOf(
        "manifest.json" to "Meta",
        "tts/t2s_encoder.onnx" to "TTS",
        "tts/t2s_fsdec.onnx" to "TTS",
        "tts/t2s_sdec_static_int8.onnx" to "TTS",
        "tts/t2s_audio_emb.bin" to "TTS",
        "tts/t2s_pos_pe.bin" to "TTS",
        "tts/vits_pre.onnx" to "TTS",
        "tts/vits_dec_subpix_T48.onnx" to "TTS",
        "tts/cnhubert_int8.onnx" to "TTS",
        "tts/templates/v2/weight_map.json" to "TTS",
        "tts/bert_zh_int8.onnx" to "TTS-ZH",
        "tts/presets/presets.json" to "TTS",
        "tts/frontend/symbols_v2.json" to "Frontend",
        "tts/frontend/zh_pinyin_dict.json" to "Frontend",
        "tts/frontend/opencpop-strict.txt" to "Frontend",
        "tts/frontend/en_cmudict.json" to "Frontend",
        "tts/frontend/bert_vocab.txt" to "Frontend",
        "tts/frontend/open_jtalk_dic/sys.dic" to "Frontend-JA",
        "rvc/vec-768-layer-12.onnx" to "RVC",
        "rvc/rmvpe.onnx" to "RVC",
        "rvc/rvc_pre.onnx" to "RVC",
        "rvc/rvc_dec_subpix_T64.onnx" to "RVC",
        "rvc/mdx_vocal.onnx" to "RVC",
        "rvc/templates/48k/weight_map.json" to "RVC"
    )

    fun inspectModels(): List<ModelFileStatus> {
        val root = modelsRoot
        return requiredFiles.map { (rel, cat) ->
            val f = File(root, rel)
            ModelFileStatus(
                relativePath = rel,
                category = cat,
                exists = f.exists() && f.length() > 0,
                sizeBytes = if (f.exists()) f.length() else 0L
            )
        }
    }

    fun isTtsReady(): Boolean = inspectModels()
        .filter { it.category in setOf("Meta", "TTS", "TTS-ZH", "Frontend", "Frontend-JA") }
        .all { it.exists }

    fun isRvcReady(): Boolean = inspectModels()
        .filter { it.category in setOf("Meta", "RVC") }
        .all { it.exists }

    /**
     * Lists built-in Zundamon plus any user-imported custom RVC v2 (.pth) voices.
     */
    fun listRvcVoices(): List<RvcVoiceProfile> {
        val list = ArrayList<RvcVoiceProfile>()
        val rvcDir = File(modelsRoot, "rvc")
        list.add(
            RvcVoiceProfile(
                id = "zundamon",
                name = "俊达萌 (内置)",
                preModelFile = File(rvcDir, "rvc_pre.onnx"),
                decModelFile = File(rvcDir, "rvc_dec_subpix_T64.onnx"),
                samplingRate = 48000,
                isBuiltin = true
            )
        )
        val voicesRoot = File(rvcDir, "voices")
        val dirs = voicesRoot.listFiles()?.filter { it.isDirectory }?.sortedByDescending { it.lastModified() } ?: emptyList()
        for (dir in dirs) {
            val metaFile = File(dir, "voice.json")
            val preFile = File(dir, "rvc_pre_tpl.onnx")
            val decFile = File(dir, "rvc_dec_subpix_T64_tpl.onnx")
            if (!metaFile.exists() || !preFile.exists() || !decFile.exists()) continue
            runCatching {
                val obj = JSONObject(metaFile.readText())
                list.add(
                    RvcVoiceProfile(
                        id = obj.optString("id", dir.name),
                        name = obj.optString("name", dir.name),
                        preModelFile = preFile,
                        decModelFile = decFile,
                        samplingRate = obj.optInt("sampling_rate", 48000),
                        isBuiltin = false,
                        voiceDir = dir
                    )
                )
            }
        }
        return list
    }

    fun deleteRvcVoice(voiceId: String): Boolean {
        if (voiceId == "zundamon") return false
        val dir = File(modelsRoot, "rvc/voices/$voiceId")
        val ok = if (dir.exists()) dir.deleteRecursively() else false
        // Also remove any QNN HTP context cache compiled for this custom voice
        File(context.cacheDir, "qnn_htp_cache").listFiles()
            ?.filter { it.name.contains("_${voiceId}_") }
            ?.forEach { it.delete() }
        return ok
    }

    /**
     * Lists built-in Zundamon TTS plus any user-imported GPT-SoVITS v2 (.ckpt/.pth) voices.
     */
    fun listTtsVoices(): List<TtsVoiceProfile> {
        val list = ArrayList<TtsVoiceProfile>()
        val builtinTtsDir = File(modelsRoot, "tts")
        list.add(
            TtsVoiceProfile(
                id = "zundamon",
                name = "俊达萌 (内置)",
                isBuiltin = true,
                ttsDir = builtinTtsDir
            )
        )
        val voicesRoot = File(builtinTtsDir, "voices")
        val dirs = voicesRoot.listFiles()?.filter { it.isDirectory }?.sortedByDescending { it.lastModified() } ?: emptyList()
        for (dir in dirs) {
            val metaFile = File(dir, "voice.json")
            val enc = File(dir, "t2s_encoder.onnx")
            val fs = File(dir, "t2s_fsdec.onnx")
            val sd = File(dir, "t2s_sdec_static_int8.onnx")
            val vp = File(dir, "vits_pre.onnx")
            val vd = File(dir, "vits_dec_subpix_T48.onnx")
            if (!metaFile.exists() || !enc.exists() || !fs.exists() || !sd.exists() || !vp.exists() || !vd.exists()) continue
            runCatching {
                val obj = JSONObject(metaFile.readText())
                val defRef = obj.optString("default_ref_id", "").ifEmpty { null }
                list.add(
                    TtsVoiceProfile(
                        id = obj.optString("id", dir.name),
                        name = obj.optString("name", dir.name),
                        isBuiltin = false,
                        ttsDir = dir,
                        defaultRefId = defRef,
                        voiceDir = dir
                    )
                )
            }
        }
        return list
    }

    fun deleteTtsVoice(voiceId: String): Boolean {
        if (voiceId == "zundamon") return false
        val dir = File(modelsRoot, "tts/voices/$voiceId")
        val ok = if (dir.exists()) dir.deleteRecursively() else false
        File(context.cacheDir, "qnn_htp_cache").listFiles()
            ?.filter { it.name.contains("_${voiceId}_") }
            ?.forEach { it.delete() }
        return ok
    }

    fun listCustomTtsRefs(): List<CustomTtsRef> {
        val refsRoot = File(modelsRoot, "tts/custom_refs")
        val dirs = refsRoot.listFiles()?.filter { it.isDirectory }?.sortedByDescending { it.lastModified() } ?: emptyList()
        val list = ArrayList<CustomTtsRef>()
        for (dir in dirs) {
            val metaFile = File(dir, "ref.json")
            val sslFile = File(dir, "ssl.bin")
            val specFile = File(dir, "spec.bin")
            val previewWav = File(dir, "preview.wav")
            if (!metaFile.exists() || !sslFile.exists() || !specFile.exists()) continue
            runCatching {
                val obj = JSONObject(metaFile.readText())
                val sslShapeArr = obj.getJSONArray("ssl_shape")
                val specShapeArr = obj.getJSONArray("spec_shape")
                val langName = obj.optString("ref_lang", TargetLanguage.AUTO.name)
                val lang = runCatching { TargetLanguage.valueOf(langName) }.getOrDefault(TargetLanguage.AUTO)
                list.add(
                    CustomTtsRef(
                        id = obj.optString("id", dir.name),
                        name = obj.optString("name", dir.name),
                        refText = obj.getString("ref_text"),
                        refLanguage = lang,
                        previewWavFile = previewWav,
                        sslFile = sslFile,
                        sslShape = LongArray(sslShapeArr.length()) { sslShapeArr.getLong(it) },
                        referSpecFile = specFile,
                        referSpecShape = LongArray(specShapeArr.length()) { specShapeArr.getLong(it) },
                        refDir = dir,
                        trimVersion = obj.optInt("trim_version", 1)
                    )
                )
            }
        }
        return list
    }

    fun deleteCustomTtsRef(refId: String): Boolean {
        val dir = File(modelsRoot, "tts/custom_refs/$refId")
        return if (dir.exists()) dir.deleteRecursively() else false
    }

    fun listOutputFiles(): List<OutputAudioItem> {
        val files = outputRoot.listFiles()
            ?.filter {
                it.isFile && (
                    it.name.endsWith(".wav", ignoreCase = true) ||
                        it.name.endsWith(".mp3", ignoreCase = true) ||
                        it.name.endsWith(".mid", ignoreCase = true)
                    )
            }
            ?.sortedByDescending { it.lastModified() }
            ?: emptyList()
        return files.map { f ->
            OutputAudioItem(
                file = f,
                name = f.name,
                sizeBytes = f.length(),
                lastModified = f.lastModified()
            )
        }
    }

    fun deleteOutputFile(file: File): Boolean {
        val rootCanonical = outputRoot.canonicalPath + File.separator
        if (!file.canonicalPath.startsWith(rootCanonical)) return false
        return file.delete()
    }

    fun clearAllOutputFiles(): Int {
        var deleted = 0
        outputRoot.listFiles()?.forEach { f ->
            if (f.isFile && f.delete()) deleted++
        }
        return deleted
    }

    /**
     * Checks whether the optional Snapdragon NPU Expansion Pack (Hexagon HTP V68..V81 Skels) is installed.
     */
    fun isSnapdragonNpuPackReady(): Boolean {
        val hasSkels = (qnnSkelDir.listFiles()?.any { it.name.startsWith("libQnnHtpV") && it.name.endsWith("Skel.so") } == true) ||
            (File(context.applicationInfo.nativeLibraryDir).listFiles()?.any { it.name.startsWith("libQnnHtpV") && it.name.endsWith("Skel.so") } == true)
        return hasSkels
    }

    fun hasBundledModelsAsset(): Boolean = runCatching {
        context.assets.list("")?.contains(BUNDLED_ZIP_NAME) == true
    }.getOrDefault(false)

    suspend fun extractBundledModels(
        onProgress: (String) -> Unit
    ): Int = withContext(Dispatchers.IO) {
        context.assets.open(BUNDLED_ZIP_NAME).use { stream ->
            extractZipStream(stream, onProgress)
        }
    }

    /**
     * Imports either a full model pack ZIP or the Snapdragon NPU Expansion Pack ZIP
     * (containing qnn_skels/libQnnHtpV*Skel.so + tts/t2s_sdec_static.onnx).
     */
    suspend fun importModelsZip(
        uri: Uri,
        onProgress: (String) -> Unit
    ): Int = withContext(Dispatchers.IO) {
        val inputStream = context.contentResolver.openInputStream(uri)
            ?: throw IllegalStateException("无法打开所选压缩包")
        inputStream.use { raw ->
            val count = extractZipStream(raw, onProgress)
            // Clear stale QNN fallback markers whenever a pack is freshly imported
            File(context.cacheDir, "qnn_htp_cache").listFiles()
                ?.filter { it.name.endsWith(".failed") }
                ?.forEach { it.delete() }
            count
        }
    }

    private fun extractZipStream(
        raw: InputStream,
        onProgress: (String) -> Unit
    ): Int {
        val root = modelsRoot
        val rootCanonical = root.canonicalPath + File.separator
        val skelRoot = qnnSkelDir
        val skelCanonical = skelRoot.canonicalPath + File.separator
        val buffer = ByteArray(64 * 1024)
        var extractedFiles = 0
        var totalWrittenBytes = 0L

        ZipInputStream(BufferedInputStream(raw, 64 * 1024)).use { zis ->
            while (true) {
                val entry = zis.nextEntry ?: break
                val rawName = entry.name.replace('\\', '/').trimStart('/')
                if (rawName.isEmpty() || rawName.startsWith("__MACOSX/")) {
                    zis.closeEntry()
                    continue
                }

                val relPath = normalizeZipPath(rawName)
                if (relPath.isEmpty()) {
                    zis.closeEntry()
                    continue
                }

                val isSkel = relPath.startsWith("qnn_skels/")
                val outFile = if (isSkel) {
                    File(skelRoot, relPath.removePrefix("qnn_skels/"))
                } else {
                    File(root, relPath)
                }

                val allowedPrefix = if (isSkel) skelCanonical else rootCanonical
                if (!outFile.canonicalPath.startsWith(allowedPrefix)) {
                    zis.closeEntry()
                    continue
                }

                if (entry.isDirectory) {
                    outFile.mkdirs()
                } else {
                    outFile.parentFile?.mkdirs()
                    val displayName = outFile.name
                    onProgress("正在解压第 ${extractedFiles + 1} 个文件: $displayName (${totalWrittenBytes / (1024 * 1024)} MB)...")
                    FileOutputStream(outFile).use { fos ->
                        var lastReport = totalWrittenBytes
                        while (true) {
                            val read = zis.read(buffer)
                            if (read <= 0) break
                            fos.write(buffer, 0, read)
                            totalWrittenBytes += read
                            if (totalWrittenBytes - lastReport >= 32L * 1024 * 1024) {
                                lastReport = totalWrittenBytes
                                onProgress("正在解压: $displayName (已写入 ${totalWrittenBytes / (1024 * 1024)} MB)...")
                            }
                        }
                    }
                    extractedFiles++
                }
                zis.closeEntry()
            }
        }
        require(extractedFiles > 0) { "压缩包内未找到有效模型或 NPU 扩展文件" }
        return extractedFiles
    }

    private fun normalizeZipPath(rawPath: String): String {
        val parts = rawPath.split('/').filter { it.isNotEmpty() && it != "." }
        if (parts.isEmpty()) return ""
        val validRoots = setOf("manifest.json", "tts", "rvc", "qnn_skels")
        if (parts[0] in validRoots) {
            return parts.joinToString("/")
        }
        if (parts.size >= 2 && parts[1] in validRoots) {
            return parts.drop(1).joinToString("/")
        }
        return ""
    }

    fun getMemoryInfo(): DeviceMemoryInfo {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mi = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mi)
        val rt = Runtime.getRuntime()
        val nativeHeapMb = android.os.Debug.getNativeHeapAllocatedSize() / (1024 * 1024)
        val jvmHeapMb = (rt.totalMemory() - rt.freeMemory()) / (1024 * 1024)
        val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL} (${Build.HARDWARE})"
        } else {
            Build.HARDWARE
        }
        return DeviceMemoryInfo(
            totalMb = mi.totalMem / (1024 * 1024),
            availMb = mi.availMem / (1024 * 1024),
            appUsedMb = nativeHeapMb + jvmHeapMb,
            socInfo = soc
        )
    }
}
