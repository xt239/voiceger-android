package com.voiceger.android.ui

import android.app.Application
import android.media.MediaPlayer
import android.net.Uri
import android.os.Build
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.voiceger.android.audio.AudioIO
import com.voiceger.android.audio.SimpleMicRecorder
import com.voiceger.android.audio.VocalMidiExporter
import com.voiceger.android.frontend.TargetLanguage
import com.voiceger.android.inference.ComputeBackend
import com.voiceger.android.inference.CustomTtsRef
import com.voiceger.android.inference.DeviceMemoryInfo
import com.voiceger.android.inference.EmotionPreset
import com.voiceger.android.inference.GptSovitsToOnnxConverter
import com.voiceger.android.inference.ModelFileStatus
import com.voiceger.android.inference.ModelManager
import com.voiceger.android.inference.OutputAudioItem
import com.voiceger.android.inference.PthToOnnxConverter
import com.voiceger.android.inference.RvcEngine
import com.voiceger.android.inference.RvcParams
import com.voiceger.android.inference.RvcVoiceProfile
import com.voiceger.android.inference.TtsEngine
import com.voiceger.android.inference.TtsParams
import com.voiceger.android.inference.TtsReferenceExtractor
import com.voiceger.android.inference.TtsVoiceProfile
import com.voiceger.android.inference.VocalSeparatorEngine
import com.voiceger.android.nativebridge.NativeBridge
import kotlin.math.roundToInt
import kotlin.math.sqrt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

enum class ActiveEngine { NONE, TTS, RVC }

data class BenchmarkItemReport(
    val title: String,
    val score: Int,
    val headline: String,
    val detail: String,
    val backendTag: String,
    val loadMs: Long,
    val inferMs: Long
)

data class BenchmarkReport(
    val timestampLabel: String,
    val deviceName: String,
    val socInfo: String,
    val androidVersion: String,
    val backend: ComputeBackend,
    val totalScore: Int,
    val rankLabel: String,
    val items: List<BenchmarkItemReport>,
    val shareText: String
)

data class VoicegerUiState(
    val selectedTab: Int = 0,
    val backend: ComputeBackend = ComputeBackend.NNAPI,
    val activeEngine: ActiveEngine = ActiveEngine.NONE,
    val isBusy: Boolean = false,
    val statusMessage: String = "就绪",
    val errorMessage: String? = null,

    // TTS state
    val ttsVoices: List<TtsVoiceProfile> = emptyList(),
    val selectedTtsVoiceId: String = "zundamon",
    val presets: List<EmotionPreset> = emptyList(),
    val customTtsRefs: List<CustomTtsRef> = emptyList(),
    val selectedRefId: String = "preset:neutral",
    val selectedEmotionId: String = "neutral",
    val targetLanguage: TargetLanguage = TargetLanguage.AUTO,
    val inputText: String = "こんにちは、ずんだもんなのだ！你好，欢迎使用 Voiceger 本地语音合成！Hello Zundamon!",
    val temperature: Float = 1.0f,
    val topK: Int = 15,
    val topP: Float = 1.0f,
    val repetitionPenalty: Float = 1.35f,
    val ttsOutputFile: File? = null,
    val ttsMetrics: String = "",

    // RVC state
    val rvcVoices: List<RvcVoiceProfile> = emptyList(),
    val selectedRvcVoiceId: String = "zundamon",
    val rvcInputUri: Uri? = null,
    val rvcInputName: String = "未选择媒体（支持音频、视频提取音轨或现场录音）",
    val isRecordingMic: Boolean = false,
    val f0UpKey: Int = 0,
    val autoPitchShift: Boolean = false,    // Experimental, default OFF
    val extractVocals: Boolean = false,     // Experimental MDX-Net vocal extraction, default OFF
    val remixInstrumental: Boolean = true,  // Sub-option: mix converted vocals back with original BGM
    val protect: Float = 0.33f,
    val rmsMixRate: Float = 0.25f,
    val filterRadius: Int = 3,
    val rvcOutputFile: File? = null,
    val rvcMetrics: String = "",
    val midiAutoBpm: Boolean = true,
    val midiBpm: Int = 120,
    val midiIncludePitchBend: Boolean = false,
    val rvcMidiFile: File? = null,
    val rvcMidiMetrics: String = "",

    // Playback
    val playingPath: String? = null,

    // Models & Memory
    val modelsRootPath: String = "",
    val modelStatuses: List<ModelFileStatus> = emptyList(),
    val outputFiles: List<OutputAudioItem> = emptyList(),
    val ttsReady: Boolean = false,
    val rvcReady: Boolean = false,
    val snapdragonNpuReady: Boolean = false,
    val memInfo: DeviceMemoryInfo? = null,

    // Benchmark state
    val benchIncludeTts: Boolean = true,
    val benchIncludeRvc: Boolean = true,
    val benchIncludeMdx: Boolean = true,
    val benchReport: BenchmarkReport? = null,
    val benchHistory: List<BenchmarkReport> = emptyList()
)

class VoicegerViewModel(application: Application) : AndroidViewModel(application) {

    private val modelManager = ModelManager(application)
    private val ttsEngine = TtsEngine(application, modelManager.modelsRoot, modelManager.qnnSkelDir)
    private val rvcEngine = RvcEngine(application, modelManager.modelsRoot, modelManager.qnnSkelDir)
    private val vocalSeparator = VocalSeparatorEngine(application, modelManager.modelsRoot, modelManager.qnnSkelDir)
    private val micRecorder = SimpleMicRecorder()
    private var mediaPlayer: MediaPlayer? = null

    private val _uiState = MutableStateFlow(VoicegerUiState())
    val uiState: StateFlow<VoicegerUiState> = _uiState.asStateFlow()

    init {
        refreshSystemStatus()
        if (_uiState.value.snapdragonNpuReady && isQualcommDevice()) {
            _uiState.update { it.copy(backend = ComputeBackend.QNN_HTP) }
        }
        if ((!modelManager.isTtsReady() || !modelManager.isRvcReady()) && modelManager.hasBundledModelsAsset()) {
            autoExtractBundledModels()
        }
    }

    private fun isQualcommDevice(): Boolean {
        val hw = Build.HARDWARE.lowercase(Locale.US)
        val board = Build.BOARD.lowercase(Locale.US)
        val socMfg = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MANUFACTURER.lowercase(Locale.US) else ""
        val socModel = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL.lowercase(Locale.US) else ""
        return hw.contains("qcom") || board.contains("qcom") || socMfg.contains("qualcomm") || socMfg.contains("qti") ||
            socModel.startsWith("sm") || socModel.startsWith("sdm") || socModel.startsWith("qcs")
    }

    private fun autoExtractBundledModels() {
        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isBusy = true,
                    errorMessage = null,
                    statusMessage = "首次启动：正在自动解压内置模型包（仅需约 15 秒）..."
                )
            }
            try {
                val count = modelManager.extractBundledModels { msg ->
                    _uiState.update { it.copy(statusMessage = "首次初始化：$msg") }
                }
                refreshSystemStatus()
                _uiState.update {
                    it.copy(
                        isBusy = false,
                        statusMessage = "内置模型包初始化完成（共 $count 个文件），可立即离线使用！",
                        memInfo = modelManager.getMemoryInfo()
                    )
                }
            } catch (e: Throwable) {
                refreshSystemStatus()
                _uiState.update {
                    it.copy(
                        isBusy = false,
                        errorMessage = "内置模型自动解压失败（请检查手机剩余空间 ≥ 2.5GB）: ${e.message}",
                        statusMessage = "初始化失败"
                    )
                }
            }
        }
    }

    fun refreshSystemStatus() {
        val statuses = modelManager.inspectModels()
        val presets = runCatching { ttsEngine.loadPresetsOnly() }.getOrDefault(emptyList())
        val ttsVoices = modelManager.listTtsVoices()
        val customRefs = modelManager.listCustomTtsRefs()
        val qnnReady = modelManager.isSnapdragonNpuPackReady()
        val voices = modelManager.listRvcVoices()
        val outputs = modelManager.listOutputFiles()
        _uiState.update { cur ->
            val validVoiceId = if (voices.any { it.id == cur.selectedRvcVoiceId }) cur.selectedRvcVoiceId else "zundamon"
            val validTtsVoiceId = if (ttsVoices.any { it.id == cur.selectedTtsVoiceId }) cur.selectedTtsVoiceId else "zundamon"
            val validRefId = when {
                cur.selectedRefId.startsWith("custom:") -> {
                    val cid = cur.selectedRefId.removePrefix("custom:")
                    if (customRefs.any { it.id == cid }) cur.selectedRefId else "preset:neutral"
                }
                cur.selectedRefId.startsWith("preset:") -> cur.selectedRefId
                else -> "preset:${cur.selectedEmotionId}"
            }
            cur.copy(
                modelsRootPath = modelManager.modelsRoot.absolutePath,
                modelStatuses = statuses,
                ttsVoices = ttsVoices,
                selectedTtsVoiceId = validTtsVoiceId,
                customTtsRefs = customRefs,
                selectedRefId = validRefId,
                rvcVoices = voices,
                selectedRvcVoiceId = validVoiceId,
                outputFiles = outputs,
                ttsReady = modelManager.isTtsReady(),
                rvcReady = modelManager.isRvcReady(),
                snapdragonNpuReady = qnnReady,
                presets = presets,
                memInfo = modelManager.getMemoryInfo()
            )
        }
    }

    fun selectTab(tab: Int) = _uiState.update { it.copy(selectedTab = tab, errorMessage = null) }

    fun setBackend(b: ComputeBackend) {
        if (b == ComputeBackend.QNN_HTP && !_uiState.value.snapdragonNpuReady) {
            _uiState.update {
                it.copy(errorMessage = "请先到「模型与设备」页导入「骁龙 NPU 扩展包 (Voiceger-Snapdragon-NPU-Pack.zip)」")
            }
            return
        }
        _uiState.update { it.copy(backend = b, errorMessage = null) }
    }

    fun cycleBackend() {
        val state = _uiState.value
        val available = if (state.snapdragonNpuReady) {
            listOf(ComputeBackend.QNN_HTP, ComputeBackend.NNAPI, ComputeBackend.CPU)
        } else {
            listOf(ComputeBackend.NNAPI, ComputeBackend.CPU)
        }
        val nextIdx = (available.indexOf(state.backend) + 1) % available.size
        _uiState.update { it.copy(backend = available[nextIdx], errorMessage = null) }
    }

    fun selectTtsVoice(voiceId: String) {
        val cur = _uiState.value
        val voice = cur.ttsVoices.firstOrNull { it.id == voiceId }
        val nextRefId = if (voice?.defaultRefId != null && cur.customTtsRefs.any { it.id == voice.defaultRefId }) {
            "custom:${voice.defaultRefId}"
        } else {
            cur.selectedRefId
        }
        _uiState.update {
            it.copy(
                selectedTtsVoiceId = voiceId,
                selectedRefId = nextRefId,
                errorMessage = null
            )
        }
    }

    fun selectTtsRef(refId: String) {
        val emoId = if (refId.startsWith("preset:")) refId.removePrefix("preset:") else _uiState.value.selectedEmotionId
        _uiState.update { it.copy(selectedRefId = refId, selectedEmotionId = emoId, errorMessage = null) }
    }

    fun setEmotion(id: String) = selectTtsRef("preset:$id")

    fun createCustomTtsRef(
        audioUri: Uri,
        refName: String,
        refText: String,
        refLang: TargetLanguage
    ) {
        if (_uiState.value.isBusy) return
        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isBusy = true,
                    errorMessage = null,
                    statusMessage = "正在提取零样本参考音色特征..."
                )
            }
            try {
                val ref = TtsReferenceExtractor.createCustomReference(
                    context = getApplication(),
                    audioUri = audioUri,
                    refName = refName,
                    refText = refText,
                    refLang = refLang,
                    modelsRoot = modelManager.modelsRoot,
                    onProgress = { msg -> _uiState.update { it.copy(statusMessage = msg) } }
                )
                val refs = modelManager.listCustomTtsRefs()
                _uiState.update {
                    it.copy(
                        isBusy = false,
                        customTtsRefs = refs,
                        selectedRefId = "custom:${ref.id}",
                        statusMessage = "已添加自定义参考音色「${ref.name}」，可立即克隆朗读！",
                        memInfo = modelManager.getMemoryInfo()
                    )
                }
            } catch (e: Throwable) {
                _uiState.update {
                    it.copy(
                        isBusy = false,
                        errorMessage = "提取参考音频失败: ${e.message}",
                        statusMessage = "提取失败"
                    )
                }
            }
        }
    }

    fun deleteCustomTtsRef(refId: String) {
        if (_uiState.value.isBusy) return
        val cur = _uiState.value
        val target = cur.customTtsRefs.firstOrNull { it.id == refId }
        if (target != null && cur.playingPath == target.previewWavFile.absolutePath) {
            stopPlayback()
        }
        modelManager.deleteCustomTtsRef(refId)
        val refs = modelManager.listCustomTtsRefs()
        _uiState.update { s ->
            val nextRef = if (s.selectedRefId == "custom:$refId") "preset:neutral" else s.selectedRefId
            s.copy(
                customTtsRefs = refs,
                selectedRefId = nextRef,
                statusMessage = "已删除自定义参考音色"
            )
        }
    }

    fun importTtsVoice(
        ckptUri: Uri?,
        pthUri: Uri?,
        voiceName: String,
        refAudioUri: Uri?,
        refText: String,
        refLang: TargetLanguage
    ) {
        if (_uiState.value.isBusy) return
        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isBusy = true,
                    errorMessage = null,
                    statusMessage = "开始本地转换 GPT-SoVITS v2 角色..."
                )
            }
            try {
                if (ttsEngine.isLoaded) {
                    withContext(Dispatchers.IO) { ttsEngine.release() }
                }
                val voice = GptSovitsToOnnxConverter.convertToVoice(
                    context = getApplication(),
                    ckptUri = ckptUri,
                    pthUri = pthUri,
                    voiceName = voiceName,
                    refAudioUri = refAudioUri,
                    refText = refText,
                    refLang = refLang,
                    modelsRoot = modelManager.modelsRoot,
                    onProgress = { msg -> _uiState.update { it.copy(statusMessage = msg) } }
                )
                val voices = modelManager.listTtsVoices()
                val refs = modelManager.listCustomTtsRefs()
                _uiState.update { cur ->
                    cur.copy(
                        isBusy = false,
                        ttsVoices = voices,
                        customTtsRefs = refs,
                        selectedTtsVoiceId = voice.id,
                        selectedRefId = if (voice.defaultRefId != null) "custom:${voice.defaultRefId}" else cur.selectedRefId,
                        statusMessage = "已成功导入 TTS 角色「${voice.name}」(NPU 声码器就绪)！",
                        memInfo = modelManager.getMemoryInfo()
                    )
                }
            } catch (e: Throwable) {
                _uiState.update {
                    it.copy(
                        isBusy = false,
                        errorMessage = "导入 GPT-SoVITS 失败: ${e.message}",
                        statusMessage = "导入失败"
                    )
                }
            }
        }
    }

    fun deleteTtsVoice(voiceId: String) {
        if (_uiState.value.isBusy || voiceId == "zundamon") return
        viewModelScope.launch {
            withContext(Dispatchers.IO) {
                ttsEngine.release()
                modelManager.deleteTtsVoice(voiceId)
            }
            val voices = modelManager.listTtsVoices()
            _uiState.update { cur ->
                cur.copy(
                    ttsVoices = voices,
                    selectedTtsVoiceId = if (cur.selectedTtsVoiceId == voiceId) "zundamon" else cur.selectedTtsVoiceId,
                    statusMessage = "已删除自定义 TTS 角色及其 NPU 缓存",
                    memInfo = modelManager.getMemoryInfo()
                )
            }
        }
    }
    fun setLanguage(lang: TargetLanguage) = _uiState.update { it.copy(targetLanguage = lang) }
    fun setInputText(txt: String) = _uiState.update { it.copy(inputText = txt) }
    fun setTemperature(v: Float) = _uiState.update { it.copy(temperature = v) }
    fun setTopK(v: Int) = _uiState.update { it.copy(topK = v) }
    fun setTopP(v: Float) = _uiState.update { it.copy(topP = v) }
    fun setRepetitionPenalty(v: Float) = _uiState.update { it.copy(repetitionPenalty = v) }

    fun setF0UpKey(v: Int) = _uiState.update { it.copy(f0UpKey = v) }
    fun setAutoPitchShift(enabled: Boolean) = _uiState.update { it.copy(autoPitchShift = enabled) }
    fun setExtractVocals(enabled: Boolean) = _uiState.update { it.copy(extractVocals = enabled) }
    fun setRemixInstrumental(enabled: Boolean) = _uiState.update { it.copy(remixInstrumental = enabled) }
    fun selectRvcVoice(voiceId: String) = _uiState.update { it.copy(selectedRvcVoiceId = voiceId, errorMessage = null) }

    fun importRvcPth(uri: Uri, displayName: String) {
        if (_uiState.value.isBusy) return
        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isBusy = true,
                    errorMessage = null,
                    statusMessage = "开始本地转换 RVC .pth 模型..."
                )
            }
            try {
                val voice = PthToOnnxConverter.convertUriToVoice(
                    context = getApplication(),
                    uri = uri,
                    displayName = displayName,
                    modelsRoot = modelManager.modelsRoot,
                    onProgress = { msg -> _uiState.update { it.copy(statusMessage = msg) } }
                )
                val voices = modelManager.listRvcVoices()
                _uiState.update {
                    it.copy(
                        isBusy = false,
                        rvcVoices = voices,
                        selectedRvcVoiceId = voice.id,
                        statusMessage = "已成功导入角色「${voice.name}」(${voice.samplingRate / 1000}k NPU 就绪)！",
                        memInfo = modelManager.getMemoryInfo()
                    )
                }
            } catch (e: Throwable) {
                _uiState.update {
                    it.copy(
                        isBusy = false,
                        errorMessage = "导入 .pth 失败: ${e.message}",
                        statusMessage = "导入失败"
                    )
                }
            }
        }
    }

    fun deleteRvcVoice(voiceId: String) {
        if (_uiState.value.isBusy || voiceId == "zundamon") return
        viewModelScope.launch {
            withContext(Dispatchers.IO) {
                rvcEngine.release()
                modelManager.deleteRvcVoice(voiceId)
            }
            val voices = modelManager.listRvcVoices()
            _uiState.update { cur ->
                cur.copy(
                    rvcVoices = voices,
                    selectedRvcVoiceId = if (cur.selectedRvcVoiceId == voiceId) "zundamon" else cur.selectedRvcVoiceId,
                    statusMessage = "已删除自定义 RVC 角色及其 NPU 缓存",
                    memInfo = modelManager.getMemoryInfo()
                )
            }
        }
    }

    fun deleteOutputFile(file: File) {
        if (_uiState.value.playingPath == file.absolutePath) {
            stopPlayback()
        }
        modelManager.deleteOutputFile(file)
        val outputs = modelManager.listOutputFiles()
        _uiState.update { cur ->
            cur.copy(
                outputFiles = outputs,
                ttsOutputFile = if (cur.ttsOutputFile?.absolutePath == file.absolutePath) null else cur.ttsOutputFile,
                rvcOutputFile = if (cur.rvcOutputFile?.absolutePath == file.absolutePath) null else cur.rvcOutputFile,
                rvcMidiFile = if (cur.rvcMidiFile?.absolutePath == file.absolutePath) null else cur.rvcMidiFile,
                statusMessage = "已删除 ${file.name}"
            )
        }
    }

    fun clearAllOutputFiles() {
        stopPlayback()
        val count = modelManager.clearAllOutputFiles()
        _uiState.update { cur ->
            cur.copy(
                outputFiles = emptyList(),
                ttsOutputFile = null,
                rvcOutputFile = null,
                rvcMidiFile = null,
                statusMessage = "已清空全部导出音频（共 $count 个文件）"
            )
        }
    }
    fun setProtect(v: Float) = _uiState.update { it.copy(protect = v) }
    fun setRmsMixRate(v: Float) = _uiState.update { it.copy(rmsMixRate = v) }
    fun setFilterRadius(v: Int) = _uiState.update { it.copy(filterRadius = v) }
    fun setMidiAutoBpm(enabled: Boolean) = _uiState.update { it.copy(midiAutoBpm = enabled) }
    fun setMidiBpm(bpm: Int) = _uiState.update { it.copy(midiBpm = bpm.coerceIn(60, 200)) }
    fun setMidiIncludePitchBend(enabled: Boolean) = _uiState.update { it.copy(midiIncludePitchBend = enabled) }

    fun setBenchIncludeTts(v: Boolean) = _uiState.update { it.copy(benchIncludeTts = v) }
    fun setBenchIncludeRvc(v: Boolean) = _uiState.update { it.copy(benchIncludeRvc = v) }
    fun setBenchIncludeMdx(v: Boolean) = _uiState.update { it.copy(benchIncludeMdx = v) }
    fun clearBenchHistory() = _uiState.update { it.copy(benchReport = null, benchHistory = emptyList()) }

    fun setRvcInputAudio(uri: Uri, displayName: String, fromVideo: Boolean = false) {
        val prefix = if (fromVideo) "视频提取音轨: " else "音频文件: "
        _uiState.update { it.copy(rvcInputUri = uri, rvcInputName = "$prefix$displayName", errorMessage = null) }
    }

    fun toggleMicRecording() {
        val cur = _uiState.value
        if (!cur.isRecordingMic) {
            val started = micRecorder.start(16000)
            if (started) {
                _uiState.update { it.copy(isRecordingMic = true, statusMessage = "正在录音（16kHz）...") }
            } else {
                _uiState.update { it.copy(errorMessage = "无法启动麦克风录音，请授予录音权限") }
            }
        } else {
            val dest = File(modelManager.outputRoot, "mic_${timestamp()}.wav")
            val saved = micRecorder.stopAndSaveWav(dest, 16000)
            if (saved != null) {
                _uiState.update {
                    it.copy(
                        isRecordingMic = false,
                        rvcInputUri = Uri.fromFile(saved),
                        rvcInputName = "麦克风录音: ${saved.name}",
                        outputFiles = modelManager.listOutputFiles(),
                        statusMessage = "录音已保存"
                    )
                }
            } else {
                _uiState.update { it.copy(isRecordingMic = false, statusMessage = "录音过短，已取消") }
            }
        }
    }

    fun releaseAllEngines() {
        stopPlayback()
        ttsEngine.release()
        rvcEngine.release()
        System.gc()
        _uiState.update {
            it.copy(
                activeEngine = ActiveEngine.NONE,
                statusMessage = "已释放全部模型内存",
                memInfo = modelManager.getMemoryInfo()
            )
        }
    }

    fun importModelsZip(uri: Uri) {
        if (_uiState.value.isBusy) return
        viewModelScope.launch {
            stopPlayback()
            ttsEngine.release()
            rvcEngine.release()
            _uiState.update {
                it.copy(
                    isBusy = true,
                    activeEngine = ActiveEngine.NONE,
                    errorMessage = null,
                    statusMessage = "开始解压导入..."
                )
            }
            try {
                val count = modelManager.importModelsZip(uri) { msg ->
                    _uiState.update { it.copy(statusMessage = msg) }
                }
                refreshSystemStatus()
                val qnnNowReady = modelManager.isSnapdragonNpuPackReady()
                _uiState.update {
                    it.copy(
                        isBusy = false,
                        backend = if (qnnNowReady) ComputeBackend.QNN_HTP else it.backend,
                        statusMessage = if (qnnNowReady) {
                            "导入完成（共 $count 个文件），已自动切换至骁龙 NPU 模式！"
                        } else {
                            "导入完成（共解压 $count 个文件）"
                        },
                        memInfo = modelManager.getMemoryInfo()
                    )
                }
            } catch (e: Throwable) {
                refreshSystemStatus()
                _uiState.update {
                    it.copy(
                        isBusy = false,
                        errorMessage = "导入压缩包失败: ${e.message}",
                        statusMessage = "导入失败"
                    )
                }
            }
        }
    }

    fun runTts() {
        val state = _uiState.value
        if (state.isBusy) return
        if (!state.ttsReady) {
            _uiState.update { it.copy(errorMessage = "TTS 模型文件不完整，请先到「模型」页导入模型包") }
            return
        }
        viewModelScope.launch {
            stopPlayback()
            _uiState.update { it.copy(isBusy = true, errorMessage = null, statusMessage = "准备 TTS 引擎...") }
            try {
                if (rvcEngine.isLoaded) {
                    _uiState.update { it.copy(statusMessage = "释放 RVC 模型内存...") }
                    withContext(Dispatchers.IO) { rvcEngine.release() }
                }

                val selectedVoice = state.ttsVoices.firstOrNull { it.id == state.selectedTtsVoiceId }
                    ?: modelManager.listTtsVoices().first()
                val selectedCustomRef = if (state.selectedRefId.startsWith("custom:")) {
                    val cid = state.selectedRefId.removePrefix("custom:")
                    state.customTtsRefs.firstOrNull { it.id == cid }
                } else {
                    null
                }
                val presetEmoId = if (state.selectedRefId.startsWith("preset:")) {
                    state.selectedRefId.removePrefix("preset:")
                } else {
                    state.selectedEmotionId
                }

                val params = TtsParams(
                    emotionId = presetEmoId,
                    customRef = selectedCustomRef,
                    language = state.targetLanguage,
                    temperature = state.temperature,
                    topK = state.topK,
                    topP = state.topP,
                    repetitionPenalty = state.repetitionPenalty
                )
                val result = ttsEngine.synthesize(
                    text = state.inputText,
                    params = params,
                    backend = state.backend,
                    voice = selectedVoice,
                    onProgress = { msg -> _uiState.update { it.copy(statusMessage = msg) } }
                )

                val safeVoiceSlug = selectedVoice.name.replace(Regex("[^a-zA-Z0-9\\u4e00-\\u9fa5_-]"), "").take(16).ifEmpty { "tts" }
                val refSlug = selectedCustomRef?.name?.replace(Regex("[^a-zA-Z0-9\\u4e00-\\u9fa5_-]"), "")?.take(12) ?: presetEmoId
                val outFile = File(modelManager.outputRoot, "tts_${safeVoiceSlug}_${refSlug}_${timestamp()}.wav")
                withContext(Dispatchers.IO) {
                    AudioIO.writeWav16(outFile, result.samples, result.sampleRate)
                }

                val durSec = result.samples.size.toFloat() / result.sampleRate
                val rtf = if (durSec > 0.01f) (result.elapsedMs / 1000.0f) / durSec else 0f
                val metrics = String.format(
                    Locale.US,
                    "时长 %.2fs | 耗时 %.2fs | RTF %.2f | Tokens %d\n%s",
                    durSec, result.elapsedMs / 1000.0f, rtf, result.totalTokens, result.backendSummary
                )

                _uiState.update {
                    it.copy(
                        isBusy = false,
                        activeEngine = ActiveEngine.TTS,
                        ttsOutputFile = outFile,
                        ttsMetrics = metrics,
                        outputFiles = modelManager.listOutputFiles(),
                        statusMessage = "TTS 合成完成",
                        memInfo = modelManager.getMemoryInfo()
                    )
                }
            } catch (e: Throwable) {
                _uiState.update {
                    it.copy(
                        isBusy = false,
                        errorMessage = "TTS 失败: ${e.message}",
                        statusMessage = "合成出错",
                        memInfo = modelManager.getMemoryInfo()
                    )
                }
            }
        }
    }

    fun runRvc() {
        val state = _uiState.value
        if (state.isBusy) return
        if (!state.rvcReady) {
            _uiState.update { it.copy(errorMessage = "RVC 模型文件不完整，请先到「模型」页导入模型包") }
            return
        }
        val uri = state.rvcInputUri
        if (uri == null) {
            _uiState.update { it.copy(errorMessage = "请先选择音频/视频文件或录制人声") }
            return
        }

        viewModelScope.launch {
            stopPlayback()
            _uiState.update { it.copy(isBusy = true, errorMessage = null, statusMessage = "准备 RVC 引擎...") }
            try {
                if (ttsEngine.isLoaded) {
                    _uiState.update { it.copy(statusMessage = "释放 TTS 模型内存...") }
                    withContext(Dispatchers.IO) { ttsEngine.release() }
                }

                val params = RvcParams(
                    f0UpKey = state.f0UpKey,
                    autoPitchShift = state.autoPitchShift,
                    protect = state.protect,
                    rmsMixRate = state.rmsMixRate,
                    filterRadius = state.filterRadius
                )

                val selectedVoice = state.rvcVoices.firstOrNull { it.id == state.selectedRvcVoiceId }
                    ?: modelManager.listRvcVoices().first()
                val safeVoiceSlug = selectedVoice.name.replace(Regex("[^a-zA-Z0-9\\u4e00-\\u9fa5_-]"), "").take(16).ifEmpty { "voice" }
                val outFile = File(
                    modelManager.outputRoot,
                    if (state.extractVocals && state.remixInstrumental) {
                        "rvc_${safeVoiceSlug}_cover_${timestamp()}.wav"
                    } else {
                        "rvc_${safeVoiceSlug}_${timestamp()}.wav"
                    }
                )

                val workDir = File(getApplication<Application>().cacheDir, "rvc_work_${System.currentTimeMillis()}").apply { mkdirs() }
                val totalStartMs = System.currentTimeMillis()
                val metrics: String
                try {
                    _uiState.update { it.copy(statusMessage = "流式解码音轨到临时缓存（超长视频零爆内存）...") }
                    val rawPcmFile = File(workDir, "raw_input.pcm")
                    val decodedPcm = AudioIO.decodeUriToPcmFile(getApplication(), uri, rawPcmFile)
                    val rvcOutF32 = File(workDir, "rvc_out.f32")

                    if (state.extractVocals) {
                        if (rvcEngine.isLoaded) {
                            _uiState.update { it.copy(statusMessage = "为人声分离释放 RVC 内存...") }
                            withContext(Dispatchers.IO) { rvcEngine.release() }
                        }

                        val sep = vocalSeparator.separatePcmFileStreaming(
                            pcm = decodedPcm,
                            workDir = workDir,
                            keepInstrumental = state.remixInstrumental,
                            backend = state.backend,
                            onProgress = { msg -> _uiState.update { it.copy(statusMessage = msg) } }
                        )
                        // Raw input no longer needed once separated
                        rawPcmFile.delete()

                        val result = rvcEngine.convert16kF32FileStreaming(
                            in16kF32File = sep.vocal16kF32File,
                            total16kSamples = sep.vocal16kSamples,
                            inputPeakAbs = sep.vocalPeakAbs,
                            outF32File = rvcOutF32,
                            params = params,
                            backend = state.backend,
                            voice = selectedVoice,
                            onProgress = { msg -> _uiState.update { it.copy(statusMessage = msg) } }
                        )

                        val outChannelsLabel: String
                        val instFile = sep.inst44kS16File
                        if (state.remixInstrumental && instFile != null && instFile.exists()) {
                            _uiState.update { it.copy(statusMessage = "流式混回原曲立体声伴奏并写入 WAV...") }
                            val vocalGain = if (sep.vocalRms > 1e-4f && result.rmsOut > 1e-4f) {
                                (sep.vocalRms / result.rmsOut).coerceIn(0.6f, 1.8f)
                            } else {
                                1.0f
                            }
                            withContext(Dispatchers.IO) {
                                AudioIO.writeStereoRemixToWav16(
                                    vocalF32File = result.outF32File,
                                    vocalSamples = result.totalSamples,
                                    vocalSr = result.sampleRate,
                                    vocalGain = vocalGain,
                                    instS16File = instFile,
                                    instSr = 44100,
                                    outWav = outFile
                                )
                            }
                            outChannelsLabel = "立体声·已混回原伴奏"
                        } else {
                            _uiState.update { it.copy(statusMessage = "流式写出纯人声 WAV...") }
                            withContext(Dispatchers.IO) {
                                AudioIO.writeMonoF32FileToWav16(
                                    f32File = result.outF32File,
                                    totalSamples = result.totalSamples,
                                    sampleRate = result.sampleRate,
                                    peakAbs = result.peakAbs,
                                    outWav = outFile
                                )
                            }
                            outChannelsLabel = "纯人声干声"
                        }

                        val totalElapsedMs = System.currentTimeMillis() - totalStartMs
                        val durSec = result.totalSamples.toDouble() / result.sampleRate.toDouble()
                        val rtf = if (durSec > 0.01) (totalElapsedMs / 1000.0) / durSec else 0.0
                        metrics = String.format(
                            Locale.US,
                            "时长 %.2fs (%dHz %s) | 总耗时 %.2fs | RTF %.2f\n人声分离(试验): %s (%.2fs)\n%s",
                            durSec, result.sampleRate, outChannelsLabel, totalElapsedMs / 1000.0, rtf,
                            sep.backendNote, sep.elapsedMs / 1000.0, result.backendSummary
                        )
                    } else {
                        _uiState.update { it.copy(statusMessage = "流式重采样至 16kHz 单声道...") }
                        val mono16kFile = File(workDir, "mono_16k.f32")
                        val (total16k, peak16k) = AudioIO.pcmFileToMono16kF32(decodedPcm, mono16kFile)
                        rawPcmFile.delete()

                        val result = rvcEngine.convert16kF32FileStreaming(
                            in16kF32File = mono16kFile,
                            total16kSamples = total16k,
                            inputPeakAbs = peak16k,
                            outF32File = rvcOutF32,
                            params = params,
                            backend = state.backend,
                            voice = selectedVoice,
                            onProgress = { msg -> _uiState.update { it.copy(statusMessage = msg) } }
                        )

                        _uiState.update { it.copy(statusMessage = "流式写出 WAV 音频...") }
                        withContext(Dispatchers.IO) {
                            AudioIO.writeMonoF32FileToWav16(
                                f32File = result.outF32File,
                                totalSamples = result.totalSamples,
                                sampleRate = result.sampleRate,
                                peakAbs = result.peakAbs,
                                outWav = outFile
                            )
                        }

                        val totalElapsedMs = System.currentTimeMillis() - totalStartMs
                        val durSec = result.totalSamples.toDouble() / result.sampleRate.toDouble()
                        val rtf = if (durSec > 0.01) (totalElapsedMs / 1000.0) / durSec else 0.0
                        metrics = String.format(
                            Locale.US,
                            "时长 %.2fs (%dHz) | 耗时 %.2fs | RTF %.2f\n%s",
                            durSec, result.sampleRate, totalElapsedMs / 1000.0, rtf, result.backendSummary
                        )
                    }
                } finally {
                    workDir.deleteRecursively()
                }

                _uiState.update {
                    it.copy(
                        isBusy = false,
                        activeEngine = ActiveEngine.RVC,
                        rvcOutputFile = outFile,
                        rvcMetrics = metrics,
                        outputFiles = modelManager.listOutputFiles(),
                        statusMessage = "RVC 变声完成",
                        memInfo = modelManager.getMemoryInfo()
                    )
                }
            } catch (e: Throwable) {
                _uiState.update {
                    it.copy(
                        isBusy = false,
                        errorMessage = "RVC 失败: ${e.message}",
                        statusMessage = "变声出错",
                        memInfo = modelManager.getMemoryInfo()
                    )
                }
            }
        }
    }

    fun exportRvcMidi() {
        val state = _uiState.value
        if (state.isBusy) return
        if (!state.rvcReady) {
            _uiState.update { it.copy(errorMessage = "RVC 模型文件不完整，请先到「模型」页导入模型包") }
            return
        }
        val uri = state.rvcInputUri
        if (uri == null) {
            _uiState.update { it.copy(errorMessage = "请先选择音频/视频文件或录制人声") }
            return
        }

        viewModelScope.launch {
            stopPlayback()
            _uiState.update { it.copy(isBusy = true, errorMessage = null, statusMessage = "准备提取人声音高导出 MIDI...") }
            try {
                if (ttsEngine.isLoaded) {
                    _uiState.update { it.copy(statusMessage = "释放 TTS 模型内存...") }
                    withContext(Dispatchers.IO) { ttsEngine.release() }
                }

                val params = RvcParams(
                    f0UpKey = state.f0UpKey,
                    autoPitchShift = state.autoPitchShift,
                    protect = state.protect,
                    rmsMixRate = state.rmsMixRate,
                    filterRadius = state.filterRadius
                )
                val midiFile = File(modelManager.outputRoot, "rvc_vocal_${timestamp()}.mid")
                val workDir = File(getApplication<Application>().cacheDir, "rvc_midi_work_${System.currentTimeMillis()}").apply { mkdirs() }
                val totalStartMs = System.currentTimeMillis()
                val metrics: String
                val noteCount: Int
                val resolvedBpm: Int
                val updateUiBpm: Boolean

                try {
                    _uiState.update { it.copy(statusMessage = "流式解码音轨到临时缓存...") }
                    val rawPcmFile = File(workDir, "raw_input.pcm")
                    val decodedPcm = AudioIO.decodeUriToPcmFile(getApplication(), uri, rawPcmFile)

                    val bpmText: String
                    if (state.midiAutoBpm) {
                        _uiState.update { it.copy(statusMessage = "正在自动检测音频曲速 (BPM)...") }
                        val est = withContext(Dispatchers.Default) {
                            VocalMidiExporter.estimateBpmFromPcmFile(decodedPcm)
                        }
                        resolvedBpm = est.bpm
                        bpmText = if (est.confident) "${est.bpm} (自动检测)" else "${est.bpm} (默认回退)"
                        updateUiBpm = est.confident
                    } else {
                        resolvedBpm = state.midiBpm
                        bpmText = "${state.midiBpm} (手动)"
                        updateUiBpm = false
                    }

                    val input16kF32: File
                    val total16k: Long
                    val peak16k: Float
                    var sepNote = ""

                    if (state.extractVocals) {
                        if (rvcEngine.isLoaded) {
                            _uiState.update { it.copy(statusMessage = "为人声分离释放 RVC 内存...") }
                            withContext(Dispatchers.IO) { rvcEngine.release() }
                        }
                        val sep = vocalSeparator.separatePcmFileStreaming(
                            pcm = decodedPcm,
                            workDir = workDir,
                            keepInstrumental = false,
                            backend = state.backend,
                            onProgress = { msg -> _uiState.update { it.copy(statusMessage = msg) } }
                        )
                        rawPcmFile.delete()
                        input16kF32 = sep.vocal16kF32File
                        total16k = sep.vocal16kSamples
                        peak16k = sep.vocalPeakAbs
                        sepNote = String.format(Locale.US, "\n人声分离: %s (%.2fs)", sep.backendNote, sep.elapsedMs / 1000.0)
                    } else {
                        _uiState.update { it.copy(statusMessage = "流式重采样至 16kHz 单声道...") }
                        val mono16kFile = File(workDir, "mono_16k.f32")
                        val (cnt, pk) = AudioIO.pcmFileToMono16kF32(decodedPcm, mono16kFile)
                        rawPcmFile.delete()
                        input16kF32 = mono16kFile
                        total16k = cnt
                        peak16k = pk
                    }

                    val pitchRes = rvcEngine.extractPitchForMidi16kF32(
                        in16kF32File = input16kF32,
                        total16kSamples = total16k,
                        inputPeakAbs = peak16k,
                        params = params,
                        backend = state.backend,
                        onProgress = { msg -> _uiState.update { it.copy(statusMessage = msg) } }
                    )

                    _uiState.update { it.copy(statusMessage = "生成 VOCALOID 标准 MIDI 文件...") }
                    val summary = withContext(Dispatchers.IO) {
                        VocalMidiExporter.exportVocalMidi(
                            f0Hz = pitchRes.f0Hz,
                            rms100fps = pitchRes.rms100fps,
                            outFile = midiFile,
                            semitoneShift = pitchRes.effectiveUpKey,
                            bpm = resolvedBpm,
                            includePitchBend = state.midiIncludePitchBend
                        )
                    }
                    noteCount = summary.noteCount
                    val totalElapsedMs = System.currentTimeMillis() - totalStartMs
                    val shiftText = if (pitchRes.effectiveUpKey > 0) "+${pitchRes.effectiveUpKey}" else "${pitchRes.effectiveUpKey}"
                    val pbText = if (summary.includePitchBend) "含弯音(±2半音)" else "纯音符(无弯音)"
                    metrics = String.format(
                        Locale.US,
                        "音符 %d 个 | 音域 %s~%s | 时长 %.2fs\nBPM %s | 量化 2~16分(含三连音) | 移调 %s半音 | %s | 耗时 %.2fs\nRMVPE:%s%s%s",
                        summary.noteCount, summary.minNoteName, summary.maxNoteName, summary.durationSec,
                        bpmText, shiftText, pbText, totalElapsedMs / 1000.0,
                        pitchRes.rmvpeBackendNote, pitchRes.autoPitchNote, sepNote
                    )
                } finally {
                    workDir.deleteRecursively()
                }

                _uiState.update {
                    it.copy(
                        isBusy = false,
                        midiBpm = if (updateUiBpm) resolvedBpm else it.midiBpm,
                        rvcMidiFile = midiFile,
                        rvcMidiMetrics = metrics,
                        outputFiles = modelManager.listOutputFiles(),
                        statusMessage = "MIDI 导出完成（共 $noteCount 个音符）",
                        memInfo = modelManager.getMemoryInfo()
                    )
                }
            } catch (e: Throwable) {
                _uiState.update {
                    it.copy(
                        isBusy = false,
                        errorMessage = "MIDI 导出失败: ${e.message}",
                        statusMessage = "MIDI 导出出错",
                        memInfo = modelManager.getMemoryInfo()
                    )
                }
            }
        }
    }

    fun runBenchmark() {
        val state = _uiState.value
        if (state.isBusy) return
        if (!state.benchIncludeTts && !state.benchIncludeRvc && !state.benchIncludeMdx) {
            _uiState.update { it.copy(errorMessage = "请至少勾选 1 个跑分测试项") }
            return
        }
        if (state.benchIncludeTts && !state.ttsReady) {
            _uiState.update { it.copy(errorMessage = "TTS 模型尚未就绪，请等待内置模型解压完成") }
            return
        }
        if ((state.benchIncludeRvc || state.benchIncludeMdx) && !state.rvcReady) {
            _uiState.update { it.copy(errorMessage = "RVC / 人声分离模型尚未就绪，请等待内置模型解压完成") }
            return
        }

        viewModelScope.launch {
            stopPlayback()
            val backend = state.backend
            val items = ArrayList<BenchmarkItemReport>()
            _uiState.update {
                it.copy(
                    isBusy = true,
                    errorMessage = null,
                    statusMessage = "准备 AI 算力跑分 (${backend.label})..."
                )
            }

            try {
                // Find built-in fixed reference WAV for RVC & MDX tests (~6.58s hero preset or first available wav)
                val presetsDir = File(modelManager.modelsRoot, "tts/presets")
                val sampleWav = File(presetsDir, "07_ref_emoHero026.wav").takeIf { it.exists() }
                    ?: presetsDir.listFiles()?.firstOrNull { it.name.endsWith(".wav") }

                // 1. TTS Fixed Benchmark (exact 100 T2S tokens + exact 4.0s VITS vocoder)
                if (state.benchIncludeTts) {
                    withContext(Dispatchers.IO) { rvcEngine.release() }
                    val ttsRes = ttsEngine.benchmarkFixed(
                        backend = backend,
                        targetTokens = 100,
                        onProgress = { msg -> _uiState.update { it.copy(statusMessage = msg) } }
                    )
                    val ttsScore = (ttsRes.t2sTokPerSec * 120.0 + ttsRes.vitsRealtimeX * 80.0).roundToInt()
                    val vitsTotalMs = ttsRes.vitsPreMs + ttsRes.vitsDecMs
                    items.add(
                        BenchmarkItemReport(
                            title = "TTS 语音合成（GPT 100 tok + SoVITS 4.0s）",
                            score = ttsScore,
                            headline = String.format(
                                Locale.US,
                                "T2S %.1f tok/s | VITS %.1fx 实时",
                                ttsRes.t2sTokPerSec, ttsRes.vitsRealtimeX
                            ),
                            detail = String.format(
                                Locale.US,
                                "T2S 解码 %dms | VITS %dms (Pre=%d + 声码器=%d) | 加载/编译 %.2fs",
                                ttsRes.t2sDecMs, vitsTotalMs, ttsRes.vitsPreMs, ttsRes.vitsDecMs,
                                ttsRes.loadMs / 1000.0
                            ),
                            backendTag = ttsRes.backendSummary,
                            loadMs = ttsRes.loadMs,
                            inferMs = ttsRes.totalInferMs
                        )
                    )
                    withContext(Dispatchers.IO) { ttsEngine.release() }
                }

                // 2. RVC Fixed Benchmark (built-in ~6.58s preset audio)
                if (state.benchIncludeRvc) {
                    require(sampleWav != null && sampleWav.exists()) { "未找到内置测试音频（tts/presets/*.wav）" }
                    withContext(Dispatchers.IO) { ttsEngine.release() }
                    _uiState.update { it.copy(statusMessage = "跑分 [RVC]: 加载 RVC 引擎 (${backend.shortLabel})...") }
                    val decoded = AudioIO.decodeUriToMonoFloat(getApplication(), Uri.fromFile(sampleWav))
                    val tLoad0 = System.currentTimeMillis()
                    rvcEngine.load(backend) { msg -> _uiState.update { it.copy(statusMessage = "跑分 [RVC]: $msg") } }
                    val rvcLoadMs = System.currentTimeMillis() - tLoad0

                    val rvcRes = rvcEngine.convert(
                        inputSamples = decoded.samples,
                        inputSampleRate = decoded.sampleRate,
                        params = RvcParams(),
                        backend = backend,
                        onProgress = { msg -> _uiState.update { it.copy(statusMessage = "跑分 [RVC]: $msg") } }
                    )
                    val audioSec = rvcRes.samples.size.toDouble() / rvcRes.sampleRate.toDouble()
                    val rtf = (rvcRes.elapsedMs / 1000.0) / audioSec.coerceAtLeast(0.01)
                    val realtimeX = audioSec / (rvcRes.elapsedMs / 1000.0).coerceAtLeast(0.001)
                    val rvcScore = (realtimeX * 850.0).roundToInt()
                    val summaryLines = rvcRes.backendSummary.split('\n')
                    items.add(
                        BenchmarkItemReport(
                            title = String.format(Locale.US, "RVC 歌声变声（%.2fs 48kHz）", audioSec),
                            score = rvcScore,
                            headline = String.format(Locale.US, "%.2fx 实时 (RTF %.3f)", realtimeX, rtf),
                            detail = String.format(
                                Locale.US,
                                "推理 %dms | 加载/编译 %.2fs\n%s",
                                rvcRes.elapsedMs, rvcLoadMs / 1000.0, summaryLines.getOrElse(1) { "" }
                            ),
                            backendTag = summaryLines.firstOrNull() ?: "",
                            loadMs = rvcLoadMs,
                            inferMs = rvcRes.elapsedMs
                        )
                    )
                    withContext(Dispatchers.IO) { rvcEngine.release() }
                }

                // 3. UVR5 MDX-Net Vocal Separation Fixed Benchmark (exact 1 stereo chunk = 5.92s @ 44.1kHz)
                if (state.benchIncludeMdx) {
                    require(sampleWav != null && sampleWav.exists()) { "未找到内置测试音频（tts/presets/*.wav）" }
                    withContext(Dispatchers.IO) {
                        ttsEngine.release()
                        rvcEngine.release()
                    }
                    _uiState.update { it.copy(statusMessage = "跑分 [人声分离]: 准备 5.92s 立体声测试块...") }
                    val stereo = AudioIO.decodeUriToStereoFloat(getApplication(), Uri.fromFile(sampleWav))
                    val target44k = 261120 // Exact 1 MDX chunk (5.921s @ 44.1kHz)
                    val l44 = if (stereo.sampleRate == 44100) stereo.left else NativeBridge.resampleAudio(stereo.left, stereo.sampleRate, 44100)
                    val r44 = if (stereo.sampleRate == 44100) stereo.right else NativeBridge.resampleAudio(stereo.right, stereo.sampleRate, 44100)
                    val chunkL = FloatArray(target44k) { i -> l44[i % l44.size] }
                    val chunkR = FloatArray(target44k) { i -> r44[i % r44.size] }

                    val sep = vocalSeparator.separate(
                        inputLeft = chunkL,
                        inputRight = chunkR,
                        inputSampleRate = 44100,
                        backend = backend,
                        onProgress = { msg -> _uiState.update { it.copy(statusMessage = "跑分 [人声分离]: $msg") } }
                    )
                    val audioSec = target44k / 44100.0
                    val realtimeX = audioSec / (sep.inferMs / 1000.0).coerceAtLeast(0.001)
                    val mdxScore = (realtimeX * 550.0).roundToInt()
                    items.add(
                        BenchmarkItemReport(
                            title = "UVR5 人声分离（Kim_Vocal_2 · 5.92s 立体声）",
                            score = mdxScore,
                            headline = String.format(Locale.US, "%.2fx 实时 (推理 %dms)", realtimeX, sep.inferMs),
                            detail = String.format(
                                Locale.US,
                                "推理 %dms (STFT+ONNX+ISTFT) | 加载/编译 %.2fs",
                                sep.inferMs, sep.loadMs / 1000.0
                            ),
                            backendTag = "MDX: ${sep.backendNote}",
                            loadMs = sep.loadMs,
                            inferMs = sep.inferMs
                        )
                    )
                }

                val totalScore = items.sumOf { it.score }
                val isFullSuite = state.benchIncludeTts && state.benchIncludeRvc && state.benchIncludeMdx
                val rankLabel = if (isFullSuite) {
                    when {
                        totalScore >= 9000 -> "S+ 满血旗舰 NPU"
                        totalScore >= 6500 -> "S 旗舰级 AI 算力"
                        totalScore >= 4000 -> "A+ 强劲流畅"
                        totalScore >= 2200 -> "A 实用流畅"
                        totalScore >= 1200 -> "B 轻度可用"
                        else -> "C 基础入门"
                    }
                } else {
                    "单项测试 (${items.size} 项)"
                }

                val mem = modelManager.getMemoryInfo()
                val deviceName = "${Build.MANUFACTURER} ${Build.MODEL}"
                val androidVer = "Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})"
                val timeStr = SimpleDateFormat("HH:mm:ss", Locale.US).format(Date())

                val sb = StringBuilder().apply {
                    appendLine("【Voiceger Android AI 算力跑分】")
                    appendLine("机型：$deviceName")
                    appendLine("芯片：${mem.socInfo} | 内存：${mem.totalMb} MB")
                    appendLine("系统：$androidVer")
                    appendLine("模式：${backend.label}")
                    appendLine("综合总分：$totalScore 分（$rankLabel）")
                    appendLine("──────────")
                    for (it in items) {
                        appendLine("• ${it.title}：${it.score} 分")
                        appendLine("  ${it.headline} | ${it.backendTag}")
                    }
                    appendLine("──────────")
                    append("Voiceger v2.2.0 · https://github.com/zunzun999/voiceger_v2")
                }

                val report = BenchmarkReport(
                    timestampLabel = timeStr,
                    deviceName = deviceName,
                    socInfo = mem.socInfo,
                    androidVersion = androidVer,
                    backend = backend,
                    totalScore = totalScore,
                    rankLabel = rankLabel,
                    items = items,
                    shareText = sb.toString()
                )

                _uiState.update { cur ->
                    cur.copy(
                        isBusy = false,
                        activeEngine = ActiveEngine.NONE,
                        benchReport = report,
                        benchHistory = (listOf(report) + cur.benchHistory).take(6),
                        statusMessage = "算力跑分完成：$totalScore 分",
                        memInfo = modelManager.getMemoryInfo()
                    )
                }
            } catch (e: Throwable) {
                _uiState.update {
                    it.copy(
                        isBusy = false,
                        errorMessage = "跑分中断: ${e.message}",
                        statusMessage = "跑分出错",
                        memInfo = modelManager.getMemoryInfo()
                    )
                }
            }
        }
    }

    fun togglePlayFile(file: File) {
        if (!file.exists()) return
        if (_uiState.value.playingPath == file.absolutePath) {
            stopPlayback()
            return
        }
        stopPlayback()
        try {
            val mp = MediaPlayer().apply {
                setDataSource(file.absolutePath)
                setOnCompletionListener {
                    _uiState.update { it.copy(playingPath = null) }
                }
                prepare()
                start()
            }
            mediaPlayer = mp
            _uiState.update { it.copy(playingPath = file.absolutePath) }
        } catch (e: Throwable) {
            _uiState.update { it.copy(errorMessage = "播放失败: ${e.message}", playingPath = null) }
        }
    }

    fun stopPlayback() {
        mediaPlayer?.runCatching {
            if (isPlaying) stop()
            release()
        }
        mediaPlayer = null
        _uiState.update { it.copy(playingPath = null) }
    }

    private fun computeRms(samples: FloatArray): Float {
        if (samples.isEmpty()) return 0f
        var sum = 0.0
        for (v in samples) {
            if (v.isFinite()) sum += v.toDouble() * v.toDouble()
        }
        return sqrt(sum / samples.size).toFloat()
    }

    private fun timestamp(): String = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

    override fun onCleared() {
        super.onCleared()
        stopPlayback()
        ttsEngine.release()
        rvcEngine.release()
    }
}
