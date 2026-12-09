package com.voiceger.android.ui

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.OpenableColumns
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.TextFieldValue
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import com.voiceger.android.frontend.TargetLanguage
import com.voiceger.android.inference.ComputeBackend
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private val ZundamonGreen = Color(0xFF4CAF50)
private val ZundamonDarkGreen = Color(0xFF2E7D32)
private val ZundamonSurface = Color(0xFFF3FAF3)
private const val UPSTREAM_REPO_URL = "https://github.com/zunzun999/voiceger_v2"

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun VoicegerApp(viewModel: VoicegerViewModel) {
    val state by viewModel.uiState.collectAsState()

    val colorScheme = lightColorScheme(
        primary = ZundamonGreen,
        onPrimary = Color.White,
        primaryContainer = Color(0xFFC8E6C9),
        onPrimaryContainer = Color(0xFF1B5E20),
        secondary = ZundamonDarkGreen,
        background = ZundamonSurface,
        surface = Color.White
    )

    MaterialTheme(colorScheme = colorScheme) {
        Scaffold(
            topBar = {
                TopAppBar(
                    title = {
                        Column {
                            Text("Voiceger", fontWeight = FontWeight.Bold, fontSize = 18.sp)
                            Text(
                                "Zundamon TTS & RVC · Android",
                                fontSize = 11.sp,
                                color = MaterialTheme.colorScheme.onPrimaryContainer
                            )
                        }
                    },
                    colors = TopAppBarDefaults.topAppBarColors(
                        containerColor = MaterialTheme.colorScheme.primaryContainer
                    ),
                    actions = {
                        AssistChip(
                            onClick = { viewModel.cycleBackend() },
                            label = { Text(state.backend.shortLabel, fontSize = 12.sp) }
                        )
                        Spacer(Modifier.width(8.dp))
                    }
                )
            },
            bottomBar = {
                NavigationBar {
                    NavigationBarItem(
                        selected = state.selectedTab == 0,
                        onClick = { viewModel.selectTab(0) },
                        icon = { Icon(Icons.Default.RecordVoiceOver, contentDescription = "TTS") },
                        label = { Text("TTS 合成") }
                    )
                    NavigationBarItem(
                        selected = state.selectedTab == 1,
                        onClick = { viewModel.selectTab(1) },
                        icon = { Icon(Icons.Default.GraphicEq, contentDescription = "RVC") },
                        label = { Text("RVC 变声") }
                    )
                    NavigationBarItem(
                        selected = state.selectedTab == 2,
                        onClick = { viewModel.selectTab(2) },
                        icon = { Icon(Icons.Default.Speed, contentDescription = "Benchmark") },
                        label = { Text("算力跑分") }
                    )
                    NavigationBarItem(
                        selected = state.selectedTab == 3,
                        onClick = {
                            viewModel.refreshSystemStatus()
                            viewModel.selectTab(3)
                        },
                        icon = { Icon(Icons.Default.Memory, contentDescription = "Models") },
                        label = { Text("模型设备") }
                    )
                }
            }
        ) { innerPadding ->
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding)
            ) {
                if (state.isBusy) {
                    LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                    Surface(
                        color = MaterialTheme.colorScheme.primaryContainer,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text(
                            text = state.statusMessage,
                            fontSize = 12.sp,
                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                            modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp)
                        )
                    }
                }
                if (state.errorMessage != null) {
                    Card(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 12.dp, vertical = 6.dp),
                        colors = CardDefaults.cardColors(containerColor = Color(0xFFFFEBEE))
                    ) {
                        Text(
                            text = state.errorMessage!!,
                            color = Color(0xFFB71C1C),
                            fontSize = 13.sp,
                            modifier = Modifier.padding(12.dp)
                        )
                    }
                }

                when (state.selectedTab) {
                    0 -> TtsScreen(state, viewModel)
                    1 -> RvcScreen(state, viewModel)
                    2 -> BenchmarkScreen(state, viewModel)
                    else -> ModelsScreen(state, viewModel)
                }
            }
        }
    }
}

@Composable
private fun TtsScreen(state: VoicegerUiState, vm: VoicegerViewModel) {
    val context = LocalContext.current
    val textFocusRequester = remember { FocusRequester() }
    var textFieldValue by remember {
        mutableStateOf(TextFieldValue(state.inputText, selection = TextRange(state.inputText.length)))
    }
    LaunchedEffect(state.inputText) {
        if (state.inputText != textFieldValue.text) {
            textFieldValue = TextFieldValue(state.inputText, selection = TextRange(state.inputText.length))
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text("1. 选择俊达萌情感预设", fontWeight = FontWeight.SemiBold, fontSize = 15.sp)
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            val emotionList = if (state.presets.isNotEmpty()) {
                state.presets.map { it.id to "${it.nameEn} (${it.nameJa})" }
            } else {
                listOf(
                    "neutral" to "Neutral", "sweet" to "Sweet", "snippy" to "Snippy",
                    "sexy" to "Sexy", "whispering" to "Whispering", "murmuring" to "Murmuring",
                    "exhausted" to "Exhausted", "sobbing" to "Sobbing"
                )
            }
            for ((id, label) in emotionList) {
                FilterChip(
                    selected = state.selectedEmotionId == id,
                    onClick = { vm.setEmotion(id) },
                    label = { Text(label, fontSize = 12.sp) }
                )
            }
        }

        val curPreset = state.presets.firstOrNull { it.id == state.selectedEmotionId }
        if (curPreset != null && curPreset.previewWavFile.exists()) {
            OutlinedButton(
                onClick = { vm.togglePlayFile(curPreset.previewWavFile) },
                modifier = Modifier.fillMaxWidth()
            ) {
                Icon(
                    if (state.playingPath == curPreset.previewWavFile.absolutePath) Icons.Default.Stop else Icons.Default.PlayArrow,
                    contentDescription = null
                )
                Spacer(Modifier.width(6.dp))
                Text("试听参考音色：${curPreset.nameJa}")
            }
        }

        Text("2. 语言模式（中日英）", fontWeight = FontWeight.SemiBold, fontSize = 15.sp)
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            for (lang in TargetLanguage.entries) {
                FilterChip(
                    selected = state.targetLanguage == lang,
                    onClick = { vm.setLanguage(lang) },
                    label = { Text(lang.label, fontSize = 12.sp) }
                )
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text("3. 输入合成文本", fontWeight = FontWeight.SemiBold, fontSize = 15.sp)
            Row(horizontalArrangement = Arrangement.spacedBy(2.dp)) {
                TextButton(
                    onClick = {
                        textFieldValue = textFieldValue.copy(selection = TextRange(0, textFieldValue.text.length))
                        runCatching { textFocusRequester.requestFocus() }
                    },
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp)
                ) {
                    Text("全选", fontSize = 12.sp)
                }
                TextButton(
                    onClick = {
                        val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                        val clip = cm.primaryClip?.getItemAt(0)?.coerceToText(context)?.toString()
                        if (!clip.isNullOrEmpty()) {
                            val cur = textFieldValue
                            val start = cur.selection.min.coerceIn(0, cur.text.length)
                            val end = cur.selection.max.coerceIn(0, cur.text.length)
                            val newText = cur.text.substring(0, start) + clip + cur.text.substring(end)
                            val newCursor = start + clip.length
                            textFieldValue = TextFieldValue(newText, selection = TextRange(newCursor))
                            vm.setInputText(newText)
                        } else {
                            Toast.makeText(context, "剪贴板为空", Toast.LENGTH_SHORT).show()
                        }
                    },
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp)
                ) {
                    Text("粘贴", fontSize = 12.sp)
                }
                TextButton(
                    onClick = {
                        textFieldValue = TextFieldValue("")
                        vm.setInputText("")
                    },
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp)
                ) {
                    Text("清空", fontSize = 12.sp, color = Color(0xFFC62828))
                }
            }
        }
        OutlinedTextField(
            value = textFieldValue,
            onValueChange = { updated ->
                textFieldValue = updated
                if (updated.text != state.inputText) {
                    vm.setInputText(updated.text)
                }
            },
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 120.dp, max = 260.dp)
                .focusRequester(textFocusRequester),
            placeholder = { Text("输入中文、日本語、English 或混合文本...") }
        )

        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("采样参数", fontWeight = FontWeight.Medium, fontSize = 13.sp)
                Text(
                    "Temperature: ${"%.2f".format(state.temperature)}  |  Top-K: ${state.topK}  |  RepPenalty: ${"%.2f".format(state.repetitionPenalty)}",
                    fontSize = 12.sp
                )
                Slider(
                    value = state.temperature,
                    onValueChange = { vm.setTemperature(it) },
                    valueRange = 0.2f..1.5f
                )
                Slider(
                    value = state.topK.toFloat(),
                    onValueChange = { vm.setTopK(it.toInt()) },
                    valueRange = 1f..40f
                )
            }
        }

        Button(
            onClick = { vm.runTts() },
            enabled = !state.isBusy,
            modifier = Modifier
                .fillMaxWidth()
                .height(50.dp)
        ) {
            Icon(Icons.Default.AutoAwesome, contentDescription = null)
            Spacer(Modifier.width(8.dp))
            Text(if (state.isBusy) state.statusMessage else "生成语音 (${state.backend.label})")
        }

        if (state.ttsOutputFile != null) {
            OutputAudioCard(
                title = "TTS 输出结果",
                file = state.ttsOutputFile,
                metrics = state.ttsMetrics,
                isPlaying = state.playingPath == state.ttsOutputFile.absolutePath,
                onTogglePlay = { vm.togglePlayFile(state.ttsOutputFile) },
                onDelete = { vm.deleteOutputFile(state.ttsOutputFile) }
            )
        }

        VoicegerFooter()
    }
}

@Composable
private fun RvcScreen(state: VoicegerUiState, vm: VoicegerViewModel) {
    val context = LocalContext.current

    fun queryDisplayName(uri: Uri): String {
        var name = uri.lastPathSegment ?: "media"
        context.contentResolver.query(uri, null, null, null, null)?.use { cursor ->
            val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (idx >= 0 && cursor.moveToFirst()) name = cursor.getString(idx)
        }
        return name
    }

    val audioPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) vm.setRvcInputAudio(uri, queryDisplayName(uri), fromVideo = false)
    }

    val videoPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) vm.setRvcInputAudio(uri, queryDisplayName(uri), fromVideo = true)
    }

    val pthPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) vm.importRvcPth(uri, queryDisplayName(uri))
    }

    val selectedVoice = state.rvcVoices.firstOrNull { it.id == state.selectedRvcVoiceId }
    val selectedVoiceName = selectedVoice?.name ?: "俊达萌"

    val micPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) vm.toggleMicRecording()
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text("0. 选择目标角色音色（支持直接导入 .pth）", fontWeight = FontWeight.SemiBold, fontSize = 15.sp)
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    for (voice in state.rvcVoices) {
                        val srLabel = "${voice.samplingRate / 1000}k"
                        FilterChip(
                            selected = voice.id == state.selectedRvcVoiceId,
                            onClick = { vm.selectRvcVoice(voice.id) },
                            label = {
                                Text(
                                    if (voice.isBuiltin) voice.name else "${voice.name} ($srLabel)",
                                    fontSize = 12.sp
                                )
                            }
                        )
                    }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(
                        onClick = { pthPicker.launch(arrayOf("*/*")) },
                        enabled = !state.isBusy,
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.Default.AddCircleOutline, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("导入 RVC .pth 模型", fontSize = 12.sp)
                    }
                    if (selectedVoice != null && !selectedVoice.isBuiltin) {
                        OutlinedButton(
                            onClick = { vm.deleteRvcVoice(selectedVoice.id) },
                            enabled = !state.isBusy,
                            colors = ButtonDefaults.outlinedButtonColors(contentColor = Color(0xFFC62828))
                        ) {
                            Icon(Icons.Default.Delete, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(4.dp))
                            Text("删角色", fontSize = 12.sp)
                        }
                    }
                }
                Text(
                    "支持直接导入标准 RVC v2 (f0, 48k/40k/32k) .pth 权重，手机本地 2 秒自动转为满血 NPU 加速模型。",
                    fontSize = 11.sp,
                    color = Color.Gray
                )
            }
        }

        Text("1. 输入干声 / 视频音轨 / 现场录音", fontWeight = FontWeight.SemiBold, fontSize = 15.sp)
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(state.rvcInputName, fontSize = 13.sp, fontWeight = FontWeight.Medium)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(
                        onClick = { audioPicker.launch(arrayOf("audio/*")) },
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.Default.AudioFile, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("选音频", fontSize = 12.sp)
                    }
                    OutlinedButton(
                        onClick = { videoPicker.launch(arrayOf("video/*")) },
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.Default.VideoFile, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("从视频提取", fontSize = 12.sp)
                    }
                }
                Button(
                    onClick = {
                        val granted = ContextCompat.checkSelfPermission(
                            context, Manifest.permission.RECORD_AUDIO
                        ) == PackageManager.PERMISSION_GRANTED
                        if (granted) vm.toggleMicRecording()
                        else micPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
                    },
                    modifier = Modifier.fillMaxWidth(),
                    colors = if (state.isRecordingMic)
                        ButtonDefaults.buttonColors(containerColor = Color(0xFFD32F2F))
                    else ButtonDefaults.buttonColors()
                ) {
                    Icon(
                        if (state.isRecordingMic) Icons.Default.Stop else Icons.Default.Mic,
                        contentDescription = null
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(if (state.isRecordingMic) "停止录音" else "现场录音")
                }
            }
        }

        Text("2. RVC 变声参数", fontWeight = FontWeight.SemiBold, fontSize = 15.sp)
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                // Experimental MDX-Net Vocal Extraction Switch (default OFF)
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            "自动提取人声再变声（试验）",
                            fontWeight = FontWeight.SemiBold,
                            fontSize = 13.sp,
                            color = ZundamonDarkGreen
                        )
                        Text(
                            "使用内置 UVR MDX-Net 去除 BGM/伴奏，仅将纯人声送入 RVC",
                            fontSize = 11.sp,
                            color = Color.Gray
                        )
                    }
                    Switch(
                        checked = state.extractVocals,
                        onCheckedChange = { vm.setExtractVocals(it) }
                    )
                }

                if (state.extractVocals) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(start = 12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                "变声后自动混回原伴奏",
                                fontWeight = FontWeight.Medium,
                                fontSize = 12.sp
                            )
                            Text(
                                "开启后输出完整立体声翻唱成品；关闭则仅输出纯人声干声",
                                fontSize = 11.sp,
                                color = Color.Gray
                            )
                        }
                        Switch(
                            checked = state.remixInstrumental,
                            onCheckedChange = { vm.setRemixInstrumental(it) }
                        )
                    }
                }

                HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))

                // Experimental Auto Pitch Shift Switch (default OFF)
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            "自动音高适配（试验）",
                            fontWeight = FontWeight.SemiBold,
                            fontSize = 13.sp,
                            color = ZundamonDarkGreen
                        )
                        Text(
                            "源声音过低或过高时自动升降 4~8 半音以贴合俊达萌音域",
                            fontSize = 11.sp,
                            color = Color.Gray
                        )
                    }
                    Switch(
                        checked = state.autoPitchShift,
                        onCheckedChange = { vm.setAutoPitchShift(it) }
                    )
                }

                HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))

                Text(
                    "手动变调 (半音): ${if (state.f0UpKey > 0) "+${state.f0UpKey}" else "${state.f0UpKey}"}",
                    fontSize = 13.sp
                )
                Slider(
                    value = state.f0UpKey.toFloat(),
                    onValueChange = { vm.setF0UpKey(it.toInt()) },
                    valueRange = -12f..12f,
                    steps = 23
                )

                Text("清辅音保护 (Protect): ${"%.2f".format(state.protect)}", fontSize = 13.sp)
                Slider(
                    value = state.protect,
                    onValueChange = { vm.setProtect(it) },
                    valueRange = 0f..0.5f
                )

                Text("音量包络融合 (RMS Mix): ${"%.2f".format(state.rmsMixRate)}", fontSize = 13.sp)
                Slider(
                    value = state.rmsMixRate,
                    onValueChange = { vm.setRmsMixRate(it) },
                    valueRange = 0f..1f
                )

                Text("音高中值滤波半径 (Median Filter): ${state.filterRadius}", fontSize = 13.sp)
                Slider(
                    value = state.filterRadius.toFloat(),
                    onValueChange = { vm.setFilterRadius(it.toInt()) },
                    valueRange = 0f..7f,
                    steps = 6
                )
            }
        }

        Button(
            onClick = { vm.runRvc() },
            enabled = !state.isBusy && !state.isRecordingMic,
            modifier = Modifier
                .fillMaxWidth()
                .height(50.dp)
        ) {
            Icon(Icons.Default.Transform, contentDescription = null)
            Spacer(Modifier.width(8.dp))
            Text(if (state.isBusy) state.statusMessage else "转换为「$selectedVoiceName」(${state.backend.shortLabel})")
        }

        if (state.rvcOutputFile != null) {
            OutputAudioCard(
                title = "RVC 变声输出",
                file = state.rvcOutputFile,
                metrics = state.rvcMetrics,
                isPlaying = state.playingPath == state.rvcOutputFile.absolutePath,
                onTogglePlay = { vm.togglePlayFile(state.rvcOutputFile) },
                onDelete = { vm.deleteOutputFile(state.rvcOutputFile) }
            )
        }

        VoicegerFooter()
    }
}

@Composable
private fun BenchmarkScreen(state: VoicegerUiState, vm: VoicegerViewModel) {
    val context = LocalContext.current

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        // Backend & Workload selector
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("AI 音频算力跑分（固定标准负载）", fontWeight = FontWeight.Bold, fontSize = 15.sp, color = ZundamonDarkGreen)
                Text(
                    "使用内置标准句与参考音频测试端侧 AI 真实推理速度（首次运行含 NPU 编译时间，成绩单中将单独区分编译与纯推理耗时）。",
                    fontSize = 11.sp,
                    color = Color.Gray
                )
                Text("1. 选择待测后端", fontWeight = FontWeight.SemiBold, fontSize = 13.sp)
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    FilterChip(
                        selected = state.backend == ComputeBackend.NNAPI,
                        onClick = { vm.setBackend(ComputeBackend.NNAPI) },
                        label = { Text("通用 NPU", fontSize = 12.sp) }
                    )
                    FilterChip(
                        selected = state.backend == ComputeBackend.CPU,
                        onClick = { vm.setBackend(ComputeBackend.CPU) },
                        label = { Text("CPU 6核", fontSize = 12.sp) }
                    )
                    FilterChip(
                        selected = state.backend == ComputeBackend.QNN_HTP,
                        onClick = { vm.setBackend(ComputeBackend.QNN_HTP) },
                        label = { Text("骁龙 NPU", fontSize = 12.sp) }
                    )
                }

                Text("2. 勾选测试项目", fontWeight = FontWeight.SemiBold, fontSize = 13.sp)
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    FilterChip(
                        selected = state.benchIncludeTts,
                        onClick = { vm.setBenchIncludeTts(!state.benchIncludeTts) },
                        label = { Text("TTS 合成", fontSize = 12.sp) }
                    )
                    FilterChip(
                        selected = state.benchIncludeRvc,
                        onClick = { vm.setBenchIncludeRvc(!state.benchIncludeRvc) },
                        label = { Text("RVC 变声", fontSize = 12.sp) }
                    )
                    FilterChip(
                        selected = state.benchIncludeMdx,
                        onClick = { vm.setBenchIncludeMdx(!state.benchIncludeMdx) },
                        label = { Text("MDX 人声分离", fontSize = 12.sp) }
                    )
                }

                Button(
                    onClick = { vm.runBenchmark() },
                    enabled = !state.isBusy,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(48.dp)
                ) {
                    Icon(Icons.Default.Speed, contentDescription = null)
                    Spacer(Modifier.width(8.dp))
                    Text(if (state.isBusy) state.statusMessage else "开始跑分 (${state.backend.label})")
                }
            }
        }

        // Latest Benchmark Scorecard
        state.benchReport?.let { report ->
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = Color(0xFFE8F5E9))
            ) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column {
                            Text("Voiceger AI 算力总分", fontSize = 12.sp, color = ZundamonDarkGreen)
                            Text(
                                text = "${report.totalScore}",
                                fontSize = 36.sp,
                                fontWeight = FontWeight.ExtraBold,
                                color = ZundamonDarkGreen
                            )
                        }
                        Surface(
                            color = ZundamonDarkGreen,
                            shape = MaterialTheme.shapes.small
                        ) {
                            Text(
                                text = report.rankLabel,
                                color = Color.White,
                                fontSize = 12.sp,
                                fontWeight = FontWeight.Bold,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp)
                            )
                        }
                    }

                    Text(
                        "${report.deviceName} · ${report.socInfo}\n${report.androidVersion} · 模式: ${report.backend.label} (${report.timestampLabel})",
                        fontSize = 11.sp,
                        color = Color.DarkGray
                    )

                    HorizontalDivider()

                    for (item in report.items) {
                        Card(
                            modifier = Modifier.fillMaxWidth(),
                            colors = CardDefaults.cardColors(containerColor = Color.White)
                        ) {
                            Column(modifier = Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Text(
                                        item.title,
                                        fontWeight = FontWeight.SemiBold,
                                        fontSize = 12.sp,
                                        modifier = Modifier.weight(1f)
                                    )
                                    Text(
                                        "${item.score} 分",
                                        fontWeight = FontWeight.Bold,
                                        fontSize = 14.sp,
                                        color = ZundamonDarkGreen
                                    )
                                }
                                Text(item.headline, fontSize = 12.sp, fontWeight = FontWeight.Medium)
                                Text(item.backendTag, fontSize = 11.sp, color = ZundamonDarkGreen)
                                Text(item.detail, fontSize = 10.sp, color = Color.Gray)
                            }
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        OutlinedButton(
                            onClick = {
                                val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                                cm.setPrimaryClip(ClipData.newPlainText("Voiceger Benchmark", report.shareText))
                                Toast.makeText(context, "成绩单已复制，可直接发群聊对比！", Toast.LENGTH_SHORT).show()
                            },
                            modifier = Modifier.weight(1f)
                        ) {
                            Icon(Icons.Default.ContentCopy, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("复制成绩单", fontSize = 12.sp)
                        }
                        Button(
                            onClick = {
                                val intent = Intent(Intent.ACTION_SEND).apply {
                                    type = "text/plain"
                                    putExtra(Intent.EXTRA_SUBJECT, "Voiceger AI 算力跑分")
                                    putExtra(Intent.EXTRA_TEXT, report.shareText)
                                }
                                context.startActivity(Intent.createChooser(intent, "分享跑分成绩"))
                            },
                            modifier = Modifier.weight(1f)
                        ) {
                            Icon(Icons.Default.Share, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("分享成绩", fontSize = 12.sp)
                        }
                    }
                }
            }
        }

        // Comparison History (great for comparing Snapdragon NPU vs NNAPI vs CPU side-by-side!)
        if (state.benchHistory.size >= 2) {
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text("本次会话后端跑分对比", fontWeight = FontWeight.SemiBold, fontSize = 13.sp)
                        TextButton(onClick = { vm.clearBenchHistory() }) {
                            Text("清空", fontSize = 11.sp)
                        }
                    }
                    val maxScore = state.benchHistory.maxOf { it.totalScore }.coerceAtLeast(1)
                    for (hist in state.benchHistory) {
                        val ratio = hist.totalScore.toFloat() / maxScore.toFloat()
                        Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Text(
                                    "${hist.backend.shortLabel} (${hist.timestampLabel}) · ${hist.rankLabel}",
                                    fontSize = 11.sp
                                )
                                Text(
                                    "${hist.totalScore} 分",
                                    fontSize = 12.sp,
                                    fontWeight = FontWeight.Bold,
                                    color = ZundamonDarkGreen
                                )
                            }
                            LinearProgressIndicator(
                                progress = { ratio },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(6.dp)
                            )
                        }
                    }
                }
            }
        }

        VoicegerFooter()
    }
}

@Composable
private fun ModelsScreen(state: VoicegerUiState, vm: VoicegerViewModel) {
    val context = LocalContext.current
    var showClearOutputsDialog by remember { mutableStateOf(false) }
    val zipPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            vm.importModelsZip(uri)
        }
    }

    if (showClearOutputsDialog) {
        AlertDialog(
            onDismissRequest = { showClearOutputsDialog = false },
            title = { Text("清空全部导出音频？") },
            text = { Text("将永久删除 App 导出目录内的全部 ${state.outputFiles.size} 个音频文件（不影响已分享出去的文件）。") },
            confirmButton = {
                TextButton(
                    onClick = {
                        showClearOutputsDialog = false
                        vm.clearAllOutputFiles()
                    }
                ) {
                    Text("确认清空", color = Color(0xFFC62828))
                }
            },
            dismissButton = {
                TextButton(onClick = { showClearOutputsDialog = false }) {
                    Text("取消")
                }
            }
        )
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        // Backend selector card
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("推理后端选择", fontWeight = FontWeight.SemiBold, fontSize = 14.sp)
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    FilterChip(
                        selected = state.backend == ComputeBackend.NNAPI,
                        onClick = { vm.setBackend(ComputeBackend.NNAPI) },
                        label = { Text("通用 NPU (NNAPI)", fontSize = 12.sp) }
                    )
                    FilterChip(
                        selected = state.backend == ComputeBackend.CPU,
                        onClick = { vm.setBackend(ComputeBackend.CPU) },
                        label = { Text("ARM64 CPU (6核)", fontSize = 12.sp) }
                    )
                    FilterChip(
                        selected = state.backend == ComputeBackend.QNN_HTP,
                        onClick = { vm.setBackend(ComputeBackend.QNN_HTP) },
                        label = { Text("骁龙 NPU (QNN HTP)", fontSize = 12.sp) }
                    )
                }
                Text(
                    "已内置全芯片加速驱动：骁龙自动启用 Hexagon HTP NPU，天玑 / 紫光展锐 / 三星 / Tensor 自动走通用 NPU (NNAPI)，也可手动切 CPU 6核。",
                    fontSize = 11.sp,
                    color = Color.Gray
                )
            }
        }

        // Model & Snapdragon NPU Expansion Pack manager
        Card(
            modifier = Modifier.fillMaxWidth(),
            colors = CardDefaults.cardColors(containerColor = Color(0xFFE8F5E9))
        ) {
            Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("模型与内置驱动状态", fontWeight = FontWeight.Bold, fontSize = 14.sp, color = ZundamonDarkGreen)
                Text(
                    "基础模型：TTS ${if (state.ttsReady) "✅" else "❌"}  |  RVC ${if (state.rvcReady) "✅" else "❌"}",
                    fontSize = 13.sp,
                    fontWeight = FontWeight.Medium
                )
                Text(
                    "高通 Hexagon HTP NPU 驱动（V68~V81）：${if (state.snapdragonNpuReady) "✅ 已内置就绪（免扩展包）" else "未检测到"}",
                    fontSize = 12.sp,
                    color = if (state.snapdragonNpuReady) ZundamonDarkGreen else Color.DarkGray
                )
                Button(
                    onClick = { zipPicker.launch(arrayOf("application/zip", "application/octet-stream", "*/*")) },
                    enabled = !state.isBusy,
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Icon(Icons.Default.FolderZip, contentDescription = null)
                    Spacer(Modifier.width(8.dp))
                    Text(if (state.isBusy) "正在导入解压..." else "导入自定义/更新模型包 (.zip)")
                }
                Text(
                    "存放路径: ${state.modelsRootPath}",
                    fontSize = 10.sp,
                    fontFamily = FontFamily.Monospace,
                    color = Color.DarkGray
                )
            }
        }

        // Device & Memory card
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("设备与内存状态（自动互斥释放保护）", fontWeight = FontWeight.SemiBold, fontSize = 14.sp)
                state.memInfo?.let { m ->
                    Text("SoC: ${m.socInfo}", fontSize = 12.sp)
                    Text("系统内存: 可用 ${m.availMb} MB / 总计 ${m.totalMb} MB", fontSize = 12.sp)
                    Text("App 占用: ${m.appUsedMb} MB | 当前驻留引擎: ${state.activeEngine}", fontSize = 12.sp)
                }
                Spacer(Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = { vm.refreshSystemStatus() }, modifier = Modifier.weight(1f)) {
                        Text("刷新状态")
                    }
                    Button(
                        onClick = { vm.releaseAllEngines() },
                        modifier = Modifier.weight(1f),
                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF546E7A))
                    ) {
                        Text("释放模型内存")
                    }
                }
            }
        }

        // Exported Audio Files Manager
        val totalOutputBytes = state.outputFiles.sumOf { it.sizeBytes }
        val dateFmt = remember { SimpleDateFormat("MM-dd HH:mm", Locale.US) }
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("已导出音频管理", fontWeight = FontWeight.SemiBold, fontSize = 14.sp)
                        Text(
                            String.format(
                                Locale.US,
                                "共 %d 个文件，占用 %.1f MB",
                                state.outputFiles.size,
                                totalOutputBytes / (1024.0 * 1024.0)
                            ),
                            fontSize = 11.sp,
                            color = Color.Gray
                        )
                    }
                    if (state.outputFiles.isNotEmpty()) {
                        OutlinedButton(
                            onClick = { showClearOutputsDialog = true },
                            colors = ButtonDefaults.outlinedButtonColors(contentColor = Color(0xFFC62828))
                        ) {
                            Icon(Icons.Default.DeleteSweep, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(4.dp))
                            Text("全部清空", fontSize = 12.sp)
                        }
                    }
                }
                if (state.outputFiles.isEmpty()) {
                    Text("暂无已导出音频", fontSize = 12.sp, color = Color.Gray)
                } else {
                    HorizontalDivider()
                    for (item in state.outputFiles) {
                        val isPlayingThis = state.playingPath == item.file.absolutePath
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(item.name, fontSize = 11.sp, fontWeight = FontWeight.Medium)
                                Text(
                                    String.format(
                                        Locale.US,
                                        "%.2f MB · %s",
                                        item.sizeBytes / (1024.0 * 1024.0),
                                        dateFmt.format(Date(item.lastModified))
                                    ),
                                    fontSize = 10.sp,
                                    color = Color.Gray
                                )
                            }
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                IconButton(onClick = { vm.togglePlayFile(item.file) }, modifier = Modifier.size(34.dp)) {
                                    Icon(
                                        if (isPlayingThis) Icons.Default.Stop else Icons.Default.PlayArrow,
                                        contentDescription = "播放",
                                        tint = ZundamonDarkGreen,
                                        modifier = Modifier.size(20.dp)
                                    )
                                }
                                IconButton(
                                    onClick = {
                                        runCatching {
                                            val uri = FileProvider.getUriForFile(
                                                context, "${context.packageName}.fileprovider", item.file
                                            )
                                            val shareIntent = Intent(Intent.ACTION_SEND).apply {
                                                type = "audio/wav"
                                                putExtra(Intent.EXTRA_STREAM, uri)
                                                putExtra(Intent.EXTRA_SUBJECT, item.name)
                                                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                                            }
                                            context.startActivity(Intent.createChooser(shareIntent, "分享音频"))
                                        }
                                    },
                                    modifier = Modifier.size(34.dp)
                                ) {
                                    Icon(Icons.Default.Share, contentDescription = "分享", modifier = Modifier.size(18.dp))
                                }
                                IconButton(onClick = { vm.deleteOutputFile(item.file) }, modifier = Modifier.size(34.dp)) {
                                    Icon(
                                        Icons.Default.Delete,
                                        contentDescription = "删除",
                                        tint = Color(0xFFC62828),
                                        modifier = Modifier.size(18.dp)
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }

        // Detailed checklist
        Text("基础模型与词典清单", fontWeight = FontWeight.SemiBold, fontSize = 14.sp)
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                for (item in state.modelStatuses) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = "${if (item.exists) "✅" else "❌"} [${item.category}] ${item.relativePath}",
                            fontSize = 11.sp,
                            modifier = Modifier.weight(1f)
                        )
                        if (item.exists) {
                            Text(
                                text = String.format(Locale.US, "%.1f MB", item.sizeBytes / 1_000_000.0),
                                fontSize = 11.sp,
                                color = Color.Gray
                            )
                        }
                    }
                }
            }
        }

        VoicegerFooter()
    }
}

@Composable
private fun OutputAudioCard(
    title: String,
    file: File,
    metrics: String,
    isPlaying: Boolean,
    onTogglePlay: () -> Unit,
    onDelete: () -> Unit
) {
    val context = LocalContext.current
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = Color(0xFFE8F5E9))
    ) {
        Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(title, fontWeight = FontWeight.Bold, fontSize = 14.sp, color = ZundamonDarkGreen)
            Text(metrics, fontSize = 12.sp)
            Text("文件: ${file.name}", fontSize = 11.sp, color = Color.DarkGray)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Button(onClick = onTogglePlay, modifier = Modifier.weight(1f)) {
                    Icon(if (isPlaying) Icons.Default.Stop else Icons.Default.PlayArrow, contentDescription = null)
                    Spacer(Modifier.width(4.dp))
                    Text(if (isPlaying) "停止" else "播放", fontSize = 12.sp)
                }
                OutlinedButton(
                    onClick = {
                        runCatching {
                            val uri = FileProvider.getUriForFile(
                                context,
                                "${context.packageName}.fileprovider",
                                file
                            )
                            val shareIntent = Intent(Intent.ACTION_SEND).apply {
                                type = "audio/wav"
                                putExtra(Intent.EXTRA_STREAM, uri)
                                putExtra(Intent.EXTRA_SUBJECT, file.name)
                                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                            }
                            context.startActivity(Intent.createChooser(shareIntent, "分享音频"))
                        }
                    },
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(Icons.Default.Share, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(4.dp))
                    Text("分享", fontSize = 12.sp)
                }
                OutlinedButton(
                    onClick = onDelete,
                    colors = ButtonDefaults.outlinedButtonColors(contentColor = Color(0xFFC62828))
                ) {
                    Icon(Icons.Default.Delete, contentDescription = "删除", modifier = Modifier.size(18.dp))
                }
            }
        }
    }
}

@Composable
private fun VoicegerFooter() {
    val context = LocalContext.current
    Spacer(Modifier.height(8.dp))
    HorizontalDivider()
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 10.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        Text(
            text = "原项目仓库：$UPSTREAM_REPO_URL",
            fontSize = 11.sp,
            color = ZundamonDarkGreen,
            textDecoration = TextDecoration.Underline,
            modifier = Modifier.clickable {
                runCatching {
                    context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(UPSTREAM_REPO_URL)))
                }
            }
        )
        Text(
            text = "Android 移植作者：xt & Gemini 4 Neon",
            fontSize = 11.sp,
            color = Color.Gray,
            fontWeight = FontWeight.Medium
        )
    }
}
