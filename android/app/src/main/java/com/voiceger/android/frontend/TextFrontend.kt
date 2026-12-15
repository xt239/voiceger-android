package com.voiceger.android.frontend

import android.util.Log
import com.voiceger.android.nativebridge.NativeBridge
import org.json.JSONObject
import java.io.File
import java.util.Locale

enum class TargetLanguage(val label: String, val code: String) {
    AUTO("中日英混合（自动）", "auto"),
    CHINESE("中文", "zh"),
    JAPANESE("日本語", "ja"),
    ENGLISH("English", "en")
}

data class FrontendSegment(
    val language: String, // "zh", "ja", "en"
    val rawText: String,
    val phonemeIds: LongArray,
    val word2ph: IntArray, // Only populated for "zh" (aligns 1:1 with normalized Chinese chars for BERT)
    val bertText: String   // Normalized Chinese text for BERT tokenizer
)

/**
 * Pure Kotlin + JNI (OpenJTalk) Multilingual Text Frontend for Voiceger v2 (ZH / JA / EN).
 * Maps input text into GPT-SoVITS v2 phoneme IDs (symbols_v2) + BERT word2ph alignment.
 */
class TextFrontend(private val modelsRoot: File) {
    companion object {
        private const val TAG = "VoicegerFrontend"
        private val PUNCT_MAP = mapOf(
            '：' to ",", '；' to ",", '，' to ",", '。' to ".",
            '！' to "!", '？' to "?", '、' to ",", '…' to "…",
            '—' to "-", '–' to "-", '·' to ",", '\n' to "."
        )
        private val VALID_PUNCT = setOf("!", "?", "…", ",", ".", "-")
        private val DIGIT_ZH = arrayOf("零", "一", "二", "三", "四", "五", "六", "七", "八", "九")
    }

    private val symbolToId = HashMap<String, Int>()
    private val zhPinyinDict = HashMap<Char, String>()
    private val opencpopMap = HashMap<String, List<String>>()
    private val enCmuDict = HashMap<String, List<String>>()
    private val bertVocab = HashMap<String, Int>()

    private var openJTalkReady = false
    private var initialized = false

    fun init(): Boolean {
        if (initialized) return true
        val feDir = File(modelsRoot, "tts/frontend")
        if (!feDir.exists()) return false

        // 1. Load symbols_v2.json
        val symFile = File(feDir, "symbols_v2.json")
        if (!symFile.exists()) return false
        val symObj = JSONObject(symFile.readText()).getJSONObject("symbol_to_id")
        symObj.keys().forEach { k -> symbolToId[k] = symObj.getInt(k) }

        // 2. Load zh_pinyin_dict.json
        val pyFile = File(feDir, "zh_pinyin_dict.json")
        if (pyFile.exists()) {
            val pyObj = JSONObject(pyFile.readText())
            pyObj.keys().forEach { k ->
                if (k.isNotEmpty()) zhPinyinDict[k[0]] = pyObj.getString(k)
            }
        }

        // 3. Load opencpop-strict.txt (pinyin_no_tone -> [initial, final])
        val ocFile = File(feDir, "opencpop-strict.txt")
        if (ocFile.exists()) {
            ocFile.readLines().forEach { line ->
                val parts = line.trim().split('\t')
                if (parts.size >= 2) {
                    val key = parts[0].trim()
                    val vals = parts[1].trim().split(' ').filter { it.isNotEmpty() }
                    if (key.isNotEmpty() && vals.isNotEmpty()) {
                        opencpopMap[key] = vals
                    }
                }
            }
        }

        // 4. Load en_cmudict.json
        val cmuFile = File(feDir, "en_cmudict.json")
        if (cmuFile.exists()) {
            val cmuObj = JSONObject(cmuFile.readText())
            cmuObj.keys().forEach { word ->
                val arr = cmuObj.getJSONArray(word)
                val list = ArrayList<String>(arr.length())
                for (i in 0 until arr.length()) list.add(arr.getString(i))
                enCmuDict[word] = list
            }
        }

        // 5. Load bert_vocab.txt for Chinese RoBERTa WordPiece tokenizer
        val vocabFile = File(feDir, "bert_vocab.txt")
        if (vocabFile.exists()) {
            vocabFile.readLines().forEachIndexed { idx, token ->
                bertVocab[token.trim()] = idx
            }
        }

        // 6. Initialize native OpenJTalk for Japanese
        val ojtDicDir = File(feDir, "open_jtalk_dic")
        if (ojtDicDir.exists()) {
            openJTalkReady = NativeBridge.openJTalkInit(ojtDicDir.absolutePath)
            Log.i(TAG, "OpenJTalk init=$openJTalkReady from ${ojtDicDir.absolutePath}")
        }

        initialized = true
        Log.i(
            TAG,
            "Frontend loaded: symbols=${symbolToId.size}, zh=${zhPinyinDict.size}, " +
                "opencpop=${opencpopMap.size}, en=${enCmuDict.size}, bertVocab=${bertVocab.size}"
        )
        return true
    }

    fun release() {
        if (openJTalkReady) {
            NativeBridge.openJTalkRelease()
            openJTalkReady = false
        }
        initialized = false
    }

    /**
     * Splits long input text into sentence chunks (<= ~maxChars chars per chunk) so each sentence
     * decodes cleanly inside the static KV-cache window (MAX_CACHE=512) without attention drift.
     */
    fun splitSentences(text: String, maxChars: Int = 60): List<String> {
        val cleaned = text.trim()
        if (cleaned.isEmpty()) return emptyList()
        val softLimit = (maxChars * 3 / 5).coerceAtLeast(18)
        val hardLimit = maxChars.coerceAtLeast(24)
        val result = ArrayList<String>()
        val sb = StringBuilder()
        for (ch in cleaned) {
            sb.append(ch)
            val isStrongBreak = ch in charArrayOf('。', '！', '？', '!', '?', '\n') && sb.length >= 4
            val isSoftBreak = ch in charArrayOf('，', ',', '、', ';', '；') && sb.length >= softLimit
            if (isStrongBreak || isSoftBreak || sb.length >= hardLimit) {
                val s = sb.toString().trim()
                if (s.isNotEmpty()) result.add(s)
                sb.clear()
            }
        }
        val rem = sb.toString().trim()
        if (rem.isNotEmpty()) result.add(rem)
        return result
    }

    /**
     * Converts a single sentence into language-tagged phoneme segments ready for GPT-SoVITS v2.
     */
    fun processSentence(sentence: String, langMode: TargetLanguage): List<FrontendSegment> {
        if (!initialized) init()
        val rawSegments = when (langMode) {
            TargetLanguage.CHINESE -> listOf("zh" to sentence)
            TargetLanguage.JAPANESE -> listOf("ja" to sentence)
            TargetLanguage.ENGLISH -> listOf("en" to sentence)
            TargetLanguage.AUTO -> segmentMultilingual(sentence)
        }

        val out = ArrayList<FrontendSegment>()
        for ((lang, txt) in rawSegments) {
            val trimmed = txt.trim()
            if (trimmed.isEmpty()) continue
            val seg = when (lang) {
                "zh" -> g2pChinese(trimmed)
                "ja" -> g2pJapanese(trimmed)
                else -> g2pEnglish(trimmed)
            }
            if (seg.phonemeIds.isNotEmpty()) {
                out.add(seg)
            }
        }
        return out
    }

    /**
     * Tokenizes normalized Chinese text into Chinese RoBERTa BERT input IDs: [CLS] c1 c2 ... [SEP].
     */
    fun tokenizeChineseForBert(normText: String): Triple<LongArray, LongArray, LongArray> {
        val clsId = (bertVocab["[CLS]"] ?: 101).toLong()
        val sepId = (bertVocab["[SEP]"] ?: 102).toLong()
        val unkId = (bertVocab["[UNK]"] ?: 100).toLong()

        val ids = LongArray(normText.length + 2)
        val mask = LongArray(normText.length + 2) { 1L }
        val typeIds = LongArray(normText.length + 2) { 0L }

        ids[0] = clsId
        for (i in normText.indices) {
            val ch = normText[i].lowercaseChar().toString()
            ids[i + 1] = (bertVocab[ch] ?: unkId).toLong()
        }
        ids[normText.length + 1] = sepId
        return Triple(ids, mask, typeIds)
    }

    private fun segmentMultilingual(text: String): List<Pair<String, String>> {
        val hasKana = text.any { isKana(it) }
        val segments = ArrayList<Pair<String, String>>()
        var curLang: String? = null
        val sb = StringBuilder()

        fun flush() {
            if (curLang != null && sb.isNotEmpty()) {
                segments.add(curLang!! to sb.toString())
                sb.clear()
            }
        }

        for (ch in text) {
            val charLang = when {
                isKana(ch) -> "ja"
                isCjk(ch) -> if (hasKana) "ja" else "zh"
                ch in 'A'..'Z' || ch in 'a'..'z' -> "en"
                else -> curLang ?: if (hasKana) "ja" else "zh"
            }
            if (curLang != null && curLang != charLang) {
                flush()
            }
            curLang = charLang
            sb.append(ch)
        }
        flush()
        return segments
    }

    private fun g2pChinese(text: String): FrontendSegment {
        val normSb = StringBuilder()
        val phones = ArrayList<String>()
        val word2ph = ArrayList<Int>()

        // Simple digit expansion for Chinese
        val expanded = buildString {
            for (ch in text) {
                if (ch in '0'..'9') append(DIGIT_ZH[ch - '0'])
                else append(ch)
            }
        }

        for (ch in expanded) {
            val mappedPunct = PUNCT_MAP[ch]
            if (mappedPunct != null) {
                normSb.append(mappedPunct)
                phones.add(mappedPunct)
                word2ph.add(1)
                continue
            }
            if (ch.toString() in VALID_PUNCT) {
                normSb.append(ch)
                phones.add(ch.toString())
                word2ph.add(1)
                continue
            }
            val pyRaw = zhPinyinDict[ch]
            if (pyRaw != null) {
                normSb.append(ch)
                val tone = if (pyRaw.last().isDigit()) pyRaw.last() else '5'
                val base = if (pyRaw.last().isDigit()) pyRaw.dropLast(1) else pyRaw
                val cleanBase = base.replace("ü", "v").replace("u:", "v")
                val pair = opencpopMap[cleanBase]
                if (pair != null && pair.size == 2) {
                    val init = pair[0]
                    val fin = "${pair[1]}$tone"
                    if (symbolToId.containsKey(init) && symbolToId.containsKey(fin)) {
                        phones.add(init)
                        phones.add(fin)
                        word2ph.add(2)
                    } else if (symbolToId.containsKey(fin)) {
                        phones.add(fin)
                        word2ph.add(1)
                    } else {
                        phones.add("SP")
                        word2ph.add(1)
                    }
                } else {
                    val fallbackFin = "${cleanBase}$tone"
                    if (symbolToId.containsKey(fallbackFin)) {
                        phones.add(fallbackFin)
                    } else {
                        phones.add("SP")
                    }
                    word2ph.add(1)
                }
            } else if (ch == ' ') {
                continue
            }
        }

        val ids = phonesToIds(phones)
        return FrontendSegment(
            language = "zh",
            rawText = text,
            phonemeIds = ids,
            word2ph = word2ph.toIntArray(),
            bertText = normSb.toString()
        )
    }

    private fun g2pJapanese(text: String): FrontendSegment {
        val phones = ArrayList<String>()
        val normalized = text.replace("％", "パーセント")
        val regex = Regex("[^A-Za-z0-9\\u3005\\u3040-\\u30ff\\u4e00-\\u9fff\\uff11-\\uff19\\uff21-\\uff3a\\uff41-\\uff5a\\uff66-\\uff9d]+")
        var lastIdx = 0
        for (match in regex.findAll(normalized)) {
            if (match.range.first > lastIdx) {
                val chunk = normalized.substring(lastIdx, match.range.first)
                appendOpenJTalkPhones(chunk, phones)
            }
            val markStr = match.value.trim()
            if (markStr.isNotEmpty()) {
                val mapped = PUNCT_MAP[markStr[0]] ?: markStr[0].toString()
                if (mapped in VALID_PUNCT) phones.add(mapped)
            }
            lastIdx = match.range.last + 1
        }
        if (lastIdx < normalized.length) {
            appendOpenJTalkPhones(normalized.substring(lastIdx), phones)
        }
        return FrontendSegment(
            language = "ja",
            rawText = text,
            phonemeIds = phonesToIds(phones),
            word2ph = IntArray(0),
            bertText = ""
        )
    }

    private fun appendOpenJTalkPhones(chunk: String, out: MutableList<String>) {
        if (openJTalkReady) {
            val res = NativeBridge.openJTalkG2p(chunk)
            if (res.isNotBlank()) {
                for (tok in res.split(' ')) {
                    if (tok.isNotEmpty()) out.add(tok)
                }
                return
            }
        }
        // Fallback kana-to-romaji phoneme mapping if OpenJTalk dictionary wasn't loaded
        for (ch in chunk) {
            val p = FALLBACK_KANA[ch]
            if (p != null) out.addAll(p)
        }
    }

    private fun g2pEnglish(text: String): FrontendSegment {
        val phones = ArrayList<String>()
        val tokens = Regex("[A-Za-z']+|[.,!?\\-]").findAll(text)
        for (m in tokens) {
            val tok = m.value
            if (tok in VALID_PUNCT) {
                phones.add(tok)
                continue
            }
            val key = tok.lowercase(Locale.US)
            val dictPhones = enCmuDict[key] ?: enCmuDict[key.replace("'", "")]
            if (dictPhones != null) {
                phones.addAll(dictPhones)
            } else {
                // Rule-based letter/grapheme fallback for OOV English words
                phones.addAll(fallbackEnglishWord(key))
            }
        }
        return FrontendSegment(
            language = "en",
            rawText = text,
            phonemeIds = phonesToIds(phones),
            word2ph = IntArray(0),
            bertText = ""
        )
    }

    private fun fallbackEnglishWord(word: String): List<String> {
        val res = ArrayList<String>()
        var i = 0
        while (i < word.length) {
            val two = if (i + 1 < word.length) word.substring(i, i + 2) else ""
            when (two) {
                "sh" -> { res.add("SH"); i += 2; continue }
                "ch" -> { res.add("CH"); i += 2; continue }
                "th" -> { res.add("TH"); i += 2; continue }
                "ng" -> { res.add("NG"); i += 2; continue }
                "ee" -> { res.add("IY1"); i += 2; continue }
                "oo" -> { res.add("UW1"); i += 2; continue }
                "ai", "ay" -> { res.add("EY1"); i += 2; continue }
            }
            when (word[i]) {
                'a' -> res.add("AE1")
                'b' -> res.add("B")
                'c' -> res.add("K")
                'd' -> res.add("D")
                'e' -> res.add("EH1")
                'f' -> res.add("F")
                'g' -> res.add("G")
                'h' -> res.add("HH")
                'i' -> res.add("IH1")
                'j' -> res.add("JH")
                'k' -> res.add("K")
                'l' -> res.add("L")
                'm' -> res.add("M")
                'n' -> res.add("N")
                'o' -> res.add("AO1")
                'p' -> res.add("P")
                'q' -> res.add("K")
                'r' -> res.add("R")
                's' -> res.add("S")
                't' -> res.add("T")
                'u' -> res.add("AH1")
                'v' -> res.add("V")
                'w' -> res.add("W")
                'x' -> { res.add("K"); res.add("S") }
                'y' -> res.add("Y")
                'z' -> res.add("Z")
            }
            i++
        }
        return res
    }

    private fun phonesToIds(phones: List<String>): LongArray {
        val unk = symbolToId["UNK"] ?: 0
        val out = ArrayList<Long>(phones.size)
        for (p in phones) {
            val mapped = if (p == "'") "-" else p
            val id = symbolToId[mapped]
            if (id != null) {
                out.add(id.toLong())
            } else {
                out.add(unk.toLong())
            }
        }
        return out.toLongArray()
    }

    private fun isKana(ch: Char): Boolean = ch in '\u3040'..'\u30FF'
    private fun isCjk(ch: Char): Boolean = ch in '\u4E00'..'\u9FFF'

    private val FALLBACK_KANA = mapOf(
        'あ' to listOf("a"), 'い' to listOf("i"), 'う' to listOf("u"), 'え' to listOf("e"), 'お' to listOf("o"),
        'か' to listOf("k", "a"), 'き' to listOf("k", "i"), 'く' to listOf("k", "u"), 'け' to listOf("k", "e"), 'こ' to listOf("k", "o"),
        'さ' to listOf("s", "a"), 'し' to listOf("sh", "i"), 'す' to listOf("s", "u"), 'せ' to listOf("s", "e"), 'そ' to listOf("s", "o"),
        'た' to listOf("t", "a"), 'ち' to listOf("ch", "i"), 'つ' to listOf("ts", "u"), 'て' to listOf("t", "e"), 'と' to listOf("t", "o"),
        'な' to listOf("n", "a"), 'に' to listOf("n", "i"), 'ぬ' to listOf("n", "u"), 'ね' to listOf("n", "e"), 'の' to listOf("n", "o"),
        'は' to listOf("h", "a"), 'ひ' to listOf("h", "i"), 'ふ' to listOf("f", "u"), 'へ' to listOf("h", "e"), 'ほ' to listOf("h", "o"),
        'ま' to listOf("m", "a"), 'み' to listOf("m", "i"), 'む' to listOf("m", "u"), 'め' to listOf("m", "e"), 'も' to listOf("m", "o"),
        'や' to listOf("y", "a"), 'ゆ' to listOf("y", "u"), 'よ' to listOf("y", "o"),
        'ら' to listOf("r", "a"), 'り' to listOf("r", "i"), 'る' to listOf("r", "u"), 'れ' to listOf("r", "e"), 'ろ' to listOf("r", "o"),
        'わ' to listOf("w", "a"), 'を' to listOf("o"), 'ん' to listOf("N"),
        'ず' to listOf("z", "u"), 'だ' to listOf("d", "a"), 'で' to listOf("d", "e"), 'ど' to listOf("d", "o")
    )
}
