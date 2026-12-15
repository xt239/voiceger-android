package com.voiceger.android.audio

import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

data class MidiNote(
    val midiPitch: Int,      // 24..108 (C1..C8)
    val startFrame: Int,     // 100fps frame index (10ms/frame)
    val endFrame: Int,       // exclusive
    val velocity: Int        // 55..118
)

data class MidiExportSummary(
    val file: File,
    val noteCount: Int,
    val minNoteName: String,
    val maxNoteName: String,
    val durationSec: Double,
    val bpm: Int,
    val includePitchBend: Boolean
)

data class BpmEstimate(
    val bpm: Int,
    val confidence: Float,
    val confident: Boolean
)

/**
 * Converts 100fps singing vocal F0 + RMS envelope into a strictly monophonic
 * Standard MIDI File (SMF Format 1, PPQ=480) tailored for VOCALOID, Synthesizer V,
 * OpenUtau, UTAU, and DAWs.
 */
object VocalMidiExporter {
    private const val PPQ = 480
    private const val FRAME_RATE = 100.0
    private const val MIN_MIDI = 24
    private const val MAX_MIDI = 108
    private const val PITCH_BEND_RANGE_SEMITONES = 2.0
    private val NOTE_NAMES = arrayOf("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

    private data class CandidateNote(
        val pitch: Int,
        val startFrame: Int,
        val endFrame: Int,
        val meanRms: Float
    )

    private data class QuantizedNote(
        val pitch: Int,
        val startFrame: Int,
        val endFrame: Int,
        var startTick: Int,
        var endTick: Int,
        val velocity: Int
    )

    private data class MidiEvent(
        val tick: Int,
        val priority: Int,
        val data: ByteArray
    )

    fun exportVocalMidi(
        f0Hz: FloatArray,
        rms100fps: FloatArray,
        outFile: File,
        semitoneShift: Int = 0,
        bpm: Int = 120,
        minNoteFrames: Int = 5,
        includePitchBend: Boolean = false
    ): MidiExportSummary {
        require(f0Hz.isNotEmpty()) { "未检测到音高序列" }
        val safeBpm = bpm.coerceIn(60, 200)
        val n = f0Hz.size
        val rmsLen = min(n, rms100fps.size)
        val ln2 = ln(2.0)

        // 1. Adaptive hysteresis RMS vocal gate (-24 dB / -30 dB) + 5-frame median filter
        val voicedRmsInit = ArrayList<Float>()
        for (t in 0 until rmsLen) {
            val hz = f0Hz[t]
            val r = rms100fps[t]
            if (hz in 55f..1200f && hz.isFinite() && r.isFinite() && r > 0.002f) {
                voicedRmsInit.add(r)
            }
        }
        val refRms = if (voicedRmsInit.isNotEmpty()) {
            voicedRmsInit.sort()
            voicedRmsInit[(voicedRmsInit.size * 0.90).toInt().coerceIn(0, voicedRmsInit.lastIndex)].coerceAtLeast(1e-4f)
        } else {
            0f
        }
        val gateHigh = if (refRms > 0f) max(0.006f, refRms * 0.065f) else 0f
        val gateLow = if (refRms > 0f) max(0.003f, refRms * 0.032f) else 0f
        val activeRms = BooleanArray(n) { refRms <= 0f }
        if (refRms > 0f) {
            var isOn = false
            for (t in 0 until rmsLen) {
                val r = if (rms100fps[t].isFinite()) rms100fps[t] else 0f
                if (!isOn) {
                    if (r >= gateHigh) isOn = true
                } else {
                    if (r < gateLow) isOn = false
                }
                activeRms[t] = isOn
            }
        }

        val rawMidi = FloatArray(n) { t ->
            val hz = f0Hz[t]
            if (activeRms[t] && hz in 55f..1200f && hz.isFinite()) {
                (69.0 + 12.0 * ln(hz / 440.0) / ln2 + semitoneShift).toFloat()
            } else {
                Float.NaN
            }
        }

        val midiF = rawMidi.copyOf()
        val buf = FloatArray(5)
        for (t in 0 until n) {
            if (!rawMidi[t].isFinite()) continue
            var cnt = 0
            for (k in max(0, t - 2)..min(n - 1, t + 2)) {
                val v = rawMidi[k]
                if (v.isFinite()) buf[cnt++] = v
            }
            if (cnt > 0) {
                buf.sort(0, cnt)
                midiF[t] = buf[cnt / 2]
            }
        }

        // 2. Global 1D Viterbi DP over {REST, C2..C7} (62 states)
        // Eliminates portamento scoops, vibrato flickers, and octave glitches globally while keeping true fast notes.
        val pMin = 36 // C2
        val pMax = 96 // C7
        val numPitches = pMax - pMin + 1
        val nStates = numPitches + 1 // 0 = REST, 1..61 = pMin..pMax
        val sixteenthFrames = (1500.0 / safeBpm).coerceIn(6.0, 16.0)
        val changePen = 0.85 * sixteenthFrames
        val restSwitch = 0.55 * sixteenthFrames
        val refRmsSafe = max(refRms.toDouble(), 1e-4)

        var dp = DoubleArray(nStates) { 1e9 }
        dp[0] = 0.0
        var newDp = DoubleArray(nStates)
        val back = ByteArray(n * nStates)

        for (t in 0 until n) {
            var best1Idx = 1
            var best1Val = dp[1]
            var best2Idx = 2
            var best2Val = dp[2]
            if (best2Val < best1Val) {
                best1Idx = 2; best1Val = dp[2]
                best2Idx = 1; best2Val = dp[1]
            }
            for (i in 3 until nStates) {
                val v = dp[i]
                if (v < best1Val) {
                    best2Idx = best1Idx; best2Val = best1Val
                    best1Idx = i; best1Val = v
                } else if (v < best2Val) {
                    best2Idx = i; best2Val = v
                }
            }

            val rowBase = t * nStates
            val stayRest = dp[0]
            val fromPitch = best1Val + restSwitch
            if (stayRest <= fromPitch) {
                newDp[0] = stayRest
                back[rowBase] = 0
            } else {
                newDp[0] = fromPitch
                back[rowBase] = best1Idx.toByte()
            }

            val restToPitch = dp[0] + restSwitch
            for (i in 1 until nStates) {
                var bestC = dp[i]
                var bestPrev = i
                if (restToPitch < bestC) {
                    bestC = restToPitch
                    bestPrev = 0
                }
                val otherIdx = if (i == best1Idx) best2Idx else best1Idx
                val otherVal = if (i == best1Idx) best2Val else best1Val
                val pen = changePen + if (abs(i - otherIdx) >= 11) 10.0 else 0.0
                if (otherVal + pen < bestC) {
                    bestC = otherVal + pen
                    bestPrev = otherIdx
                }
                newDp[i] = bestC
                back[rowBase + i] = bestPrev.toByte()
            }

            val mf = midiF[t]
            if (mf.isFinite()) {
                val r = if (t < rmsLen && rms100fps[t].isFinite()) rms100fps[t].toDouble() else 0.0
                val w = 0.7 + 0.6 * min(1.0, r / refRmsSafe)
                newDp[0] += w * 2.8
                val mfD = mf.toDouble()
                for (i in 1 until nStates) {
                    val d = (pMin + i - 1) - mfD
                    newDp[i] += w * min(d * d, 6.0)
                }
            } else {
                for (i in 1 until nStates) {
                    newDp[i] += 1.6
                }
            }

            val tmp = dp
            dp = newDp
            newDp = tmp
        }

        val path = ByteArray(n)
        var bestFinal = 0
        var bestFinalVal = dp[0]
        for (i in 1 until nStates) {
            if (dp[i] < bestFinalVal) {
                bestFinalVal = dp[i]
                bestFinal = i
            }
        }
        var curSt = bestFinal
        for (t in n - 1 downTo 0) {
            path[t] = curSt.toByte()
            curSt = back[t * nStates + curSt].toInt() and 0xFF
        }

        // 3. Extract contiguous Viterbi pitch segments + repeated same-pitch syllable split
        val rawNotes = ArrayList<CandidateNote>()
        val minSyllableFrames = (sixteenthFrames * 0.85).roundToInt().coerceAtLeast(4)
        fun segMeanRms(s: Int, e: Int): Float {
            if (rmsLen <= 0) return 0f
            var sum = 0.0
            var cnt = 0
            for (f in s until min(e, rmsLen)) {
                val v = rms100fps[f]
                if (v.isFinite()) {
                    sum += v
                    cnt++
                }
            }
            return if (cnt > 0) (sum / cnt).toFloat() else 0f
        }

        var t = 0
        while (t < n) {
            val st = path[t].toInt() and 0xFF
            if (st == 0) {
                t++
                continue
            }
            var segStart = t
            var localPeakRms = if (t < rmsLen && rms100fps[t].isFinite()) rms100fps[t] else 0f
            t++
            while (t < n && (path[t].toInt() and 0xFF) == st) {
                if (t < rmsLen && rms100fps[t].isFinite()) {
                    localPeakRms = max(localPeakRms * 0.985f, rms100fps[t])
                }
                if ((t - segStart >= minSyllableFrames) && (t in 2 until rmsLen) && localPeakRms > 0.015f) {
                    val rPrev = rms100fps[t - 2]
                    val rCur = rms100fps[t]
                    if (rPrev < localPeakRms * 0.35f && rCur > rPrev * 2.0f && rCur > gateHigh * 1.5f) {
                        rawNotes.add(CandidateNote(pMin + st - 1, segStart, t, segMeanRms(segStart, t)))
                        segStart = t
                        localPeakRms = rCur
                    }
                }
                t++
            }
            if (t - segStart >= min(minNoteFrames, 4)) {
                rawNotes.add(CandidateNote(pMin + st - 1, segStart, t, segMeanRms(segStart, t)))
            }
        }

        check(rawNotes.isNotEmpty()) {
            "未检测到有效人声音高，请确认输入包含清晰人声（若含伴奏请开启「自动提取人声」）"
        }

        // 4. Beat-phase alignment + Strict {2, 3, 4, 6, 8, 12, 16} Musical Grid Quantization (PPQ = 480)
        fun frameToRawTick(fr: Int): Double =
            fr * (1.0 / FRAME_RATE) * (safeBpm / 60.0) * PPQ

        var bestPhi = 0.0
        var bestPhiErr = Double.MAX_VALUE
        for (phiInt in 0 until 120 step 4) {
            val phi = phiInt.toDouble()
            var err = 0.0
            for (c in rawNotes) {
                val ot = frameToRawTick(c.startFrame)
                val r = ((ot - phi) % 120.0 + 120.0) % 120.0
                val d = min(r, 120.0 - r)
                err += d * d
            }
            if (err < bestPhiErr) {
                bestPhiErr = err
                bestPhi = phi
            }
        }

        val duplePts = intArrayOf(0, 120, 240, 360, 480)
        val tripletPts = intArrayOf(0, 160, 320, 480)
        val beatOnsets = HashMap<Int, ArrayList<Double>>()
        for (c in rawNotes) {
            val tRel = max(0.0, frameToRawTick(c.startFrame) - bestPhi)
            val bIdx = (tRel / PPQ).toInt()
            beatOnsets.getOrPut(bIdx) { ArrayList() }.add(tRel - bIdx * PPQ)
        }
        val beatIsTriplet = HashMap<Int, Boolean>()
        for ((bIdx, offs) in beatOnsets) {
            if (offs.size >= 2) {
                var dErr = 0.0
                var tErr = 0.0
                var maxTErr = 0.0
                for (o in offs) {
                    var bestD = Double.MAX_VALUE
                    for (g in duplePts) bestD = min(bestD, abs(o - g))
                    var bestT = Double.MAX_VALUE
                    for (g in tripletPts) bestT = min(bestT, abs(o - g))
                    dErr += bestD * bestD
                    tErr += bestT * bestT
                    if (bestT > maxTErr) maxTErr = bestT
                }
                val isTriplet = if (offs.size >= 3) {
                    tErr < dErr * 0.50
                } else {
                    tErr < dErr * 0.40 && maxTErr < 25.0
                }
                beatIsTriplet[bIdx] = isTriplet
            } else {
                beatIsTriplet[bIdx] = false
            }
        }

        fun snapTick(rawT: Double, forceDuple: Boolean = false): Int {
            val tRel = max(0.0, rawT - bestPhi)
            val bIdx = (tRel / PPQ).toInt()
            val off = tRel - bIdx * PPQ
            val grid = if (!forceDuple && beatIsTriplet[bIdx] == true) tripletPts else duplePts
            var bestG = grid[0]
            var bestDist = abs(off - grid[0])
            for (k in 1 until grid.size) {
                val dist = abs(off - grid[k])
                if (dist < bestDist) {
                    bestDist = dist
                    bestG = grid[k]
                }
            }
            return bIdx * PPQ + bestG
        }

        var quantized = ArrayList<QuantizedNote>(rawNotes.size)
        for (c in rawNotes) {
            val sTick = snapTick(frameToRawTick(c.startFrame))
            val startedOnDuple = (sTick % 120 == 0)
            var eTick = snapTick(frameToRawTick(c.endFrame), forceDuple = startedOnDuple)
            val minStep = if (!startedOnDuple) 160 else 120
            if (eTick <= sTick) {
                val rawDurTicks = frameToRawTick(c.endFrame) - frameToRawTick(c.startFrame)
                if (rawDurTicks >= minStep * 0.55) {
                    eTick = sTick + minStep
                } else {
                    continue
                }
            }
            val vel = if (refRms > 0f && c.meanRms > 0f) {
                val ratio = (c.meanRms / refRms).coerceIn(0f, 1.25f) / 1.25f
                (55 + (ratio * (118 - 55)).roundToInt()).coerceIn(55, 118)
            } else {
                96
            }
            quantized.add(
                QuantizedNote(
                    pitch = c.pitch.coerceIn(MIN_MIDI, MAX_MIDI),
                    startFrame = c.startFrame,
                    endFrame = c.endFrame,
                    startTick = sTick,
                    endTick = eTick,
                    velocity = vel
                )
            )
        }

        // Drop isolated single-16th (<= 120t) octave-jump outliers
        if (quantized.size >= 3) {
            val filtered = ArrayList<QuantizedNote>(quantized.size)
            for (i in quantized.indices) {
                val cur = quantized[i]
                if (cur.endTick - cur.startTick <= 120 && i in 1 until quantized.lastIndex) {
                    val prevP = quantized[i - 1].pitch
                    val nextP = quantized[i + 1].pitch
                    if (abs(cur.pitch - prevP) >= 11 && abs(cur.pitch - nextP) >= 11 && abs(prevP - nextP) <= 7) {
                        continue
                    }
                }
                filtered.add(cur)
            }
            quantized = filtered
        }

        // Enforce strict monophony on the quantized grid
        val finalNotes = ArrayList<QuantizedNote>(quantized.size)
        for (q in quantized) {
            while (finalNotes.isNotEmpty()) {
                val prev = finalNotes.last()
                if (prev.endTick > q.startTick) {
                    prev.endTick = q.startTick
                    if (prev.endTick <= prev.startTick) {
                        finalNotes.removeAt(finalNotes.lastIndex)
                        continue
                    }
                }
                break
            }
            finalNotes.add(q)
        }

        check(finalNotes.isNotEmpty()) {
            "未检测到有效人声音高，请确认输入包含清晰人声（若含伴奏请开启「自动提取人声」）"
        }

        // 5. Write SMF Format 1 (PPQ = 480)
        val track0 = buildTempoTrack(safeBpm)
        val events = ArrayList<MidiEvent>(finalNotes.size * 4 + 16)
        events.add(MidiEvent(0, 0, metaTextEvent(0x03, "Voiceger Vocal")))
        // Program Change Ch0: Acoustic Grand Piano (clean mobile playback + universal DAW import)
        events.add(MidiEvent(0, 0, byteArrayOf(0xC0.toByte(), 0x00)))

        if (includePitchBend) {
            // RPN 0,0 -> Pitch Bend Sensitivity = +/- 2 semitones, 0 cents
            events.add(MidiEvent(0, 0, byteArrayOf(0xB0.toByte(), 101, 0)))
            events.add(MidiEvent(0, 0, byteArrayOf(0xB0.toByte(), 100, 0)))
            events.add(MidiEvent(0, 0, byteArrayOf(0xB0.toByte(), 6, 2)))
            events.add(MidiEvent(0, 0, byteArrayOf(0xB0.toByte(), 38, 0)))
        }

        for (note in finalNotes) {
            val sTick = note.startTick
            val eTick = note.endTick

            if (includePitchBend) {
                events.add(MidiEvent(sTick, 2, byteArrayOf(0xE0.toByte(), 0x00, 0x40)))
            }
            // Note On (priority 3) & Note Off (priority 1 so Note Off precedes same-tick Note On)
            events.add(MidiEvent(sTick, 3, byteArrayOf(0x90.toByte(), note.pitch.toByte(), note.velocity.toByte())))
            events.add(MidiEvent(eTick, 1, byteArrayOf(0x80.toByte(), note.pitch.toByte(), 0x00)))

            if (includePitchBend) {
                var lastTick = sTick
                var f = note.startFrame
                while (f < note.endFrame) {
                    val pVal = midiF[f]
                    if (pVal.isFinite()) {
                        val tick = (frameToRawTick(f) - bestPhi).roundToInt()
                        if (tick > lastTick && tick < eTick) {
                            val bendSemi = (pVal.toDouble() - note.pitch).coerceIn(-PITCH_BEND_RANGE_SEMITONES, PITCH_BEND_RANGE_SEMITONES)
                            val bend14 = (8192 + (bendSemi / PITCH_BEND_RANGE_SEMITONES * 8191.0).roundToInt()).coerceIn(0, 16383)
                            val lsb = (bend14 and 0x7F).toByte()
                            val msb = ((bend14 ushr 7) and 0x7F).toByte()
                            events.add(MidiEvent(tick, 4, byteArrayOf(0xE0.toByte(), lsb, msb)))
                            lastTick = tick
                        }
                    }
                    f += 4 // 25 Hz curve
                }
            }
        }

        events.sortWith(compareBy<MidiEvent>({ it.tick }, { it.priority }))

        val track1Body = ByteArrayOutputStream(finalNotes.size * 12 + 128)
        var prevTick = 0
        for (ev in events) {
            val delta = (ev.tick - prevTick).coerceAtLeast(0)
            writeVlq(track1Body, delta)
            track1Body.write(ev.data)
            prevTick += delta
        }
        // End of Track
        writeVlq(track1Body, 0)
        track1Body.write(byteArrayOf(0xFF.toByte(), 0x2F, 0x00))
        val track1 = wrapMTrk(track1Body.toByteArray())

        outFile.parentFile?.mkdirs()
        FileOutputStream(outFile).use { fos ->
            val header = ByteBuffer.allocate(14).order(ByteOrder.BIG_ENDIAN).apply {
                put('M'.code.toByte()); put('T'.code.toByte()); put('h'.code.toByte()); put('d'.code.toByte())
                putInt(6)
                putShort(1)
                putShort(2)
                putShort(PPQ.toShort())
            }.array()
            fos.write(header)
            fos.write(track0)
            fos.write(track1)
        }

        val minPitch = finalNotes.minOf { it.pitch }
        val maxPitch = finalNotes.maxOf { it.pitch }
        return MidiExportSummary(
            file = outFile,
            noteCount = finalNotes.size,
            minNoteName = midiNoteToName(minPitch),
            maxNoteName = midiNoteToName(maxPitch),
            durationSec = n / FRAME_RATE,
            bpm = safeBpm,
            includePitchBend = includePitchBend
        )
    }

    fun midiNoteToName(midi: Int): String {
        val clamped = midi.coerceIn(0, 127)
        val octave = (clamped / 12) - 1
        val name = NOTE_NAMES[clamped % 12]
        return "$name$octave"
    }

    /**
     * Estimates tempo (BPM in 65..200) directly from decoded 16-bit PCM (preferably the full original mix
     * before vocal separation) using a 3-band onset-flux + 4/4 comb-filter autocorrelation estimator
     * in O(1) RAM.
     */
    fun estimateBpmFromPcmFile(pcm: DecodedPcmFile): BpmEstimate {
        val sr = pcm.sampleRate.coerceAtLeast(8000)
        val ch = pcm.channels.coerceAtLeast(1)
        val hop = sr / FRAME_RATE
        val maxFrames = 18_000 // up to 3 minutes @ 100fps
        val totalFrames = min(maxFrames, (pcm.totalFrames / hop).toInt())
        if (totalFrames < 200 || !pcm.file.exists()) {
            return BpmEstimate(120, 0f, false)
        }

        val aLow = 1.0 - exp(-2.0 * PI * 250.0 / sr)
        val aMid = 1.0 - exp(-2.0 * PI * 2500.0 / sr)
        var low = 0.0
        var midLp = 0.0

        val eLow = DoubleArray(totalFrames)
        val eMid = DoubleArray(totalFrames)
        val eHigh = DoubleArray(totalFrames)

        var frameIdx = 0
        var nextFrameEnd = hop.roundToInt().coerceAtLeast(1).toLong()
        var sl = 0.0
        var sm = 0.0
        var sh = 0.0
        var cnt = 0
        var sampleIdx = 0L

        val bytesPerFrame = ch * 2
        val batchSampleFrames = 4096
        val buf = ByteArray(batchSampleFrames * bytesPerFrame)
        val invCh32k = 1.0 / (ch * 32768.0)

        BufferedInputStream(FileInputStream(pcm.file), 64 * 1024).use { bis ->
            var carry = 0
            while (frameIdx < totalFrames) {
                val read = bis.read(buf, carry, buf.size - carry)
                val totalAvail = if (read < 0) carry else carry + read
                val usableBytes = (totalAvail / bytesPerFrame) * bytesPerFrame
                if (usableBytes == 0) {
                    if (read < 0) break else continue
                }
                val bb = ByteBuffer.wrap(buf, 0, usableBytes).order(ByteOrder.LITTLE_ENDIAN)
                val numSampleFrames = usableBytes / bytesPerFrame
                for (s in 0 until numSampleFrames) {
                    var sum = 0.0
                    for (c in 0 until ch) {
                        sum += bb.short
                    }
                    val x = sum * invCh32k
                    low += aLow * (x - low)
                    midLp += aMid * (x - midLp)
                    val mid = midLp - low
                    val high = x - midLp
                    sl += low * low
                    sm += mid * mid
                    sh += high * high
                    cnt++
                    sampleIdx++

                    if (sampleIdx >= nextFrameEnd && frameIdx < totalFrames) {
                        val invC = 1.0 / max(1, cnt)
                        eLow[frameIdx] = ln(1.0 + 100.0 * sqrt(sl * invC))
                        eMid[frameIdx] = ln(1.0 + 100.0 * sqrt(sm * invC))
                        eHigh[frameIdx] = ln(1.0 + 100.0 * sqrt(sh * invC))
                        frameIdx++
                        sl = 0.0; sm = 0.0; sh = 0.0; cnt = 0
                        nextFrameEnd = ((frameIdx + 1) * hop).roundToInt().toLong()
                    }
                }
                val leftover = totalAvail - usableBytes
                if (leftover > 0) {
                    System.arraycopy(buf, usableBytes, buf, 0, leftover)
                }
                carry = leftover
                if (read < 0) break
            }
        }

        val actualFrames = frameIdx
        if (actualFrames < 200) return BpmEstimate(120, 0f, false)

        val flux = DoubleArray(actualFrames)
        for (f in 1 until actualFrames) {
            val dl = max(0.0, eLow[f] - eLow[f - 1])
            val dm = max(0.0, eMid[f] - eMid[f - 1])
            val dh = max(0.0, eHigh[f] - eHigh[f - 1])
            flux[f] = 1.6 * dl + 1.0 * dm + 0.5 * dh
        }

        // Prefix-sum 51-frame (0.5s) moving mean subtraction
        val prefix = DoubleArray(actualFrames + 1)
        for (i in 0 until actualFrames) prefix[i + 1] = prefix[i] + flux[i]
        val halfWin = 25
        val rawOnset = DoubleArray(actualFrames)
        var maxOnset = 0.0
        for (i in 0 until actualFrames) {
            val lo = max(0, i - halfWin)
            val hi = min(actualFrames - 1, i + halfWin)
            val mean = (prefix[hi + 1] - prefix[lo]) / (hi - lo + 1)
            val v = max(0.0, flux[i] - mean)
            rawOnset[i] = v
            if (v > maxOnset) maxOnset = v
        }
        if (maxOnset < 1e-4) return BpmEstimate(120, 0f, false)

        val onsetLen = min(actualFrames, 12_000)
        val offset = (actualFrames - onsetLen) / 2
        val maxLag = min(410, onsetLen / 2)
        if (maxLag <= 20) return BpmEstimate(120, 0f, false)

        val acf = DoubleArray(maxLag + 1)
        var maxAcf = 0.0
        for (lag in 15..maxLag) {
            var acc = 0.0
            val count = onsetLen - lag
            for (t in 0 until count) {
                acc += rawOnset[offset + t] * rawOnset[offset + t + lag]
            }
            val valNorm = acc / count
            acf[lag] = valNorm
            if (valNorm > maxAcf) maxAcf = valNorm
        }
        if (maxAcf <= 1e-9) return BpmEstimate(120, 0f, false)

        fun acfAt(lagF: Double): Double {
            val i0 = lagF.toInt()
            if (i0 < 15 || i0 + 1 > maxLag) return 0.0
            val frac = lagF - i0
            return acf[i0] * (1.0 - frac) + acf[i0 + 1] * frac
        }

        val ln2 = ln(2.0)
        var bestBpm = 120
        var bestScore = -1.0
        for (bpm in 65..200) {
            val p = 6000.0 / bpm
            val rawScore = 1.0 * acfAt(p) +
                0.65 * acfAt(2.0 * p) +
                0.30 * acfAt(4.0 * p) +
                0.15 * acfAt(0.5 * p)
            val octDist = (ln(bpm / 120.0) / ln2) / 0.80
            val prior = exp(-0.5 * octDist * octDist)
            val sc = rawScore * prior
            if (sc > bestScore) {
                bestScore = sc
                bestBpm = bpm
            }
        }

        val conf = (bestScore / maxAcf).toFloat()
        return if (conf >= 0.18f) {
            BpmEstimate(bestBpm, conf, true)
        } else {
            BpmEstimate(120, conf, false)
        }
    }

    private fun buildTempoTrack(bpm: Int): ByteArray {
        val body = ByteArrayOutputStream(64)
        // Track Name: Tempo
        writeVlq(body, 0)
        body.write(metaTextEvent(0x03, "Tempo"))
        // Time Signature 4/4: FF 58 04 nn dd cc bb (4, 2 -> 2^2=4, 24 clocks/tick, 8 32nd notes per quarter)
        writeVlq(body, 0)
        body.write(byteArrayOf(0xFF.toByte(), 0x58, 0x04, 0x04, 0x02, 0x18, 0x08))
        // Set Tempo (us per quarter note)
        val usPerQuarter = (60_000_000.0 / bpm).roundToInt().coerceIn(1, 0xFFFFFF)
        writeVlq(body, 0)
        body.write(
            byteArrayOf(
                0xFF.toByte(), 0x51, 0x03,
                ((usPerQuarter ushr 16) and 0xFF).toByte(),
                ((usPerQuarter ushr 8) and 0xFF).toByte(),
                (usPerQuarter and 0xFF).toByte()
            )
        )
        // End of Track
        writeVlq(body, 0)
        body.write(byteArrayOf(0xFF.toByte(), 0x2F, 0x00))
        return wrapMTrk(body.toByteArray())
    }

    private fun wrapMTrk(payload: ByteArray): ByteArray {
        val out = ByteBuffer.allocate(8 + payload.size).order(ByteOrder.BIG_ENDIAN)
        out.put('M'.code.toByte()); out.put('T'.code.toByte()); out.put('r'.code.toByte()); out.put('k'.code.toByte())
        out.putInt(payload.size)
        out.put(payload)
        return out.array()
    }

    private fun metaTextEvent(metaType: Int, text: String): ByteArray {
        val bytes = text.toByteArray(Charsets.UTF_8)
        val out = ByteArrayOutputStream(bytes.size + 4)
        out.write(0xFF)
        out.write(metaType)
        writeVlq(out, bytes.size)
        out.write(bytes)
        return out.toByteArray()
    }

    private fun writeVlq(out: ByteArrayOutputStream, value: Int) {
        var v = value.coerceAtLeast(0)
        val bytes = ByteArray(5)
        var count = 0
        bytes[count++] = (v and 0x7F).toByte()
        v = v ushr 7
        while (v > 0) {
            bytes[count++] = ((v and 0x7F) or 0x80).toByte()
            v = v ushr 7
        }
        for (i in count - 1 downTo 0) {
            out.write(bytes[i].toInt())
        }
    }
}
