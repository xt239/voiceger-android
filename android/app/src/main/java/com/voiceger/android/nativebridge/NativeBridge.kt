package com.voiceger.android.nativebridge

object NativeBridge {
    init {
        System.loadLibrary("voiceger_native")
    }

    // OpenJTalk Japanese G2P (compiled natively for arm64-v8a)
    external fun openJTalkInit(dicDir: String): Boolean
    external fun openJTalkG2p(text: String): String
    external fun openJTalkRelease()

    // DSP & RVC signal processing
    external fun resampleAudio(input: FloatArray, srcSr: Int, dstSr: Int): FloatArray
    external fun highpass48Hz16k(input: FloatArray): FloatArray
    external fun computeRmvpeMel(audio16k: FloatArray, outDims: IntArray): FloatArray
    external fun decodeRmvpeF0(salience: FloatArray, nFrames: Int, threshold: Float): FloatArray
    external fun postprocessF0(
        f0In: FloatArray,
        targetLen: Int,
        f0UpKey: Int,
        filterRadius: Int,
        outCoarsePitch: LongArray,
        outPitchF: FloatArray
    )
    external fun mixRmsEnvelope(
        srcAudio: FloatArray,
        srcSr: Int,
        dstAudio: FloatArray,
        dstSr: Int,
        rmsMixRate: Float
    )

    // UVR5 MDX-Net (Kim_Vocal_2: n_fft=7680, hop=1024, dim_f=3072, dim_t=256, chunk=261120)
    external fun mdxStft7680(leftChunk: FloatArray, rightChunk: FloatArray, outSpec: FloatArray)
    external fun mdxIstft7680(spec: FloatArray, compensate: Float, outLeft: FloatArray, outRight: FloatArray)
}
