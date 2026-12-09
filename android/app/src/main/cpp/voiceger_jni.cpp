#include "dsp.h"

#include <jni.h>
#include <string>
#include <vector>

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_voiceger_android_nativebridge_NativeBridge_openJTalkInit(
    JNIEnv* env, jobject, jstring dicDir
) {
    const char* cDir = env->GetStringUTFChars(dicDir, nullptr);
    std::string dir(cDir ? cDir : "");
    env->ReleaseStringUTFChars(dicDir, cDir);
    return voiceger::openJTalkInit(dir) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_com_voiceger_android_nativebridge_NativeBridge_openJTalkG2p(
    JNIEnv* env, jobject, jstring text
) {
    const char* cText = env->GetStringUTFChars(text, nullptr);
    std::string input(cText ? cText : "");
    env->ReleaseStringUTFChars(text, cText);
    std::string phones = voiceger::openJTalkG2p(input);
    return env->NewStringUTF(phones.c_str());
}

JNIEXPORT void JNICALL
Java_com_voiceger_android_nativebridge_NativeBridge_openJTalkRelease(
    JNIEnv*, jobject
) {
    voiceger::openJTalkRelease();
}

JNIEXPORT jfloatArray JNICALL
Java_com_voiceger_android_nativebridge_NativeBridge_resampleAudio(
    JNIEnv* env, jobject, jfloatArray input, jint srcSr, jint dstSr
) {
    jsize len = env->GetArrayLength(input);
    jfloat* ptr = env->GetFloatArrayElements(input, nullptr);
    auto out = voiceger::resampleAudio(ptr, static_cast<size_t>(len), srcSr, dstSr);
    env->ReleaseFloatArrayElements(input, ptr, JNI_ABORT);

    jfloatArray res = env->NewFloatArray(static_cast<jsize>(out.size()));
    env->SetFloatArrayRegion(res, 0, static_cast<jsize>(out.size()), out.data());
    return res;
}

JNIEXPORT jfloatArray JNICALL
Java_com_voiceger_android_nativebridge_NativeBridge_highpass48Hz16k(
    JNIEnv* env, jobject, jfloatArray input
) {
    jsize len = env->GetArrayLength(input);
    jfloat* ptr = env->GetFloatArrayElements(input, nullptr);
    auto out = voiceger::butterworthHighpass48Hz16k(ptr, static_cast<size_t>(len));
    env->ReleaseFloatArrayElements(input, ptr, JNI_ABORT);

    jfloatArray res = env->NewFloatArray(static_cast<jsize>(out.size()));
    env->SetFloatArrayRegion(res, 0, static_cast<jsize>(out.size()), out.data());
    return res;
}

JNIEXPORT jfloatArray JNICALL
Java_com_voiceger_android_nativebridge_NativeBridge_computeRmvpeMel(
    JNIEnv* env, jobject, jfloatArray audio16k, jintArray outDims
) {
    jsize len = env->GetArrayLength(audio16k);
    jfloat* ptr = env->GetFloatArrayElements(audio16k, nullptr);
    std::vector<float> mel;
    int origFrames = 0;
    int paddedFrames = 0;
    voiceger::computeRmvpeMel(ptr, static_cast<size_t>(len), mel, origFrames, paddedFrames);
    env->ReleaseFloatArrayElements(audio16k, ptr, JNI_ABORT);

    jint dims[2] = {origFrames, paddedFrames};
    env->SetIntArrayRegion(outDims, 0, 2, dims);

    jfloatArray res = env->NewFloatArray(static_cast<jsize>(mel.size()));
    env->SetFloatArrayRegion(res, 0, static_cast<jsize>(mel.size()), mel.data());
    return res;
}

JNIEXPORT jfloatArray JNICALL
Java_com_voiceger_android_nativebridge_NativeBridge_decodeRmvpeF0(
    JNIEnv* env, jobject, jfloatArray salience, jint nFrames, jfloat threshold
) {
    jfloat* ptr = env->GetFloatArrayElements(salience, nullptr);
    auto f0 = voiceger::decodeRmvpeF0(ptr, nFrames, threshold);
    env->ReleaseFloatArrayElements(salience, ptr, JNI_ABORT);

    jfloatArray res = env->NewFloatArray(static_cast<jsize>(f0.size()));
    env->SetFloatArrayRegion(res, 0, static_cast<jsize>(f0.size()), f0.data());
    return res;
}

JNIEXPORT void JNICALL
Java_com_voiceger_android_nativebridge_NativeBridge_postprocessF0(
    JNIEnv* env,
    jobject,
    jfloatArray f0In,
    jint targetLen,
    jint f0UpKey,
    jint filterRadius,
    jlongArray outCoarsePitch,
    jfloatArray outPitchF
) {
    jsize len = env->GetArrayLength(f0In);
    jfloat* ptr = env->GetFloatArrayElements(f0In, nullptr);
    std::vector<int64_t> coarse;
    std::vector<float> pitchf;
    voiceger::postprocessF0(ptr, static_cast<int>(len), targetLen, f0UpKey, filterRadius, coarse, pitchf);
    env->ReleaseFloatArrayElements(f0In, ptr, JNI_ABORT);

    env->SetLongArrayRegion(outCoarsePitch, 0, targetLen, reinterpret_cast<const jlong*>(coarse.data()));
    env->SetFloatArrayRegion(outPitchF, 0, targetLen, pitchf.data());
}

JNIEXPORT void JNICALL
Java_com_voiceger_android_nativebridge_NativeBridge_mixRmsEnvelope(
    JNIEnv* env,
    jobject,
    jfloatArray srcAudio,
    jint srcSr,
    jfloatArray dstAudio,
    jint dstSr,
    jfloat rmsMixRate
) {
    jsize srcLen = env->GetArrayLength(srcAudio);
    jsize dstLen = env->GetArrayLength(dstAudio);
    jfloat* srcPtr = env->GetFloatArrayElements(srcAudio, nullptr);
    jfloat* dstPtr = env->GetFloatArrayElements(dstAudio, nullptr);

    voiceger::mixRmsEnvelope(srcPtr, static_cast<size_t>(srcLen), srcSr, dstPtr, static_cast<size_t>(dstLen), dstSr, rmsMixRate);

    env->ReleaseFloatArrayElements(srcAudio, srcPtr, JNI_ABORT);
    env->ReleaseFloatArrayElements(dstAudio, dstPtr, 0);
}

JNIEXPORT void JNICALL
Java_com_voiceger_android_nativebridge_NativeBridge_mdxStft7680(
    JNIEnv* env,
    jobject,
    jfloatArray leftChunk,
    jfloatArray rightChunk,
    jfloatArray outSpec
) {
    jfloat* lPtr = env->GetFloatArrayElements(leftChunk, nullptr);
    jfloat* rPtr = env->GetFloatArrayElements(rightChunk, nullptr);
    jfloat* sPtr = env->GetFloatArrayElements(outSpec, nullptr);

    voiceger::mdxStft7680(lPtr, rPtr, sPtr);

    env->ReleaseFloatArrayElements(leftChunk, lPtr, JNI_ABORT);
    env->ReleaseFloatArrayElements(rightChunk, rPtr, JNI_ABORT);
    env->ReleaseFloatArrayElements(outSpec, sPtr, 0);
}

JNIEXPORT void JNICALL
Java_com_voiceger_android_nativebridge_NativeBridge_mdxIstft7680(
    JNIEnv* env,
    jobject,
    jfloatArray spec,
    jfloat compensate,
    jfloatArray outLeft,
    jfloatArray outRight
) {
    jfloat* sPtr = env->GetFloatArrayElements(spec, nullptr);
    jfloat* lPtr = env->GetFloatArrayElements(outLeft, nullptr);
    jfloat* rPtr = env->GetFloatArrayElements(outRight, nullptr);

    voiceger::mdxIstft7680(sPtr, compensate, lPtr, rPtr);

    env->ReleaseFloatArrayElements(spec, sPtr, JNI_ABORT);
    env->ReleaseFloatArrayElements(outLeft, lPtr, 0);
    env->ReleaseFloatArrayElements(outRight, rPtr, 0);
}

}  // extern "C"
