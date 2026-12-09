#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace voiceger {

// High-quality linear/windowed-sinc resampler
std::vector<float> resampleAudio(const float* input, size_t inputLen, int srcSr, int dstSr);

// 5th-order Butterworth high-pass filter at 48 Hz (fs = 16000 Hz) with zero-phase filtfilt
// Matches scipy.signal.butter(N=5, Wn=48, btype="high", fs=16000) + filtfilt
std::vector<float> butterworthHighpass48Hz16k(const float* input, size_t len);

// Compute 128-bin HTK Mel-Spectrogram for RMVPE (n_fft=1024, hop=160, win=1024, fmin=30, fmax=8000, sr=16000)
// Output layout: [128, paddedFrames] row-major, paddedFrames = ceil(nFrames / 32) * 32
void computeRmvpeMel(
    const float* audio16k,
    size_t audioLen,
    std::vector<float>& outMel,
    int& outOrigFrames,
    int& outPaddedFrames
);

// Decode RMVPE salience [nFrames, 360] -> F0 in Hz [nFrames]
std::vector<float> decodeRmvpeF0(const float* salience, int nFrames, float threshold = 0.03f);

// Apply median filter to F0 (ignoring 0/unvoiced or standard window matching RVC) + pitch shift (semitones)
void postprocessF0(
    const float* f0In,
    int f0Len,
    int targetLen,
    int f0UpKey,
    int filterRadius,
    std::vector<int64_t>& outCoarsePitch,
    std::vector<float>& outPitchF
);

// RMS envelope mixing (matches RVC change_rms)
void mixRmsEnvelope(
    const float* srcAudio,
    size_t srcLen,
    int srcSr,
    float* dstAudio,
    size_t dstLen,
    int dstSr,
    float rmsMixRate
);

// UVR5 MDX-Net (Kim_Vocal_2: n_fft=7680, hop=1024, dim_f=3072, dim_t=256, chunk=261120)
// Input: left[261120], right[261120] -> Output: spec[4 * 3072 * 256] in [L_re, L_im, R_re, R_im]
void mdxStft7680(
    const float* leftChunk,
    const float* rightChunk,
    float* outSpec
);

// Inverse STFT for UVR5 MDX-Net
// Input: spec[4 * 3072 * 256], compensate -> Output: outLeft[261120], outRight[261120]
void mdxIstft7680(
    const float* spec,
    float compensate,
    float* outLeft,
    float* outRight
);

// OpenJTalk Japanese G2P wrapper
bool openJTalkInit(const std::string& dicDir);
std::string openJTalkG2p(const std::string& utf8Text);
void openJTalkRelease();

}  // namespace voiceger
