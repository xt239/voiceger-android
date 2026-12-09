#include "dsp.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>

namespace voiceger {

namespace {

constexpr double kPi = 3.14159265358979323846;

// Radix-2 Cooley-Tukey FFT (in-place, N must be power of 2)
void fftRadix2(std::vector<std::complex<double>>& a) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = -2.0 * kPi / static_cast<double>(len);
        std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t j = 0; j < len / 2; ++j) {
                std::complex<double> u = a[i + j];
                std::complex<double> v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

inline double hzToHtkMel(double f) {
    return 2595.0 * std::log10(1.0 + f / 700.0);
}

inline double htkMelToHz(double m) {
    return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0);
}

// Precompute librosa HTK mel filterbank with Slaney area normalization
std::vector<float> buildHtkMelBasis(int sr, int nFft, int nMels, double fMin, double fMax) {
    const int nFreqs = nFft / 2 + 1;
    std::vector<float> weights(static_cast<size_t>(nMels) * nFreqs, 0.0f);

    double melMin = hzToHtkMel(fMin);
    double melMax = hzToHtkMel(fMax);

    std::vector<double> melPts(nMels + 2);
    for (int i = 0; i < nMels + 2; ++i) {
        melPts[i] = htkMelToHz(melMin + (melMax - melMin) * i / (nMels + 1));
    }

    std::vector<double> fftFreqs(nFreqs);
    for (int k = 0; k < nFreqs; ++k) {
        fftFreqs[k] = static_cast<double>(sr) * k / nFft;
    }

    for (int m = 0; m < nMels; ++m) {
        double lower = melPts[m];
        double center = melPts[m + 1];
        double upper = melPts[m + 2];
        double enorm = 2.0 / (upper - lower);

        for (int k = 0; k < nFreqs; ++k) {
            double f = fftFreqs[k];
            double w = 0.0;
            if (f >= lower && f <= center && center > lower) {
                w = (f - lower) / (center - lower);
            } else if (f > center && f <= upper && upper > center) {
                w = (upper - f) / (upper - center);
            }
            weights[static_cast<size_t>(m) * nFreqs + k] = static_cast<float>(w * enorm);
        }
    }
    return weights;
}

// Single biquad (Second-Order Section) Direct Form II Transposed
void biquadPass(const double s[6], const double* x, double* y, size_t n) {
    const double b0 = s[0], b1 = s[1], b2 = s[2];
    const double a1 = s[4], a2 = s[5];
    double z1 = 0.0, z2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double xi = x[i];
        double yi = b0 * xi + z1;
        z1 = b1 * xi - a1 * yi + z2;
        z2 = b2 * xi - a2 * yi;
        y[i] = yi;
    }
}

void sosFilter(const double sos[3][6], const double* x, double* y, size_t n) {
    std::vector<double> tmp1(n), tmp2(n);
    biquadPass(sos[0], x, tmp1.data(), n);
    biquadPass(sos[1], tmp1.data(), tmp2.data(), n);
    biquadPass(sos[2], tmp2.data(), y, n);
}

}  // namespace

std::vector<float> resampleAudio(const float* input, size_t inputLen, int srcSr, int dstSr) {
    if (inputLen == 0 || srcSr <= 0 || dstSr <= 0) return {};
    if (srcSr == dstSr) return std::vector<float>(input, input + inputLen);

    const double ratio = static_cast<double>(dstSr) / static_cast<double>(srcSr);
    const size_t outLen = static_cast<size_t>(std::llround(inputLen * ratio));
    std::vector<float> out(outLen, 0.0f);

    // Windowed-sinc (Lanczos-3) resampling for clean vocal quality
    constexpr int kRadius = 4;
    const double cutoff = std::min(1.0, ratio);
    for (size_t i = 0; i < outLen; ++i) {
        double pos = static_cast<double>(i) / ratio;
        int center = static_cast<int>(std::floor(pos));
        double sum = 0.0;
        double wsum = 0.0;
        for (int j = center - kRadius + 1; j <= center + kRadius; ++j) {
            if (j < 0 || j >= static_cast<int>(inputLen)) continue;
            double dx = (pos - j) * cutoff;
            double sinc = (std::abs(dx) < 1e-9) ? 1.0 : std::sin(kPi * dx) / (kPi * dx);
            double xWin = (pos - j) / kRadius;
            double win = (std::abs(xWin) < 1e-9) ? 1.0
                         : (std::abs(xWin) < 1.0 ? std::sin(kPi * xWin) / (kPi * xWin) : 0.0);
            double w = sinc * win;
            sum += input[j] * w;
            wsum += w;
        }
        out[i] = (wsum > 1e-9) ? static_cast<float>(sum / wsum) : 0.0f;
    }
    return out;
}

std::vector<float> butterworthHighpass48Hz16k(const float* input, size_t len) {
    if (len < 32) return std::vector<float>(input, input + len);

    // Exact 17-digit SOS from scipy.signal.butter(N=5, Wn=48, btype="high", fs=16000, output="sos")
    // All poles strictly inside unit circle (max |p| = 0.9942 < 1.0) -> unconditionally stable!
    static constexpr double kSos[3][6] = {
        {0.96996064518384473, -0.96996064518384473, 0.0, 1.0, -0.98132589049268815, 0.0},
        {1.0,                 -2.0,                 1.0, 1.0, -1.9696106864374547,  0.96996064525598436},
        {1.0,                 -2.0,                 1.0, 1.0, -1.9880652422382208,  0.9884184800471566}
    };

    const size_t pad = std::min<size_t>(64, len - 1);
    const size_t paddedLen = len + 2 * pad;
    std::vector<double> buf(paddedLen);
    std::vector<double> tmp(paddedLen);

    for (size_t i = 0; i < pad; ++i) {
        buf[i] = 2.0 * input[0] - input[pad - i];
    }
    for (size_t i = 0; i < len; ++i) {
        buf[pad + i] = input[i];
    }
    for (size_t i = 0; i < pad; ++i) {
        buf[pad + len + i] = 2.0 * input[len - 1] - input[len - 2 - i];
    }

    // Zero-phase forward + backward SOS pass (matches scipy.signal.sosfiltfilt)
    sosFilter(kSos, buf.data(), tmp.data(), paddedLen);
    std::reverse(tmp.begin(), tmp.end());
    sosFilter(kSos, tmp.data(), buf.data(), paddedLen);
    std::reverse(buf.begin(), buf.end());

    std::vector<float> out(len);
    for (size_t i = 0; i < len; ++i) {
        double v = buf[pad + i];
        out[i] = std::isfinite(v) ? static_cast<float>(v) : 0.0f;
    }
    return out;
}

void computeRmvpeMel(
    const float* audio16k,
    size_t audioLen,
    std::vector<float>& outMel,
    int& outOrigFrames,
    int& outPaddedFrames
) {
    constexpr int kSr = 16000;
    constexpr int kNFft = 1024;
    constexpr int kHop = 160;
    constexpr int kWin = 1024;
    constexpr int kNMels = 128;
    constexpr int kNFreqs = kNFft / 2 + 1;

    static const std::vector<float> kMelBasis = buildHtkMelBasis(kSr, kNFft, kNMels, 30.0, 8000.0);
    static std::vector<double> kHann;
    if (kHann.empty()) {
        kHann.resize(kWin);
        for (int i = 0; i < kWin; ++i) {
            kHann[i] = 0.5 * (1.0 - std::cos(2.0 * kPi * i / kWin));
        }
    }

    // Center reflect padding by n_fft / 2 = 512
    const int pad = kNFft / 2;
    const size_t paddedAudioLen = audioLen + 2 * pad;
    std::vector<float> padded(paddedAudioLen, 0.0f);
    for (int i = 0; i < pad; ++i) {
        size_t idx = (audioLen > 1) ? static_cast<size_t>(std::min<int>(pad - i, static_cast<int>(audioLen) - 1)) : 0;
        padded[i] = audio16k[idx];
    }
    std::memcpy(padded.data() + pad, audio16k, audioLen * sizeof(float));
    for (int i = 0; i < pad; ++i) {
        size_t idx = (audioLen > 1) ? static_cast<size_t>(std::max<int>(0, static_cast<int>(audioLen) - 2 - i)) : 0;
        padded[pad + audioLen + i] = audio16k[idx];
    }

    outOrigFrames = static_cast<int>((paddedAudioLen - kNFft) / kHop) + 1;
    outPaddedFrames = 32 * ((outOrigFrames - 1) / 32 + 1);

    // Output layout [kNMels, outPaddedFrames], zero-padded on right (matches F.pad(..., mode="constant"))
    outMel.assign(static_cast<size_t>(kNMels) * outPaddedFrames, 0.0f);

    std::vector<std::complex<double>> fftBuf(kNFft);
    std::vector<float> mag(kNFreqs);

    for (int f = 0; f < outOrigFrames; ++f) {
        const size_t offset = static_cast<size_t>(f) * kHop;
        for (int i = 0; i < kNFft; ++i) {
            fftBuf[i] = std::complex<double>(padded[offset + i] * kHann[i], 0.0);
        }
        fftRadix2(fftBuf);
        for (int k = 0; k < kNFreqs; ++k) {
            double re = fftBuf[k].real();
            double im = fftBuf[k].imag();
            mag[k] = static_cast<float>(std::sqrt(re * re + im * im + 1e-9));
        }

        for (int m = 0; m < kNMels; ++m) {
            const float* basisRow = kMelBasis.data() + static_cast<size_t>(m) * kNFreqs;
            double val = 0.0;
            for (int k = 0; k < kNFreqs; ++k) {
                val += basisRow[k] * mag[k];
            }
            if (val < 1e-5) val = 1e-5;
            outMel[static_cast<size_t>(m) * outPaddedFrames + f] = static_cast<float>(std::log(val));
        }
    }
}

std::vector<float> decodeRmvpeF0(const float* salience, int nFrames, float threshold) {
    constexpr int kBins = 360;
    std::vector<double> centsMapping(kBins + 8, 0.0);
    for (int i = 0; i < kBins; ++i) {
        centsMapping[i + 4] = 20.0 * i + 1997.3794084376191;
    }

    std::vector<float> f0(nFrames, 0.0f);
    for (int t = 0; t < nFrames; ++t) {
        const float* row = salience + static_cast<size_t>(t) * kBins;
        int bestIdx = 0;
        float maxVal = row[0];
        for (int i = 1; i < kBins; ++i) {
            if (row[i] > maxVal) {
                maxVal = row[i];
                bestIdx = i;
            }
        }
        if (maxVal <= threshold) {
            f0[t] = 0.0f;
            continue;
        }
        int center = bestIdx + 4;
        double prodSum = 0.0;
        double weightSum = 0.0;
        for (int offset = -4; offset <= 4; ++offset) {
            int rawIdx = bestIdx + offset;
            float w = (rawIdx >= 0 && rawIdx < kBins) ? row[rawIdx] : 0.0f;
            prodSum += w * centsMapping[center + offset];
            weightSum += w;
        }
        double cents = (weightSum > 1e-9) ? (prodSum / weightSum) : 0.0;
        double hz = 10.0 * std::pow(2.0, cents / 1200.0);
        f0[t] = (hz <= 10.01) ? 0.0f : static_cast<float>(hz);
    }
    return f0;
}

void postprocessF0(
    const float* f0In,
    int f0Len,
    int targetLen,
    int f0UpKey,
    int filterRadius,
    std::vector<int64_t>& outCoarsePitch,
    std::vector<float>& outPitchF
) {
    std::vector<float> f0(targetLen, 0.0f);
    for (int i = 0; i < targetLen; ++i) {
        if (f0Len > 0) {
            int idx = std::min(i, f0Len - 1);
            f0[i] = f0In[idx];
        }
    }

    // Optional median filter when filterRadius >= 3
    if (filterRadius >= 3) {
        int win = (filterRadius % 2 == 0) ? (filterRadius + 1) : filterRadius;
        int half = win / 2;
        std::vector<float> filtered(targetLen);
        std::vector<float> scratch;
        scratch.reserve(win);
        for (int i = 0; i < targetLen; ++i) {
            scratch.clear();
            for (int j = i - half; j <= i + half; ++j) {
                int jj = std::clamp(j, 0, targetLen - 1);
                scratch.push_back(f0[jj]);
            }
            std::nth_element(scratch.begin(), scratch.begin() + scratch.size() / 2, scratch.end());
            filtered[i] = scratch[scratch.size() / 2];
        }
        f0.swap(filtered);
    }

    // Apply semitone pitch shift
    const double shiftMul = std::pow(2.0, static_cast<double>(f0UpKey) / 12.0);
    for (int i = 0; i < targetLen; ++i) {
        if (f0[i] > 0.0f) {
            f0[i] = static_cast<float>(f0[i] * shiftMul);
        }
    }

    // Quantize to RVC coarse mel pitch [1..255]
    constexpr double f0Min = 50.0;
    constexpr double f0Max = 1100.0;
    const double f0MelMin = 1127.0 * std::log(1.0 + f0Min / 700.0);
    const double f0MelMax = 1127.0 * std::log(1.0 + f0Max / 700.0);

    outCoarsePitch.resize(targetLen);
    outPitchF = f0;
    for (int i = 0; i < targetLen; ++i) {
        double mel = (f0[i] > 0.0f) ? (1127.0 * std::log(1.0 + f0[i] / 700.0)) : 0.0;
        if (mel > 0.0) {
            mel = (mel - f0MelMin) * 254.0 / (f0MelMax - f0MelMin) + 1.0;
        }
        if (mel <= 1.0) mel = 1.0;
        if (mel > 255.0) mel = 255.0;
        outCoarsePitch[i] = static_cast<int64_t>(std::llrint(mel));
    }
}

void mixRmsEnvelope(
    const float* srcAudio,
    size_t srcLen,
    int srcSr,
    float* dstAudio,
    size_t dstLen,
    int dstSr,
    float rmsMixRate
) {
    if (srcLen == 0 || dstLen == 0 || rmsMixRate >= 0.999f) return;

    auto computeRmsFrames = [](const float* x, size_t n, int sr) {
        int hop = std::max(1, sr / 2);
        int frame = hop * 2;
        size_t nFrames = std::max<size_t>(1, n / hop + 1);
        std::vector<float> rms(nFrames, 1e-6f);
        for (size_t f = 0; f < nFrames; ++f) {
            int center = static_cast<int>(f * hop);
            int start = center - frame / 2;
            int end = start + frame;
            double sumSq = 0.0;
            for (int i = start; i < end; ++i) {
                float v = (i >= 0 && i < static_cast<int>(n)) ? x[i] : 0.0f;
                sumSq += static_cast<double>(v) * v;
            }
            rms[f] = std::max(1e-6f, static_cast<float>(std::sqrt(sumSq / frame)));
        }
        return rms;
    };

    auto rms1 = computeRmsFrames(srcAudio, srcLen, srcSr);
    auto rms2 = computeRmsFrames(dstAudio, dstLen, dstSr);

    auto sampleLinear = [](const std::vector<float>& arr, double normPos) {
        if (arr.size() <= 1) return arr[0];
        double idx = normPos * (arr.size() - 1);
        size_t i0 = static_cast<size_t>(std::floor(idx));
        size_t i1 = std::min(i0 + 1, arr.size() - 1);
        double frac = idx - i0;
        return static_cast<float>(arr[i0] * (1.0 - frac) + arr[i1] * frac);
    };

    for (size_t i = 0; i < dstLen; ++i) {
        double p = (dstLen > 1) ? static_cast<double>(i) / (dstLen - 1) : 0.0;
        float r1 = sampleLinear(rms1, p);
        float r2 = std::max(1e-6f, sampleLinear(rms2, p));
        float gain = std::pow(r1, 1.0f - rmsMixRate) * std::pow(r2, rmsMixRate - 1.0f);
        if (!std::isfinite(gain)) gain = 1.0f;
        gain = std::clamp(gain, 0.0f, 10.0f);
        dstAudio[i] *= gain;
    }
}

namespace {

// Precomputed mixed-radix FFT plan for N = 7680 = 3 * 5 * 512 (UVR5 MDX-Net Kim_Vocal_2)
struct Fft7680Plan {
    static constexpr int kN = 7680;
    static constexpr int kM1 = 2560; // 5 * 512
    static constexpr int kM2 = 512;  // 2^9

    int bitRev512[kM2];
    std::complex<float> tw512[kM2];         // stage twiddles indexed by stage base + j
    std::complex<float> tw2560[5][kM2];     // W_2560^(r5 * k2)
    std::complex<float> tw7680[3][kM1];     // W_7680^(r3 * k1)
    std::complex<float> w5[5];              // W_5^k
    std::complex<float> w3[3];              // W_3^k
    float hann[kN];

    Fft7680Plan() {
        for (int i = 0; i < kM2; ++i) {
            int rev = 0;
            int x = i;
            for (int b = 0; b < 9; ++b) {
                rev = (rev << 1) | (x & 1);
                x >>= 1;
            }
            bitRev512[i] = rev;
        }
        int offset = 0;
        for (int half = 1; half < kM2; half <<= 1) {
            double angStep = -kPi / static_cast<double>(half);
            for (int j = 0; j < half; ++j) {
                double ang = angStep * j;
                tw512[offset + j] = std::complex<float>(
                    static_cast<float>(std::cos(ang)),
                    static_cast<float>(std::sin(ang))
                );
            }
            offset += half;
        }
        for (int r5 = 0; r5 < 5; ++r5) {
            for (int k2 = 0; k2 < kM2; ++k2) {
                double ang = -2.0 * kPi * (r5 * k2) / static_cast<double>(kM1);
                tw2560[r5][k2] = std::complex<float>(
                    static_cast<float>(std::cos(ang)),
                    static_cast<float>(std::sin(ang))
                );
            }
        }
        for (int r3 = 0; r3 < 3; ++r3) {
            for (int k1 = 0; k1 < kM1; ++k1) {
                double ang = -2.0 * kPi * (r3 * k1) / static_cast<double>(kN);
                tw7680[r3][k1] = std::complex<float>(
                    static_cast<float>(std::cos(ang)),
                    static_cast<float>(std::sin(ang))
                );
            }
        }
        for (int k = 0; k < 5; ++k) {
            double ang = -2.0 * kPi * k / 5.0;
            w5[k] = std::complex<float>(static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang)));
        }
        for (int k = 0; k < 3; ++k) {
            double ang = -2.0 * kPi * k / 3.0;
            w3[k] = std::complex<float>(static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang)));
        }
        for (int i = 0; i < kN; ++i) {
            hann[i] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * i / static_cast<double>(kN))));
        }
    }

    inline void fft512(std::complex<float>* a) const {
        for (int i = 0; i < kM2; ++i) {
            int j = bitRev512[i];
            if (i < j) std::swap(a[i], a[j]);
        }
        int twOff = 0;
        for (int half = 1; half < kM2; half <<= 1) {
            int step = half << 1;
            const std::complex<float>* tw = tw512 + twOff;
            for (int i = 0; i < kM2; i += step) {
                for (int j = 0; j < half; ++j) {
                    std::complex<float> u = a[i + j];
                    std::complex<float> v = a[i + j + half] * tw[j];
                    a[i + j] = u + v;
                    a[i + j + half] = u - v;
                }
            }
            twOff += half;
        }
    }

    void forward(
        const std::complex<float>* in,
        std::complex<float>* out,
        std::complex<float>* scratchZ,   // size 5 * 512
        std::complex<float>* scratchY    // size 3 * 2560
    ) const {
        for (int r3 = 0; r3 < 3; ++r3) {
            for (int r5 = 0; r5 < 5; ++r5) {
                std::complex<float>* z = scratchZ + r5 * kM2;
                int base = 3 * r5 + r3;
                for (int q = 0; q < kM2; ++q) {
                    z[q] = in[15 * q + base];
                }
                fft512(z);
            }
            std::complex<float>* y = scratchY + r3 * kM1;
            for (int k2 = 0; k2 < kM2; ++k2) {
                std::complex<float> a0 = scratchZ[0 * kM2 + k2];
                std::complex<float> a1 = scratchZ[1 * kM2 + k2] * tw2560[1][k2];
                std::complex<float> a2 = scratchZ[2 * kM2 + k2] * tw2560[2][k2];
                std::complex<float> a3 = scratchZ[3 * kM2 + k2] * tw2560[3][k2];
                std::complex<float> a4 = scratchZ[4 * kM2 + k2] * tw2560[4][k2];

                y[k2 + 0 * kM2] = a0 + a1 + a2 + a3 + a4;
                y[k2 + 1 * kM2] = a0 + a1 * w5[1] + a2 * w5[2] + a3 * w5[3] + a4 * w5[4];
                y[k2 + 2 * kM2] = a0 + a1 * w5[2] + a2 * w5[4] + a3 * w5[1] + a4 * w5[3];
                y[k2 + 3 * kM2] = a0 + a1 * w5[3] + a2 * w5[1] + a3 * w5[4] + a4 * w5[2];
                y[k2 + 4 * kM2] = a0 + a1 * w5[4] + a2 * w5[3] + a3 * w5[2] + a4 * w5[1];
            }
        }

        const std::complex<float>* y0 = scratchY + 0 * kM1;
        const std::complex<float>* y1 = scratchY + 1 * kM1;
        const std::complex<float>* y2 = scratchY + 2 * kM1;
        for (int k1 = 0; k1 < kM1; ++k1) {
            std::complex<float> b0 = y0[k1];
            std::complex<float> b1 = y1[k1] * tw7680[1][k1];
            std::complex<float> b2 = y2[k1] * tw7680[2][k1];
            out[k1 + 0 * kM1] = b0 + b1 + b2;
            out[k1 + 1 * kM1] = b0 + b1 * w3[1] + b2 * w3[2];
            out[k1 + 2 * kM1] = b0 + b1 * w3[2] + b2 * w3[1];
        }
    }
};

const Fft7680Plan& getFft7680Plan() {
    static const Fft7680Plan plan;
    return plan;
}

}  // namespace

void mdxStft7680(
    const float* leftChunk,
    const float* rightChunk,
    float* outSpec
) {
    constexpr int kNFft = 7680;
    constexpr int kHop = 1024;
    constexpr int kDimF = 3072;
    constexpr int kDimT = 256;
    constexpr int kChunk = kHop * (kDimT - 1); // 261120
    constexpr int kPad = kNFft / 2;            // 3840
    constexpr int kPaddedLen = kChunk + 2 * kPad;

    const auto& plan = getFft7680Plan();

    std::vector<float> padded(kPaddedLen);
    std::vector<std::complex<float>> fftIn(kNFft);
    std::vector<std::complex<float>> fftOut(kNFft);
    std::vector<std::complex<float>> scratchZ(5 * 512);
    std::vector<std::complex<float>> scratchY(3 * 2560);

    const float* channels[2] = {leftChunk, rightChunk};
    const size_t planeStride = static_cast<size_t>(kDimF) * kDimT;

    for (int ch = 0; ch < 2; ++ch) {
        const float* src = channels[ch];
        // Center reflect padding matching torch.stft(..., center=True)
        for (int i = 0; i < kPad; ++i) {
            padded[i] = src[kPad - i];
        }
        std::memcpy(padded.data() + kPad, src, kChunk * sizeof(float));
        for (int i = 0; i < kPad; ++i) {
            padded[kPad + kChunk + i] = src[kChunk - 2 - i];
        }

        float* outRe = outSpec + static_cast<size_t>(ch * 2) * planeStride;
        float* outIm = outSpec + static_cast<size_t>(ch * 2 + 1) * planeStride;

        for (int t = 0; t < kDimT; ++t) {
            const float* framePtr = padded.data() + static_cast<size_t>(t) * kHop;
            for (int i = 0; i < kNFft; ++i) {
                fftIn[i] = std::complex<float>(framePtr[i] * plan.hann[i], 0.0f);
            }
            plan.forward(fftIn.data(), fftOut.data(), scratchZ.data(), scratchY.data());
            for (int k = 0; k < kDimF; ++k) {
                const size_t idx = static_cast<size_t>(k) * kDimT + t;
                outRe[idx] = fftOut[k].real();
                outIm[idx] = fftOut[k].imag();
            }
        }
    }
}

void mdxIstft7680(
    const float* spec,
    float compensate,
    float* outLeft,
    float* outRight
) {
    constexpr int kNFft = 7680;
    constexpr int kHop = 1024;
    constexpr int kDimF = 3072;
    constexpr int kDimT = 256;
    constexpr int kChunk = kHop * (kDimT - 1); // 261120
    constexpr int kPad = kNFft / 2;            // 3840
    constexpr int kPaddedLen = kChunk + 2 * kPad;
    constexpr float kInvN = 1.0f / static_cast<float>(kNFft);

    const auto& plan = getFft7680Plan();

    std::vector<double> ola(kPaddedLen);
    std::vector<double> winSq(kPaddedLen, 0.0);
    // Window-squared envelope is identical across both channels; precompute once
    for (int t = 0; t < kDimT; ++t) {
        const size_t off = static_cast<size_t>(t) * kHop;
        for (int i = 0; i < kNFft; ++i) {
            double w = plan.hann[i];
            winSq[off + i] += w * w;
        }
    }

    std::vector<std::complex<float>> fftIn(kNFft);
    std::vector<std::complex<float>> fftOut(kNFft);
    std::vector<std::complex<float>> scratchZ(5 * 512);
    std::vector<std::complex<float>> scratchY(3 * 2560);

    float* outs[2] = {outLeft, outRight};
    const size_t planeStride = static_cast<size_t>(kDimF) * kDimT;

    for (int ch = 0; ch < 2; ++ch) {
        std::fill(ola.begin(), ola.end(), 0.0);
        const float* inRe = spec + static_cast<size_t>(ch * 2) * planeStride;
        const float* inIm = spec + static_cast<size_t>(ch * 2 + 1) * planeStride;

        for (int t = 0; t < kDimT; ++t) {
            std::fill(fftIn.begin(), fftIn.end(), std::complex<float>(0.0f, 0.0f));
            // Conjugate Hermitian spectrum for inverse via forward FFT
            fftIn[0] = std::complex<float>(inRe[t], 0.0f);
            for (int k = 1; k < kDimF; ++k) {
                const size_t idx = static_cast<size_t>(k) * kDimT + t;
                float re = inRe[idx];
                float im = inIm[idx];
                fftIn[k] = std::complex<float>(re, -im);
                fftIn[kNFft - k] = std::complex<float>(re, im);
            }
            plan.forward(fftIn.data(), fftOut.data(), scratchZ.data(), scratchY.data());
            const size_t off = static_cast<size_t>(t) * kHop;
            for (int i = 0; i < kNFft; ++i) {
                ola[off + i] += static_cast<double>(fftOut[i].real() * kInvN) * plan.hann[i];
            }
        }

        float* dst = outs[ch];
        for (int i = 0; i < kChunk; ++i) {
            double denom = winSq[kPad + i];
            double val = (denom > 1e-8) ? (ola[kPad + i] / denom) * compensate : 0.0;
            dst[i] = std::isfinite(val) ? static_cast<float>(val) : 0.0f;
        }
    }
}

}  // namespace voiceger
