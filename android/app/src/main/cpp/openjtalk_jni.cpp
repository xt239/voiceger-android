#include "dsp.h"

#include <android/log.h>
#include <mutex>
#include <sstream>
#include <vector>

#include "mecab.h"
#include "njd.h"
#include "jpcommon.h"
#include "mecab2njd.h"
#include "njd2jpcommon.h"
#include "njd_set_accent_phrase.h"
#include "njd_set_accent_type.h"
#include "njd_set_digit.h"
#include "njd_set_long_vowel.h"
#include "njd_set_pronunciation.h"
#include "njd_set_unvoiced_vowel.h"
#include "text2mecab.h"

#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "VoicegerOJT", __VA_ARGS__)
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "VoicegerOJT", __VA_ARGS__)

namespace voiceger {

namespace {
std::mutex gOjtMutex;
Mecab gMecab;
bool gMecabLoaded = false;

// Extract phoneme p3 from OpenJTalk full-context label: "xx^xx-PHONEME+xx=xx/A:..."
std::string extractPhonemeFromLabel(const char* label) {
    if (!label) return "";
    const char* dash = std::strchr(label, '-');
    if (!dash) return "";
    const char* plus = std::strchr(dash + 1, '+');
    if (!plus || plus <= dash + 1) return "";
    return std::string(dash + 1, static_cast<size_t>(plus - (dash + 1)));
}
}  // namespace

bool openJTalkInit(const std::string& dicDir) {
    std::lock_guard<std::mutex> lock(gOjtMutex);
    if (gMecabLoaded) {
        Mecab_clear(&gMecab);
        gMecabLoaded = false;
    }
    Mecab_initialize(&gMecab);
    if (Mecab_load(&gMecab, dicDir.c_str()) != TRUE) {
        LOGE("Failed to load OpenJTalk dictionary at: %s", dicDir.c_str());
        Mecab_clear(&gMecab);
        return false;
    }
    gMecabLoaded = true;
    LOGI("Loaded OpenJTalk dictionary successfully from: %s", dicDir.c_str());
    return true;
}

std::string openJTalkG2p(const std::string& utf8Text) {
    std::lock_guard<std::mutex> lock(gOjtMutex);
    if (!gMecabLoaded || utf8Text.empty()) {
        return "";
    }

    // Convert UTF-8 text into MeCab-normalized buffer
    std::vector<char> buff(std::max<size_t>(8192, utf8Text.size() * 8 + 1024), 0);
    text2mecab(buff.data(), utf8Text.c_str());

    if (Mecab_analysis(&gMecab, buff.data()) != TRUE) {
        return "";
    }

    NJD njd;
    JPCommon jpcommon;
    NJD_initialize(&njd);
    JPCommon_initialize(&jpcommon);

    mecab2njd(&njd, Mecab_get_feature(&gMecab), Mecab_get_size(&gMecab));
    njd_set_pronunciation(&njd);
    njd_set_digit(&njd);
    njd_set_accent_phrase(&njd);
    njd_set_accent_type(&njd);
    njd_set_unvoiced_vowel(&njd);
    njd_set_long_vowel(&njd);
    njd2jpcommon(&jpcommon, &njd);
    JPCommon_make_label(&jpcommon);

    int labelSize = JPCommon_get_label_size(&jpcommon);
    char** labelFeature = JPCommon_get_label_feature(&jpcommon);

    std::ostringstream oss;
    bool first = true;
    for (int i = 0; i < labelSize; ++i) {
        std::string ph = extractPhonemeFromLabel(labelFeature[i]);
        if (ph.empty() || ph == "sil") continue;
        if (ph == "pau") ph = ",";
        if (!first) oss << ' ';
        oss << ph;
        first = false;
    }

    JPCommon_clear(&jpcommon);
    NJD_clear(&njd);
    Mecab_refresh(&gMecab);
    return oss.str();
}

void openJTalkRelease() {
    std::lock_guard<std::mutex> lock(gOjtMutex);
    if (gMecabLoaded) {
        Mecab_clear(&gMecab);
        gMecabLoaded = false;
    }
}

}  // namespace voiceger
