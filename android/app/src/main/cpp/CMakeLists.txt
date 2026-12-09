cmake_minimum_required(VERSION 3.22.1)
project(voiceger_native LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_C_STANDARD 99)

# ------------------------------------------------------------------
# OpenJTalk (r9y9/open_jtalk) built directly as static library for Android arm64-v8a
# ------------------------------------------------------------------
set(OJT_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../upstream/open_jtalk/src")

# Generate mecab/src/config.h for Android arm64-v8a
include(CheckIncludeFiles)
include(CheckFunctionExists)
include(CheckTypeSize)
check_include_files(ctype.h HAVE_CTYPE_H)
check_include_files(dirent.h HAVE_DIRENT_H)
check_include_files(fcntl.h HAVE_FCNTL_H)
check_include_files(inttypes.h HAVE_INTTYPES_H)
check_include_files(memory.h HAVE_MEMORY_H)
check_include_files(setjmp.h HAVE_SETJMP_H)
check_include_files(stdint.h HAVE_STDINT_H)
check_include_files(stdlib.h HAVE_STDLIB_H)
check_include_files(strings.h HAVE_STRINGS_H)
check_include_files(string.h HAVE_STRING_H)
check_include_files(sys/mman.h HAVE_SYS_MMAN_H)
check_include_files(sys/stat.h HAVE_SYS_STAT_H)
check_include_files(sys/times.h HAVE_SYS_TIMES_H)
check_include_files(sys/types.h HAVE_SYS_TYPES_H)
check_include_files(unistd.h HAVE_UNISTD_H)
check_function_exists(getenv HAVE_GETENV)
check_function_exists(getpagesize HAVE_GETPAGESIZE)
check_function_exists(mmap HAVE_MMAP)
check_function_exists(opendir HAVE_OPENDIR)
check_function_exists(setjmp HAVE_SETJMP)
check_function_exists(sqrt HAVE_SQRT)
check_function_exists(strstr HAVE_STRSTR)
set(HAVE_LIBM 1)
check_type_size(char SIZEOF_CHAR)
check_type_size(int SIZEOF_INT)
check_type_size(long SIZEOF_LONG)
check_type_size("long long" SIZEOF_LONG_LONG)
check_type_size(short SIZEOF_SHORT)
check_type_size(size_t SIZEOF_SIZE_T)

set(PACKAGE "open_jtalk")
set(PACKAGE_NAME "open_jtalk")
set(PACKAGE_VERSION "1.11")
set(PACKAGE_STRING "open_jtalk 1.11")
set(PACKAGE_BUGREPORT "https://github.com/r9y9/open_jtalk/")
set(PACKAGE_URL "")

configure_file(
    "${OJT_SRC}/mecab/config.h.in"
    "${CMAKE_CURRENT_BINARY_DIR}/ojt_config/config.h"
)

file(GLOB OJT_JPCOMMON "${OJT_SRC}/jpcommon/*.c")
file(GLOB OJT_MECAB "${OJT_SRC}/mecab/src/*.cpp")
# Exclude standalone CLI tools inside mecab/src if present
list(FILTER OJT_MECAB EXCLUDE REGEX ".*(mecab-cost-train|mecab-dict-gen|mecab-dict-index|mecab-system-eval|mecab-test-gen)\\.cpp$")
file(GLOB OJT_MECAB2NJD "${OJT_SRC}/mecab2njd/*.c")
file(GLOB OJT_NJD "${OJT_SRC}/njd/*.c")
file(GLOB OJT_NJD2JPCOMMON "${OJT_SRC}/njd2jpcommon/*.c")
file(GLOB OJT_ACCENT_PHRASE "${OJT_SRC}/njd_set_accent_phrase/*.c")
file(GLOB OJT_ACCENT_TYPE "${OJT_SRC}/njd_set_accent_type/*.c")
file(GLOB OJT_DIGIT "${OJT_SRC}/njd_set_digit/*.c")
file(GLOB OJT_LONG_VOWEL "${OJT_SRC}/njd_set_long_vowel/*.c")
file(GLOB OJT_PRON "${OJT_SRC}/njd_set_pronunciation/*.c")
file(GLOB OJT_UNVOICED "${OJT_SRC}/njd_set_unvoiced_vowel/*.c")
file(GLOB OJT_TEXT2MECAB "${OJT_SRC}/text2mecab/*.c")

add_library(openjtalk_static STATIC
    ${OJT_JPCOMMON}
    ${OJT_MECAB}
    ${OJT_MECAB2NJD}
    ${OJT_NJD}
    ${OJT_NJD2JPCOMMON}
    ${OJT_ACCENT_PHRASE}
    ${OJT_ACCENT_TYPE}
    ${OJT_DIGIT}
    ${OJT_LONG_VOWEL}
    ${OJT_PRON}
    ${OJT_UNVOICED}
    ${OJT_TEXT2MECAB}
)

target_include_directories(openjtalk_static PUBLIC
    "${CMAKE_CURRENT_BINARY_DIR}/ojt_config"
    "${OJT_SRC}/jpcommon"
    "${OJT_SRC}/mecab/src"
    "${OJT_SRC}/mecab2njd"
    "${OJT_SRC}/njd"
    "${OJT_SRC}/njd2jpcommon"
    "${OJT_SRC}/njd_set_accent_phrase"
    "${OJT_SRC}/njd_set_accent_type"
    "${OJT_SRC}/njd_set_digit"
    "${OJT_SRC}/njd_set_long_vowel"
    "${OJT_SRC}/njd_set_pronunciation"
    "${OJT_SRC}/njd_set_unvoiced_vowel"
    "${OJT_SRC}/text2mecab"
)

target_compile_definitions(openjtalk_static PRIVATE
    HAVE_CONFIG_H
    DIC_VERSION=102
    MECAB_DEFAULT_RC="dummy"
    MECAB_WITHOUT_SHARE_DIC
    PACKAGE="open_jtalk"
    VERSION="1.11"
    CHARSET_UTF_8
    MECAB_CHARSET=utf-8
    MECAB_UTF8_USE_ONLY
)

target_compile_options(openjtalk_static PRIVATE
    -O3
    -Wno-deprecated-register
    -Wno-writable-strings
    -Wno-unused-value
    -Wno-sign-compare
    -Wno-format
)

# ------------------------------------------------------------------
# Main Voiceger JNI Library (OpenJTalk G2P + DSP/FFT/Mel/RMVPE/Butterworth)
# ------------------------------------------------------------------
add_library(voiceger_native SHARED
    dsp.cpp
    openjtalk_jni.cpp
    voiceger_jni.cpp
)

target_include_directories(voiceger_native PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(voiceger_native
    openjtalk_static
    log
    m
)
