import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.voiceger.android"
    compileSdk = 35
    ndkVersion = "27.2.12479018"

    defaultConfig {
        applicationId = "com.voiceger.android"
        minSdk = 29
        targetSdk = 35
        versionCode = 3
        versionName = "2.2.0"

        ndk {
            // Snapdragon 8 Elite Gen 5 (SM8850) is 64-bit arm64-v8a only
            abiFilters += listOf("arm64-v8a")
        }

        if (file("../../upstream/open_jtalk/src").exists()) {
            externalNativeBuild {
                cmake {
                    cppFlags += listOf("-std=c++17", "-O3", "-fexceptions")
                    arguments += listOf(
                        "-DANDROID_STL=c++_shared",
                        "-DANDROID_ARM_NEON=TRUE"
                    )
                }
            }
        }
    }

    signingConfigs {
        create("release") {
            val propsFile = rootProject.file("keystore.properties")
            val props = Properties()
            if (propsFile.exists()) {
                propsFile.inputStream().use { props.load(it) }
            }
            val ksPath = props.getProperty("storeFile")
                ?: System.getenv("VOICEGER_KEYSTORE_PATH")
                ?: "../voiceger-release.jks"
            val ks = file(ksPath)
            if (ks.exists()) {
                storeFile = ks
                storePassword = props.getProperty("storePassword") ?: System.getenv("VOICEGER_STORE_PASSWORD") ?: ""
                keyAlias = props.getProperty("keyAlias") ?: System.getenv("VOICEGER_KEY_ALIAS") ?: "voiceger"
                keyPassword = props.getProperty("keyPassword") ?: System.getenv("VOICEGER_KEY_PASSWORD") ?: ""
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("release")
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
        debug {
            isDebuggable = true
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    androidResources {
        noCompress += listOf("zip")
    }

    if (file("../../upstream/open_jtalk/src").exists()) {
        externalNativeBuild {
            cmake {
                path = file("src/main/cpp/CMakeLists.txt")
                version = "3.22.1"
            }
        }
    }

    packaging {
        jniLibs {
            // Bundle ARM64 QNN stubs/loader + Hexagon HTP V68..V81 Skels (~21 MB compressed) directly in APK
            // so Snapdragon, Dimensity, UNISOC, Kirin, Exynos, and Tensor all work out of the box in 1 single APK!
            useLegacyPackaging = true
            pickFirsts += listOf("lib/arm64-v8a/libc++_shared.so")
            excludes += listOf(
                "lib/arm64-v8a/libQnnDsp*.so",
                "lib/arm64-v8a/libQnnGpu.so"
            )
        }
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2024.12.01")
    implementation(composeBom)

    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.activity:activity-compose:1.9.3")

    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")

    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")

    // ONNX Runtime with Qualcomm QNN Execution Provider (supports Snapdragon 8 Elite Gen 5 / Hexagon HTP v81)
    implementation("com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0")
    implementation("com.qualcomm.qti:qnn-runtime:2.45.0")
}
