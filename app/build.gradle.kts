import org.gradle.api.GradleException
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import java.io.File

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

fun parseVersionName(raw: String): Pair<String, Int> {
    val pattern = Regex("""^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-(alpha|beta|rc)\.(0|[1-9][0-9]*))?$""")
    val match = pattern.matchEntire(raw)
        ?: throw GradleException("VERSION must be MAJOR.MINOR.PATCH or MAJOR.MINOR.PATCH-(alpha|beta|rc).N; got '$raw'.")
    val major = match.groupValues[1].toLong()
    val minor = match.groupValues[2].toLong()
    val patch = match.groupValues[3].toLong()
    val label = match.groupValues[4]
    val preNumber = match.groupValues[5].toLongOrNull() ?: 0L
    if (minor > 99 || patch > 99) {
        throw GradleException("VERSION MINOR and PATCH must be 0..99 for the versionCode scheme; got '$raw'.")
    }
    val preCode = when (label) {
        "" -> 999L
        "alpha" -> {
            if (preNumber !in 1..299) throw GradleException("VERSION alpha prerelease number must be 1..299; got '$raw'.")
            preNumber
        }
        "beta" -> {
            if (preNumber !in 1..299) throw GradleException("VERSION beta prerelease number must be 1..299; got '$raw'.")
            300L + preNumber
        }
        "rc" -> {
            if (preNumber !in 1..299) throw GradleException("VERSION rc prerelease number must be 1..299; got '$raw'.")
            600L + preNumber
        }
        else -> throw GradleException("Unsupported VERSION prerelease label '$label'.")
    }
    val versionCode = major * 10_000_000L + minor * 100_000L + patch * 1_000L + preCode
    if (versionCode > Int.MAX_VALUE) {
        throw GradleException("VERSION '$raw' produces versionCode $versionCode above Android's 2147483647 limit.")
    }
    return raw to versionCode.toInt()
}

fun gitOutput(vararg args: String): String? = try {
    val process = ProcessBuilder(listOf("git", "-C", rootProject.projectDir.absolutePath) + args)
        .redirectErrorStream(true)
        .start()
    val output = process.inputStream.bufferedReader().readText().trim()
    if (process.waitFor() == 0) output else null
} catch (_: Exception) {
    null
}

fun buildConfigString(value: String): String =
    "\"${value.replace("\\", "\\\\").replace("\"", "\\\"")}\""

val versionFile = rootProject.file("VERSION")
val rawVersion = if (versionFile.isFile) versionFile.readText().trim() else "0.1.0-alpha.2"
val (resolvedVersionName, resolvedVersionCode) = parseVersionName(rawVersion)
val gitCommitFull = gitOutput("rev-parse", "HEAD")?.takeIf { it.isNotBlank() } ?: "unknown"
val gitCommitShort = gitOutput("rev-parse", "--short", "HEAD")?.takeIf { it.isNotBlank() } ?: gitCommitFull.take(7)
val gitDirty = gitOutput("status", "--porcelain")?.isNotBlank() ?: false

// Enable C++/NDK NEON + Vulkan native build automatically when NDK and CMake are installed.
// Cloud build containers without NDK/CMake skip native compilation gracefully and run with
// pure-Kotlin GGUF inspection + real non-root sysfs/thermal hardware probing.
val sdkRootPath = System.getenv("ANDROID_SDK_ROOT") ?: System.getenv("ANDROID_HOME")
val localNdkDir = sdkRootPath?.let { File(it, "ndk") }?.listFiles()?.firstOrNull { it.isDirectory }
val localCmakeDir = sdkRootPath?.let { File(it, "cmake") }?.listFiles()?.firstOrNull { it.isDirectory }
val enableNativeBuild = (localNdkDir != null && localCmakeDir != null) ||
    providers.gradleProperty("munch.native").orNull == "true"

android {
    namespace = "org.baremetal.llm"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.aistudio.baremetalllm.qrmkpt"
        minSdk = 26
        targetSdk = 36
        versionCode = resolvedVersionCode
        versionName = resolvedVersionName
        buildConfigField("String", "GIT_COMMIT_SHORT", buildConfigString(gitCommitShort))
        buildConfigField("String", "GIT_COMMIT_FULL", buildConfigString(gitCommitFull))
        buildConfigField("boolean", "GIT_DIRTY", gitDirty.toString())
        buildConfigField("boolean", "NATIVE_CMAKE_ENABLED", enableNativeBuild.toString())
        buildConfigField("String", "TARGET_SOC", buildConfigString("SM8250-AC (Snapdragon 870)"))
        buildConfigField("String", "TARGET_DEVICE_CODENAME", buildConfigString("munch"))
        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64")
        }
        if (enableNativeBuild) {
            externalNativeBuild {
                cmake {
                    cppFlags += listOf("-std=c++17", "-O3", "-fno-exceptions", "-fno-rtti")
                    arguments += listOf("-DANDROID_STL=c++_static")
                }
            }
        }
    }

    if (enableNativeBuild) {
        externalNativeBuild {
            cmake {
                path = file("src/main/cpp/CMakeLists.txt")
                version = "3.22.1"
            }
        }
    }

    signingConfigs {
        create("debugConfig") {
            storeFile = file("${rootDir}/debug.keystore")
            storePassword = "android"
            keyAlias = "androiddebugkey"
            keyPassword = "android"
        }
    }

    buildTypes {
        debug {
            signingConfig = signingConfigs.getByName("debugConfig")
        }
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            isDebuggable = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
            signingConfig = signingConfigs.getByName("debugConfig")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlin {
        compilerOptions {
            jvmTarget.set(JvmTarget.JVM_17)
        }
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
    }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2025.10.01"))
    implementation("androidx.activity:activity-compose:1.11.0")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.9.4")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.4")
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")
    testImplementation("junit:junit:4.13.2")
}
