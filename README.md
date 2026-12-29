# baremetal.llm (POCO F4 / `munch` — Snapdragon 870)

Root-level Android (Kotlin + Jetpack Compose) app tailored for the **POCO F4 (`munch`, Qualcomm Snapdragon 870 / SM8250-AC)** with an AMOLED dark industrial interface, live SM8250-AC cluster gauges, pure-Kotlin GGUF header inspection, read-only sysfs/Vulkan hardware probing, and an optional NDK C++ NEON/Vulkan engine layer (`libmunch_engine.so`).

## Key Features
- **Zero-permission privacy model:** No `INTERNET`, `READ_EXTERNAL_STORAGE`, or `READ_MEDIA_*` permissions. Models and benchmark exports use Android's Storage Access Framework (SAF).
- **SM8250-AC Telemetry Dashboard:** Radial arc gauges for the 1+3+4 Kryo 585 topology (Prime 3.20 GHz, Gold 2.42 GHz, Silver 1.80 GHz), thermal headroom bar, RAM & RSS breakdown, and read-only per-core clocks.
- **Compute Unit Matrix:** Real probing for CPU (`NEON+DotProd` / `FP16` flags), **Adreno 650** (Vulkan loader & hardware level), and honest **Hexagon 698 DSP** status (`UNAVAILABLE` on stock non-root Android without vendor QNN runtime).
- **Core Affinity Presets:** Non-root POSIX `sched_setaffinity` masks (`Prime+Gold 0xF0`, `Gold Only 0x70`, `All 8 0xFF`, `Silver 0x0F`).
- **Four Screens:** Chat, Benchmark (schema-v1 config + verified JSON/CSV export), SoC Telemetry, and Settings (AMOLED Dark / Light / System, sampling, affinity, and bundled Apache-2.0 / third-party notices).

## Honest Runtime Modes
This cloud build environment does not include the Android NDK or CMake, so `libmunch_engine.so` is conditionally skipped and the APK launches in **INSPECT-ONLY** mode:
- Real GGUF v2/v3 header parsing, quantization detection, chat template detection, and streaming SHA-256 work immediately.
- Real read-only hardware/thermal/Vulkan telemetry works immediately (unavailable or emulator readings display as `N/A`).
- Token generation and benchmark execution are honestly gated until a native `.so` is built or supplied (no mock tokens).

## Local Build with Android NDK / CMake
To compile `libmunch_engine.so` (`arm64-v8a`, `-march=armv8.2-a+dotprod+fp16`) in Android Studio or CLI:
1. Install **NDK (r26+)** and **CMake (3.22.1+)** via SDK Manager.
2. Run:
   ```bash
   ./gradlew assembleDebug -Pmunch.native=true
   ```
   (Gradle also enables `externalNativeBuild` automatically when NDK and CMake are installed locally.)
3. To run full GGUF inference with an existing Rust backend, place `libbmllm_android.so` into `app/src/main/jniLibs/arm64-v8a/`; `NativeBridge` loads `bmllm_android` first, then `munch_engine`.

## GitHub Actions APK Release
The workflow at `.github/workflows/android-release.yml` automatically runs unit tests, installs NDK `r27` + CMake `3.22.1`, builds `assembleRelease` with `libmunch_engine.so`, generates a `.sha256` checksum, and uploads the APK as a workflow artifact.
- **Publish a release:** Push a tag matching `v*` (e.g., `v0.1.0-alpha.2`) or trigger **Android APK Build & Release** manually via **Actions → Run workflow**.
- **Optional release signing:** By default, the workflow builds with a fallback `debug.keystore` so APKs install immediately. To re-sign releases with your own keystore, add repository secrets `KEYSTORE_BASE64`, `KEYSTORE_PASSWORD`, `KEY_ALIAS`, and optionally `KEY_PASSWORD`.

## License
Apache-2.0 (see `LICENSE`, `NOTICE`, and `app/src/main/assets/THIRD_PARTY_NOTICES.txt`).
