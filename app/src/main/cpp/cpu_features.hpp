#pragma once

#include <cstdint>

#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
#include <sys/auxv.h>
#if defined(__has_include) && __has_include(<asm/hwcap.h>)
#include <asm/hwcap.h>
#endif
#endif

namespace munch::kernels {

struct CpuFeatures {
    bool asimd = false;
    bool dotprod = false;
    bool fp16_vec = false;
    bool fphp = false;
    bool compiled_asimd = false;
    bool compiled_dotprod = false;
    bool compiled_fp16 = false;
    const char* hwcap_source = "compile-time";
};

inline const CpuFeatures& cpu_features() {
    static const CpuFeatures cached = []() -> CpuFeatures {
        CpuFeatures f;
#if defined(__aarch64__) && defined(__ARM_NEON)
        f.compiled_asimd = true;
#endif
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        f.compiled_dotprod = true;
#endif
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        f.compiled_fp16 = true;
#endif

#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
        // Standard ARM64 ELF HWCAP bit positions (Linux uapi/asm/hwcap.h)
        constexpr unsigned long kHwcapAsimd   = 1UL << 1;
        constexpr unsigned long kHwcapFphp    = 1UL << 9;
        constexpr unsigned long kHwcapAsimdhp = 1UL << 10;
        constexpr unsigned long kHwcapAsimddp = 1UL << 20;

#ifdef HWCAP_ASIMD
        const unsigned long bit_asimd = HWCAP_ASIMD;
#else
        const unsigned long bit_asimd = kHwcapAsimd;
#endif
#ifdef HWCAP_FPHP
        const unsigned long bit_fphp = HWCAP_FPHP;
#else
        const unsigned long bit_fphp = kHwcapFphp;
#endif
#ifdef HWCAP_ASIMDHP
        const unsigned long bit_asimdhp = HWCAP_ASIMDHP;
#else
        const unsigned long bit_asimdhp = kHwcapAsimdhp;
#endif
#ifdef HWCAP_ASIMDDP
        const unsigned long bit_asimddp = HWCAP_ASIMDDP;
#else
        const unsigned long bit_asimddp = kHwcapAsimddp;
#endif

        const unsigned long hwcap = getauxval(AT_HWCAP);
        f.hwcap_source = "getauxval";
        f.asimd = (hwcap & bit_asimd) != 0;
        f.fphp = (hwcap & bit_fphp) != 0;
        f.fp16_vec = (hwcap & bit_asimdhp) != 0;
        f.dotprod = (hwcap & bit_asimddp) != 0;
#else
        f.asimd = f.compiled_asimd;
        f.dotprod = f.compiled_dotprod;
        f.fp16_vec = f.compiled_fp16;
        f.fphp = f.compiled_fp16;
#endif
        return f;
    }();
    return cached;
}

inline bool has_asimd() {
    const auto& f = cpu_features();
    return f.compiled_asimd && f.asimd;
}

inline bool has_neon_dotprod() {
    const auto& f = cpu_features();
    return f.compiled_dotprod && f.dotprod;
}

inline bool has_fp16() {
    const auto& f = cpu_features();
    return f.compiled_fp16 && f.fp16_vec;
}

} // namespace munch::kernels
