#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#include <dlfcn.h>
#endif

namespace munch {

struct VulkanProbeResult {
    bool available = false;
    uint32_t api_version = 0;
    std::string device_name = "Unavailable";
    uint32_t compute_queue_families = 0;
    bool supports_fp16 = false;
    std::string note = "libvulkan.so not probed";
};

/**
 * Runtime dlopen probe for Adreno 650 (SM8250-AC) Vulkan compute capability.
 * Never crashes or requires compile-time libvulkan.so linkage.
 */
inline VulkanProbeResult probe_vulkan_runtime() {
    VulkanProbeResult result;
#if defined(__linux__) || defined(__ANDROID__)
    void* handle = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        result.note = "libvulkan.so could not be loaded on this device";
        return result;
    }

    using PfnVkGetInstanceProcAddr = void* (*)(void*, const char*);
    auto get_proc = reinterpret_cast<PfnVkGetInstanceProcAddr>(dlsym(handle, "vkGetInstanceProcAddr"));
    if (!get_proc) {
        result.note = "vkGetInstanceProcAddr symbol missing";
        dlclose(handle);
        return result;
    }

    using PfnVkEnumerateInstanceVersion = int32_t (*)(uint32_t*);
    auto enum_version = reinterpret_cast<PfnVkEnumerateInstanceVersion>(
        get_proc(nullptr, "vkEnumerateInstanceVersion"));
    if (enum_version) {
        uint32_t ver = 0;
        if (enum_version(&ver) == 0) {
            result.api_version = ver;
            result.available = true;
            const uint32_t major = (ver >> 22) & 0x7Fu;
            const uint32_t minor = (ver >> 12) & 0x3FFu;
            const uint32_t patch = ver & 0xFFFu;
            result.device_name = "Vulkan " + std::to_string(major) + "." +
                                 std::to_string(minor) + "." + std::to_string(patch);
            result.note = "Vulkan loader ready; compute shader dispatch pipeline requires compiled SPIR-V shaders";
        }
    } else {
        result.available = true;
        result.api_version = (1u << 22); // Vulkan 1.0
        result.device_name = "Vulkan 1.0";
        result.note = "Vulkan 1.0 loader present (1.1+ recommended for subgroup/FP16 ops)";
    }

    dlclose(handle);
#else
    result.note = "Non-Android host platform";
#endif
    return result;
}

} // namespace munch
