package org.baremetal.llm.data

import org.json.JSONObject

const val DEFAULT_BACKEND = "aarch64"
val DEFAULT_BACKENDS: List<String> = listOf("aarch64", "scalar")

/**
 * Backend names the loaded native library accepts at session creation. A
 * legacy library without `nativeBackendCapabilities` keeps [DEFAULT_BACKENDS]
 * and is flagged with [legacyLibrary].
 */
data class BackendCapabilities(
    val backends: List<String> = DEFAULT_BACKENDS,
    val acceleratorDeviceClass: String? = null,
    val legacyLibrary: Boolean = false,
    val asimd: Boolean? = null,
    val dotprod: Boolean? = null,
    val fp16: Boolean? = null,
    val fphp: Boolean? = null,
    val hwcapSource: String? = null,
    val poolMode: String? = null,
)

private fun JSONObject.optBoolOrNull(key: String): Boolean? =
    if (has(key) && !isNull(key)) optBoolean(key) else null

private fun JSONObject.optTextOrNull(key: String): String? =
    if (has(key) && !isNull(key)) optString(key).trim().ifEmpty { null } else null

/** Parses the JSON object returned by `NativeBridge.nativeBackendCapabilities`. */
fun parseBackendCapabilities(json: String): BackendCapabilities {
    val root = JSONObject(json)
    val array = root.optJSONArray("backends") ?: return BackendCapabilities()
    val names = LinkedHashSet<String>()
    for (i in 0 until array.length()) {
        if (array.isNull(i)) continue
        val name = array.optString(i).trim()
        if (name.isNotEmpty()) names += name
    }
    if (names.isEmpty()) return BackendCapabilities()
    val deviceClass = root.optTextOrNull("accelerator_device_class")
    val dotprod = root.optBoolOrNull("dotprod") ?: root.optBoolOrNull("neon_dotprod")
    return BackendCapabilities(
        backends = names.toList(),
        acceleratorDeviceClass = deviceClass,
        asimd = root.optBoolOrNull("asimd"),
        dotprod = dotprod,
        fp16 = root.optBoolOrNull("fp16"),
        fphp = root.optBoolOrNull("fphp"),
        hwcapSource = root.optTextOrNull("hwcap_source"),
        poolMode = root.optTextOrNull("pool_mode"),
    )
}

/**
 * Queries the loaded library, keeping the legacy list only when an older
 * library lacks the native call ([UnsatisfiedLinkError]).
 */
fun loadBackendCapabilities(query: () -> String): BackendCapabilities =
    try {
        parseBackendCapabilities(query())
    } catch (_: UnsatisfiedLinkError) {
        BackendCapabilities(backends = DEFAULT_BACKENDS, legacyLibrary = true)
    }

data class BackendSelection(val backend: String, val message: String?)

/**
 * Keeps a saved backend choice when the loaded library supports it; otherwise
 * falls back to the default and returns a visible message for the UI.
 */
fun reconcileSavedBackend(saved: String, supported: List<String>): BackendSelection {
    val supportedBackends = supported.ifEmpty { DEFAULT_BACKENDS }
    if (saved in supportedBackends) return BackendSelection(saved, null)
    val fallback = if (DEFAULT_BACKEND in supportedBackends) DEFAULT_BACKEND else supportedBackends.first()
    return BackendSelection(
        backend = fallback,
        message = "Saved backend \"$saved\" is not supported by the loaded native library; switched to \"$fallback\".",
    )
}

fun isBackendSupported(backend: String, supported: List<String>): Boolean {
    val supportedBackends = supported.ifEmpty { DEFAULT_BACKENDS }
    return backend in supportedBackends
}
