package org.baremetal.llm.data

/**
 * Non-root POSIX sched_setaffinity core-mask presets tailored for the
 * Snapdragon 870 (SM8250-AC) 1+3+4 Kryo 585 topology on POCO F4 ("munch").
 */
data class AffinityPreset(
    val id: String,
    val label: String,
    val coresLabel: String,
    val coreMask: Long,
    val recommendedWorkers: Int,
    val description: String,
)

val SM8250_AFFINITY_PRESETS: List<AffinityPreset> = listOf(
    AffinityPreset(
        id = "prime_gold",
        label = "Prime+Gold",
        coresLabel = "4–7",
        coreMask = 0xF0L, // CPUs 4,5,6 (2.42 GHz Gold) + CPU 7 (3.20 GHz Prime)
        recommendedWorkers = 4,
        description = "1× Prime + 3× Gold (avoids Silver stalls during decode)",
    ),
    AffinityPreset(
        id = "gold_only",
        label = "Gold Only",
        coresLabel = "4–6",
        coreMask = 0x70L, // CPUs 4,5,6 (2.42 GHz)
        recommendedWorkers = 3,
        description = "3× Gold (sustained thermals without Prime heat spike)",
    ),
    AffinityPreset(
        id = "all_cores",
        label = "All 8",
        coresLabel = "0–7",
        coreMask = 0xFFL, // All 8 cores
        recommendedWorkers = 8,
        description = "Full Kryo 585 pool (best for heavy prefill when cool)",
    ),
    AffinityPreset(
        id = "efficiency",
        label = "Silver",
        coresLabel = "0–3",
        coreMask = 0x0FL, // CPUs 0,1,2,3 (1.80 GHz)
        recommendedWorkers = 4,
        description = "4× Silver efficiency cluster (lowest battery & heat)",
    ),
)

fun resolveAffinityPreset(id: String): AffinityPreset =
    SM8250_AFFINITY_PRESETS.firstOrNull { it.id == id } ?: SM8250_AFFINITY_PRESETS.first()
