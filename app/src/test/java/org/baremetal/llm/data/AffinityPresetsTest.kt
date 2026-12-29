package org.baremetal.llm.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class AffinityPresetsTest {

    @Test
    fun sm8250PresetsExposeExpectedCoreMasks() {
        val byId = SM8250_AFFINITY_PRESETS.associateBy { it.id }
        assertEquals(0xF0L, byId.getValue("prime_gold").coreMask)
        assertEquals(0x70L, byId.getValue("gold_only").coreMask)
        assertEquals(0xFFL, byId.getValue("all_cores").coreMask)
        assertEquals(0x0FL, byId.getValue("efficiency").coreMask)
    }

    @Test
    fun unknownPresetFallsBackToPrimeGold() {
        val resolved = resolveAffinityPreset("nonexistent")
        assertEquals("prime_gold", resolved.id)
        assertEquals(4, resolved.recommendedWorkers)
        assertTrue(resolved.coreMask != 0L)
    }
}
