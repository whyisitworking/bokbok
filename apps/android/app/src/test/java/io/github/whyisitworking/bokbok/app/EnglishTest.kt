package io.github.whyisitworking.bokbok.app

import io.github.whyisitworking.bokbok.app.text.looksEnglish
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class EnglishTest {
    @Test fun `knows other languages`() {
        assertFalse(looksEnglish("Bienvenue sur la chaîne. Aujourd’hui, nous réparons un vélo."))
        assertFalse(looksEnglish("El perro come en la cocina todos los días"))
        assertFalse(looksEnglish("Das ist nicht der richtige Weg für uns"))
        assertFalse(looksEnglish("Сегодня мы чиним велосипед"))
    }

    @Test fun `does not doubt English`() {
        assertTrue(looksEnglish("Welcome back to the channel. Today we are fixing a bike that has not moved in ten years."))
        assertTrue(looksEnglish("Quantum chromodynamics lattice simulations overview"))
        assertTrue(looksEnglish("Bonjour"))
        assertTrue(looksEnglish("Café owner José said the déjà vu was real"))
        assertTrue(looksEnglish("🙂"))
    }
}
