package dev.notune.transcribe

import dev.notune.transcribe.engine.LanguageVote
import dev.notune.transcribe.engine.NpuLanguage
import org.junit.Assert.assertEquals
import org.junit.Test

class LanguageVoteTest {
    private val all = NpuLanguage.entries  // en, de, sk, he

    @Test fun opinionsAreMultiplied() {
        // From a real recording: Whisper alone would have taken this German for English.
        val vote = LanguageVote.decide(all, listOf(0.01f, 0.98f, 0.01f, 0f), listOf(0.95f, 0.05f, 0f, 0f), null)
        assertEquals(NpuLanguage.GERMAN, vote.language)
        assertEquals(1f, vote.combined!!.sum(), 1e-4f)
    }

    @Test fun oneOpinionIsEnough() {
        val hebrew = listOf(0f, 0f, 0.1f, 0.9f)
        assertEquals(NpuLanguage.HEBREW, LanguageVote.decide(all, hebrew, null, null).language)
        assertEquals(NpuLanguage.HEBREW, LanguageVote.decide(all, null, hebrew, NpuLanguage.ENGLISH).language)
    }

    @Test fun unclearSpeechKeepsTheLanguageOfTheRecording() {
        val unclear = listOf(0.3f, 0.4f, 0.2f, 0.1f)
        assertEquals(NpuLanguage.SLOVAK, LanguageVote.decide(all, unclear, null, NpuLanguage.SLOVAK).language)
        assertEquals("the best guess at first", NpuLanguage.GERMAN, LanguageVote.decide(all, unclear, null, null).language)
        assertEquals(NpuLanguage.ENGLISH, LanguageVote.decide(all, null, null, null).language)
        val contradiction = LanguageVote.decide(all, listOf(1f, 0f, 0f, 0f), listOf(0f, 1f, 0f, 0f), NpuLanguage.HEBREW)
        assertEquals(NpuLanguage.HEBREW, contradiction.language)
    }

    @Test fun softmaxAddsUpToOne() {
        val p = LanguageVote.softmax(listOf(23.5f, 2.8f, 2.7f, 2.7f))
        assertEquals(1f, p.sum(), 1e-4f)
        assertEquals(1f, p[0], 1e-4f)
    }

    @Test fun describesTheMostLikelyFirst() {
        assertEquals("de 0.81 en 0.19 sk 0.00 he 0.00", LanguageVote.describe(all, listOf(0.19f, 0.81f, 0f, 0f)))
        assertEquals("-", LanguageVote.describe(all, null))
    }
}
