package dev.notune.transcribe

import dev.notune.transcribe.engine.Repetition
import org.junit.Assert.assertEquals
import org.junit.Test

/** Most of the looping texts are real output of Whisper. */
class RepetitionTest {
    @Test fun leavesNormalTextAlone() {
        val texts = listOf(
            "",
            "Hello.",
            "Am 15. August 1940 fielen die Alliierten in Südfrankreich ein.",
            "Das ist sehr, sehr, sehr gut.",
            "No, no, no, I said tomorrow.",
            "ha ha ha ha ha",
            "Er sagte: Ich komme. Sie sagte: Ich komme auch.",
            "הרכבת מתעכבת הגיעה בעוד עשר דקות בערך.",
        )
        for (text in texts) assertEquals(text, Repetition.trim(text))
    }

    @Test fun dropsARepeatedSentence() {
        val sentence = "Der Kongress begann im August 2005 mit der Finanzierung der Anti-Obszönitätsinitiative und " +
            "legte fest, dass das FBI 10 Agenten für die Erwachsenenpornografie einsetzen muss."
        assertEquals(sentence, Repetition.trim("$sentence $sentence "))
    }

    @Test fun dropsAShortLoopingPhrase() {
        val text = "Nachdem der Damm 1963 erbaut worden war, kamen die Überflutungen zum Stillstand. Die Darm der " +
            "Darm, die Darm der Darm, die Darm der Darm, "
        assertEquals(
            "Nachdem der Damm 1963 erbaut worden war, kamen die Überflutungen zum Stillstand.",
            Repetition.trim(text),
        )
    }

    @Test fun dropsLoopsThatAreCutOffOrDrift() {
        val texts = mapOf(
            "Prevádzkové frekvencie štandardu 802 11n sú 2,4 GHz a 5 GHz. Vážitom prvom ráde a výšetkové " +
                "frekvencie štandardu 802 11n sú 2,4 GHz a 5 GHz. Vážitom prvom ráde a výšetkové frekvencie " +
                "štandardu 802 11n sú 2,4 GHz a 5 GHz. Vážitom prvom ráde a výšetkové frekvenských" to
                "Prevádzkové frekvencie štandardu 802 11n sú 2,4 GHz a 5 GHz.",
            "prevádzkové frekvencie štandardu 80211n sú 2,4 GHz a 5 GHz. Všetkové frekvencie štandardu " +
                "80211n sú 2,4 GHz a 5 GHz. Všetkové frekvencie štandardu 80211n sú 2,4 GHz a 5 GHz. Všetkové " +
                "frekvenie štandardu 80211n sú 2,4 GHz a 5 GHz. Všetkové frekvenie štandardu 80211n sú 2,4 GHz " +
                "a 5 GHz. Všetkové frekvenie štandardu 802 GHz a 5 GHz. Všetkové frekvenie štandardu 802 GHz a" to
                "prevádzkové frekvencie štandardu 80211n sú 2,4 GHz a 5 GHz.",
            "prevádzkové frekvencie štandardu 80211n sú 2,4 GHz a 5 GHz. Výšetkové frekvencie štandardu " +
                "80211n sú 2,4 GHz a 5 GHz. Výšetkové frekvencie štandardu 80211n sú 2,4 GHz a 5 GHz. Výšetkové " +
                "frekvencie štandardu 80211n sú 2,4 GHz a 5 GHz. Výšetkové frekvenie štandardu 802 GHz a 5 GHz. " +
                "Výšetkové frekvenie štandardov Národnej rady je" to
                "prevádzkové frekvencie štandardu 80211n sú 2,4 GHz a 5 GHz.",
        )
        for ((text, wanted) in texts) assertEquals(wanted, Repetition.trim(text))
    }

    @Test fun needsMoreCopiesOfShortBlocks() {
        val block = "eins zwei drei vier"
        assertEquals("may be on purpose", "$block $block", Repetition.trim("$block $block"))
        assertEquals(block, Repetition.trim("$block $block $block"))
        assertEquals("the the the the the the the", Repetition.trim("the the the the the the the"))
        assertEquals("Okay the", Repetition.trim("Okay the the the the the the the the"))
        assertEquals("Go left, go left, then stop.", Repetition.trim("Go left, go left, then stop."))
    }

    @Test fun partialCopiesMustContinueTheBlock() {
        val block = "eins zwei drei vier fünf sechs sieben acht"
        assertEquals("$block $block neun zehn", Repetition.trim("$block $block neun zehn"))
        assertEquals(block, Repetition.trim("$block $block eins zwei dre"))
    }
}
