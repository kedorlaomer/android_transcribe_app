package dev.notune.transcribe.engine

import java.util.Locale
import kotlin.math.exp

/** The language that was heard last in a recording. Its later pieces keep it when they are unclear. */
class LanguageMemory {
    internal var last: NpuLanguage? = null
}

/** Decides which language a piece of speech is in. */
internal object LanguageVote {
    class Result(val language: NpuLanguage, val reason: String, val combined: List<Float>?)

    /**
     * [sound] and [whisper] are the probabilities that two models give to each of [languages], or null.
     * They count as independent opinions, so they are multiplied. When the winner is unlikely, [last] stays.
     */
    fun decide(languages: List<NpuLanguage>, sound: List<Float>?, whisper: List<Float>?, last: NpuLanguage?): Result {
        val combined = combine(sound, whisper)
        val best = combined?.indices?.maxBy { combined[it] }
        return when {
            best != null && combined[best] >= CERTAIN -> Result(languages[best], "identified", combined)
            last != null -> Result(last, "unsure, kept the recording's", combined)
            best != null -> Result(languages[best], "first run, unsure", combined)
            else -> Result(languages.first(), "unidentified, default", null)
        }
    }

    private fun combine(a: List<Float>?, b: List<Float>?): List<Float>? {
        if (a == null || b == null) return a ?: b
        val products = a.zip(b) { x, y -> x * y }
        val sum = products.sum()
        return if (sum > 0) products.map { it / sum } else null
    }

    fun softmax(logits: List<Float>): List<Float> {
        val most = logits.max()
        val powers = logits.map { exp(it - most) }
        return powers.map { it / powers.sum() }
    }

    /** For the log: "de 0.81 en 0.19", the most likely first. */
    fun describe(languages: List<NpuLanguage>, probabilities: List<Float>?): String =
        probabilities?.let { languages.zip(it) }?.sortedByDescending { it.second }
            ?.joinToString(" ") { (language, p) -> String.format(Locale.ROOT, "%s %.2f", language.code, p) } ?: "-"

    private const val CERTAIN = 0.5f
}
