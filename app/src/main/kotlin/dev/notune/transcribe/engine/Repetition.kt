package dev.notune.transcribe.engine

/**
 * Removes a decode loop from the end of a text.
 *
 * Whisper sometimes gets stuck after the real speech and repeats a phrase or a whole sentence until it
 * runs out of room. The loop is always at the end: a block of words back to back, often followed by a
 * part of it whose last word is cut off. What stays is the text up to the end of the first copy, or to
 * the last end of a sentence in it, because a loop mostly begins after real speech.
 *
 * Real speech repeats itself too ("very, very, very"), so short blocks need more copies to count as a
 * loop. A long loop can also drift, a word changing from copy to copy. Those are found as a long stretch
 * in which most sequences of three words were there before.
 */
internal object Repetition {
    /** A block of at least this many words is a loop with 2 copies. */
    private const val LONG_BLOCK = 8

    /** Shorter blocks need this many copies, and this many words in all of them together. */
    private const val SHORT_COPIES = 3
    private const val SHORT_SPAN = 8

    /** A last word is a cut-off copy when it begins with this many letters of the other one. */
    private const val CUT_WORD_PREFIX = 3

    /** A drifting loop has this many words... */
    private const val DRIFT_SPAN = 16

    /** ...and in every window of this size, this many words end a sequence that was there before. */
    private const val DRIFT_WINDOW = 8
    private const val DRIFT_REPEATS = 5

    /** So many other words may follow it, or half its length. */
    private const val DRIFT_TAIL = 6

    /** The cut moves back to the end of a sentence by this many words at most. */
    private const val DRIFT_BACK = 8

    private val WORD = Regex("\\S+")

    /** [text] with a loop at its end reduced to the first copy. */
    fun trim(text: String): String {
        val words = WORD.findAll(text).toList()
        // Compared without case and punctuation.
        val keys = words.map { word -> word.value.filter(Char::isLetterOrDigit).lowercase() }
        val ends = words.map { it.value.last() in ".!?…" }
        val keep = minOf(exactLoop(keys, ends) ?: words.size, driftingLoop(keys, ends) ?: words.size)
        return if (keep == words.size) text else text.substring(0, words[keep - 1].range.last + 1)
    }

    /** Words to keep before a block that repeats exactly up to the end. */
    private fun exactLoop(keys: List<String>, ends: List<Boolean>): Int? {
        val n = keys.size
        for (block in 1..n / 2) {
            val copies = if (block >= LONG_BLOCK) 2 else maxOf(SHORT_COPIES, (SHORT_SPAN + block - 1) / block)
            val stops = if (isCutOff(keys[n - 1], keys[n - 1 - block])) listOf(n, n - 1) else listOf(n)
            for (stop in stops) {
                var start = stop - block
                while (start > 0 && keys[start - 1] == keys[start - 1 + block]) start--
                if ((stop - start) / block >= copies) {
                    val first = start + block
                    return (first downTo maxOf(start, 1)).firstOrNull { ends[it - 1] } ?: first
                }
            }
        }
        return null
    }

    private fun isCutOff(word: String, other: String) = word != other && word.commonPrefixWith(other).length >= CUT_WORD_PREFIX

    /** Words to keep before a stretch at the end that mostly repeats earlier text. */
    private fun driftingLoop(keys: List<String>, ends: List<Boolean>): Int? {
        val n = keys.size
        if (n < DRIFT_SPAN + 2) return null
        val seen = mutableSetOf<List<String>>()
        val repeats = BooleanArray(n) { it >= 2 && !seen.add(keys.subList(it - 2, it + 1)) }
        fun dense(at: Int) = (at until at + DRIFT_WINDOW).count { repeats[it] } >= DRIFT_REPEATS

        val last = (n - DRIFT_WINDOW downTo 0).firstOrNull(::dense) ?: return null
        val stop = last + DRIFT_WINDOW
        var start = last
        while (start > 0 && dense(start - 1)) start--
        if (stop - start < DRIFT_SPAN || n - stop > maxOf(DRIFT_TAIL, (stop - start) / 2)) return null
        val cut = (start until stop).first { repeats[it] } - 2
        return (cut downTo maxOf(cut - DRIFT_BACK, 1)).firstOrNull { ends[it - 1] } ?: cut
    }
}
