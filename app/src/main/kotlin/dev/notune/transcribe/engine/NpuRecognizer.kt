package dev.notune.transcribe.engine

import android.content.Context
import android.system.Os
import android.util.Log
import java.io.Closeable
import java.io.File
import java.util.Locale

/**
 * Whisper on the NPU, with a model of its own for some languages. Not thread-safe.
 * Throws an [java.io.IOException] when a model does not load or run.
 */
internal class NpuRecognizer(context: Context, private val models: NpuModels, first: NpuLanguage?) : Closeable {
    private val opened = mutableMapOf<String, Long>()  // handles by directory
    private var languageId = 0L

    init {
        // The NPU loads its half of the libraries itself, from the files of the app.
        val libraries = context.applicationInfo.nativeLibraryDir
        Os.setenv("ADSP_LIBRARY_PATH", "$libraries;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp", true)
        model((first ?: models.languages.first()).directory)
    }

    /**
     * The text of up to 30 s of sound, or null when the run was cancelled.
     * Without a [language], finds out which one it is.
     */
    fun run(number: Long, pcm: FloatArray, language: NpuLanguage?, memory: LanguageMemory): String? {
        var encoded = 0L
        val spoken = language ?: run {
            val sound = listen(pcm)
            var whisper: List<Float>? = null
            if (models.languages.any { it.directory == NpuModels.STOCK }) {
                encoded = model(NpuModels.STOCK)
                val logits = NpuNative.encode(encoded, pcm, pcm.size)
                if (logits.isNotEmpty()) whisper = LanguageVote.softmax(models.languages.map { logits[it.index] })
            }
            val vote = LanguageVote.decide(models.languages, sound, whisper, memory.last)
            memory.last = vote.language
            note(pcm.size, vote, sound, whisper)
            vote.language
        }
        val model = model(spoken.directory)
        if (model != encoded) NpuNative.encode(model, pcm, pcm.size)
        val text = NpuNative.decode(model, number, FIRST_LANGUAGE_TOKEN + spoken.index) ?: return null
        return Repetition.trim(text.toString(Charsets.UTF_8).trim())
    }

    /** Loads a model if needed. The one for all languages stays, and one of the others. */
    private fun model(directory: String): Long = opened[directory] ?: run {
        if (directory != NpuModels.STOCK) {
            opened.keys.filter { it != NpuModels.STOCK }.forEach { NpuNative.close(opened.remove(it)!!) }
        }
        val start = System.nanoTime()
        NpuNative.open(models.directory(directory).path, models.shared.path).also {
            opened[directory] = it
            Log.i(TAG, "$directory on the NPU, loaded in ${(System.nanoTime() - start) / 1_000_000} ms")
        }
    }

    /** What the model for language identification says, or null without it. */
    private fun listen(pcm: FloatArray): List<Float>? {
        if (languageId == 0L && models.languageId.isFile) {
            languageId = NpuNative.languageOpen(models.languageId.path, Cpu.threads)
            if (languageId == 0L) Log.w(TAG, "${models.languageId.name} does not load")
        }
        if (languageId == 0L) return null
        return NpuNative.languageRun(languageId, pcm, pcm.size, models.languages.map { it.code }.toTypedArray())?.asList()
    }

    private fun note(samples: Int, vote: LanguageVote.Result, sound: List<Float>?, whisper: List<Float>?) {
        fun describe(probabilities: List<Float>?) = LanguageVote.describe(models.languages, probabilities)
        val line = String.format(Locale.ROOT, "%.1fs: ", samples / 16_000f) + "${vote.language.code} (${vote.reason}; " +
            "combined ${describe(vote.combined)}; langid ${describe(sound)}; whisper ${describe(whisper)})"
        Log.i(TAG, line)
        runCatching {
            if (models.log.length() > MAX_LOG) models.log.delete()
            models.log.appendText("${System.currentTimeMillis() / 1000} $line\n")
        }
    }

    override fun close() {
        opened.values.forEach(NpuNative::close)
        opened.clear()
        if (languageId != 0L) NpuNative.languageClose(languageId)
        languageId = 0
    }

    private companion object {
        const val TAG = "OfflineVoice"
        const val FIRST_LANGUAGE_TOKEN = 50259
        const val MAX_LOG = 256 * 1024L
    }
}
