package dev.notune.transcribe.engine

import java.io.File

/** A language with a model for the NPU. [index] is its place among Whisper's language tokens. */
enum class NpuLanguage(val code: String, val directory: String, val index: Int) {
    ENGLISH("en", NpuModels.STOCK, 0),
    GERMAN("de", NpuModels.STOCK, 2),
    SLOVAK("sk", "qnn-sk", 39),
    HEBREW("he", "qnn-he", 20),
}

/**
 * The models of the NPU build. They are too large to import, so the user copies them
 * to [folder] in the media directory of the app. See npu/README.md.
 */
class NpuModels(private val folder: File) {
    /** The vocabulary and the mel filters, the same for all models. */
    val shared = File(folder, "qnn-shared")

    /** Tells the language of speech. Optional. */
    val languageId = File(folder, "lang-id-voxlingua107-ecapa-Q8_0.gguf")

    /** Tells why a language was chosen, without the text. */
    val log = File(folder.parentFile, "language.log")

    val languages: List<NpuLanguage> = NpuLanguage.entries.filter { language ->
        File(shared, "tokens.bin").isFile && FILES.all { File(directory(language.directory), it).isFile }
    }

    fun directory(name: String) = File(folder, name)

    val info: ModelInfo
        get() = ModelInfo(
            architecture = "whisper",
            variant = "large-v3-turbo",
            languages = languages.map { it.code },
            recognizesSpeech = true,
            detectsLanguage = true,
            translates = false,  // Whisper Turbo never learned it
            streams = false,
        )

    private val files get() = languages.map { it.directory }.distinct().flatMap { directory(it).listFiles().orEmpty().asList() }
    val size: Long get() = files.sumOf { it.length() }
    val version: Long get() = files.maxOfOrNull { it.lastModified() } ?: 0

    companion object {
        /** Whisper as OpenAI published it. The others are trained further for one language. */
        const val STOCK = "qnn-en"
        private val FILES = listOf("encoder-ep.onnx", "encoder.bin", "decoder-ep.onnx", "decoder.bin", "qnn.cfg")
    }
}
