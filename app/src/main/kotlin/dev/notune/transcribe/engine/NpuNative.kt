package dev.notune.transcribe.engine

/**
 * The functions of npu_jni.cpp, which only the NPU build has. Only [NpuRecognizer] uses them.
 * They throw an [java.io.IOException] when the NPU fails.
 */
internal object NpuNative {
    init {
        System.loadLibrary("offlinevoice")
    }

    external fun open(directory: String, shared: String): Long
    external fun close(handle: Long)
    external fun encode(handle: Long, pcm: FloatArray, count: Int): FloatArray
    external fun decode(handle: Long, number: Long, languageToken: Int): ByteArray?
    external fun cancel(number: Long)

    external fun languageOpen(path: String, threads: Int): Long
    external fun languageRun(handle: Long, pcm: FloatArray, count: Int, codes: Array<String>): FloatArray?
    external fun languageClose(handle: Long)
}
