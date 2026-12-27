// JNI bridge to Whisper on the NPU and to the language identification that goes
// with it. Only in the NPU build. See engine/NpuNative.kt for the Kotlin side.

#include "npu_whisper.h"

#include <jni.h>

#include <atomic>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "transcribe.h"
#include "transcribe/langid.h"

namespace {

struct LanguageId {
    transcribe_model *          model   = nullptr;
    transcribe_langid_session * session = nullptr;

    ~LanguageId() {
        transcribe_langid_session_free(session);
        transcribe_model_free(model);
    }
};

// Runs carry growing numbers, as in native.cpp. This is not part of a model,
// because a run may still change the model when it is cancelled.
std::atomic<int64_t> cancelled{0};

std::string to_string(JNIEnv * env, jstring s) {
    const char * chars = env->GetStringUTFChars(s, nullptr);
    std::string  out   = chars != nullptr ? chars : "";
    env->ReleaseStringUTFChars(s, chars);
    return out;
}

std::vector<float> to_samples(JNIEnv * env, jfloatArray pcm, jint count) {
    std::vector<float> samples(static_cast<size_t>(count));
    env->GetFloatArrayRegion(pcm, 0, count, samples.data());
    return samples;
}

jfloatArray to_floats(JNIEnv * env, const std::vector<float> & values) {
    const auto  size = static_cast<jsize>(values.size());
    jfloatArray out  = env->NewFloatArray(size);
    if (out != nullptr) {
        env->SetFloatArrayRegion(out, 0, size, values.data());
    }
    return out;
}

void fail(JNIEnv * env, const std::exception & e) {
    env->ThrowNew(env->FindClass("java/io/IOException"), e.what());
}

}  // namespace

#define JNI(type, name) extern "C" JNIEXPORT type JNICALL Java_dev_notune_transcribe_engine_NpuNative_##name

JNI(jlong, open)(JNIEnv * env, jobject, jstring directory, jstring shared) {
    try {
        return reinterpret_cast<jlong>(new NpuWhisper(to_string(env, directory), to_string(env, shared)));
    } catch (const std::exception & e) {
        fail(env, e);
        return 0;
    }
}

JNI(void, close)(JNIEnv *, jobject, jlong handle) {
    delete reinterpret_cast<NpuWhisper *>(handle);
}

JNI(jfloatArray, encode)(JNIEnv * env, jobject, jlong handle, jfloatArray pcm, jint count) {
    try {
        const std::vector<float> samples = to_samples(env, pcm, count);
        return to_floats(env, reinterpret_cast<NpuWhisper *>(handle)->encode(samples.data(), samples.size()));
    } catch (const std::exception & e) {
        fail(env, e);
        return nullptr;
    }
}

// Returns UTF-8, or null when the run was cancelled.
JNI(jbyteArray, decode)(JNIEnv * env, jobject, jlong handle, jlong number, jint language_token) {
    try {
        const auto text = reinterpret_cast<NpuWhisper *>(handle)->decode(
            language_token, [number] { return cancelled.load(std::memory_order_relaxed) >= number; });
        if (!text) {
            return nullptr;
        }
        const auto size = static_cast<jsize>(text->size());
        jbyteArray out  = env->NewByteArray(size);
        if (out != nullptr) {
            env->SetByteArrayRegion(out, 0, size, reinterpret_cast<const jbyte *>(text->data()));
        }
        return out;
    } catch (const std::exception & e) {
        fail(env, e);
        return nullptr;
    }
}

// Stop every run up to and including `number`. May be called from any thread.
JNI(void, cancel)(JNIEnv *, jobject, jlong number) {
    cancelled.store(number);
}

JNI(jlong, languageOpen)(JNIEnv * env, jobject, jstring path, jint threads) {
    transcribe_model_load_params params;
    transcribe_model_load_params_init(&params);
    params.backend = TRANSCRIBE_BACKEND_CPU;
    auto id        = std::make_unique<LanguageId>();
    if (transcribe_model_load_file(to_string(env, path).c_str(), &params, &id->model) != TRANSCRIBE_OK) {
        return 0;
    }
    transcribe_langid_session_params session;
    transcribe_langid_session_params_init(&session);
    session.n_threads = threads;
    if (transcribe_langid_session_init(id->model, &session, &id->session) != TRANSCRIBE_OK) {
        return 0;
    }
    return reinterpret_cast<jlong>(id.release());
}

// The probability of each of the languages `codes`, or null on an error.
JNI(jfloatArray, languageRun)(JNIEnv * env, jobject, jlong handle, jfloatArray pcm, jint count, jobjectArray codes) {
    const LanguageId &        id = *reinterpret_cast<LanguageId *>(handle);
    const jsize               n  = env->GetArrayLength(codes);
    std::vector<std::string>  names;
    std::vector<const char *> allowed;
    for (jsize i = 0; i < n; ++i) {
        auto item = static_cast<jstring>(env->GetObjectArrayElement(codes, i));
        names.push_back(to_string(env, item));
        env->DeleteLocalRef(item);
    }
    for (const auto & name : names) {
        allowed.push_back(name.c_str());
    }
    transcribe_langid_params params;
    transcribe_langid_params_init(&params);
    params.allowed                   = allowed.data();
    params.n_allowed                 = n;
    const std::vector<float> samples = to_samples(env, pcm, count);
    if (transcribe_langid_run(id.session, samples.data(), count, &params) != TRANSCRIBE_OK) {
        return nullptr;
    }
    std::vector<float> out(static_cast<size_t>(n));
    for (jsize rank = 0; rank < n; ++rank) {
        transcribe_langid_candidate candidate;
        transcribe_langid_candidate_init(&candidate);
        transcribe_langid_get_candidate(id.session, rank, &candidate);
        for (jsize i = 0; i < n; ++i) {
            // By index, because the model has names of its own: "iw" for "he".
            if (candidate.code != nullptr && transcribe_langid_label_index(id.model, allowed[i]) == candidate.index) {
                out[i] = candidate.p;
            }
        }
    }
    return to_floats(env, out);
}

JNI(void, languageClose)(JNIEnv *, jobject, jlong handle) {
    delete reinterpret_cast<LanguageId *>(handle);
}
