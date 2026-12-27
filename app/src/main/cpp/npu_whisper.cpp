// A model directory holds a w8a16 encoder/decoder pair, compiled for the HTP
// ahead of time by Qualcomm AI Hub:
//
//   encoder-ep.onnx, encoder.bin   log-mel [1,128,3000] -> cross-attention K/V
//   decoder-ep.onnx, decoder.bin   one token per call, 199-token self cache
//   qnn.cfg                        the quantization of the encoder's input and,
//                                  optionally, of the logits
//
// The .onnx files only wrap the context binaries (.bin) in an EPContext node.
// Inputs and outputs are quantized: the mel is uint16, the K/V caches uint8
// (zero point 128), the attention mask uint16 (65535 = attend, 0 = masked).
// Decoding is greedy.

#include "npu_whisper.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <unordered_map>

namespace {

constexpr int kLayers = 4, kHeads = 20, kHeadDim = 64, kCross = 1500, kSelf = 199, kMask = 200;
constexpr int kVocab = 51866, kMelBins = 128, kMelFrames = 3000;
constexpr int kSot = 50258, kEot = 50257, kTranscribe = 50360, kNoTimestamps = 50364;
constexpr int kFirstLanguage = 50259, kLanguages = 100;
constexpr int kMaxTokens = 196;  // what the self cache holds, without the prompt
constexpr uint16_t kAttend = 65535, kMasked = 0;
constexpr uint8_t kCacheZero = 128;

constexpr size_t  kCrossSize = size_t(kHeads) * kHeadDim * kCross;
constexpr size_t  kSelfSize  = size_t(kHeads) * kHeadDim * kSelf;
constexpr int64_t kMelShape[] = {1, kMelBins, kMelFrames};
constexpr int64_t kCrossKeyShape[] = {kHeads, 1, kHeadDim, kCross}, kCrossValueShape[] = {kHeads, 1, kCross, kHeadDim};
constexpr int64_t kSelfKeyShape[] = {kHeads, 1, kHeadDim, kSelf}, kSelfValueShape[] = {kHeads, 1, kSelf, kHeadDim};
constexpr int64_t kIdsShape[] = {1, 1}, kPositionShape[] = {1}, kMaskShape[] = {1, 1, 1, kMask};
constexpr int64_t kLogitsShape[] = {1, kVocab, 1, 1};

constexpr int kFft = 400, kHop = 160, kBins = kFft / 2 + 1;
constexpr size_t kWindow = size_t(kMelFrames) * kHop;  // 30 s

std::vector<char> read_file(const std::string & path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error(path + " is missing");
    }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

// Whisper's log-mel front end: reflect-padded 400-point Hann-windowed STFT
// every 160 samples, power spectrum through 128 mel filters, log10, clamped to
// 8 below the maximum and scaled to (x + 4) / 4.
class Mel {
  public:
    explicit Mel(const std::string & path) : filters(size_t(kMelBins) * kBins), cosine(size_t(kBins) * kFft), sine(cosine.size()) {
        const std::vector<char> data = read_file(path);
        if (data.size() != filters.size() * sizeof(float)) {
            throw std::runtime_error(path + " has an unexpected size");
        }
        for (size_t i = 0; i < filters.size(); ++i) {  // from a row per mel bin to a row per frequency
            std::memcpy(&filters[i % kBins * kMelBins + i / kBins], &data[i * sizeof(float)], sizeof(float));
        }
        for (int i = 0; i < kFft; ++i) {
            window[i] = float(0.5 - 0.5 * std::cos(2 * M_PI * i / kFft));
        }
        for (int i = 0; i < kFft; ++i) {
            for (int k = 0; k < kBins; ++k) {
                const double angle = 2 * M_PI * (k * i % kFft) / kFft;
                cosine[size_t(i) * kBins + k] = float(std::cos(angle));
                sine[size_t(i) * kBins + k]   = float(std::sin(angle));
            }
        }
    }

    // 128 x 3000, a row for every mel bin.
    std::vector<float> features(const float * pcm, size_t count) const {
        constexpr int      pad = kFft / 2;
        std::vector<float> audio(kWindow + 2 * pad);
        std::copy_n(pcm, std::min(count, kWindow), audio.begin() + pad);
        for (int i = 1; i <= pad; ++i) {
            audio[pad - i]               = audio[pad + i];
            audio[pad + kWindow - 1 + i] = audio[pad + kWindow - 1 - i];
        }
        std::vector<float>          mel(size_t(kMelBins) * kMelFrames);
        std::array<float, kBins>    re, im, power;
        std::array<float, kMelBins> energy;
        for (int t = 0; t < kMelFrames; ++t) {
            // All frequencies side by side: fast, and every sum is still added up in order.
            // Another order rounds differently, which is enough to change a word now and then.
            re.fill(0);
            im.fill(0);
            energy.fill(0);
            for (int i = 0; i < kFft; ++i) {
                const float x = audio[size_t(t) * kHop + i] * window[i];
                if (x != 0) {
                    add(re, x, &cosine[size_t(i) * kBins]);
                    add(im, x, &sine[size_t(i) * kBins]);
                }
            }
            for (int k = 0; k < kBins; ++k) {
#pragma clang fp contract(off)
                power[k] = re[k] * re[k] + im[k] * im[k];
            }
            for (int k = 0; k < kBins; ++k) {
                add(energy, power[k], &filters[size_t(k) * kMelBins]);
            }
            for (int m = 0; m < kMelBins; ++m) {
                mel[size_t(m) * kMelFrames + t] = std::log10(std::max(energy[m], 1e-10f));
            }
        }
        const float least = *std::max_element(mel.begin(), mel.end()) - 8;
        for (float & x : mel) {
            x = (std::max(x, least) + 4) / 4;
        }
        return mel;
    }

  private:
    // sums += x * row
    template <size_t N>
    static void add(std::array<float, N> & sums, float x, const float * row) {
#pragma clang fp contract(off)
        for (size_t i = 0; i < N; ++i) {
            sums[i] += x * row[i];
        }
    }

    std::vector<float>      filters;  // 201 x 128
    std::array<float, kFft> window;
    std::vector<float>      cosine, sine;  // 400 x 201
};

// The bytes of every token: a u32 count, then a u16 length and the bytes of each.
std::vector<std::string> read_tokens(const std::string & path) {
    const std::vector<char> data = read_file(path);
    size_t                  at   = 0;
    const auto              take = [&](size_t size) {
        if (data.size() - at < size) {
            throw std::runtime_error(path + " is incomplete");
        }
        at += size;
        return data.data() + at - size;
    };
    uint32_t count;
    std::memcpy(&count, take(sizeof(count)), sizeof(count));
    std::vector<std::string> tokens;
    for (uint32_t i = 0; i < count; ++i) {
        uint16_t size;
        std::memcpy(&size, take(sizeof(size)), sizeof(size));
        const char * bytes = take(size);
        tokens.emplace_back(bytes, size);
    }
    return tokens;
}

Ort::Env & environment() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "npu_whisper");
    return env;
}

Ort::Session open_session(const std::string & path) {
    Ort::SessionOptions options;
    // Everything runs on the NPU. Threads of ONNX Runtime would only spin meanwhile.
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    options.AddConfigEntry("session.intra_op.allow_spinning", "0");
    options.AddConfigEntry("session.inter_op.allow_spinning", "0");
    // Fail instead of silently using the CPU.
    options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
    const std::unordered_map<std::string, std::string> qnn = {
        {"backend_path", "libQnnHtp.so"},
        {"htp_performance_mode", "burst"},
    };
    options.AppendExecutionProvider("QNN", qnn);
    return Ort::Session(environment(), path.c_str(), options);
}

using Cache = std::vector<std::vector<uint8_t>>;  // key and value of every layer

}  // namespace

struct NpuWhisper::Impl {
    Mel                      mel;
    std::vector<std::string> tokens;
    Ort::Session             encoder{nullptr}, decoder{nullptr};
    Ort::MemoryInfo          memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    float input_scale      = 0;
    int   input_zero_point = 0;
    float logits_scale     = 0;  // 0 when qnn.cfg does not tell
    int   logits_offset    = 0;

    std::vector<std::string> encoder_outputs, decoder_inputs, decoder_outputs;

    std::vector<uint16_t> input  = std::vector<uint16_t>(size_t(kMelBins) * kMelFrames);
    std::vector<uint16_t> logits = std::vector<uint16_t>(kVocab);
    std::vector<uint16_t> mask   = std::vector<uint16_t>(kMask);
    Cache                 cross  = Cache(2 * kLayers, std::vector<uint8_t>(kCrossSize));
    Cache                 past   = Cache(2 * kLayers, std::vector<uint8_t>(kSelfSize));
    Cache                 next   = past;
    int32_t               position = 0;
    bool                  encoded  = false;

    Impl(const std::string & directory, const std::string & shared) :
        mel(shared + "/mel_filters.bin"),
        tokens(read_tokens(shared + "/tokens.bin")) {
        std::ifstream config(directory + "/qnn.cfg");
        for (std::string line; std::getline(config, line);) {
            const size_t equals = line.find('=');
            if (equals == std::string::npos) {
                continue;
            }
            const std::string key = line.substr(0, equals), value = line.substr(equals + 1);
            if (key == "input_scale") {
                input_scale = std::stof(value);
            } else if (key == "input_zero_point") {
                input_zero_point = std::stoi(value);
            } else if (key == "logits_scale") {
                logits_scale = std::stof(value);
            } else if (key == "logits_offset") {
                logits_offset = std::stoi(value);
            }
        }
        if (input_scale <= 0) {
            throw std::runtime_error(directory + "/qnn.cfg has no input_scale");
        }

        encoder = open_session(directory + "/encoder-ep.onnx");
        decoder = open_session(directory + "/decoder-ep.onnx");

        decoder_inputs = {"input_ids", "position_ids", "attention_mask"};
        for (int layer = 0; layer < kLayers; ++layer) {
            const std::string n = std::to_string(layer);
            for (const char * part : {"k", "v"}) {
                encoder_outputs.push_back(std::string(part) + "_cache_cross_" + n);
                decoder_inputs.push_back(encoder_outputs.back());
                decoder_outputs.push_back(std::string(part) + "_cache_self_" + n + "_out");
            }
            for (const char * part : {"k", "v"}) {
                decoder_inputs.push_back(std::string(part) + "_cache_self_" + n + "_in");
            }
        }
        decoder_outputs.push_back("logits");
    }

    template <typename T, size_t N>
    Ort::Value tensor(std::vector<T> & data, const int64_t (&shape)[N]) {
        return Ort::Value::CreateTensor<T>(memory, data.data(), data.size(), shape, N);
    }

    static void run(Ort::Session & session, const std::vector<std::string> & input_names, std::vector<Ort::Value> & inputs,
                    const std::vector<std::string> & output_names, std::vector<Ort::Value> & outputs) {
        std::vector<const char *> in, out;
        for (const auto & name : input_names) {
            in.push_back(name.c_str());
        }
        for (const auto & name : output_names) {
            out.push_back(name.c_str());
        }
        session.Run(Ort::RunOptions{nullptr}, in.data(), inputs.data(), inputs.size(), out.data(), outputs.data(), outputs.size());
    }

    // Reads one token. Afterwards, `logits` tell the next one.
    void step(int32_t token) {
        mask[kMask - 1 - position] = kAttend;
        std::vector<Ort::Value> inputs, outputs;
        inputs.push_back(Ort::Value::CreateTensor<int32_t>(memory, &token, 1, kIdsShape, 2));
        inputs.push_back(Ort::Value::CreateTensor<int32_t>(memory, &position, 1, kPositionShape, 1));
        inputs.push_back(tensor(mask, kMaskShape));
        for (int layer = 0; layer < kLayers; ++layer) {
            const int key = 2 * layer, value = key + 1;
            inputs.push_back(tensor(cross[key], kCrossKeyShape));
            inputs.push_back(tensor(cross[value], kCrossValueShape));
            inputs.push_back(tensor(past[key], kSelfKeyShape));
            inputs.push_back(tensor(past[value], kSelfValueShape));
            outputs.push_back(tensor(next[key], kSelfKeyShape));
            outputs.push_back(tensor(next[value], kSelfValueShape));
        }
        outputs.push_back(tensor(logits, kLogitsShape));
        run(decoder, decoder_inputs, inputs, decoder_outputs, outputs);
        std::swap(past, next);
        ++position;
    }
};

NpuWhisper::NpuWhisper(const std::string & directory, const std::string & shared) :
    impl(std::make_unique<Impl>(directory, shared)) {}

NpuWhisper::~NpuWhisper() = default;

std::vector<float> NpuWhisper::encode(const float * pcm, size_t count) {
    Impl & m  = *impl;
    m.encoded = false;

    const std::vector<float> mel = m.mel.features(pcm, count);
    for (size_t i = 0; i < mel.size(); ++i) {
        const float quantized = std::nearbyint(mel[i] / m.input_scale) + float(m.input_zero_point);
        m.input[i]            = uint16_t(std::clamp(quantized, 0.0f, 65535.0f));
    }
    std::vector<Ort::Value> inputs, outputs;
    inputs.push_back(m.tensor(m.input, kMelShape));
    for (int layer = 0; layer < kLayers; ++layer) {
        outputs.push_back(m.tensor(m.cross[2 * layer], kCrossKeyShape));
        outputs.push_back(m.tensor(m.cross[2 * layer + 1], kCrossValueShape));
    }
    Impl::run(m.encoder, {"input_features"}, inputs, m.encoder_outputs, outputs);

    for (auto & cache : m.past) {
        std::fill(cache.begin(), cache.end(), kCacheZero);
    }
    std::fill(m.mask.begin(), m.mask.end(), kMasked);
    m.position = 0;
    m.step(kSot);
    m.encoded = true;

    std::vector<float> languages;
    for (int i = 0; m.logits_scale > 0 && i < kLanguages; ++i) {
        languages.push_back(m.logits_scale * float(m.logits[kFirstLanguage + i] + m.logits_offset));
    }
    return languages;
}

std::optional<std::string> NpuWhisper::decode(int language_token, const std::function<bool()> & stop) {
    Impl & m = *impl;
    if (!m.encoded) {
        throw std::runtime_error("nothing is encoded");
    }
    m.encoded = false;  // the prompt can only follow once
    for (const int token : {language_token, kTranscribe, kNoTimestamps}) {
        m.step(token);
    }
    std::string text;
    for (int n = 0; n < kMaxTokens; ++n) {
        if (stop()) {
            return std::nullopt;
        }
        const auto token = int(std::max_element(m.logits.begin(), m.logits.end()) - m.logits.begin());
        if (token >= kEot) {
            break;  // the end, or a special token that does not belong here
        }
        if (size_t(token) < m.tokens.size()) {
            text += m.tokens[token];
        }
        if (m.position >= kSelf) {
            break;  // the cache is full
        }
        m.step(token);
    }
    return text;
}
