// Whisper large-v3-turbo on the Qualcomm NPU (Hexagon HTP), through the QNN
// execution provider of ONNX Runtime. Only in the NPU build, see npu/README.md.
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

class NpuWhisper {
  public:
    // `directory` holds one precompiled model, `shared` what all of them need:
    // tokens.bin and mel_filters.bin. Throws std::exception when it does not load.
    NpuWhisper(const std::string & directory, const std::string & shared);
    ~NpuWhisper();

    // The first half of a run, for up to 30 s of 16 kHz audio. Returns a logit
    // for each of Whisper's 100 languages, in the order of their tokens, or
    // nothing when qnn.cfg does not tell their scale. Throws std::exception.
    std::vector<float> encode(const float * pcm, size_t count);

    // The second half: the text of what was encoded last, in the language of
    // this token. Nothing when `stop` ended it. Throws std::exception.
    std::optional<std::string> decode(int language_token, const std::function<bool()> & stop);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
