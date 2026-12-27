# NPU build (Qualcomm Hexagon, QNN)

An opt-in build in which Whisper large-v3-turbo runs entirely on the NPU of the phone, through the QNN execution provider of ONNX Runtime. It is not part of the regular or F-Droid builds: the QNN libraries are Qualcomm's and closed source.

```sh
npu/build-npu-apk.sh
```

The app installs as "Voice Input (dev)", `dev.notune.transcribe.dev`, next to the released one.

On FLEURS (100 clips per language; English: 650 British clips from OpenSLR 83) the word error rates are those of the CPU within noise. They were measured with the engine of the branch `npu-qnn`. This one gives the same text for the 109 test clips it was compared on.

| | NPU | CPU, Q8_0 |
|---|---|---|
| English (en-GB) | 2.82% | 2.75% |
| German | 5.05% | 5.01% |
| Slovak | 6.90% | 7.29% |
| Hebrew | 22.30% | 21.38% |

## Phones

Only the Snapdragon 8s Gen 4 is tested. The models are compiled for one generation of the NPU, Hexagon v73, and the APK only has the libraries for that one. Elsewhere the models do not load.

## Models

This build uses these models and no others. Imported ones, also those of an earlier version, are ignored: they would run on the CPU and answer in any language. If the NPU models are missing or do not load, the app says so.

They are too large to import. Copy them to `Android/media/dev.notune.transcribe.dev/models/` and restart the app, which then lists them as one model, "Whisper Large v3 Turbo (NPU)". Android deletes this folder when the app is uninstalled.

| | Used for | Contents |
|---|---|---|
| `qnn-en/` | English, German | Whisper large-v3-turbo from [Qualcomm AI Hub](https://huggingface.co/qualcomm/Whisper-Large-V3-Turbo-Quantized) (Apache-2.0) |
| `qnn-sk/` | Slovak | NaiveNeuron/whisper-large-v3-turbo-sk |
| `qnn-he/` | Hebrew | ivrit-ai/whisper-large-v3-turbo |
| `qnn-shared/` | all | `tokens.bin` (vocabulary), `mel_filters.bin` |
| `lang-id-voxlingua107-ecapa-Q8_0.gguf` | automatic language | optional, runs on the CPU |

Each language directory has `encoder-ep.onnx`, `encoder.bin`, `decoder-ep.onnx`, `decoder.bin` (1 GB together) and `qnn.cfg`: the quantization of the encoder's input (`input_scale`, `input_zero_point`) and of the logits (`logits_scale`, `logits_offset`). The `.onnx` files wrap the context binaries in an EPContext node. All are w8a16. The Slovak and Hebrew ones were calibrated with AIMET on 40 FLEURS clips and compiled on Qualcomm AI Hub (QAIRT 2.50, Snapdragon 7 Gen 4, which has the same NPU).

## Language

With the language on automatic, the language identification model and Whisper's own guess (from `qnn-en/`) decide together for every piece of speech. An unclear piece keeps the language of the piece before it in the same recording. Every decision, without the text, is added to `language.log` next to `models/`.

## Limits

- Greedy decoding without timestamps, at most 196 tokens for a piece. Pieces are 15 s at most.
- No translation, which Whisper Turbo never learned.
- No live mode for subtitles; they are recognized in steps.
