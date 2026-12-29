# speech-provider-kokoro

A [Spiel](https://project-spiel.org) speech provider (`org.freedesktop.Speech.Provider`, bus name
`ai.kokoro.Speech.Provider`) for [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M).

- Engine: the kokoro-onnx model files (`kokoro-v1.0.onnx` fp32 or `kokoro-v1.0.int8.onnx`) on ONNX Runtime, loaded
  at run time (`ort` with `load-dynamic`).
- Phonemizer: eSpeak NG (`libespeak-ng.so.1`), as kokoro-onnx does. Voices for English (US, GB), Spanish, French,
  Hindi, Italian and Brazilian Portuguese are listed. Japanese and Mandarin voices need misaki and are not.
- Streaming: audio goes out after the first sentence (or 400-phoneme batch) is synthesized, while the next one runs.
- Rate (0.5x to 2x) and pitch (resampling), `<break>`, `<mark>`, `<sub>`, `<say-as>`, sentence and mark events,
  cancel by closing the pipe. Text and SSML handling is shared with
  [speech-provider-piper](https://github.com/tuna-os/speech-provider-piper), which this code derives from.

## Files

`KOKORO_MODEL_PATH` (colon separated), the build-time `MODEL_DIR`, then `kokoro/` under `$XDG_DATA_HOME` and
each of `$XDG_DATA_DIRS` are searched for a directory holding one `*.onnx` and one `voices*.bin`
(from <https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0>).

| Variable | Meaning |
|---|---|
| `KOKORO_ONNXRUNTIME` | path of `libonnxruntime.so` (build-time `ONNXRUNTIME_LIB`) |
| `KOKORO_ESPEAK_DATA` | espeak-ng-data directory (build-time `ESPEAK_DATA_DIR`) |
| `KOKORO_THREADS` | ONNX Runtime intra-op threads (default: all cores) |
| `KOKORO_PROVIDER_DEBUG` | log timings to stderr |

## Build and test

`cargo build --release`, with `libspeech-provider-1.0` (libspeechprovider) installed. `tests/Containerfile` builds
a Fedora image with libspeechprovider, libspiel and the `spiel` tool; inside it:

```
cargo test --release
tests/spiel-smoke.sh target/release/speech-provider-kokoro <assets dir> <libonnxruntime.so>
tests/test-provider.sh target/release/speech-provider-kokoro <assets dir> tests/test_provider.py <libonnxruntime.so>
tools/bench.sh target/release/speech-provider-kokoro <assets dir> <libonnxruntime.so>
```

## Licence

GPL-3.0-or-later (the provider code derives from the GPL Piper provider and links eSpeak NG). Kokoro-82M weights
and voices are Apache-2.0; `src/vocab.json` is the token table of Kokoro-82M's `config.json`.
