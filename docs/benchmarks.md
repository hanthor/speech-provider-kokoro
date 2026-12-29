# Small local TTS models on CPU (2026-12-28)

Host: karnataka, AMD Ryzen AI Max+ 395 (Strix Halo), 32 threads, shared and loaded by other jobs during the runs
(load average 25 to 45), so absolute numbers are noisy. 1 core is `taskset -c 2` with 1 thread; 8 cores is
`taskset -c 2-9` with 8 threads. Method and texts are those of the Hugging Face post
[Piper, Kokoro, pocket-tts and Linnet on one core](https://huggingface.co/blog/VoxRT/small-cpu-text-to-speech-models-compared-piper-kok)
(`tools/bench_cpu_tts.py` from VoxRT/LinnetTTS, extended for the other models): three English texts of 44, 99 and 321
characters (3.6, 6.2 and 17.9 s of speech), one warm-up, median of 3 runs. RTF is generation time divided by audio
time (0.30 is 3.3x faster than real time). "First audio" is the time to the first chunk the Python API returns for the
short and the long text. kokoro-onnx, Kitten, Melo and Kokoro-through-Python return a whole utterance, so their first
audio equals their total time; a caller that splits sentences gets the short-text figure.
RSS is the peak of the Python process. The Kitten rows include a PyTorch import that Kitten's ONNX path does not need.

## CPU, same sentence set

| Model | Threads | RTF short / medium / long | First audio short / long (s) | Peak RSS (MB) |
|---|---|---|---|---|
| Piper en_US-ljspeech-medium | 1 | 0.03 / 0.04 / 0.04 | 0.11 / 0.18 | 446 |
| Piper en_US-ljspeech-medium | 8 | 0.01 / 0.01 / 0.01 | 0.04 / 0.05 | 520 |
| **Piper en_US-ljspeech-high** | 1 | 0.28 / 0.26 / 0.28 | 0.92 / 1.31 | 557 |
| **Piper en_US-ljspeech-high** | 8 | 0.05 / 0.05 / 0.05 | 0.18 / 0.27 | 568 |
| **Kokoro-82M int8 (kokoro-onnx)** | 1 | 0.28 / 0.30 / 0.34 | 0.75 / 6.38 | 1054 |
| **Kokoro-82M int8 (kokoro-onnx)** | 8 | 0.14 / 0.11 / 0.10 | 0.37 / 1.89 | 1048 |
| Kokoro-82M fp32 | 1 | 0.56 / 0.41 / 0.33 | 1.50 / 6.24 | 1303 |
| Kokoro-82M fp32 | 8 | 0.12 / 0.11 / 0.09 | 0.31 / 1.78 | 1307 |
| pocket-tts 4.0.1 (2 cores in the 1-thread row) | 1 | 0.32 / 0.33 / 0.30 | 0.09 / 0.10 | 1009 |
| pocket-tts 4.0.1 | 8 | 0.32 / 0.30 / 0.28 | 0.11 / 0.11 | 1035 |
| Linnet linnet-en-35m fp16 | 1 | 0.08 / 0.07 / 0.07 | 0.07 / 0.12 | 194 |
| Linnet linnet-en-35m fp16 | 8 | 0.07 / 0.02 / 0.02 | 0.03 / 0.02 | 193 |
| KittenTTS 2 pico (int8, English) | 1 | 0.04 / 0.04 / 0.03 | 0.11 / 0.53 | 776 |
| KittenTTS 2 pico | 8 | 0.04 / 0.02 / 0.02 | 0.10 / 0.28 | 720 |
| KittenTTS 2 nano (int8, English) | 1 | 0.07 / 0.06 / 0.06 | 0.26 / 1.04 | 1247 |
| KittenTTS 2 nano | 8 | 0.08 / 0.05 / 0.03 | 0.28 / 0.62 | 1254 |
| KittenTTS 2 mini (int8) | 1 | 0.31 / 0.30 / 0.31 | 1.05 / 5.27 | 1840 |
| KittenTTS 2 mini | 8 | 0.15 / 0.10 / 0.09 | 0.50 / 1.60 | 1796 |
| KittenTTS 0.8 nano int8 | 1 | 0.10 / 0.10 / 0.10 | 0.56 / 3.37 | 347 |
| KittenTTS 0.8 nano int8 | 8 | 0.09 / 0.06 / 0.07 | 0.48 / 2.35 | 348 |
| MeloTTS English (torch 2.5, CPU) | 1 | 2.75 / 2.76 / 2.98 | 10.1 / 57.5 | 22752 (see note) |
| MeloTTS English | 8 | 0.54 / 0.54 / 0.69 | 2.00 / 13.25 | 4997 |

MeloTTS needed older pins (torch 2.5, transformers 4.46, fugashi 1.4 override) to run at all. The 22 GB peak at one
thread is what `ru_maxrss` reported and was not investigated.

## Kokoro through the Spiel provider (this repo), int8, af_heart

Provider measured through libspiel and D-Bus in a Fedora 44 container, median of 5, first audio as the provider logs
it (request received to first bytes written, model already loaded). Total time is playback-paced, so it is not listed.

| Threads | Short sentence first audio | First sentence of the 321-char paragraph | Peak RSS |
|---|---|---|---|
| 1 (one core) | 0.72 s | 1.26 s | 409 MB |
| 8 | 0.40 s | 0.58 s | 410 MB |

The model loads on the first request (0.4 to 0.6 s) and stays loaded. The Python numbers above for the same model
show 6.4 s to first audio on the long text because kokoro-onnx synthesizes it as one batch; the provider sends each
sentence as soon as it is ready.

## GPU: Chatterbox and Qwen3-TTS on karnataka

karnataka has no NVIDIA GPU. Its GPU is the Strix Halo iGPU (Radeon 8060S, gfx1151), which PyTorch 2.14 ROCm 7.2
wheels do see (`torch.cuda.is_available()` is true), so both models ran there.

| Model | Device | RTF short / medium / long | Seconds to first audio short / long | Peak RSS |
|---|---|---|---|---|
| Chatterbox (0.5B, MIT) | iGPU, ROCm 7.2, fp32 | 4.36 / 2.67 / 2.63 | 10.1 / 41.2 | 5.4 GB |
| Qwen3-TTS-12Hz-0.6B-CustomVoice | iGPU, ROCm 7.2, bf16 | 10.9 (short text only, 2 runs: 41.7 s and 39.6 s for 3.8 s and 3.7 s of audio) | 41.7 / not run | not measured |

The full Qwen3-TTS sentence set did not finish in 25 minutes, so only the short text was timed, twice. Chatterbox did not reach real time on this iGPU; its first load took 250 s (download and kernel compilation). Neither
model is CPU-viable on one core, and neither fits a default desktop image (multi-GB weights, ROCm or CUDA stack).

## Properties

| Model | Weights size | Licence (weights / code) | Languages | Streaming |
|---|---|---|---|---|
| Piper (high voice) | 114 MB per voice | per voice: ljspeech public domain / piper1-gpl GPL-3.0 | one model per voice, 30+ languages | per sentence |
| Kokoro-82M | 92 MB int8 or 326 MB fp32, plus 28 MB voices | Apache-2.0 / kokoro-onnx MIT, eSpeak NG GPL-3.0 | 9 variants (en-US, en-GB, es, fr, hi, it, pt-BR, ja, zh), 54 voices | one call per utterance; the provider splits by sentence |
| pocket-tts | 236 MB | CC BY 4.0 (gated on Hugging Face) / code MIT | 7, one model each | every 80 ms |
| Linnet 35M | 83 MB fp16 | Apache-2.0 (model card; the Hugging Face org page calls it a separate "Linnet Weights License") | English (German model exists) | every 80 ms |
| KittenTTS 2 pico / nano / mini | 4 to 8 / 9 to 17 per language / 47 to 83 MB | Apache-2.0 (the 1.7B KittenTTS 2 uses the Stellon Labs Community License) | 8 / 8 / 16 | sentence chunking |
| KittenTTS 0.8 | 25 to 80 MB | Apache-2.0 | English | sentence chunking |
| MeloTTS | about 200 MB | MIT | English (5 accents), es, fr, zh, ja, ko | no |
| Chatterbox 0.5B | about 3 GB | MIT | 23 to 25 | community forks only |
| Qwen3-TTS 0.6B / 1.7B | 2 to 7 GB | Apache-2.0 | 10 | yes (97 ms first packet claimed) |

Sources: the models' own READMEs and cards, read 2026-12-28. Quality was not measured.

## Choice

Kokoro is the provider built: Apache-2.0 weights, nine language variants and 54 voices in one 120 MB download, and ONNX
Runtime is already in Ohio for Piper. On one core it is about as fast as Piper high on the first sentence once split
by sentence (0.72 s against 0.92 s) and slower overall (RTF 0.30 against 0.28 at the same thread count, but real time
is held). The second candidate worth a provider is Linnet (English, Apache-2.0, 80 ms streaming, RTF 0.07 and 194 MB
on one core) for old hardware, or KittenTTS 2 nano (8 languages, RTF 0.06, 17 MB per language) if language coverage
matters more than streaming; neither is built. Parakeet (NVIDIA) is speech to text and belongs to dictation
(`crates/dictation`, OpenAI-style transcription API), not to Spiel.
