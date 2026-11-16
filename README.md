# voice-agent-bench

**Open, reproducible benchmarks for the parts of a phone voice agent that decide whether callers hang up:**
speech recognition on real phone-line audio, phantom transcripts on background noise, Whisper inference
speed, and small-LLM latency and tool calling in German.

Everything runs on **free GPUs** (Google Colab T4, Kaggle T4/P100), uses **public models and public data
only**, and writes every raw hypothesis to disk, so any number here can be checked or re-run by anyone.

> Results: see [`report/RESULTS.md`](report/RESULTS.md) *(filled in after the runs)*.

## What is measured

| # | Notebook | Question | Time on a T4 |
|---|---|---|---|
| 1 | [ASR accuracy & hallucination](notebooks/01_asr_accuracy_and_hallucination.ipynb) | How much accuracy does each model lose on a phone line, and how often does it transcribe words that were never said? | ~3–4 h |
| 2 | [Whisper backends](notebooks/02_whisper_backends.ipynb) | Same checkpoint, six runtimes: how much latency is left on the table? | ~40 min / model |
| 3 | [Small LLMs for a voice agent](notebooks/03_llm_voice_agent_latency.ipynb) | Which small LLM answers a German caller fast enough, calls the right tool, and punctuates German without rewriting it? | ~2.5 h |
| 4 | [Mid-size and 27B LLMs, long context](notebooks/04_midsize_llms_and_long_context.ipynb) | On two free T4s: how do Gemma-4 26B-A4B / 31B, Qwen3.6 27B / 35B-A3B, Qwen3.8-27B and Nemotron-3-Nano 30B-A3B compare; what does each bit of quantisation cost; how does turn latency grow from 2K to 32K tokens of context; which speculative decoding helps? | ~10 h (Kaggle T4 x2, resumable) |
| 5 | [New open ASR models, Nov 2026](notebooks/05_new_asr_models_nov2026.ipynb) | Do this autumn's Parakeet post-trains (Parakeet Ultra, Fluid Speech Pro) and Rumble-2-Flash keep their gains on German phone audio, and do they hallucinate on noise? | ~1.5 h |
| 6 | [Tiny TTS reading structured data](notebooks/06_tiny_tts_structured_data.ipynb) | Can 4.5M–82M-parameter TTS models (Underdog Woof, Kitten TTS 2 Mini, tiny-voca, Kokoro) read phone numbers, times and prices so that an ASR hears them right, in English and German? | ~1 h |

Open in Colab: [1](https://colab.research.google.com/github/hannan72/voice-agent-bench/blob/main/notebooks/01_asr_accuracy_and_hallucination.ipynb) · [2](https://colab.research.google.com/github/hannan72/voice-agent-bench/blob/main/notebooks/02_whisper_backends.ipynb) · [3](https://colab.research.google.com/github/hannan72/voice-agent-bench/blob/main/notebooks/03_llm_voice_agent_latency.ipynb) · [5](https://colab.research.google.com/github/hannan72/voice-agent-bench/blob/main/notebooks/05_new_asr_models_nov2026.ipynb) · [6](https://colab.research.google.com/github/hannan72/voice-agent-bench/blob/main/notebooks/06_tiny_tts_structured_data.ipynb). Notebook 4 needs two GPUs: on Kaggle, *File → Import Notebook → GitHub* and pick *GPU T4 x2*.

### 1 · Speech recognition on phone audio

- **Models**: Whisper large-v3, large-v3-turbo, medium; a public German fine-tune of large-v3-turbo
  (`primeline/whisper-large-v3-turbo-german`); NVIDIA Parakeet-TDT 0.6B v3 and Canary-1B v2.
- **Data**: FLEURS German test (862 utterances, CC BY 4.0) and a fixed seeded sample of 1,000 utterances from
  Common Voice 17 German test (CC0).
- **Three listening conditions** for every utterance:
  - `clean`: the original 16 kHz recording.
  - `phone`: resampled to 8 kHz, band-limited to 300–3400 Hz, G.711 μ-law companded and expanded, back to 16 kHz.
    This is what a SIP trunk hands your agent.
  - `phone_noise`: an ESC-50 background (street, rain, dog, keyboard, ...) mixed in at 15 dB SNR before the phone channel.
- **Scoring**: corpus-level WER and CER (total edits / total reference length), after one simple normaliser applied
  identically to every model: NFKC, lowercase, punctuation removed, umlauts and ß kept. Numbers are not verbalised.
- **Hallucination**: 1,600 ESC-50 clips (folds 1–4, five seconds each, no speech) plus six synthetic line signals
  (digital silence, hiss, hum, dial tone), through the phone channel. Reported: share of clips that produce any
  text, characters per clip, and the most common phantom outputs. Then the same with a **Silero VAD gate** in
  front, together with the gate's cost: the share of real speech utterances it wrongly drops.

### 2 · Whisper inference backends

`hf-eager`, `hf-sdpa`, `hf-compiled` (static KV cache + `torch.compile`), `hf-compiled-cg` (+ CUDA graphs),
`fw-fp16` and `fw-int8` (CTranslate2 via faster-whisper). Batch-1 latency on 1, 3, 5, 7, 10 and 20 s of
continuous German speech (5 warmups, 15 timed runs, GPU synchronised before every clock read, median and p90),
ms per decoded token, and batched throughput at batch 1/4/8/16 in audio-seconds per second. Every backend runs in
its own process: if one crashes (CUDA graphs sometimes do), the crash is a result, not a lost run.

### 3 · LLM latency and tool calls for a German phone agent

llama.cpp (pinned prebuilt CUDA release), single stream, thinking off. Per model and quantisation:

- `t1`: a full request producing 1 token, i.e. the fixed cost per turn.
- decode speed and `L200`: 200 tokens with EOS ignored, measured, not extrapolated.
- **time to first token for a real agent prompt** (~1.3k tokens: a dental-practice receptionist with six tools),
  *cold* vs *warm*. Warm means the same system prompt is already in the prefix cache and only the caller's new
  utterance is new, which is the cost of every turn after the first on a real call.
- **tool-call accuracy** on 12 German caller utterances with known correct calls (dates relative to "today",
  spoken phone numbers, names with diacritics, one case where the right answer is a question, not a call), and
  time to a complete tool call.
- speculative decoding with a small draft model of the same family.

### 4 · Mid-size and 27B LLMs, long context (Kaggle, two T4s)

Two T4s give 30 GB, enough for 25–35B models at 4 bits split by layers. Same llama.cpp release, single stream.

- **The mid-size field**, measured as in section 3 plus German post-processing quality: Gemma-4-26B-A4B (MoE),
  Gemma-4-31B, Qwen3.6-27B, Qwen3.6-35B-A3B (MoE), Qwen3.8-27B, Nemotron-3-Nano-30B-A3B (MoE). Small models
  that fit one T4 (Gemma-4-12B, Phi-4 14B, Nemotron-3-Nano-4B) are in notebook 3.
- **What each bit costs**: Qwen3.8-27B in six files from Q4_K_XL down to IQ1_M, plus two community builds of the
  same base model (a 2-bit mix with an MTP head and a ternary build), and Google's quantisation-aware Q4_0 vs. a
  post-training Q4 of Gemma-4-26B-A4B. Speed and German quality per file.
- **Turn latency vs. context length**: the receptionist prompt plus a German call archive (public FLEURS and Common
  Voice sentences) with five invented facts at 10–90 % depth, padded to 2K, 4K, 8K, 16K and 32K tokens. Three
  cases, each with a latency budget: an answer from the archive (300 ms), a tool call with one argument (500 ms),
  a new-patient form with ten arguments (3 s). **Cold** (nothing cached) vs. **warm** (context cached, a new
  question arrives), thinking off vs. low. Every reply is checked: the right fact, or the exact tool call.
- **Speculative decoding** on Qwen3.8-27B: none, the model's own MTP head, a 0.8B draft model, n-gram lookup.

A model that llama.cpp cannot load is recorded as a result ("could not start") rather than silently skipped.

### German post-processing quality (notebooks 3 and 4)

Vendor scores (MMLU-Pro, MMMLU) are published for the BF16 checkpoint and say little about the job a small LLM
does after German ASR. This scores the exact quantised file being served: 200 FLEURS German sentences, lower-cased
with punctuation removed, are given back to the model to restore punctuation and capitalisation without changing
a word. Reported: punctuation F1, capitalisation accuracy, and **words changed** (WER between input and output
words, where anything above 0 means the model rewrote what the caller said).

## Reproduce

Each notebook clones this repo, installs what it needs and runs end to end. Locally:

```bash
pip install -r requirements.txt
python -m vab.asr_accuracy --models hf:openai/whisper-large-v3-turbo nemo:nvidia/parakeet-tdt-0.6b-v3 --limit 100
python -m vab.hallucination --vad --models hf:openai/whisper-large-v3-turbo
python -m vab.whisper_backends --model openai/whisper-large-v3-turbo
python -m vab.llm_latency --base-url http://localhost:8080/v1 --label "my server"   # any OpenAI-compatible server
python -m vab.llm_quality --base-url http://localhost:8080/v1 --label "my server"
python -m vab.llm_context --base-url http://localhost:8080/v1 --label "my server" --sizes 2048 8192 32768 --thinking low
python -m vab.tts_eval --models woof:juno kitten:auto kokoro:af_heart --langs EN DE
python -m vab.report
```

Every run writes `env.json` next to its results: GPU, driver, library versions, platform, date and arguments.

## Limitations

- A T4 is not a production GPU. Absolute latencies are T4 numbers; the *ratios* between backends and models are the
  transferable part.
- The phone channel is simulated. Real calls add packet loss, jitter buffers, echo and codecs other than G.711.
- FLEURS and Common Voice are read speech. Spontaneous conversational speech is harder for every model, so treat the
  WERs here as a floor.
- The 12 tool-calling cases are a smoke test of instruction following, not a leaderboard.
- A layer split over two T4s adds memory, not speed: the GPUs run one after the other. 27B dense models on T4s
  are far slower than on a datacenter GPU; the long-context section is about how latency *grows* with context
  and how much a cached prefix saves, not about absolute numbers.
- The call archive is a set of unrelated sentences, not a coherent document; it measures retrieval of planted
  facts and the cost of context, not reading comprehension.

## Licences

Code: MIT. Data is downloaded at run time from its owners and keeps its own licence: FLEURS (CC BY 4.0),
Common Voice (CC0), ESC-50 (CC BY-NC 3.0, so the hallucination set is for non-commercial benchmarking),
Gradium TTS Hard Cases (CC BY 4.0). Models keep their own licences; Underdog Woof is non-commercial (audio by
Underdog Woof, underdog.ai, used here for non-commercial benchmarking).

## Author

Hannan Komari Alaei, ML engineer working on real-time voice agents: streaming ASR, LLM serving, TTS.
[LinkedIn](https://www.linkedin.com/in/hannan-komari-2653a171) · issues and PRs welcome.
