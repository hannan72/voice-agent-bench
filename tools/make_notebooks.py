import json, sys
from pathlib import Path
OUT = Path(sys.argv[1])

def nb(cells):
    return {"cells": [{"cell_type": t, "metadata": {}, "source": s.strip("\n").splitlines(keepends=True),
                       **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                         "kernelspec": {"display_name": "Python 3", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}

SETUP = r'''
# Works on Google Colab (Runtime > Change runtime type > T4 GPU) and Kaggle (Accelerator: GPU T4 x2 or P100,
# Settings > Internet on). Nothing here needs a paid account.
REPO = "https://github.com/hannan72/voice-agent-bench"   # <- your public repo
import os, subprocess
os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # Kaggle's T4 x2: measure one GPU, like Colab
if not os.path.exists("voice-agent-bench"):
    subprocess.run(["git", "clone", "--depth", "1", REPO], check=True)
os.chdir("voice-agent-bench")
!git log -1 --format="code commit %h %cd"
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
'''

SAVE = r'''
# Keep the results: (1) download the zip, and/or (2) push them to a public Hugging Face dataset, which
# timestamps them under your name. Create a write token at https://huggingface.co/settings/tokens
# and store it as a Colab/Kaggle secret called HF_TOKEN.
!zip -qr results.zip results report && ls -la results.zip
PUSH_TO_HF = False
HF_DATASET = "YOUR-HF-USER/voice-agent-bench-results"
if PUSH_TO_HF:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):  # Kaggle images also ship google.colab, so check Kaggle first
        from kaggle_secrets import UserSecretsClient; token = UserSecretsClient().get_secret("HF_TOKEN")
    else:
        from google.colab import userdata; token = userdata.get("HF_TOKEN")
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(HF_DATASET, repo_type="dataset", exist_ok=True)
    api.upload_folder(folder_path="results", path_in_repo="results", repo_id=HF_DATASET, repo_type="dataset",
                      commit_message=f"results from {os.popen('nvidia-smi --query-gpu=name --format=csv,noheader').read().strip()}")
'''

asr = nb([
 ("markdown", """
# 1 · German ASR on phone audio: accuracy and hallucination

Public models, public data, free GPU. Measures:

* **WER / CER** on FLEURS German and Common Voice 17 German, each heard three ways: *clean*, through a
  simulated **phone line** (8 kHz G.711 μ-law, 300–3400 Hz), and phone line **plus background noise** (ESC-50, 15 dB SNR).
* **Hallucination**: the share of 1,606 no-speech clips (ESC-50 + synthetic line noise) that produce a transcript,
  with and without a Silero VAD gate.

Runtime on a T4 is roughly 3–4 h for all six models. Every model/corpus/condition is saved as soon as it
finishes, and re-running the cell skips finished combinations, so a disconnected session resumes where it stopped.
"""),
 ("code", SETUP),
 ("code", r'''
%pip install -q -U "transformers>=5" faster-whisper silero-vad jiwer "nemo_toolkit[asr]"
'''),
 ("markdown", "Quick check first (2 models, 40 utterances, ~5 min). Then the full run."),
 ("code", r'''
!python -m vab.asr_accuracy --models hf:openai/whisper-large-v3-turbo nemo:nvidia/parakeet-tdt-0.6b-v3 \
    --corpora fleurs_de --limit 40 --out results_smoke
'''),
 ("code", r'''
# Full run. FLEURS: all 862 test utterances; Common Voice: a fixed seeded sample of 1,000.
# One process per model: a CUDA error in one model then only loses that model, and a re-run resumes.
for m in ["hf:openai/whisper-large-v3", "hf:openai/whisper-large-v3-turbo", "hf:primeline/whisper-large-v3-turbo-german",
          "hf:openai/whisper-medium", "nemo:nvidia/parakeet-tdt-0.6b-v3", "nemo:nvidia/canary-1b-v2"]:
    !python -m vab.asr_accuracy --corpora fleurs_de cv17_de --limit 1000 --batch-size 16 --models {m}
'''),
 ("code", r'''
!python -m vab.hallucination --vad --models \
    hf:openai/whisper-large-v3 hf:openai/whisper-large-v3-turbo hf:primeline/whisper-large-v3-turbo-german \
    hf:openai/whisper-medium nemo:nvidia/parakeet-tdt-0.6b-v3 nemo:nvidia/canary-1b-v2
'''),
 ("code", r'''
!python -m vab.report --results results --out report
from IPython.display import Markdown, display
display(Markdown(open("report/RESULTS.md").read()))
'''),
 ("code", SAVE),
])

backends = nb([
 ("markdown", """
# 2 · Whisper inference backends on a free T4

Same checkpoint, six ways to run it: transformers eager / SDPA / `torch.compile` (with and without CUDA graphs),
and CTranslate2 via faster-whisper in fp16 and int8. Single-stream latency at 1–20 s of real German speech, plus
batched throughput at batch 1/4/8/16. Each backend runs in its own process, so a crash is recorded, not fatal.

About 30–40 min per model on a T4.
"""),
 ("code", SETUP),
 ("code", r'''
%pip install -q -U "transformers>=5" faster-whisper jiwer
'''),
 ("code", r'''
!python -m vab.whisper_backends --model openai/whisper-large-v3-turbo
!python -m vab.whisper_backends --model openai/whisper-medium
'''),
 ("code", r'''
!python -m vab.report --results results --out report
from IPython.display import Markdown, display
display(Markdown(open("report/RESULTS.md").read()))
'''),
 ("code", SAVE),
])

INSTALL = r'''
%pip install -q huggingface_hub requests jiwer pyarrow matplotlib
LLAMA = "b12436"   # pinned llama.cpp release
import os, subprocess
if not os.path.exists(f"llama-{LLAMA}"):
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA}"
    for f in [f"llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"cudart-llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64.tar.gz"]:
        subprocess.run(f"curl -sL {base}/{f} | tar xz", shell=True, check=True)
SERVER = os.path.abspath(f"llama-{LLAMA}/llama-server")
os.environ["LD_LIBRARY_PATH"] = f"{os.path.abspath(f'llama-{LLAMA}')}:{os.path.abspath(f'cudart-llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64')}:" + os.environ.get("LD_LIBRARY_PATH", "")
!$SERVER --version
'''

HELPERS = r'''
import sys, time, json, re, glob, shlex, requests
from pathlib import Path
from huggingface_hub import hf_hub_download

GPU_NAME = os.popen("nvidia-smi --query-gpu=name --format=csv,noheader").read().strip().splitlines()[0]
N_GPUS = len(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(","))

def fetch(spec):
    # (repo, file) -> local path; a plain string is passed through
    return hf_hub_download(*spec) if isinstance(spec, tuple) else str(spec)

def serve(repo, file, args=(), ctx=8192, thinking="off", kv="f16", log="server.log"):
    # One llama-server, single slot (-np 1) so a warm request always finds its own prefix cache.
    cmd = [SERVER, "-m", fetch((repo, file)), "-ngl", "999", "-c", str(ctx), "-np", "1", "--jinja",
           "--port", "8080", "-fa", "auto", "--cache-reuse", "256", "-ctk", kv, "-ctv", kv]
    cmd += ["--reasoning-budget", "0"] if thinking == "off" else ["--reasoning-effort", thinking]
    if N_GPUS > 1:
        cmd += ["--split-mode", "layer"]
    cmd += [fetch(a) for a in args]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(log, "w"))
    for _ in range(1200):  # big GGUFs take minutes to load
        if p.poll() is not None:
            break
        try:
            if requests.get("http://localhost:8080/health", timeout=1).status_code == 200:
                return p, " ".join(shlex.quote(c) for c in cmd)
        except Exception:
            pass
        time.sleep(1)
    p.kill(); p.wait()
    raise RuntimeError(open(log).read()[-2500:])

def _slug(label):
    return re.sub(r"[^A-Za-z0-9.]+", "_", label) + ".json"

def bench(repo, file, label, args=(), ctx=8192, thinking="off", kv="f16", latency=True, quality=False,
          context_sizes=None, cleanup=False):
    # Start the server once, run the requested measurements, record a failure as a result.
    label = f"llama.cpp {LLAMA} {label} | {GPU_NAME}" + (f" x{N_GPUS}" if N_GPUS > 1 else "")
    todo = [(m, Path("results") / m / _slug(label + suffix)) for m, on, suffix in [
        ("llm_latency", latency, ""), ("llm_quality", quality, ""),
        ("llm_context", bool(context_sizes), f" | thinking {thinking}")] if on]
    todo = [(m, f) for m, f in todo if m == "llm_context" or not f.exists()]
    if not todo:
        print("done already:", label); return
    try:
        p, cmd = serve(repo, file, args, ctx, thinking, kv)
    except Exception as e:
        print("SERVER FAILED", label, "\n", str(e)[-1200:])
        Path("results/llm_failures").mkdir(parents=True, exist_ok=True)
        Path("results/llm_failures", _slug(label)).write_text(json.dumps({"label": label, "error": str(e)[-2500:]}))
        return
    try:
        common = ["--server-cmd", cmd]
        for m, _ in todo:
            extra = {"llm_latency": ["--runs", "10"], "llm_quality": ["--limit", "200"],
                     "llm_context": ["--sizes", *map(str, context_sizes or []), "--thinking", thinking]}[m]
            lab = label + (f" | thinking {thinking}" if m == "llm_context" else "")
            r = subprocess.run([sys.executable, "-m", f"vab.{m}", "--label", lab, *common, *extra])
            if r.returncode:
                print(m, "failed with exit code", r.returncode, "(server log tail below)")
                print(open("server.log").read()[-1500:])
    finally:
        p.terminate(); p.wait()
        if cleanup:  # free disk on Kaggle: delete the GGUFs this run downloaded
            for f in glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--" + repo.replace("/", "--"))):
                subprocess.run(["rm", "-rf", f])
'''

llm = nb([
 ("markdown", """
# 3 · Small LLMs for a German phone agent: latency and tool calls on a free T4

Runs [llama.cpp](https://github.com/ggml-org/llama.cpp) (pinned prebuilt CUDA release, no compile) and measures,
per model and quantisation: fixed cost `t1`, decode speed, `L200` (200 tokens, measured), time-to-first-token
for a ~1.3k-token receptionist prompt **cold vs. prefix-cached**, and tool-call accuracy on 12 German caller
utterances, plus **German post-processing quality** (restore punctuation and capitalisation of 200 FLEURS
sentences without changing a word), measured on the exact quantised file being served. Thinking is off. A last
section adds **speculative decoding** with a small draft model and with a model's own MTP head.

~2–2.5 h for the full grid. Mid-size and 27B models are in notebook 4 (Kaggle, two T4s).
"""),
 ("code", SETUP),
 ("code", INSTALL),
 ("code", HELPERS),
 ("code", r'''
GRID = [  # (repo, file, label)
    ("unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q8_0.gguf", "Qwen3.5-0.8B Q8_0"),
    ("unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q8_0.gguf", "Qwen3.5-2B Q8_0"),
    ("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q8_0.gguf", "Qwen3.5-4B Q8_0"),
    ("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf", "Qwen3.5-4B Q4_K_M"),
    ("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf", "Qwen3.5-9B Q4_K_M"),
    ("unsloth/gemma-4-E2B-it-GGUF", "gemma-4-E2B-it-Q8_0.gguf", "Gemma-4-E2B Q8_0"),
    ("unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q8_0.gguf", "Gemma-4-E4B Q8_0"),
    ("unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf", "Gemma-4-E4B Q4_K_M"),
    ("unsloth/Phi-4-mini-instruct-GGUF", "Phi-4-mini-instruct-Q4_K_M.gguf", "Phi-4-mini Q4_K_M"),
    ("lmstudio-community/NVIDIA-Nemotron-3-Nano-4B-GGUF", "NVIDIA-Nemotron-3-Nano-4B-Q8_0.gguf", "Nemotron-3-Nano-4B Q8_0"),
    # mid-size models that still fit one 16 GB T4
    ("unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-Q4_K_M.gguf", "Gemma-4-12B Q4_K_M"),
    ("google/gemma-4-12B-it-qat-q4_0-gguf", "gemma-4-12b-it-qat-q4_0.gguf", "Gemma-4-12B QAT Q4_0 (Google)"),
    ("unsloth/phi-4-GGUF", "phi-4-Q4_K_M.gguf", "Phi-4 14B Q4_K_M"),
]
for repo, file, label in GRID:
    bench(repo, file, label, quality=True)
'''),
 ("markdown", "### Speculative decoding: same target model, with and without a small draft model of the same family"),
 ("code", r'''
DRAFT = ["--spec-type", "draft-simple", "--spec-draft-model", ("unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q8_0.gguf"),
         "--spec-draft-ngl", "all", "--spec-draft-n-max", "16"]
bench("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf", "Qwen3.5-9B Q4_K_M + draft 0.8B", args=DRAFT)
bench("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q8_0.gguf", "Qwen3.5-4B Q8_0 + draft 0.8B", args=DRAFT)
bench("unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-Q4_K_M.gguf", "Gemma-4-12B Q4_K_M + MTP head",
      args=["--spec-type", "draft-mtp", "--spec-draft-model", ("unsloth/gemma-4-12b-it-GGUF", "MTP/mtp-gemma-4-12b-it-Q8_0.gguf")])
'''),
 ("code", r'''
!python -m vab.report --results results --out report
from IPython.display import Markdown, display
display(Markdown(open("report/RESULTS.md").read()))
'''),
 ("code", SAVE),
])

SETUP2 = SETUP.replace('os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # Kaggle\'s T4 x2: measure one GPU, like Colab',
                       'os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"   # both T4s (2 x 15 GB); llama.cpp splits the model by layers')

assert SETUP2 != SETUP

mid = nb([
 ("markdown", """
# 4 · Mid-size and 27B LLMs for a German phone agent on two free T4s

**Run on Kaggle** with *Accelerator: GPU T4 x2* and *Internet on*. Two T4s give 30 GB, enough for 25–35B models
at 4 bits, split by layers with llama.cpp. Every section is resumable: finished results are skipped, so you can
run it across several Kaggle sessions (each up to 12 h; the free quota is about 30 GPU hours a week).

| Section | Question | Time |
|---|---|---|
| A | Mid-size field: Gemma-4 26B-A4B / 31B, Qwen3.6 27B / 35B-A3B, Qwen3.8-27B, Nemotron-3-Nano 30B-A3B. Speed, tool calls, German post-processing quality. Do MoE models really decode at the speed of their *active* parameters? | ~2.5 h |
| B | Qwen3.8-27B, one model in eight files: Q4 down to 2-bit and 1-bit, community 2-bit and ternary builds, Google-style QAT vs. post-training quantisation on Gemma. What does each bit cost in German quality? | ~2.5 h |
| C | Turn latency as the context grows (2K–32K tokens), cold vs. warm, three cases with budgets of 300 / 500 / 3000 ms, thinking off vs. low. Which configuration still answers a caller in time with a long knowledge base? | ~4 h |
| D | Speculative decoding on Qwen3.8-27B: none vs. its MTP head vs. a 0.8B draft model vs. n-gram lookup. | ~1 h |

All latencies are single-stream on T4s, not production numbers: compare configurations with each other, not with
datacenter GPUs. A layer split runs the two GPUs one after the other, so it adds memory, not speed.
"""),
 ("code", SETUP2),
 ("code", INSTALL),
 ("code", HELPERS),
 ("markdown", "## A · The mid-size field (thinking off)"),
 ("code", r'''
MID = [  # (repo, file, label)
    ("unsloth/gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", "Gemma-4-26B-A4B UD-Q4_K_M"),
    ("unsloth/gemma-4-31B-it-GGUF", "gemma-4-31B-it-Q4_K_M.gguf", "Gemma-4-31B Q4_K_M"),
    ("unsloth/Qwen3.6-27B-GGUF", "Qwen3.6-27B-Q4_K_M.gguf", "Qwen3.6-27B Q4_K_M"),
    ("unsloth/Qwen3.6-35B-A3B-GGUF", "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "Qwen3.6-35B-A3B UD-Q4_K_M"),
    ("unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-Q4_K_XL.gguf", "Qwen3.8-27B UD-Q4_K_XL"),
    ("unsloth/Nemotron-3-Nano-30B-A3B-GGUF", "Nemotron-3-Nano-30B-A3B-UD-Q4_K_XL.gguf", "Nemotron-3-Nano-30B-A3B UD-Q4_K_XL"),
]
for repo, file, label in MID:
    bench(repo, file, label, quality=True, cleanup=True)
'''),
 ("markdown", """
## B · One model, many files: what each bit costs

Qwen3.8-27B from 4.6 down to ~1.6 bits per weight, plus two community builds of the same base model: a 2-bit mix
with an MTP head (`Underdog-Saluki`) and a ternary build (`Ternary-Bonsai-2`, which its authors run on their own
llama.cpp fork; if stock llama.cpp cannot load it, that is recorded as the result). The Gemma pair compares
Google's quantisation-aware Q4_0 with a post-training Q4.
"""),
 ("code", r'''
LADDER = [
    ("unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-Q4_K_XL.gguf", "Qwen3.8-27B UD-Q4_K_XL"),  # also in A
    ("byteshape/Qwen3.8-27B-GGUF", "Qwen3.8-27B-IQ4_XS-3.84bpw.gguf", "Qwen3.8-27B byteshape IQ4_XS"),
    ("unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-Q3_K_XL.gguf", "Qwen3.8-27B UD-Q3_K_XL"),
    ("unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-Q2_K_XL.gguf", "Qwen3.8-27B UD-Q2_K_XL"),
    ("unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-IQ2_XXS.gguf", "Qwen3.8-27B UD-IQ2_XXS"),
    ("unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-IQ1_M.gguf", "Qwen3.8-27B UD-IQ1_M"),
    ("Kujira/Underdog-Saluki-27B-1.0-MTP-GGUF", "Underdog-Saluki-27B-1.0-IQ2-mix-MTP.gguf", "Underdog-Saluki-27B IQ2-mix"),
    ("prism-ml/Ternary-Bonsai-2-27B-gguf", "Ternary-Bonsai-2-27B-PTQ1_0.gguf", "Ternary-Bonsai-2-27B PTQ1_0"),
    ("unsloth/gemma-4-26B-A4B-it-qat-GGUF", "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", "Gemma-4-26B-A4B QAT UD-Q4_K_XL"),
    ("google/gemma-4-26B-A4B-it-qat-q4_0-gguf", "gemma-4-26B_q4_0-it.gguf", "Gemma-4-26B-A4B QAT Q4_0 (Google)"),
]
for repo, file, label in LADDER:
    bench(repo, file, label, quality=True, cleanup=repo != "unsloth/Qwen3.8-27B-GGUF")
'''),
 ("markdown", """
## C · Turn latency vs. context length

The receptionist prompt plus a German call archive (public FLEURS and Common Voice sentences) with five
invented facts at 10–90 % depth, padded to 2K–32K tokens. Each size is measured **cold** (nothing cached) and
**warm** (context cached, a new question arrives), for three cases: answer from the archive (budget 300 ms),
a tool call with one argument (500 ms) and a new-patient form with ten arguments (3 s). Every reply is checked.
Set `SIZES` to include 65536 if you have time: Qwen3.8's hybrid attention keeps the KV cache small.
"""),
 ("code", r'''
SIZES = [2048, 4096, 8192, 16384, 32768]
CTX = [
    ("unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-Q4_K_XL.gguf", "Qwen3.8-27B UD-Q4_K_XL"),
    ("byteshape/Qwen3.8-27B-GGUF", "Qwen3.8-27B-IQ4_XS-3.84bpw.gguf", "Qwen3.8-27B byteshape IQ4_XS"),
    ("Kujira/Underdog-Saluki-27B-1.0-MTP-GGUF", "Underdog-Saluki-27B-1.0-IQ2-mix-MTP.gguf", "Underdog-Saluki-27B IQ2-mix"),
    ("unsloth/Qwen3.6-35B-A3B-GGUF", "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "Qwen3.6-35B-A3B UD-Q4_K_M"),
    ("unsloth/gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", "Gemma-4-26B-A4B UD-Q4_K_M"),
]
for repo, file, label in CTX:
    for thinking in ["off", "low"]:
        bench(repo, file, label, ctx=max(SIZES) + 4096, thinking=thinking, kv="q8_0",
              latency=False, context_sizes=SIZES)
'''),
 ("markdown", """
## D · Speculative decoding on Qwen3.8-27B

Speculative decoding is lossless (the target model checks every drafted token), so only speed changes. Four
setups on the same Q4 file: none, the model's own **MTP head** (published next to the GGUF), a **0.8B draft model**
of the same family, and **n-gram lookup**, which needs no extra model and suits tool calls that repeat the prompt.
"""),
 ("code", r'''
T = ("unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-Q4_0.gguf")
SPEC = {
    "none": [],
    "MTP head": ["--spec-type", "draft-mtp", "--spec-draft-model", ("unsloth/Qwen3.8-27B-GGUF", "MTP/mtp-Qwen3.8-27B-Q4_0.gguf")],
    "draft Qwen3.5-0.8B": ["--spec-type", "draft-simple", "--spec-draft-model", ("unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q8_0.gguf"),
                           "--spec-draft-ngl", "all", "--spec-draft-n-max", "16"],
    "n-gram": ["--spec-type", "ngram-mod"],
}
for name, args in SPEC.items():
    bench(*T, f"Qwen3.8-27B Q4_0 + spec {name}", args=args, ctx=12288, kv="q8_0", context_sizes=[8192])
'''),
 ("code", r'''
!python -m vab.report --results results --out report
from IPython.display import Markdown, display
display(Markdown(open("report/RESULTS.md").read()))
for f in sorted(Path("results/llm_failures").glob("*.json")) if Path("results/llm_failures").exists() else []:
    print("could not start:", json.loads(f.read_text())["label"])
'''),
 ("code", SAVE),
])

newasr = nb([
 ("markdown", """
# 5 · This month's new open ASR models on German phone audio

Three open speech-recognition models released or updated in autumn 2026 report better accuracy than
NVIDIA's Parakeet-TDT 0.6B v3. All of them publish English and clean-speech numbers. This notebook puts them through the
same German phone-line test as notebook 1:

| Model | What it is | Licence |
|---|---|---|
| [moondream/parakeet-ultra](https://huggingface.co/moondream/parakeet-ultra) | Parakeet-TDT 0.6B v3, post-trained (25 languages) | CC BY 4.0 |
| [FluidVoice-Labs/fluid-speech-pro](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro) | built on Parakeet Ultra, #2 open model on the Open ASR Leaderboard at release | CC BY 4.0 |
| [Reson8/Rumble-2-Flash](https://huggingface.co/reson8/rumble-2-flash) | 0.5B Qwen3-ASR-style model, 45 languages (gated: request access first) | Apache 2.0 |
| baselines | `nvidia/parakeet-tdt-0.6b-v3`, `openai/whisper-large-v3-turbo` | CC BY 4.0, MIT |

Same data, phone-line simulation, noise and scoring as notebook 1, plus the hallucination test on 1,606 no-speech clips.
Parakeet Ultra ships weights for its own runtime (Photon). Here it runs in Transformers with the Parakeet v3
preprocessing borrowed from Fluid Speech Pro, which is built on it, so its numbers can differ from the authors'.
About 1.5 h on a T4.
"""),
 ("code", SETUP),
 ("code", r'''
%pip install -q -U "transformers>=5.22" silero-vad jiwer "nemo_toolkit[asr]"
'''),
 ("code", r'''
NEW = ["pipe:FluidVoice-Labs/fluid-speech-pro", "pipe:moondream/parakeet-ultra@FluidVoice-Labs/fluid-speech-pro"]
BASE = ["nemo:nvidia/parakeet-tdt-0.6b-v3", "hf:openai/whisper-large-v3-turbo"]
# Rumble-2-Flash is gated: click "Agree and access" on its model page, then add an HF_TOKEN secret.
try:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):  # Kaggle images also ship google.colab, so check Kaggle first
        from kaggle_secrets import UserSecretsClient; os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    else:
        from google.colab import userdata; os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    NEW.append("qwen3asr:reson8/rumble-2-flash")
except Exception as e:
    print("no HF_TOKEN secret, skipping Rumble-2-Flash:", e)
MODELS = " ".join(NEW + BASE)
'''),
 ("code", r'''
# One process per model: a CUDA error in one model then only loses that model, and a re-run resumes.
for m in MODELS.split():
    !python -m vab.asr_accuracy --corpora fleurs_de cv17_de --limit 1000 --batch-size 16 --models {m}
'''),
 ("code", r'''
!python -m vab.hallucination --vad --models $MODELS
'''),
 ("code", r'''
!python -m vab.report --results results --out report
from IPython.display import Markdown, display
display(Markdown(open("report/RESULTS.md").read()))
'''),
 ("code", SAVE),
])

tts = nb([
 ("markdown", """
# 6 · Can a tiny TTS model read a phone number? English and German

Several very small open text-to-speech models came out in November 2026. Their model cards all claim they read
numbers, dates and codes well. This notebook checks that on the public [Gradium TTS Hard Cases](https://huggingface.co/datasets/gradium/tts-hard-sentences-202610)
set (CC BY 4.0, 20 categories such as phone numbers, times, prices, order numbers), in English and German:

| Model | Size | Languages | Licence |
|---|---|---|---|
| [Underdog Woof](https://huggingface.co/ConwayResearch/Underdog-Woof) | 40.6 MB, numpy on CPU | English | **non-commercial**: credit "Underdog Woof" |
| [Kitten TTS 2 Mini](https://huggingface.co/KittenML/kitten-tts-2-mini) | 82M, ONNX int8 on CPU | 16, incl. German | Apache 2.0 |
| [tiny-voca](https://huggingface.co/n4ze3m/tiny-voca) | 4.5M | English | Apache 2.0 |
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | 82M, the reference small open TTS | English (here) | Apache 2.0 |

Protocol: synthesise each sentence, transcribe it with Whisper large-v3 (one fixed judge), normalise both sides to what
was said (number words, symbols, units, abbreviations, and dates and times however the judge writes them; where the
text has several correct readings, such as 02/10/2026, the closest one counts), and report word error rate and
**numbers exact**, the share of sentences whose numbers all come through. Plus speed in × real time on the device each
model uses. About 1 h on a Colab or Kaggle T4. A saved run can be re-scored without audio:
`python -m vab.tts_eval --rescore results/tts_eval/<gpu>`.
"""),
 ("code", SETUP),
 ("code", r'''
!apt-get -qq install -y espeak-ng > /dev/null
%pip install -q -U "transformers>=5" jiwer text2num soundfile scipy
# One TTS package per line: a package that can't install on this Python only drops its own model (recorded as
# "could not start"). misaki 0.9.4 and kokoro 0.9.4 declare Python < 3.13 (Kaggle runs 3.13); without the flag pip
# falls back to old releases (kittenml without Kitten 2, kokoro with a spaCy that has to be compiled). spaCy has
# 3.13 wheels, so pin current versions and ignore the cap.
%pip install -q --ignore-requires-python --only-binary=spacy,thinc,blis "spacy>=3.8.14" "misaki[en]==0.9.4"
%pip install -q --ignore-requires-python "kittenml==0.9.8"
%pip install -q --ignore-requires-python "kokoro==0.9.4"
%pip install -q git+https://github.com/n4ze3m/dizione git+https://github.com/n4ze3m/tiny-voca
!python -c "import text_to_num, jiwer; print('scoring deps ok')"
!python -c "import importlib.metadata as m, sys; print(sys.version.split()[0], {p: m.version(p) for p in ['kittenml', 'kokoro', 'misaki', 'spacy'] if p in {d.metadata['Name'].lower() for d in m.distributions()}})"
'''),
 ("markdown", "Quick check (1 sentence per category, small judge, ~3 min), then the full run."),
 ("code", r'''
!python -m vab.tts_eval --models woof:juno kitten:auto kokoro:af_heart --limit 20 --judge openai/whisper-base --out results_smoke
'''),
 ("code", r'''
!python -m vab.tts_eval --langs EN DE --models woof:juno woof:mira kitten:auto kokoro:af_heart tinyvoca:F2
'''),
 ("code", r'''
!python -m vab.report --results results --out report
from IPython.display import Markdown, display
display(Markdown(open("report/RESULTS.md").read()))
'''),
 ("code", SAVE),
])

OUT.mkdir(parents=True, exist_ok=True)
for name, n in [("01_asr_accuracy_and_hallucination.ipynb", asr), ("02_whisper_backends.ipynb", backends),
                ("03_llm_voice_agent_latency.ipynb", llm), ("04_midsize_llms_and_long_context.ipynb", mid),
                ("05_new_asr_models_nov2026.ipynb", newasr), ("06_tiny_tts_structured_data.ipynb", tts)]:
    (OUT / name).write_text(json.dumps(n, indent=1, ensure_ascii=False))
    print("wrote", OUT / name)
