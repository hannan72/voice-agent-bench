"""Same Whisper checkpoint, different inference backends: how much latency is left on the table?

Backends (all fp16 activations, greedy, German, no timestamps, 30 s padded input):

    hf-eager      transformers, eager attention
    hf-sdpa       transformers, PyTorch scaled-dot-product attention
    hf-compiled   transformers, static KV cache + torch.compile (Inductor)
    hf-compiled-cg  same, plus CUDA graphs (mode="reduce-overhead")
    fw-fp16       faster-whisper / CTranslate2, float16
    fw-int8       faster-whisper / CTranslate2, int8 weights + float16 activations

Part 1, single-stream latency by clip length (1-20 s of continuous speech): warmups discarded,
the GPU synchronised before each clock read, median and p90 of the timed runs.
Part 2, batched throughput: N different 10 s clips per call, audio seconds processed per second.

    python -m vab.whisper_backends --model openai/whisper-large-v3-turbo
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .common import env_info, gpu_slug, write_json
from .data import SR, speech_clips

FW_NAMES = {"openai/whisper-large-v3-turbo": "large-v3-turbo", "openai/whisper-large-v3": "large-v3",
            "openai/whisper-medium": "medium", "openai/whisper-small": "small", "openai/whisper-tiny": "tiny"}
BACKENDS = ["hf-eager", "hf-sdpa", "hf-compiled", "hf-compiled-cg", "fw-fp16", "fw-int8"]


def sync():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def gpu_used_mb() -> float:
    import torch

    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


class HFBackend:
    def __init__(self, model_id, kind):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        attn = "eager" if kind == "hf-eager" else "sdpa"
        self.proc = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.float16, attn_implementation=attn).cuda().eval()
        self.note = ""
        if kind.startswith("hf-compiled"):
            # hf-compiled: Inductor kernels only. hf-compiled-cg: plus CUDA graphs ("reduce-overhead"),
            # which removes most per-step launch overhead but can fail on the in-place static cache.
            mode = "reduce-overhead" if kind == "hf-compiled-cg" else "default"
            self.model.generation_config.cache_implementation = "static"
            self.model.forward = torch.compile(self.model.__class__.forward.__get__(self.model),
                                               mode=mode, fullgraph=True)
            self.run([np.zeros(SR, np.float32)])  # compile
            self.run([np.zeros(SR, np.float32)])  # CUDA graphs are only exercised from the 2nd call
            self.note = f"static cache + torch.compile mode={mode}"

    def run(self, audios):
        import torch

        feats = self.proc(audios, sampling_rate=SR, return_tensors="pt").input_features.cuda().half()
        with torch.inference_mode():
            ids = self.model.generate(input_features=feats, language="de", task="transcribe",
                                      num_beams=1, do_sample=False, max_new_tokens=440)
        sync()
        texts = self.proc.batch_decode(ids, skip_special_tokens=True)
        special = set(self.proc.tokenizer.all_special_ids)
        n_tok = sum(int(t) not in special for t in ids.flatten().tolist())  # text tokens actually decoded
        return texts, n_tok


class FWBackend:
    def __init__(self, model_id, kind):
        from faster_whisper import BatchedInferencePipeline, WhisperModel

        ct = "float16" if kind == "fw-fp16" else "int8_float16"
        self.model = WhisperModel(FW_NAMES.get(model_id, model_id), device="cuda", compute_type=ct)
        self.batched = BatchedInferencePipeline(self.model)
        self.note = f"compute_type={ct}"

    def run(self, audios):
        kw = dict(language="de", task="transcribe", beam_size=1, temperature=0.0,
                  condition_on_previous_text=False, without_timestamps=True)
        if len(audios) == 1:
            segs, _ = self.model.transcribe(audios[0], vad_filter=False, **kw)
            segs = list(segs)
            return [" ".join(s.text.strip() for s in segs)], sum(len(s.tokens) for s in segs)
        # batched: concatenate and hand the pipeline the clip boundaries, no VAD involved
        bounds, t = [], 0.0
        for a in audios:
            bounds.append({"start": t, "end": t + len(a) / SR})
            t += len(a) / SR
        segs, _ = self.batched.transcribe(np.concatenate(audios), clip_timestamps=bounds,
                                          batch_size=len(audios), vad_filter=False, **kw)
        segs = list(segs)
        return [s.text.strip() for s in segs], sum(len(s.tokens) for s in segs)


def make(model_id, kind):
    return HFBackend(model_id, kind) if kind.startswith("hf") else FWBackend(model_id, kind)


def run(args):
    import torch

    out_dir = Path(args.out) / "whisper_backends" / gpu_slug()
    if not args.only:
        write_json(out_dir / "env.json", env_info({"args": vars(args)}))
    clips = speech_clips(tuple(args.lengths))
    long = np.concatenate([clips[max(args.lengths)]] * 4)
    batch_clips = [long[i * 5 * SR: i * 5 * SR + 10 * SR] for i in range(max(args.batch_sizes))]

    if args.only:  # child process: measure exactly one backend
        measure(args, args.only, clips, batch_clips, out_dir)
        return
    # Parent: one child process per backend, so a hard crash (torch.compile + CUDA graphs can
    # segfault) is recorded as a result instead of killing the whole run.
    for kind in args.backends:
        cmd = [sys.executable, "-m", "vab.whisper_backends", "--only", kind] + sys.argv[1:]
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            row = {"model": args.model, "backend": kind, "note": f"crashed (exit code {rc})",
                   "latency_ms": {}, "throughput": {}}
            with (out_dir / "results.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(kind, "CRASHED", rc)


def measure(args, kind, clips, batch_clips, out_dir):
    import torch

    base = gpu_used_mb()
    t0 = time.time()
    b = make(args.model, kind)
    load_s = time.time() - t0
    row = {"model": args.model, "backend": kind, "note": b.note, "load_s": round(load_s, 1),
           "latency_ms": {}, "p90_ms": {}, "ms_per_token": None, "text": {}, "throughput": {}}
    for s in args.lengths:
        for _ in range(args.warmup):
            b.run([clips[s]])
        times = []
        for _ in range(args.runs):
            t = time.perf_counter()
            texts, n_tok = b.run([clips[s]])
            times.append((time.perf_counter() - t) * 1000)
        row["latency_ms"][s] = round(statistics.median(times), 1)
        row["p90_ms"][s] = round(float(np.percentile(times, 90)), 1)
        row["text"][s] = texts[0]
        if s == 10:
            row["ms_per_token"] = round(statistics.median(times) / max(n_tok, 1), 2)
            row["tokens_10s"] = n_tok
    for bs in args.batch_sizes:
        try:
            b.run(batch_clips[:bs])
            t = time.perf_counter()
            for _ in range(3):
                b.run(batch_clips[:bs])
            dt = (time.perf_counter() - t) / 3
            row["throughput"][bs] = {"call_ms": round(dt * 1000, 1), "audio_s_per_s": round(bs * 10 / dt, 1)}
        except torch.cuda.OutOfMemoryError:
            row["throughput"][bs] = "OOM"
            torch.cuda.empty_cache()
    row["gpu_mem_mb"] = round(gpu_used_mb() - base)
    print(kind, row["latency_ms"], {k: v if isinstance(v, str) else v["audio_s_per_s"] for k, v in row["throughput"].items()})
    with (out_dir / "results.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="openai/whisper-large-v3-turbo")
    p.add_argument("--backends", nargs="+", default=BACKENDS, choices=BACKENDS)
    p.add_argument("--lengths", nargs="+", type=int, default=[1, 3, 5, 7, 10, 20])
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4, 8, 16])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--runs", type=int, default=15)
    p.add_argument("--out", default="results")
    p.add_argument("--only", choices=BACKENDS, help=argparse.SUPPRESS)
    run(p.parse_args())


if __name__ == "__main__":
    main()
