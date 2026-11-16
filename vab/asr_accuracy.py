"""WER/CER of public ASR models on German speech, clean and through a simulated phone line.

    python -m vab.asr_accuracy --models hf:openai/whisper-large-v3-turbo nemo:nvidia/parakeet-tdt-0.6b-v3 \
        --corpora fleurs_de cv17_de --conditions clean phone phone_noise --limit 500

Writes ``results/asr_accuracy/<gpu>/<model>__<corpus>__<condition>.jsonl`` (one hypothesis per
utterance) and appends a summary row to ``summary.jsonl`` in the same folder. Re-running skips
combinations that already have a hypothesis file, so a session that times out can resume.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from .asr_models import DEFAULT_MODELS, load_model
from .common import corpus_wer_cer, env_info, gpu_slug, write_json, write_jsonl
from .data import CONDITIONS, apply_condition, load_corpus


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", s).strip("_")


def run(args):
    out_dir = Path(args.out) / "asr_accuracy" / gpu_slug()
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "env.json", env_info({"args": vars(args)}))

    data = {}
    for c in args.corpora:
        base = load_corpus(c, args.limit, args.seed)
        for cond in args.conditions:
            data[(c, cond)] = apply_condition(base, cond, args.snr, args.seed)
        print(f"{c}: {len(base)} utterances, {sum(u.seconds for u in base) / 60:.1f} min")

    for spec in args.models:
        todo = [k for k in data if not (out_dir / f"{slug(spec)}__{k[0]}__{k[1]}.jsonl").exists()]
        if not todo:
            print(f"skip {spec}: done")
            continue
        t0 = time.time()
        model = load_model(spec)
        print(f"loaded {spec} in {time.time() - t0:.0f}s")
        for corpus, cond in todo:
            utts = sorted(data[(corpus, cond)], key=lambda u: len(u.audio))  # length-sorted batches
            hyps, secs = [], []
            for i in range(0, len(utts), args.batch_size):
                batch = utts[i:i + args.batch_size]
                t = time.perf_counter()
                hyps += model.transcribe([u.audio for u in batch])
                secs += [(time.perf_counter() - t) / len(batch)] * len(batch)
            rows = [{"id": u.id, "ref": u.text, "hyp": h, "audio_s": round(u.seconds, 3),
                     "infer_s": round(s, 5), **u.meta} for u, h, s in zip(utts, hyps, secs)]
            write_jsonl(out_dir / f"{slug(spec)}__{corpus}__{cond}.jsonl", rows)
            score = corpus_wer_cer([r["ref"] for r in rows], [r["hyp"] for r in rows])
            audio = sum(r["audio_s"] for r in rows)
            summary = {"model": spec, "corpus": corpus, "condition": cond, **score,
                       "audio_min": round(audio / 60, 2), "batch_size": args.batch_size,
                       "rtf": round(sum(secs) / audio, 5)}
            with (out_dir / "summary.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(summary) + "\n")
            print(f"  {corpus:10s} {cond:12s} WER {score['wer']:.2%}  CER {score['cer']:.2%}  RTF {summary['rtf']}")
        model.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--corpora", nargs="+", default=["fleurs_de", "cv17_de"])
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    p.add_argument("--limit", type=int, default=None, help="utterances per corpus (seeded sample)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--snr", type=float, default=15.0, help="SNR in dB for phone_noise")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    run(p.parse_args())


if __name__ == "__main__":
    main()
