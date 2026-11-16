"""How often does an ASR model "hear" words in audio that contains no speech?

For a voice agent this is not cosmetic: a phantom transcript on background noise triggers
barge-in, interrupts the caller, or sends a made-up user turn to the LLM.

Input: ESC-50 folds 1-4 (1,600 five-second clips of rain, dogs, engines, keyboards, ...) plus
six synthetic line signals (digital silence, hiss, hum, dial tone). Each clip is scored as
heard through the phone channel by default (``--clean`` to skip it).

    python -m vab.hallucination --models hf:openai/whisper-large-v3-turbo nemo:nvidia/parakeet-tdt-0.6b-v3 --vad

With ``--vad``, every model is also scored behind a Silero VAD gate (no detected speech -> no
transcript), and the gate's false-reject rate on real phone speech is measured, so the fix is
shown with its cost.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from .asr_accuracy import slug
from .asr_models import DEFAULT_MODELS, load_model
from .common import env_info, gpu_slug, normalize_de, write_json, write_jsonl
from .data import SR, apply_condition, load_esc50, load_fleurs_de, synthetic_nonspeech


class VADGate:
    def __init__(self, threshold: float = 0.5):
        from silero_vad import get_speech_timestamps, load_silero_vad

        self.model, self.fn, self.threshold = load_silero_vad(), get_speech_timestamps, threshold

    def has_speech(self, audio: np.ndarray) -> bool:
        import torch

        ts = self.fn(torch.from_numpy(audio), self.model, sampling_rate=SR, threshold=self.threshold,
                     min_speech_duration_ms=250)
        return len(ts) > 0


def summarise(rows: list[dict], key: str = "hyp") -> dict:
    texts = [normalize_de(r[key]) for r in rows]
    nonempty = [t for t in texts if t]
    return {
        "clips": len(rows),
        "pct_clips_with_text": round(100 * len(nonempty) / len(rows), 2),
        "chars_per_clip": round(sum(map(len, texts)) / len(rows), 2),
        "top_outputs": collections.Counter(nonempty).most_common(8),
    }


def run(args):
    out_dir = Path(args.out) / "hallucination" / gpu_slug()
    write_json(out_dir / "env.json", env_info({"args": vars(args)}))

    clips = load_esc50({1, 2, 3, 4}) + synthetic_nonspeech()
    if args.limit:
        clips = clips[: args.limit]
    if not args.clean:
        clips = apply_condition(clips, "phone")
    channel = "clean" if args.clean else "phone"
    print(f"{len(clips)} non-speech clips, channel={channel}")

    gate = VADGate(args.vad_threshold) if args.vad else None
    if gate:
        passed = [gate.has_speech(c.audio) for c in clips]
        speech = apply_condition(load_fleurs_de(limit=args.speech_check, seed=1), "phone")
        rejected = sum(not gate.has_speech(u.audio) for u in speech)
        write_json(out_dir / f"vad_gate_{channel}.json", {
            "threshold": args.vad_threshold,
            "noise_clips_passed_pct": round(100 * sum(passed) / len(clips), 2),
            "speech_utts_checked": len(speech),
            "speech_utts_rejected_pct": round(100 * rejected / len(speech), 2),
        })
        print(f"VAD gate: {sum(passed)}/{len(clips)} noise clips pass, "
              f"{rejected}/{len(speech)} real speech utterances wrongly dropped")

    for spec in args.models:
        model = load_model(spec)
        hyps = []
        for i in range(0, len(clips), args.batch_size):
            hyps += model.transcribe([c.audio for c in clips[i:i + args.batch_size]])
        model.close()
        rows = [{"id": c.id, "category": c.meta.get("category"), "hyp": h,
                 **({"hyp_gated": h if ok else ""} if gate else {})}
                for c, h, ok in zip(clips, hyps, passed if gate else [True] * len(clips))]
        write_jsonl(out_dir / f"{slug(spec)}__{channel}.jsonl", rows)
        summary = {"model": spec, "channel": channel, **summarise(rows)}
        if gate:
            g = summarise(rows, "hyp_gated")
            summary.update({"gated_pct_clips_with_text": g["pct_clips_with_text"],
                            "gated_chars_per_clip": g["chars_per_clip"]})
        with (out_dir / "summary.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")
        print(f"{spec}: {summary['pct_clips_with_text']}% clips with text; top: {summary['top_outputs'][:3]}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--clean", action="store_true", help="skip the phone channel")
    p.add_argument("--vad", action="store_true", help="also score behind a Silero VAD gate")
    p.add_argument("--vad-threshold", type=float, default=0.5)
    p.add_argument("--speech-check", type=int, default=300, help="FLEURS utterances for the gate's false-reject rate")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out", default="results")
    run(p.parse_args())


if __name__ == "__main__":
    main()
