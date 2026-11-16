"""Can a tiny TTS model read a phone number? Intelligibility of structured data, English and German.

A phone agent spends its day reading out order numbers, dates, times, prices and phone numbers. This scores
TTS models on exactly that, with the public Gradium "TTS Hard Cases" set (CC BY 4.0: 500 short sentences per
language in 20 categories such as phone numbers, times, currency, codes):

    python -m vab.tts_eval --models woof:juno kitten:auto kokoro:af_heart --langs EN DE --limit 500

Protocol (the dataset's suggested ASR proxy):
1. synthesise each sentence with the model's own text normaliser (what a user of the model gets);
2. transcribe it with one fixed judge, Whisper large-v3, told the language;
3. normalise both sides the same way: number words to digits (``text2num``), symbols to words, digit groups
   joined ("020 7946 0018" -> "02079460018"), leading zeros dropped;
4. report WER and **numbers exact**: the share of sentences whose sequence of numbers survives the round trip.

Categories where an ASR proxy is unreliable (math symbols, file names/URLs, alphanumeric codes, short replies)
are reported but left out of the headline. The judge makes mistakes too: the same judge scores every model,
so compare models with each other, and read a number near 0 % as "as good as the judge can tell".
Speed: real-time factor on the device the model uses (most of these run on CPU).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import time
from pathlib import Path

import numpy as np

from .common import env_info, gpu_slug, write_json

UNRELIABLE = {"math_symbols", "files_urls", "alnum_codes", "short_replies"}
LANG = {"EN": "en", "DE": "de"}

# ---------------------------------------------------------------------------------------------- data

def load_cases(langs, limit=None):
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("gradium/tts-hard-sentences-202610", "data.csv", repo_type="dataset")
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["language"] in langs]
    if limit:  # keep every category: take the first `limit // 20` items of each per language
        per = max(1, limit // 20)
        seen, keep = {}, []
        for r in rows:
            k = (r["language"], r["category"])
            if seen.get(k, 0) < per:
                keep.append(r)
                seen[k] = seen.get(k, 0) + 1
        rows = keep
    return rows


# ---------------------------------------------------------------------------------------------- scoring

SYMBOLS = {
    "en": [("°c", " degrees celsius "), ("°f", " degrees fahrenheit "), ("°", " degrees "), ("%", " percent "),
           ("€", " euros "), ("$", " dollars "), ("£", " pounds "), ("±", " plus minus "), ("&", " and "),
           ("#", " number "), ("+", " plus "), ("@", " at ")],
    "de": [("°c", " grad celsius "), ("°", " grad "), ("%", " prozent "), ("€", " euro "), ("$", " dollar "),
           ("£", " pfund "), ("±", " plus minus "), ("&", " und "), ("#", " nummer "), ("+", " plus "),
           ("@", " at ")],
}
UNITS = {"en": {"kg": "kilograms", "km": "kilometers", "cm": "centimeters", "mm": "millimeters", "ml": "milliliters",
                "gb": "gigabytes", "mb": "megabytes", "kmh": "kilometers per hour", "mph": "miles per hour"},
         "de": {"kg": "kilogramm", "km": "kilometer", "cm": "zentimeter", "mm": "millimeter", "ml": "milliliter",
                "gb": "gigabyte", "mb": "megabyte", "kmh": "kilometer pro stunde"}}
FILLER = {"en": {"o'clock", "oclock"}, "de": set()}
ABBR = {"en": [(r"\bdr\.?(?=\s)", "doctor"), (r"\bmrs\.?(?=\s)", "missus"), (r"\bmr\.?(?=\s)", "mister"),
               (r"\bprof\.?(?=\s)", "professor")],
        "de": [(r"\bdr\.?(?=\s)", "doktor"), (r"\bprof\.?(?=\s)", "professor"), (r"\bnr\.?(?=\s)", "nummer")]}


def normalise(text: str, lang: str) -> list[str]:
    from text_to_num import alpha2digit

    t = " " + text.lower().replace("’", "'") + " "
    t = re.sub(r"(?<![\w\d])-(?=\d)", " minus ", t)                 # -3.5 -> minus 3.5
    t = re.sub(r"([€$£])\s?(\d[\d.,]*)", r"\2 \1", t)               # €12.50 -> 12.50 € (the order it is said)
    for sym, word in SYMBOLS[lang]:
        t = t.replace(sym, word)
    for abbr, word in ABBR[lang]:
        t = re.sub(abbr, word, t)
    if lang == "de":
        t = re.sub(r"\b(\d{1,2}):00(\s*uhr)?\b", r"\1 uhr", t)        # 10:00 (Uhr) -> 10 uhr, as it is said
        t = re.sub(r"\b(\d{1,2}):(\d{2})(\s*uhr)?\b", r"\1 uhr \2", t)  # 14:30 (Uhr) -> 14 uhr 30
    else:
        t = re.sub(r"\b(\d{1,2}):00\b", r"\1", t)                    # 10:00 -> 10 ("ten", "ten o'clock")
    t = alpha2digit(t, lang, threshold=0)                             # also single digits: "two" -> 2
    t = re.sub(r"(\d) (?:point|komma) (\d)", r"\1.\2", t)            # three point ten -> 3.10
    t = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", t)                     # 3rd -> 3
    # "1,234 euros and 56 cents" -> "1,234.56 euros"
    t = re.sub(r"(\d) (euros?|dollars?|pounds?) (?:and |und )?(\d{1,2}) (?:cents?|pence)\b", r"\1.\3 \2", t)
    t = re.sub(r"(?<=\d)[ ,.:']{1,2}(?=\d)", "", t)                 # digit groups: 020 7946 0018 -> 02079460018
    toks = re.findall(r"[a-zäöüßàâçéèêëîïôûùœ']+|\d+", t)
    out = []
    for w in toks:
        if w.isdigit():
            out.append(w.lstrip("0") or "0")
        elif w in FILLER[lang]:
            continue
        else:
            out.extend(UNITS[lang].get(w, w).split())
    return out


def numbers(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t.isdigit()]


def score_rows(rows):
    import jiwer

    def agg(rs):
        refs = [" ".join(r["ref_norm"]) or "_" for r in rs]
        hyps = [" ".join(r["hyp_norm"]) or "_" for r in rs]
        return {"n": len(rs), "wer": round(jiwer.wer(refs, hyps), 4),
                "numbers_exact": round(sum(r["numbers_ok"] and r["has_numbers"] for r in rs) / sum(r["has_numbers"] for r in rs), 4)
                if any(r["has_numbers"] for r in rs) else None}

    out = {}
    for lang in sorted({r["language"] for r in rows}):
        rl = [r for r in rows if r["language"] == lang]
        head = [r for r in rl if r["category"] not in UNRELIABLE]
        out[lang] = {"headline": agg(head), "all": agg(rl),
                     "by_category": {c: agg([r for r in rl if r["category"] == c]) for c in sorted({r["category"] for r in rl})}}
    return out


# ---------------------------------------------------------------------------------------------- TTS models

class TTS:
    sr = 24000
    device = "cpu"
    langs = ("EN",)

    def synth(self, text: str, lang: str) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class Woof(TTS):
    """Underdog Woof (English, numpy-only, non-commercial licence: credit 'Underdog Woof')."""

    def __init__(self, voice="juno"):
        import sys

        from huggingface_hub import snapshot_download

        d = snapshot_download("ConwayResearch/Underdog-Woof", allow_patterns=["underdog_woof/*", "*.npz"])
        sys.path.insert(0, d)
        from underdog_woof import Woof as _W

        self.m = _W(voice=voice)
        self.name = f"Underdog Woof ({voice})"

    def synth(self, text, lang):
        return np.asarray(self.m(text, seed=0), dtype=np.float32)


class Kitten(TTS):
    """KittenML Kitten TTS 2 Mini (16 languages, ONNX int8 on CPU)."""
    langs = ("EN", "DE")

    def __init__(self, voice="auto"):
        from kittenml import KittenTTS

        self.m = KittenTTS("KittenML/kitten-tts-2-mini")
        self.voice = None if voice == "auto" else voice
        self.name = "Kitten TTS 2 Mini" + (f" ({voice})" if self.voice else "")

    def synth(self, text, lang):
        if self.voice:
            return np.asarray(self.m.generate(text, voice=self.voice), dtype=np.float32)
        return np.asarray(self.m.generate(text, language=LANG[lang]), dtype=np.float32)


class Kokoro(TTS):
    """hexgrad Kokoro-82M (English here; the reference small open TTS)."""

    def __init__(self, voice="af_heart"):
        import torch
        from kokoro import KPipeline

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.p = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device=self.device)
        self.voice = voice
        self.name = f"Kokoro-82M ({voice})"

    def synth(self, text, lang):
        parts = [np.asarray(a, dtype=np.float32) for _, _, a in self.p(text, voice=self.voice)]
        return np.concatenate(parts) if parts else np.zeros(1, np.float32)


class TinyVoca(TTS):
    """n4ze3m tiny-voca (4.5M parameters, English), through its command line (speed not comparable)."""

    def __init__(self, voice="F2"):
        import os

        from huggingface_hub import snapshot_download

        self.dir = snapshot_download("n4ze3m/tiny-voca")
        os.environ["DIZIONE_DATA"] = os.path.join(self.dir, "phonemizer")
        self.voice = voice
        self.name = f"tiny-voca ({voice})"
        self.speed_note = "includes process start"

    def synth(self, text, lang):
        import subprocess
        import sys
        import tempfile

        import soundfile as sf

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "o.wav"
            subprocess.run([sys.executable, "-m", "tiny_voca.infer", "--checkpoint", f"{self.dir}/tiny-voca.pt",
                            "--voice", self.voice, "--text", text, "--output", str(out)], check=True,
                           capture_output=True)
            a, self.sr = sf.read(out, dtype="float32")
        return a


def load_tts(spec: str) -> TTS:
    kind, _, opt = spec.partition(":")
    return {"woof": lambda: Woof(opt or "juno"), "kitten": lambda: Kitten(opt or "auto"),
            "kokoro": lambda: Kokoro(opt or "af_heart"), "tinyvoca": lambda: TinyVoca(opt or "F2")}[kind]()


# ---------------------------------------------------------------------------------------------- judge

class Judge:
    def __init__(self, model_id="openai/whisper-large-v3"):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.dev == "cuda" else torch.float32
        self.proc = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=self.dtype).to(self.dev).eval()
        self.model_id = model_id

    def __call__(self, audios16k, lang):
        import torch

        feats = self.proc(audios16k, sampling_rate=16000, return_tensors="pt").input_features.to(self.dev, self.dtype)
        with torch.inference_mode():
            ids = self.model.generate(input_features=feats, language=LANG[lang], task="transcribe", num_beams=1,
                                      max_new_tokens=200)
        return [t.strip() for t in self.proc.batch_decode(ids, skip_special_tokens=True)]


def to16k(a: np.ndarray, sr: int) -> np.ndarray:
    from math import gcd

    from scipy.signal import resample_poly

    if sr == 16000:
        return a.astype(np.float32)
    g = gcd(16000, sr)
    return resample_poly(a, 16000 // g, sr // g).astype(np.float32)


# ---------------------------------------------------------------------------------------------- runner

def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", s).strip("_")


def run(args):
    out_dir = Path(args.out) / "tts_eval" / gpu_slug()
    write_json(out_dir / "env.json", env_info({"args": vars(args)}))
    cases = load_cases(set(args.langs), args.limit)
    judge = Judge(args.judge)
    for spec in args.models:
        f = out_dir / f"{slug(spec)}.jsonl"
        if f.exists() and not args.overwrite:
            print("done already:", spec)
            continue
        try:
            tts = load_tts(spec)
        except Exception as e:
            print("could not load", spec, e)
            (out_dir / f"{slug(spec)}.failed").write_text(str(e)[:2000])
            continue
        rows, audio_s, synth_s = [], 0.0, 0.0
        todo = [c for c in cases if c["language"] in tts.langs]
        for lang in args.langs:
            batch = [c for c in todo if c["language"] == lang]
            for i in range(0, len(batch), args.batch):
                chunk = batch[i:i + args.batch]
                audios = []
                for c in chunk:
                    t0 = time.perf_counter()
                    try:
                        a = tts.synth(c["sentence"], lang)
                    except Exception as e:
                        print("synth failed:", c["item_id"], str(e)[:200])
                        a = np.zeros(tts.sr // 2, np.float32)
                    synth_s += time.perf_counter() - t0
                    audio_s += len(a) / tts.sr
                    audios.append(to16k(a, tts.sr))
                hyps = judge(audios, lang)
                for c, h in zip(chunk, hyps):
                    l = LANG[lang]
                    rn, hn = normalise(c["sentence"], l), normalise(h, l)
                    rows.append({"item_id": c["item_id"], "language": lang, "category": c["category"],
                                 "text": c["sentence"], "heard": h, "ref_norm": rn, "hyp_norm": hn,
                                 "has_numbers": bool(numbers(rn)), "numbers_ok": numbers(rn) == numbers(hn)})
        with f.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        summ = {"model": spec, "name": tts.name, "device": tts.device, "judge": args.judge,
                "rtf_x_realtime": round(audio_s / synth_s, 2) if synth_s else None,
                "speed_note": getattr(tts, "speed_note", ""), "scores": score_rows(rows)}
        with (out_dir / "summary.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(summ, ensure_ascii=False) + "\n")
        print(spec, json.dumps({k: v["headline"] for k, v in summ["scores"].items()}), "x realtime", summ["rtf_x_realtime"])
        del tts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["woof:juno", "woof:mira", "kitten:auto", "kokoro:af_heart",
                                                   "tinyvoca:F2"])
    p.add_argument("--langs", nargs="+", default=["EN", "DE"], choices=list(LANG))
    p.add_argument("--limit", type=int, default=None, help="sentences per language (spread over all 20 categories)")
    p.add_argument("--judge", default="openai/whisper-large-v3")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--out", default="results")
    run(p.parse_args())


if __name__ == "__main__":
    main()
