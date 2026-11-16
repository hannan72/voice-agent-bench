"""Text normalisation, scoring and run metadata shared by every benchmark."""
from __future__ import annotations

import datetime as dt
import json
import os
import platform
import re
import subprocess
import unicodedata
from pathlib import Path

_PUNCT = re.compile(r"[^\w\s]|_", re.UNICODE)
_WS = re.compile(r"\s+")


def normalize_de(text: str) -> str:
    """Lowercase, NFKC, drop punctuation, collapse whitespace. Umlauts and ß are kept.

    Deliberately simple and identical for every model, so differences come from the models and
    not from a normaliser tuned to one of them. Numbers are not verbalised: a model writing
    "1855" where the reference says "achtzehnhundertfünfundfünfzig" is counted as an error,
    and the report says so.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("-", " ")
    text = _PUNCT.sub(" ", text)
    return _WS.sub(" ", text).strip()


def corpus_wer_cer(refs: list[str], hyps: list[str]) -> dict:
    """Corpus-level WER/CER: total edits over total reference length (not a mean of ratios)."""
    import jiwer

    pairs = [(normalize_de(r), normalize_de(h)) for r, h in zip(refs, hyps)]
    pairs = [(r, h) for r, h in pairs if r]  # an empty reference can't be scored
    r, h = [p[0] for p in pairs], [p[1] for p in pairs]
    w = jiwer.process_words(r, h)
    c = jiwer.process_characters(r, h)
    return {
        "n": len(pairs),
        "wer": w.wer,
        "cer": c.cer,
        "sub": w.substitutions,
        "del": w.deletions,
        "ins": w.insertions,
        "ref_words": sum(len(x.split()) for x in r),
    }


def env_info(extra: dict | None = None) -> dict:
    info = {
        "date_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": detect_platform(),
    }
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10).stdout.strip()
        info["gpu"] = out.splitlines()
    except Exception:
        info["gpu"] = None
    for mod in ("torch", "transformers", "faster_whisper", "ctranslate2", "nemo", "jiwer"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    if extra:
        info.update(extra)
    return info


def detect_platform() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or os.path.exists("/content"):
        return "colab"
    if os.environ.get("SPACE_ID"):
        return "hf-space"
    return "local"


def gpu_slug() -> str:
    try:
        import torch

        name = torch.cuda.get_device_name(0)
    except Exception:
        return "cpu"
    return re.sub(r"[^a-z0-9]+", "-", name.lower().replace("nvidia", "")).strip("-")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
