"""Public evaluation data and audio conditions.

Every corpus here is public and downloaded from the Hugging Face Hub at run time:

- FLEURS German test split (google/fleurs, CC BY 4.0): read Wikipedia sentences.
- Common Voice 17 German test split (fixie-ai/common_voice_17_0 mirror, CC0): crowd-sourced,
  many speakers and microphones.
- ESC-50 (ashraq/esc50 mirror, CC BY-NC 3.0): 2,000 five-second environmental sound clips with
  no speech, used for the hallucination test and as additive noise.

Conditions simulate what a voice agent actually receives over a phone line:
``clean`` (16 kHz original), ``phone`` (G.711 mu-law at 8 kHz, 300-3400 Hz band) and
``phone_noise`` (phone plus an ESC-50 background at a fixed SNR).
"""
from __future__ import annotations

import io
import random
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

SR = 16_000

FLEURS_DE = "datasets/google/fleurs/parquet-data/de_de/test-00000-of-00001.parquet"
CV17_DE = "datasets/fixie-ai/common_voice_17_0/de/test-0000{i}-of-00008.parquet"
ESC50 = [
    "datasets/ashraq/esc50/data/train-00000-of-00002-2f1ab7b824ec751f.parquet",
    "datasets/ashraq/esc50/data/train-00001-of-00002-27425e5c1846b494.parquet",
]
# ESC-50 fold 5 is reserved as the additive-noise pool, folds 1-4 are the hallucination set,
# so no clip is used both as "background" and as "pure noise".
NOISE_FOLD = 5


@dataclass
class Utt:
    id: str
    audio: np.ndarray  # float32, mono, 16 kHz
    text: str = ""  # reference; empty for non-speech clips
    meta: dict = field(default_factory=dict)

    @property
    def seconds(self) -> float:
        return len(self.audio) / SR


def _read_parquet(path: str, columns: list[str]):
    """Download once into the HF cache (so repeated runs and resumed sessions don't re-fetch)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    _, owner, name, filename = path.split("/", 3)
    local = hf_hub_download(f"{owner}/{name}", filename, repo_type="dataset")
    return pq.read_table(local, columns=columns).to_pylist()


def _decode(b: bytes) -> np.ndarray:
    audio, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        audio = resample_poly(audio, SR // g, sr // g).astype(np.float32)
    return audio


def _subsample(rows: list, limit: int | None, seed: int) -> list:
    if limit is None or limit >= len(rows):
        return rows
    rng = random.Random(seed)
    return sorted(rng.sample(rows, limit), key=lambda r: str(r.get("_key")))


def load_fleurs_de(limit: int | None = None, seed: int = 0) -> list[Utt]:
    rows = _read_parquet(FLEURS_DE, ["id", "path", "audio", "raw_transcription", "gender"])
    for r in rows:
        r["_key"] = r["path"]
    rows = _subsample(rows, limit, seed)
    return [
        Utt(f"fleurs/{r['path']}", _decode(r["audio"]["bytes"]), r["raw_transcription"],
            {"corpus": "fleurs_de", "sentence_id": r["id"], "gender": r["gender"]})
        for r in rows
    ]


def load_cv17_de(limit: int | None = 1000, seed: int = 0, shards: int = 1) -> list[Utt]:
    rows = []
    for i in range(shards):
        rows += _read_parquet(CV17_DE.format(i=i), ["path", "audio", "sentence"])
    for r in rows:
        r["_key"] = r["path"]
    rows = _subsample(rows, limit, seed)
    return [
        Utt(f"cv17/{r['path']}", _decode(r["audio"]["bytes"]), r["sentence"], {"corpus": "cv17_de"})
        for r in rows
    ]


def load_esc50(folds: set[int]) -> list[Utt]:
    out = []
    for p in ESC50:
        for r in _read_parquet(p, ["filename", "fold", "category", "audio"]):
            if r["fold"] in folds:
                out.append(Utt(f"esc50/{r['filename']}", _decode(r["audio"]["bytes"]), "",
                               {"corpus": "esc50", "category": r["category"], "fold": r["fold"]}))
    return sorted(out, key=lambda u: u.id)


def synthetic_nonspeech(seconds: float = 5.0, seed: int = 0) -> list[Utt]:
    """Signals a phone line produces between words: silence, hiss, hum, comfort noise."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR

    def pink(scale):
        white = rng.standard_normal(n)
        spec = np.fft.rfft(white)
        spec /= np.sqrt(np.maximum(np.arange(len(spec)), 1))
        x = np.fft.irfft(spec, n)
        return (x / np.abs(x).max() * scale).astype(np.float32)

    sig = {
        "digital_silence": np.zeros(n, np.float32),
        "white_-60dBFS": (rng.standard_normal(n) * 10 ** (-60 / 20)).astype(np.float32),
        "white_-40dBFS": (rng.standard_normal(n) * 10 ** (-40 / 20)).astype(np.float32),
        "pink_-30dBFS": pink(10 ** (-30 / 20)),
        "hum_50Hz": (0.05 * np.sin(2 * np.pi * 50 * t)).astype(np.float32),
        "dial_tone_425Hz": (0.1 * np.sin(2 * np.pi * 425 * t)).astype(np.float32),
    }
    return [Utt(f"synthetic/{k}", v, "", {"corpus": "synthetic", "category": k}) for k, v in sig.items()]


# ---------------------------------------------------------------- telephone channel

def mulaw_roundtrip(x: np.ndarray, mu: int = 255) -> np.ndarray:
    """G.711-style mu-law companding with 8-bit quantisation, then expansion."""
    x = np.clip(x, -1.0, 1.0)
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    q = np.round((y + 1) / 2 * 255) / 255 * 2 - 1  # 256 levels
    return (np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu).astype(np.float32)


_PHONE_SOS = butter(4, [300, 3400], btype="bandpass", fs=8000, output="sos")


def phone_channel(x: np.ndarray) -> np.ndarray:
    """16 kHz -> 8 kHz narrowband G.711 mu-law -> back to 16 kHz (what a SIP trunk delivers)."""
    x8 = resample_poly(x, 1, 2)
    x8 = sosfilt(_PHONE_SOS, x8)
    peak = np.abs(x8).max()
    if peak > 0.99:
        x8 = x8 / peak * 0.99
    x8 = mulaw_roundtrip(x8)
    return resample_poly(x8, 2, 1).astype(np.float32)


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    if len(noise) < len(speech):
        noise = np.tile(noise, int(np.ceil(len(speech) / len(noise))))
    noise = noise[: len(speech)]
    ps = np.mean(speech ** 2) + 1e-12
    pn = np.mean(noise ** 2) + 1e-12
    out = speech + noise * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    peak = np.abs(out).max()
    return (out / peak * 0.99 if peak > 0.99 else out).astype(np.float32)


CONDITIONS = ("clean", "phone", "phone_noise")


def apply_condition(utts: list[Utt], condition: str, snr_db: float = 15.0, seed: int = 0) -> list[Utt]:
    if condition == "clean":
        return utts
    if condition == "phone":
        return [Utt(u.id, phone_channel(u.audio), u.text, {**u.meta, "condition": "phone"}) for u in utts]
    if condition == "phone_noise":
        pool = load_esc50({NOISE_FOLD})
        rng = random.Random(seed)
        out = []
        for u in utts:
            n = rng.choice(pool)
            mixed = mix_at_snr(u.audio, n.audio, snr_db)
            out.append(Utt(u.id, phone_channel(mixed), u.text,
                           {**u.meta, "condition": f"phone_noise_{snr_db:g}dB", "noise": n.meta["category"]}))
        return out
    raise ValueError(f"unknown condition {condition!r}; choose from {CONDITIONS}")


def load_corpus(name: str, limit: int | None, seed: int = 0) -> list[Utt]:
    if name == "fleurs_de":
        return load_fleurs_de(limit, seed)
    if name == "cv17_de":
        return load_cv17_de(limit, seed)
    raise ValueError(name)


def speech_clips(lengths=(1, 3, 5, 7, 10, 20), seed: int = 0) -> dict[int, np.ndarray]:
    """Fixed-length clips of continuous German speech, cut from concatenated FLEURS utterances.

    Leading/trailing silence of each utterance is trimmed before concatenation so every clip is
    speech from start to end.
    """
    import librosa

    utts = load_fleurs_de(limit=60, seed=seed)
    parts = [librosa.effects.trim(u.audio, top_db=30)[0] for u in utts]
    long = np.concatenate(parts)
    assert len(long) >= max(lengths) * SR, "not enough speech for the longest clip"
    return {s: long[: s * SR].copy() for s in lengths}
