"""Uniform wrappers: every model takes a list of 16 kHz float32 arrays and returns a list of strings.

Model specs are ``<backend>:<model id>[@<option>]``, for example::

    hf:openai/whisper-large-v3-turbo
    fw:large-v3-turbo@float16          (faster-whisper / CTranslate2)
    fw:large-v3-turbo@int8_float16
    nemo:nvidia/parakeet-tdt-0.6b-v3
    nemo:nvidia/canary-1b-v2
    voxtral:mistralai/Voxtral-Mini-3B-2507

All models decode greedily (beam 1), German, transcription task, no timestamps, no prompt.
"""
from __future__ import annotations

import numpy as np

from .data import SR

LANG = "de"


class ASRModel:
    name: str

    def transcribe(self, audios: list[np.ndarray]) -> list[str]:  # pragma: no cover
        raise NotImplementedError

    def close(self):
        import gc

        import torch

        for k in list(vars(self)):
            setattr(self, k, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class HFWhisper(ASRModel):
    def __init__(self, model_id: str, attn: str = "sdpa"):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.name = f"hf:{model_id}"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_id, dtype=self.dtype, attn_implementation=attn).to(self.device).eval()

    def transcribe(self, audios):
        import torch

        feats = self.processor(audios, sampling_rate=SR, return_tensors="pt").input_features
        feats = feats.to(self.device, self.dtype)
        with torch.inference_mode():
            ids = self.model.generate(input_features=feats, language=LANG, task="transcribe",
                                      num_beams=1, do_sample=False, max_new_tokens=440)
        return [t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True)]


class FasterWhisper(ASRModel):
    def __init__(self, model_id: str, compute_type: str = "float16"):
        import torch
        from faster_whisper import WhisperModel

        self.name = f"fw:{model_id}@{compute_type}"
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = WhisperModel(model_id, device=dev, compute_type=compute_type if dev == "cuda" else "int8")

    def transcribe(self, audios):
        out = []
        for a in audios:
            segs, _ = self.model.transcribe(a, language=LANG, task="transcribe", beam_size=1,
                                            temperature=0.0, condition_on_previous_text=False,
                                            vad_filter=False, without_timestamps=True)
            out.append(" ".join(s.text.strip() for s in segs).strip())
        return out


class NeMoASR(ASRModel):
    def __init__(self, model_id: str):
        import torch
        from nemo.collections.asr.models import ASRModel as _NeMo

        self.name = f"nemo:{model_id}"
        self.model = _NeMo.from_pretrained(model_id).eval()
        if torch.cuda.is_available():
            self.model = self.model.cuda().half() if "canary" not in model_id else self.model.cuda()
        self.is_canary = "canary" in model_id

    def transcribe(self, audios):
        import torch

        # The FastConformer encoders reject input shorter than ~1 s; pad with zeros.
        audios = [np.pad(a, (0, max(0, SR - len(a)))) for a in audios]
        kw = {"source_lang": LANG, "target_lang": LANG} if self.is_canary else {}
        with torch.inference_mode():
            hyps = self.model.transcribe(audios, batch_size=len(audios), verbose=False, **kw)
        if isinstance(hyps, tuple):  # older RNNT API returns (best, all)
            hyps = hyps[0]
        return [(h if isinstance(h, str) else h.text).strip() for h in hyps]


class Voxtral(ASRModel):
    def __init__(self, model_id: str):
        import torch
        from transformers import AutoProcessor, VoxtralForConditionalGeneration

        self.name = f"voxtral:{model_id}"
        self.model_id = model_id
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = VoxtralForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.float16, device_map="cuda").eval()

    def transcribe(self, audios):
        import torch

        inputs = self.processor.apply_transcription_request(
            language=LANG, audio=list(audios), model_id=self.model_id, sampling_rate=SR)
        inputs = inputs.to(self.model.device, dtype=torch.float16)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=440, do_sample=False)
        new = out[:, inputs.input_ids.shape[1]:]
        return [t.strip() for t in self.processor.batch_decode(new, skip_special_tokens=True)]


def load_model(spec: str) -> ASRModel:
    backend, _, rest = spec.partition(":")
    model_id, _, opt = rest.partition("@")
    if backend == "hf":
        return HFWhisper(model_id, **({"attn": opt} if opt else {}))
    if backend == "fw":
        return FasterWhisper(model_id, opt or "float16")
    if backend == "nemo":
        return NeMoASR(model_id)
    if backend == "voxtral":
        return Voxtral(model_id)
    raise ValueError(f"unknown backend in {spec!r}")


DEFAULT_MODELS = [
    "hf:openai/whisper-large-v3",
    "hf:openai/whisper-large-v3-turbo",
    "hf:primeline/whisper-large-v3-turbo-german",  # public German fine-tune of the turbo model
    "hf:openai/whisper-medium",
    "nemo:nvidia/parakeet-tdt-0.6b-v3",
    "nemo:nvidia/canary-1b-v2",
]
