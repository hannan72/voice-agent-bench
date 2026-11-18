"""Uniform wrappers: every model takes a list of 16 kHz float32 arrays and returns a list of strings.

Model specs are ``<backend>:<model id>[@<option>]``, for example::

    hf:openai/whisper-large-v3-turbo
    fw:large-v3-turbo@float16          (faster-whisper / CTranslate2)
    fw:large-v3-turbo@int8_float16
    nemo:nvidia/parakeet-tdt-0.6b-v3
    nemo:nvidia/canary-1b-v2
    voxtral:mistralai/Voxtral-Mini-3B-2507
    pipe:FluidVoice-Labs/fluid-speech-pro   (any Transformers ASR pipeline model)
    qwen3asr:Qwen/Qwen3-ASR-1.7B           (Qwen3-ASR and fine-tunes such as Reson8/Rumble-2-Flash)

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
        self.is_canary = "canary" in model_id
        if not self.is_canary:
            # The CUDA-graph greedy TDT/RNNT decoder hit "illegal memory access" on Kaggle T4s with batched long
            # clips (and the crash takes the whole CUDA context down). Plain greedy decoding gives the same output.
            from omegaconf import open_dict

            dc = self.model.cfg.decoding
            with open_dict(dc):
                dc.greedy.use_cuda_graph_decoder = False
            self.model.change_decoding_strategy(dc, verbose=False)
        if torch.cuda.is_available():
            self.model = self.model.cuda().half() if not self.is_canary else self.model.cuda()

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


class HFPipeline(ASRModel):
    """Any model that ``transformers.pipeline("automatic-speech-recognition")`` can load, e.g. Parakeet TDT
    post-trains published in Transformers format. These pick the language themselves (no prompt)."""

    def __init__(self, model_id: str, processor_from: str = ""):
        import torch
        import transformers
        from transformers import AutoConfig, AutoFeatureExtractor, AutoTokenizer, GenerationConfig, pipeline

        self.name = f"pipe:{model_id}"
        cuda = torch.cuda.is_available()
        dtype = torch.float16 if cuda else torch.float32
        model, kw = model_id, {}
        if processor_from:
            # The repo ships weights and config only (it targets its own runtime). Take the preprocessing,
            # vocabulary and decoding settings from a repo of the same architecture.
            arch = AutoConfig.from_pretrained(model_id).architectures[0]  # e.g. ParakeetForTDT
            model = getattr(transformers, arch).from_pretrained(model_id, dtype=dtype)
            model.generation_config = GenerationConfig.from_pretrained(processor_from)
            kw = {"feature_extractor": AutoFeatureExtractor.from_pretrained(processor_from),
                  "tokenizer": AutoTokenizer.from_pretrained(processor_from)}
        self.pipe = pipeline("automatic-speech-recognition", model=model, device=0 if cuda else -1,
                             dtype=dtype, **kw)

    def transcribe(self, audios):
        audios = [np.pad(a, (0, max(0, SR - len(a)))) for a in audios]
        outs = self.pipe([{"raw": a, "sampling_rate": SR} for a in audios], batch_size=len(audios))
        return [o["text"].strip() for o in outs]


class Qwen3ASR(ASRModel):
    """Qwen3-ASR and models built on it (e.g. Reson8 Rumble-2-Flash), told the language explicitly."""

    def __init__(self, model_id: str):
        import torch
        from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

        self.name = f"qwen3asr:{model_id}"
        cuda = torch.cuda.is_available()
        # The weights are bf16. GPUs without native bf16 (T4) get fp32 rather than fp16, which can overflow in the
        # Qwen3 decoder; at 0.5B parameters fp32 still fits easily.
        try:
            native_bf16 = cuda and torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:  # older torch without the argument
            native_bf16 = cuda and torch.cuda.get_device_capability()[0] >= 8
        self.dtype = torch.bfloat16 if native_bf16 else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen3ASRForConditionalGeneration.from_pretrained(model_id, dtype=self.dtype).to(
            "cuda" if cuda else "cpu").eval()

    def _one(self, audio):
        import torch

        inputs = self.processor.apply_transcription_request(audio=audio, language="German", return_tensors="pt")
        inputs = inputs.to(self.model.device, dtype=self.dtype)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=440, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]
        text = None
        try:  # the model card's call: text only, without the language tag
            text = self.processor.decode(new, return_format="transcription_only")
        except (TypeError, ValueError):
            pass
        if not isinstance(text, list):  # older processor: plain decode
            text = self.processor.batch_decode(new, skip_special_tokens=True)
        return text[0]

    def transcribe(self, audios):
        return [self._one(a).strip() for a in audios]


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
    if backend == "pipe":  # pipe:<model>[@<repo to take the feature extractor from>]
        return HFPipeline(model_id, opt)
    if backend == "qwen3asr":
        return Qwen3ASR(model_id)
    raise ValueError(f"unknown backend in {spec!r}")


DEFAULT_MODELS = [
    "hf:openai/whisper-large-v3",
    "hf:openai/whisper-large-v3-turbo",
    "hf:primeline/whisper-large-v3-turbo-german",  # public German fine-tune of the turbo model
    "hf:openai/whisper-medium",
    "nemo:nvidia/parakeet-tdt-0.6b-v3",
    "nemo:nvidia/canary-1b-v2",
]
