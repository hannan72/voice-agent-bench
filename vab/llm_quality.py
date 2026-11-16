"""German ASR post-processing quality: restore punctuation and capitalisation, change no words.

Vendor benchmarks (MMLU-Pro, MMMLU) say little about the job a small LLM actually does after a
German ASR: turn ``der termin ist am dienstag um drei kann ich kommen`` into
``Der Termin ist am Dienstag um drei. Kann ich kommen?`` without rewriting what the caller said.
They are also published for the BF16 checkpoint, not for the Q4 or QAT file you serve. This scores
the served file directly:

    python -m vab.llm_quality --base-url http://localhost:8080/v1 --label "llama.cpp Gemma-4-12B Q4_K_M" --limit 200

Input: FLEURS German test transcriptions (CC BY 4.0), lower-cased with punctuation removed.
Reference: the original FLEURS ``raw_transcription``. Scores (corpus level):

    words_changed    WER between input words and output words: anything above 0 means the model
                     rewrote the caller (the dangerous failure for post-processing)
    case_acc         share of aligned words whose capitalisation matches the reference
    punct_f1         F1 of the punctuation mark after each aligned word (, . ? ! : ;), micro-averaged
    full_wer         WER with case and punctuation kept, the single headline number
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
from pathlib import Path

import requests

from .common import env_info, write_json

PUNCT = ",.?!:;"
QUOTES = "\"'»«“”„‚‘’"
PROMPT = ("Setze in diesem deutschen Transkript die Groß- und Kleinschreibung und die Satzzeichen. "
          "Ändere, ergänze oder entferne keine Wörter und schreibe Zahlen genau so, wie sie dastehen. "
          "Antworte nur mit dem korrigierten Text.\n\nTranskript: {text}")


def tokens(text: str) -> list[tuple[str, str, str]]:
    """Split into (word key, word as written, punctuation mark that follows it or '')."""
    out = []
    for raw in text.split():
        mark = ""
        m = re.search(f"([{re.escape(PUNCT)}]+)[\"'»«“”‘’)]*$", raw)
        if m:
            mark = m.group(1)[-1]
        word = raw.strip(PUNCT + QUOTES + "()[]–-")
        if not word:
            if out and mark:
                out[-1] = (out[-1][0], out[-1][1], mark)
            continue
        out.append((word.lower(), word, mark))
    return out


def plain(text: str) -> str:
    return " ".join(k for k, _, _ in tokens(text))


def align(ref: list, hyp: list):
    """Yield (ref_tok, hyp_tok) for words that match on the lower-cased key."""
    import jiwer

    r = [k for k, _, _ in ref]
    h = [k for k, _, _ in hyp]
    if not r or not h:
        return
    al = jiwer.process_words(" ".join(r), " ".join(h))
    for chunk in al.alignments[0]:
        if chunk.type == "equal":
            for i, j in zip(range(chunk.ref_start_idx, chunk.ref_end_idx), range(chunk.hyp_start_idx, chunk.hyp_end_idx)):
                yield ref[i], hyp[j]


def score(refs: list[str], hyps: list[str], inputs: list[str]) -> dict:
    import jiwer

    case_ok = case_n = tp = fp = fn = 0
    for ref, hyp in zip(refs, hyps):
        rt, ht = tokens(ref), tokens(hyp)
        for (_, rw, rm), (_, hw, hm) in align(rt, ht):
            case_n += 1
            case_ok += rw[:1].isupper() == hw[:1].isupper()
            if rm and hm:
                tp += rm == hm
                fp += rm != hm
                fn += rm != hm
            elif hm:
                fp += 1
            elif rm:
                fn += 1
    full = [" ".join(w + m for _, w, m in tokens(t)) or "_" for t in refs]
    fullh = [" ".join(w + m for _, w, m in tokens(t)) or "_" for t in hyps]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"words_changed": round(jiwer.wer(inputs, [plain(h) or "_" for h in hyps]), 4),
            "case_acc": round(case_ok / max(case_n, 1), 4),
            "punct_precision": round(p, 4), "punct_recall": round(r, 4),
            "punct_f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "full_wer": round(jiwer.wer(full, fullh), 4)}


def load_items(limit: int, seed: int = 0):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    f = hf_hub_download("google/fleurs", "parquet-data/de_de/test-00000-of-00001.parquet", repo_type="dataset")
    refs = [s.strip() for s in dict.fromkeys(pq.read_table(f, columns=["raw_transcription"]).column(0).to_pylist()) if s]
    random.Random(seed).shuffle(refs)
    return refs[:limit]


def clean_reply(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    text = re.sub(r"^(korrigierter text|transkript)\s*:\s*", "", text, flags=re.I)
    return text.strip().strip('"„“').strip()


def run(args):
    url = args.base_url.rstrip("/") + "/chat/completions"
    refs = load_items(args.limit, args.seed)
    inputs = [plain(r) for r in refs]
    extra = {} if args.thinking else {"chat_template_kwargs": {"enable_thinking": False}}
    hyps, lat, rows = [], [], []
    for ref, inp in zip(refs, inputs):
        body = {"model": args.model, "temperature": 0, "max_tokens": 2 * len(inp.split()) * 3 + 32,
                "messages": [{"role": "user", "content": PROMPT.format(text=inp)}], **extra}
        t0 = time.perf_counter()
        try:
            r = requests.post(url, json=body, timeout=300)
            r.raise_for_status()
            out = clean_reply(r.json()["choices"][0]["message"].get("content") or "")
        except Exception as e:
            out = ""
            print("error", str(e)[:200])
        lat.append(time.perf_counter() - t0)
        hyps.append(out)
        rows.append({"input": inp, "ref": ref, "hyp": out})
    res = {"label": args.label, "n": len(refs), **score(refs, hyps, inputs),
           "latency_p50_ms": round(statistics.median(lat) * 1000, 1),
           "env": env_info({"base_url": args.base_url, "server_cmd": args.server_cmd, "args": vars(args)}),
           "rows": rows}
    print({k: v for k, v in res.items() if k not in ("rows", "env")})
    out = Path(args.out) / "llm_quality" / (re.sub(r"[^A-Za-z0-9.]+", "_", args.label) + ".json")
    write_json(out, res)
    print("wrote", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://localhost:8080/v1")
    p.add_argument("--model", default="default")
    p.add_argument("--label", required=True)
    p.add_argument("--server-cmd", default="")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--out", default="results")
    run(p.parse_args())


if __name__ == "__main__":
    main()
