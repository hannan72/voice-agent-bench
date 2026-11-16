"""Latency of a voice-agent turn as the context grows: 2K to 32K+ tokens, cold vs. warm.

A phone agent often carries a long context: a knowledge base, a call transcript, a customer file.
This measures what that costs per turn, against any OpenAI-compatible server:

    python -m vab.llm_context --base-url http://localhost:8080/v1 --label "llama.cpp Qwen3.8-27B Q4_K_XL" \
        --sizes 2048 4096 8192 16384 32768

The context is the receptionist system prompt from ``vab.llm_latency`` plus a German "call archive"
of public sentences (FLEURS German, CC BY 4.0, and Common Voice German, CC0) padded to each target
size, with five invented facts ("needles") at 10/30/50/70/90 % depth. Three cases per turn:

    case 1  simple     a question answered from one needle          budget  300 ms end to end
    case 2  tool-1     one tool call with one argument (a phone no.) budget  500 ms
    case 3  tool-10    one tool call with ten arguments (new patient) budget 3000 ms

and two cache states:

    cold   nothing cached (a unique first line defeats the prefix cache)
    warm   the same context is already cached and a *new* question arrives, i.e. the real cost
           of every turn after the first on a call

Every response is checked: the needle answer must be in the reply, and a tool call counts only if
the name, every argument and the JSON are right. Timings include any reasoning tokens.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
import uuid
from pathlib import Path

import requests

from .common import env_info, write_json
from .llm_latency import SYSTEM

NEEDLES = [  # (fact inserted into the archive, question, answer that must appear in the reply)
    ("Notiz der Praxis: Der Zugangscode für die Garage in der Stiftgasse lautet 4719.",
     "Wie lautet der Zugangscode für die Garage in der Stiftgasse?", "4719"),
    ("Notiz der Praxis: Frau Dr. Berger ist vom 7. bis 11. Dezember auf einer Fortbildung in Graz.",
     "In welcher Stadt ist Frau Dr. Berger im Dezember auf Fortbildung?", "graz"),
    ("Notiz der Praxis: Das WLAN im Wartezimmer heißt Laecheln-Gast, das Passwort ist Zahnfee2026.",
     "Wie lautet das WLAN-Passwort im Wartezimmer?", "zahnfee2026"),
    ("Notiz der Praxis: Der Praxishund heißt Bruno und schläft meistens unter dem Empfang.",
     "Wie heißt der Hund der Praxis?", "bruno"),
    ("Notiz der Praxis: Die Lachgas-Sprechstunde für Angstpatienten findet jeden Dienstag ab 16 Uhr statt.",
     "An welchem Wochentag ist die Lachgas-Sprechstunde?", "dienstag"),
]

CTX_TOOLS = [
    {"type": "function", "function": {
        "name": "find_appointments",
        "description": "Die gebuchten Termine einer Person über ihre Telefonnummer finden.",
        "parameters": {"type": "object", "properties": {
            "phone": {"type": "string", "description": "nur Ziffern"}}, "required": ["phone"]}}},
    {"type": "function", "function": {
        "name": "register_patient",
        "description": "Eine neue Patientin oder einen neuen Patienten anlegen.",
        "parameters": {"type": "object", "properties": {
            "first_name": {"type": "string"}, "last_name": {"type": "string"},
            "birth_date": {"type": "string", "description": "JJJJ-MM-TT"},
            "phone": {"type": "string", "description": "nur Ziffern"},
            "email": {"type": "string"}, "street": {"type": "string", "description": "Straße und Hausnummer"},
            "postal_code": {"type": "string"}, "city": {"type": "string"},
            "insurance": {"type": "string", "description": "Krankenkasse, Abkürzung genügt"},
            "treatment": {"type": "string", "enum": ["kontrolle", "zahnreinigung", "füllung", "schmerzbehandlung", "beratung"]},
        }, "required": ["first_name", "last_name", "birth_date", "phone", "email", "street",
                        "postal_code", "city", "insurance", "treatment"]}}},
    {"type": "function", "function": {
        "name": "transfer_to_human",
        "description": "Das Gespräch an das Praxisteam weiterleiten.",
        "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}},
]

TOOL1 = [  # (utterance, expected phone)
    ("Können Sie bitte nachsehen, wann mein nächster Termin ist? Meine Nummer ist null sechs sechs vier, "
     "eins zwei drei, vier fünf sechs sieben.", "06641234567"),
    ("Ich weiß nicht mehr, wann ich bei Ihnen eingetragen bin. Meine Telefonnummer: 0676 555 1234.", "06765551234"),
    ("Schauen Sie bitte unter der Nummer null eins, vier null eins, zwei drei, vier fünf nach, wann ich komme.",
     "014012345"),
]

TOOL10 = [  # (utterance, expected arguments)
    ("Ich bin neu bei Ihnen und möchte mich anmelden. Ich heiße Katharina Hofer, geboren am 3. März 1988, "
     "Telefon 0664 987 6543, E-Mail katharina.hofer@example.at, ich wohne in der Lindengasse 12, 1070 Wien, "
     "versichert bei der ÖGK, und ich brauche eine Zahnreinigung.",
     {"first_name": "katharina", "last_name": "hofer", "birth_date": "1988-03-03", "phone": "06649876543",
      "email": "katharina.hofer@example.at", "street": "lindengasse 12", "postal_code": "1070", "city": "wien",
      "insurance": "ögk", "treatment": "zahnreinigung"}),
    ("Grüß Gott, ich möchte als neuer Patient aufgenommen werden: Markus Leitner, geboren am 21. Juli 1975, "
     "Handynummer 0699 111 2233, Mail markus.leitner@example.com, Adresse Hauptstraße 5, 2340 Mödling, "
     "Versicherung BVAEB, ich hätte gern eine Kontrolle.",
     {"first_name": "markus", "last_name": "leitner", "birth_date": "1975-07-21", "phone": "06991112233",
      "email": "markus.leitner@example.com", "street": "hauptstraße 5", "postal_code": "2340", "city": "mödling",
      "insurance": "bvaeb", "treatment": "kontrolle"}),
    ("Hallo, Anmeldung bitte: Selin Demir, Geburtsdatum 9. Februar 2001, Telefon 0650 432 1098, E-Mail "
     "selin.demir@example.org, Gumpendorfer Straße 40, 1060 Wien, bei der SVS versichert, ich brauche eine Füllung.",
     {"first_name": "selin", "last_name": "demir", "birth_date": "2001-02-09", "phone": "06504321098",
      "email": "selin.demir@example.org", "street": "gumpendorfer straße 40", "postal_code": "1060", "city": "wien",
      "insurance": "svs", "treatment": "füllung"}),
]

BUDGET_MS = {"simple": 300, "tool1": 500, "tool10": 3000}


# ---------------------------------------------------------------------------------------------- context

def archive_sentences(seed: int = 0) -> list[str]:
    """Public German sentences: FLEURS test (raw transcriptions) + one Common Voice 17 test shard."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    fleurs = hf_hub_download("google/fleurs", "parquet-data/de_de/test-00000-of-00001.parquet", repo_type="dataset")
    cv = hf_hub_download("fixie-ai/common_voice_17_0", "de/test-00000-of-00008.parquet", repo_type="dataset")
    s = pq.read_table(fleurs, columns=["raw_transcription"]).column(0).to_pylist()
    s += pq.read_table(cv, columns=["sentence"]).column(0).to_pylist()
    s = [x.strip() for x in dict.fromkeys(s) if x and x.strip()]
    random.Random(seed).shuffle(s)
    return s


class ContextBuilder:
    def __init__(self, base_url: str, sentences: list[str]):
        self.tok_url = base_url.rstrip("/").removesuffix("/v1") + "/tokenize"
        self.sentences = sentences

    def n_tokens(self, text: str) -> int:
        try:
            r = requests.post(self.tok_url, json={"content": text}, timeout=60)
            r.raise_for_status()
            return len(r.json()["tokens"])
        except Exception:  # server without /tokenize: ~3.3 characters per token for German
            return int(len(text) / 3.3)

    def build(self, target_tokens: int) -> str:
        """Archive text of about ``target_tokens`` tokens with the five needles at fixed depths."""
        base = self.n_tokens(SYSTEM + json.dumps(CTX_TOOLS, ensure_ascii=False)) + 80  # + chat template
        lo, hi = 0, 4 * target_tokens  # binary search on the number of sentences (cycled if needed)
        best = None
        for _ in range(14):
            mid = (lo + hi) // 2
            doc = self._doc(mid)
            n = base + self.n_tokens(doc)
            if n <= target_tokens:
                best, lo = doc, mid + 1
            else:
                hi = mid - 1
            if hi < lo:
                break
        return best if best is not None else self._doc(0)

    def _doc(self, n: int) -> str:
        sents = [self.sentences[i % len(self.sentences)] for i in range(n)]
        for k, (fact, _, _) in enumerate(NEEDLES):
            sents.insert(int(len(sents) * (0.1 + 0.2 * k)), fact)
        lines = [f"[{i + 1:04d}] {t}" for i, t in enumerate(sents)]
        return "\n".join(lines)


def system_with(doc: str, nonce: str | None = None) -> str:
    head = f"Sitzung {nonce}\n" if nonce else ""
    return (head + SYSTEM + "\nGesprächsarchiv und Notizen der Praxis (nutze sie, wenn eine Frage dazu passt):\n"
            + doc + "\n")


# ---------------------------------------------------------------------------------------------- client

def stream_call(url, body, timeout=900):
    """Stream one chat completion. Returns ttft_s, total_s, content, reasoning, tool_calls, usage."""
    t0 = time.perf_counter()
    ttft, content, reasoning, calls, usage = None, [], [], {}, {}
    with requests.post(url, json={**body, "stream": True, "stream_options": {"include_usage": True}},
                       stream=True, timeout=timeout) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            for ch in d.get("choices", []):
                delta = ch.get("delta", {})
                got = False
                if delta.get("content"):
                    content.append(delta["content"]); got = True
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"]); got = True
                for tc in delta.get("tool_calls") or []:
                    slot = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                    fn = tc.get("function", {})
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
                    got = True
                if got and ttft is None:
                    ttft = time.perf_counter() - t0
    return ttft, time.perf_counter() - t0, "".join(content), "".join(reasoning), \
        [calls[k] for k in sorted(calls)], usage


def _n(v) -> str:
    return re.sub(r"\s+", " ", str(v)).strip().lower()


def check(case: str, item, content: str, calls: list) -> tuple[bool, str]:
    if case == "simple":
        want = item[2]
        txt = _n(content)
        ok = want in (re.sub(r"\D", "", txt) if want.isdigit() else txt)
        return ok, "" if ok else f"answer missing {want!r}"
    want_tool = "find_appointments" if case == "tool1" else "register_patient"
    want = {"phone": item[1]} if case == "tool1" else item[1]
    if not calls:
        return False, "no tool call"
    try:
        args = json.loads(calls[0]["arguments"] or "{}")
    except json.JSONDecodeError:
        return False, "invalid JSON"
    if calls[0]["name"] != want_tool:
        return False, f"wrong tool {calls[0]['name']}"
    bad = []
    for k, v in want.items():
        got = _n(args.get(k, ""))
        if k == "phone":
            got = re.sub(r"\D", "", got)
        elif k == "insurance":
            got = {"österreichische gesundheitskasse": "ögk"}.get(got, got)
            ok = v in got.replace("oegk", "ögk")
            bad += [] if ok else [k]
            continue
        elif k == "street":
            got = got.replace("str.", "straße").replace("strasse", "straße")
        if got != v:
            bad.append(k)
    return not bad, "" if not bad else "wrong " + ",".join(bad)


# ---------------------------------------------------------------------------------------------- runner

def run(args):
    url = args.base_url.rstrip("/") + "/chat/completions"
    extra = {}
    if args.thinking == "off":
        extra = {"chat_template_kwargs": {"enable_thinking": False}}
    elif args.thinking in ("minimal", "low", "medium", "high"):
        extra = {"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": args.thinking},
                 "reasoning_effort": args.thinking}
    extra.update(json.loads(args.extra) if args.extra else {})

    def body(system, user, max_tokens):
        return {"model": args.model, "temperature": 0, "max_tokens": max_tokens, "tools": CTX_TOOLS,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], **extra}

    cases = {"simple": [(q, q, a) for _, q, a in NEEDLES], "tool1": TOOL1, "tool10": TOOL10}
    max_tok = {"simple": 96, "tool1": 160, "tool10": 400}
    if args.thinking not in ("off",):
        max_tok = {k: v + 512 for k, v in max_tok.items()}

    out = Path(args.out) / "llm_context" / (re.sub(r"[^A-Za-z0-9.]+", "_", args.label) + ".json")
    res = json.loads(out.read_text()) if out.exists() else {"label": args.label, "rows": []}
    res["env"] = env_info({"base_url": args.base_url, "server_cmd": args.server_cmd, "thinking": args.thinking,
                           "args": vars(args)})
    done = {(r["size"], r["state"], r["case"]) for r in res["rows"]}

    builder = ContextBuilder(args.base_url, archive_sentences())
    stream_call(url, body(SYSTEM, "Hallo?", 4))  # warmup
    for size in args.sizes:
        doc = builder.build(size)
        for state in ("warm", "cold"):
            if state == "warm":  # prime the cache once with this exact context
                try:
                    stream_call(url, body(system_with(doc), "Guten Tag.", 1))
                except Exception as e:
                    print(size, "prime failed", e)
            for case, items in cases.items():
                if (size, state, case) in done:
                    continue
                n_runs = args.runs if state == "warm" else (args.cold_runs if size < 16384 else 1)
                rows = []
                for i in range(n_runs):
                    item = items[i % len(items)]
                    utt = item[0] if case != "simple" else item[1]
                    sysmsg = system_with(doc, uuid.uuid4().hex if state == "cold" else None)
                    try:
                        ttft, tot, content, reasoning, calls, usage = stream_call(url, body(sysmsg, utt, max_tok[case]))
                        ok, why = check(case, item, content, calls)
                        rows.append({"ttft_ms": round((ttft or tot) * 1000, 1), "e2e_ms": round(tot * 1000, 1),
                                     "ok": ok, "why": why, "prompt_tokens": usage.get("prompt_tokens"),
                                     "completion_tokens": usage.get("completion_tokens"),
                                     "reasoning_chars": len(reasoning), "reply": (content or json.dumps(calls))[:300]})
                    except Exception as e:
                        rows.append({"error": str(e)[:300], "ok": False})
                good = [r for r in rows if "e2e_ms" in r]
                row = {"size": size, "state": state, "case": case, "n": len(rows),
                       "prompt_tokens": statistics.median([r["prompt_tokens"] for r in good if r.get("prompt_tokens")] or [0]),
                       "ttft_p50_ms": round(statistics.median([r["ttft_ms"] for r in good]), 1) if good else None,
                       "e2e_p50_ms": round(statistics.median([r["e2e_ms"] for r in good]), 1) if good else None,
                       "valid": sum(r["ok"] for r in rows), "budget_ms": BUDGET_MS[case], "runs": rows}
                row["meets_budget"] = bool(row["e2e_p50_ms"] is not None and row["e2e_p50_ms"] <= BUDGET_MS[case])
                res["rows"].append(row)
                print(f"{size:>6} {state:4} {case:6} tokens={row['prompt_tokens']} ttft={row['ttft_p50_ms']} "
                      f"e2e={row['e2e_p50_ms']} valid={row['valid']}/{row['n']}")
                write_json(out, res)
    print("wrote", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://localhost:8080/v1")
    p.add_argument("--model", default="default")
    p.add_argument("--label", required=True)
    p.add_argument("--server-cmd", default="")
    p.add_argument("--sizes", nargs="+", type=int, default=[2048, 4096, 8192, 16384, 32768])
    p.add_argument("--runs", type=int, default=3, help="warm runs per (size, case)")
    p.add_argument("--cold-runs", type=int, default=2, help="cold runs per (size, case); 1 from 16K up")
    p.add_argument("--thinking", default="off", choices=["off", "on", "minimal", "low", "medium", "high"])
    p.add_argument("--extra", default="", help="JSON merged into every request body")
    p.add_argument("--out", default="results")
    run(p.parse_args())


if __name__ == "__main__":
    main()
