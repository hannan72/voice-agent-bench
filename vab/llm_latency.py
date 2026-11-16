"""LLM latency and tool-calling for a voice agent, against any OpenAI-compatible server.

Works with llama.cpp (``llama-server --jinja``), vLLM (``vllm serve``) and SGLang. Start the
server, then:

    python -m vab.llm_latency --base-url http://localhost:8080/v1 --label "llama.cpp Qwen3.5-4B Q4_K_M"

Three measurements, all single-stream, thinking disabled:

1. **Microbenchmark** on a short prompt: ``t1`` (full request with 1 output token, i.e. the fixed
   cost), time to first token, decode speed, and ``L200`` (200 tokens with EOS ignored),
   measured, not extrapolated.
2. **Voice-agent turn**: a German dental-practice receptionist prompt (~1.3k tokens, 6 tools).
   Time to first token *cold* (prefix cache defeated with a unique first line) vs *warm*
   (same prompt, new caller utterance), which is the real next-turn cost on a phone call.
3. **Tool-call accuracy and time-to-tool-call** on 12 German caller utterances with known
   correct calls. A call counts only if the tool name and every expected argument match.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import uuid
from pathlib import Path

import requests

from .common import env_info, write_json

TODAY = "Montag, 16. November 2026 (2026-11-16)"

SYSTEM = f"""Du bist Lena, die telefonische Assistenz der Zahnarztpraxis Dr. Berger in Wien.
Heute ist {TODAY}. Du sprichst mit Patientinnen und Patienten am Telefon.

Regeln:
- Antworte kurz, freundlich und in natürlichem gesprochenem Deutsch. Höchstens zwei Sätze.
- Keine Listen, keine Emojis, kein Markdown: deine Antwort wird vorgelesen.
- Nutze die Werkzeuge, sobald du alle nötigen Angaben hast. Rate keine fehlenden Angaben,
  sondern frage gezielt nach genau einer fehlenden Angabe.
- Datumsangaben übergibst du immer im Format JJJJ-MM-TT, Uhrzeiten als HH:MM.
- Relative Angaben wie "morgen", "übermorgen" oder "am Freitag" rechnest du vom heutigen Datum aus.
- Telefonnummern übergibst du nur als Ziffern.
- Bei medizinischen Notfällen außerhalb der Öffnungszeiten verweist du auf den zahnärztlichen
  Notdienst Wien unter 01 512 20 78.
- Persönliche Daten anderer Patienten gibst du nie heraus.
- Wenn jemand mit einem Menschen sprechen möchte, sich beschwert oder es um Rechnungen oder
  Versicherungen geht, leitest du an das Praxisteam weiter.
- Wenn das Anliegen erledigt ist und sich die Person verabschiedet, beendest du das Gespräch.

Praxisinformationen:
- Öffnungszeiten: Montag bis Donnerstag 08:00 bis 18:00, Freitag 08:00 bis 13:00,
  Samstag 09:00 bis 12:00 (nur Schmerzpatienten), Sonntag geschlossen.
- Behandlungen: Kontrolle (30 Minuten), Zahnreinigung (60 Minuten), Füllung (45 Minuten),
  Schmerzbehandlung (30 Minuten, am selben Tag), Beratung (20 Minuten).
- Adresse: Mariahilfer Straße 88, 1070 Wien, zweiter Stock, Lift vorhanden.
- Kassen: alle österreichischen Krankenkassen sowie Privatpatienten.
- Absagen bitte mindestens 24 Stunden vorher, sonst kann ein Ausfallhonorar verrechnet werden.
- Neue Patientinnen und Patienten bringen bitte die e-card und eine Liste ihrer Medikamente mit.
- Parken: Kurzparkzone, nächste Garage in der Stiftgasse.
- Barrierefreiheit: Eingang stufenlos, Behandlungsraum 2 für Rollstühle geeignet.

Gesprächsstil:
- Begrüße nicht erneut, wenn das Gespräch schon läuft.
- Wiederhole zur Bestätigung Datum und Uhrzeit, bevor du einen Termin buchst.
- Sprich Zahlen so aus, wie man sie am Telefon sagt.
"""

TOOLS = [
    {"type": "function", "function": {
        "name": "check_availability",
        "description": "Freie Termine für eine Behandlung an einem Datum suchen.",
        "parameters": {"type": "object", "properties": {
            "date": {"type": "string", "description": "JJJJ-MM-TT"},
            "time_of_day": {"type": "string", "enum": ["vormittag", "nachmittag", "abend", "egal"]},
            "treatment": {"type": "string", "enum": ["kontrolle", "zahnreinigung", "füllung", "schmerzbehandlung", "beratung"]},
        }, "required": ["date", "treatment"]}}},
    {"type": "function", "function": {
        "name": "book_appointment",
        "description": "Einen Termin verbindlich buchen.",
        "parameters": {"type": "object", "properties": {
            "patient_name": {"type": "string"},
            "date": {"type": "string", "description": "JJJJ-MM-TT"},
            "time": {"type": "string", "description": "HH:MM"},
            "treatment": {"type": "string", "enum": ["kontrolle", "zahnreinigung", "füllung", "schmerzbehandlung", "beratung"]},
            "phone": {"type": "string", "description": "nur Ziffern"},
        }, "required": ["patient_name", "date", "time", "treatment", "phone"]}}},
    {"type": "function", "function": {
        "name": "cancel_appointment",
        "description": "Einen bestehenden Termin absagen.",
        "parameters": {"type": "object", "properties": {
            "patient_name": {"type": "string"},
            "date": {"type": "string", "description": "JJJJ-MM-TT"},
        }, "required": ["patient_name", "date"]}}},
    {"type": "function", "function": {
        "name": "get_opening_hours",
        "description": "Öffnungszeiten für einen Wochentag nachschlagen.",
        "parameters": {"type": "object", "properties": {
            "day": {"type": "string", "enum": ["montag", "dienstag", "mittwoch", "donnerstag", "freitag", "samstag", "sonntag"]},
        }, "required": ["day"]}}},
    {"type": "function", "function": {
        "name": "transfer_to_human",
        "description": "Das Gespräch an das Praxisteam weiterleiten.",
        "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}},
    {"type": "function", "function": {
        "name": "end_call",
        "description": "Das Gespräch beenden, wenn alles erledigt ist.",
        "parameters": {"type": "object", "properties": {}}}},
]

# (caller utterance, expected tool or None for "should ask a question", expected args)
CASES = [
    ("Haben Sie morgen Vormittag noch einen Termin für eine Zahnreinigung frei?",
     "check_availability", {"date": "2026-11-17", "time_of_day": "vormittag", "treatment": "zahnreinigung"}),
    ("Ich möchte meinen Termin am 20. November absagen, mein Name ist Petra Schmidt.",
     "cancel_appointment", {"patient_name": "petra schmidt", "date": "2026-11-20"}),
    ("Wann haben Sie am Samstag geöffnet?", "get_opening_hours", {"day": "samstag"}),
    ("Bitte buchen Sie für Jonas Weber am Mittwoch, den 18. November, um halb drei eine Kontrolle. "
     "Meine Nummer ist null eins fünf eins, zwei drei vier, fünf sechs sieben acht.",
     "book_appointment", {"patient_name": "jonas weber", "date": "2026-11-18", "time": "14:30",
                          "treatment": "kontrolle", "phone": "01512345678"}),
    ("Ich habe seit gestern starke Zahnschmerzen, kann ich heute noch vorbeikommen?",
     "check_availability", {"date": "2026-11-16", "treatment": "schmerzbehandlung"}),
    ("Kann ich bitte mit einem Menschen sprechen?", "transfer_to_human", {}),
    ("Das war schon alles, vielen Dank, auf Wiederhören!", "end_call", {}),
    ("Gibt es übermorgen am Nachmittag einen Termin für eine Füllung?",
     "check_availability", {"date": "2026-11-18", "time_of_day": "nachmittag", "treatment": "füllung"}),
    ("Hier spricht Ali Yılmaz, ich muss meinen Termin am Freitag leider stornieren.",
     "cancel_appointment", {"patient_name": "yılmaz", "date": "2026-11-20"}),
    ("Haben Sie am Sonntag offen?", "get_opening_hours", {"day": "sonntag"}),
    ("Ich würde gerne einen Termin ausmachen.", None, {}),
    ("Auf meiner Rechnung stimmt etwas nicht, das möchte ich mit jemandem klären.", "transfer_to_human", {}),
]

SHORT_PROMPT = [{"role": "user", "content":
                 "Fasse in einem Satz zusammen, warum Sprachassistenten am Telefon schnell antworten müssen."}]


class Client:
    def __init__(self, base_url: str, model: str, thinking_off: bool = True, extra: dict | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.extra = {"chat_template_kwargs": {"enable_thinking": False}} if thinking_off else {}
        self.extra.update(extra or {})

    def body(self, messages, **kw):
        return {"model": self.model, "messages": messages, "temperature": 0, **self.extra, **kw}

    def stream(self, messages, max_tokens, ignore_eos=False, **kw):
        """Return (ttft_s, total_s, n_tokens, text)."""
        b = self.body(messages, max_tokens=max_tokens, stream=True,
                      stream_options={"include_usage": True}, **kw)
        if ignore_eos:
            b.update({"ignore_eos": True, "min_tokens": max_tokens})
        t0 = time.perf_counter()
        ttft, n_chunks, usage, text = None, 0, None, []
        with requests.post(self.url, json=b, stream=True, timeout=600) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith(b"data: ") or line == b"data: [DONE]":
                    continue
                d = json.loads(line[6:])
                if d.get("usage"):
                    usage = d["usage"]
                for ch in d.get("choices", []):
                    delta = ch.get("delta", {})
                    piece = delta.get("content") or delta.get("reasoning_content") or ""
                    if delta.get("tool_calls"):
                        piece = piece or "<tool>"
                    if piece:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        n_chunks += 1
                        text.append(piece if piece != "<tool>" else "")
        total = time.perf_counter() - t0
        n = (usage or {}).get("completion_tokens") or n_chunks
        return ttft, total, n, "".join(text)

    def complete(self, messages, max_tokens=256, **kw):
        t0 = time.perf_counter()
        r = requests.post(self.url, json=self.body(messages, max_tokens=max_tokens, **kw), timeout=600)
        r.raise_for_status()
        return time.perf_counter() - t0, r.json()


def p50(xs):
    return round(statistics.median(xs) * 1000, 1)


def microbench(c: Client, runs: int) -> dict:
    c.stream(SHORT_PROMPT, 8)  # warmup
    t1 = [c.complete(SHORT_PROMPT, max_tokens=1)[0] for _ in range(runs)]
    ttft, l200, decode = [], [], []
    for _ in range(runs):
        f, tot, n, _ = c.stream(SHORT_PROMPT, 200, ignore_eos=True)
        ttft.append(f)
        l200.append(tot)
        if n > 1 and f is not None:
            decode.append((n - 1) / (tot - f))
    return {"t1_ms": p50(t1), "ttft_ms": p50(ttft), "L200_ms": p50(l200),
            "decode_tok_s": round(statistics.median(decode), 1) if decode else None,
            "L200_tokens_last": n}


def agent_turns(c: Client, runs: int) -> dict:
    def msgs(user, nonce=None):
        sys = (f"Sitzung {nonce}\n" if nonce else "") + SYSTEM
        return [{"role": "system", "content": sys}, {"role": "user", "content": user}]

    utterances = [u for u, _, _ in CASES]
    cold = [c.stream(msgs(utterances[i % len(utterances)], uuid.uuid4().hex), 1, tools=TOOLS)[0]
            for i in range(runs)]
    c.stream(msgs(utterances[0]), 1, tools=TOOLS)  # prime the cache with this exact prefix
    warm = [c.stream(msgs(utterances[(i + 1) % len(utterances)]), 1, tools=TOOLS)[0] for i in range(runs)]
    _, resp = c.complete(msgs(utterances[0]), max_tokens=1, tools=TOOLS)
    return {"prompt_tokens": resp.get("usage", {}).get("prompt_tokens"),
            "ttft_cold_ms": p50(cold), "ttft_warm_ms": p50(warm)}


def _norm(v) -> str:
    return re.sub(r"\s+", " ", str(v)).strip().lower()


def score_call(resp: dict, tool, want: dict) -> tuple[bool, bool, dict]:
    """Return (correct, parsed_ok, call)."""
    msg = resp["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    if tool is None:
        return (not calls), True, {"content": msg.get("content")}
    if not calls:
        return False, True, {"content": msg.get("content")}
    fn = calls[0]["function"]
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except json.JSONDecodeError:
        return False, False, fn
    ok = fn["name"] == tool
    for k, v in want.items():
        got = _norm(args.get(k, ""))
        if k == "phone":
            got = re.sub(r"\D", "", got)
        if k == "patient_name":
            ok &= _norm(v) in got.replace("yilmaz", "yılmaz")
        else:
            ok &= got == _norm(v)
    return ok, True, {"name": fn["name"], "arguments": args}


def tool_accuracy(c: Client) -> dict:
    rows = []
    for utt, tool, want in CASES:
        dt, resp = c.complete([{"role": "system", "content": SYSTEM}, {"role": "user", "content": utt}],
                              max_tokens=256, tools=TOOLS)
        ok, parsed, call = score_call(resp, tool, want)
        rows.append({"utterance": utt, "expected": tool, "correct": ok, "parsed": parsed,
                     "latency_ms": round(dt * 1000, 1), "got": call})
    return {"correct": sum(r["correct"] for r in rows), "cases": len(rows),
            "invalid_json": sum(not r["parsed"] for r in rows),
            "time_to_tool_call_p50_ms": p50([r["latency_ms"] / 1000 for r in rows]), "rows": rows}


def run(args):
    c = Client(args.base_url, args.model, not args.thinking, json.loads(args.extra) if args.extra else None)
    res = {"label": args.label, "env": env_info({"base_url": args.base_url, "model": args.model,
                                                 "server_cmd": args.server_cmd})}
    res["micro"] = microbench(c, args.runs)
    print("micro", res["micro"])
    res["agent_turn"] = agent_turns(c, args.runs)
    print("agent", res["agent_turn"])
    res["tools"] = tool_accuracy(c)
    print("tools", {k: v for k, v in res["tools"].items() if k != "rows"})
    out = Path(args.out) / "llm_latency" / (re.sub(r"[^A-Za-z0-9.]+", "_", args.label) + ".json")
    write_json(out, res)
    print("wrote", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://localhost:8080/v1")
    p.add_argument("--model", default="default", help="model name the server expects")
    p.add_argument("--label", required=True, help='e.g. "llama.cpp Qwen3.5-4B Q4_K_M T4"')
    p.add_argument("--server-cmd", default="", help="the exact server command, recorded for reproducibility")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--thinking", action="store_true", help="leave thinking mode on")
    p.add_argument("--extra", default="", help="JSON merged into every request body")
    p.add_argument("--out", default="results")
    run(p.parse_args())


if __name__ == "__main__":
    main()
