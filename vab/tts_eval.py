"""Can a tiny TTS model read a phone number? Intelligibility of structured data, English and German.

A phone agent spends its day reading out order numbers, dates, times, prices and phone numbers. This scores
TTS models on exactly that, with the public Gradium "TTS Hard Cases" set (CC BY 4.0: 500 short sentences per
language in 20 categories such as phone numbers, times, currency, codes):

    python -m vab.tts_eval --models woof:juno kitten:auto kokoro:af_heart --langs EN DE --limit 500

Protocol (the dataset's suggested ASR proxy):
1. synthesise each sentence with the model's own text normaliser (what a user of the model gets);
2. transcribe it with one fixed judge, Whisper large-v3, told the language;
3. normalise both sides the same way, so the score measures what was said rather than how the judge chose to
   write it: number words to digits (``text2num``), symbols and unit symbols to words, abbreviations expanded,
   dates to one form ("2027-06-30" = "June 30, 2027"), "10.30" = "10:30", "1,250" = "1250", digit groups joined
   ("020 7946 0018" -> "02079460018"), leading zeros dropped. Where the text has several correct readings
   (02/10/2026; "St." = Street or Saint) the one closest to what the judge heard is scored;
4. report WER and **numbers exact**: the share of sentences whose sequence of numbers survives the round trip.

Saved runs keep the text and what the judge heard, so a better normaliser can re-score them without audio:
``python -m vab.tts_eval --rescore results/tts_eval/<gpu>``.

Categories where an ASR proxy is unreliable (math symbols, file names/URLs, alphanumeric codes, short replies)
are reported but left out of the headline. The judge makes mistakes too: the same judge scores every model,
so compare models with each other, and read a number near 0 % as "as good as the judge can tell".
Speed: real-time factor on the device the model uses (most of these run on CPU).
"""
from __future__ import annotations

import argparse
import csv
import itertools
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
#
# Both sides go through the same normaliser, so the score measures what was *said*, not how the judge chose to
# write it: "10.30" vs "10:30", "June 30, 2027" vs "2027-06-30", "km" vs "kilometers", "Tire" vs "Tyre".
# Where a written form has more than one correct reading (02/10/2026; "St." = Street or Saint; German "Fr." = Frau
# or Freitag) every reading is generated and the one closest to what the judge heard is scored.

SYMBOLS = {
    "en": [("°c", " degrees celsius "), ("°f", " degrees fahrenheit "), ("°", " degrees "), ("%", " percent "),
           ("€", " euros "), ("$", " dollars "), ("£", " pounds "), ("¢", " cents "), ("±", " plus minus "),
           ("&", " and "), ("#", " number "), ("+", " plus "), ("@", " at ")],
    "de": [("°c", " grad celsius "), ("°", " grad "), ("%", " prozent "), ("€", " euro "), ("$", " dollar "),
           ("£", " pfund "), ("±", " plus minus "), ("&", " und "), ("#", " nummer "), ("+", " plus "),
           ("@", " at ")],
}
# unit symbols after a number; the judge writes "km" or "kilometers" for the same sound
UNIT_AFTER_NUMBER = {
    "en": {"kmh": "kilometers per hour", "mph": "miles per hour", "m²": "square meters", "m2": "square meters",
           "kwh": "kilowatt hours", "mah": "milliamp hours", "kg": "kilograms", "km": "kilometers",
           "cm": "centimeters", "mm": "millimeters", "ml": "milliliters", "mg": "milligrams", "gb": "gigabytes",
           "mb": "megabytes", "kb": "kilobytes", "tb": "terabytes", "ha": "hectares", "hp": "horsepower",
           "tsp": "teaspoons", "tbsp": "tablespoons", "min": "minutes", "m": "meters", "l": "liters", "g": "grams"},
    "de": {"kmh": "kilometer pro stunde", "m²": "quadratmeter", "m2": "quadratmeter", "kwh": "kilowattstunden",
           "mah": "milliamperestunden", "kg": "kilogramm", "km": "kilometer", "cm": "zentimeter",
           "mm": "millimeter", "ml": "milliliter", "mg": "milligramm", "gb": "gigabyte", "mb": "megabyte",
           "kb": "kilobyte", "tb": "terabyte", "ha": "hektar", "tl": "teelöffel", "el": "esslöffel",
           "min": "minuten", "m": "meter", "l": "liter", "g": "gramm"},
}
UNITS = {"en": {"kg": "kilograms", "km": "kilometers", "cm": "centimeters", "mm": "millimeters", "ml": "milliliters",
                "gb": "gigabytes", "mb": "megabytes", "kmh": "kilometers per hour", "mph": "miles per hour"},
         "de": {"kg": "kilogramm", "km": "kilometer", "cm": "zentimeter", "mm": "millimeter", "ml": "milliliter",
                "gb": "gigabyte", "mb": "megabyte", "kmh": "kilometer pro stunde"}}
FILLER = {"en": {"o'clock", "oclock"}, "de": set()}
SPELLING = {"en": {"tyre": "tire", "tyres": "tires", "favourite": "favorite", "litre": "liter", "litres": "liters",
                   "metre": "meter", "metres": "meters", "kilometre": "kilometer", "kilometres": "kilometers",
                   "centimetre": "centimeter", "centimetres": "centimeters", "millimetre": "millimeter",
                   "millimetres": "millimeters", "cheque": "check", "cheques": "checks", "colour": "color",
                   "centre": "center", "programme": "program", "grey": "gray", "cancelled": "canceled",
                   "travelling": "traveling", "catalogue": "catalog", "licence": "license", "okay": "ok"},
            "de": {}}
# written abbreviation (with its period) -> spoken form(s); several = each is a correct reading
ABBR = {"en": [(r"\bdr\.", ["doctor"]), (r"\bmrs\.", ["missus"]), (r"\bmr\.", ["mister"]), (r"\bms\.", ["miz", "miss"]),
               (r"\bprof\.", ["professor"]), (r"\bcapt\.", ["captain"]), (r"\bsgt\.", ["sergeant"]),
               (r"\best\.", ["estimated"]), (r"\bapprox\.", ["approximately"]), (r"\bmt\.", ["mount"]),
               (r"\bln\.", ["lane"]), (r"\bi\.\s?e\.", ["that is"]), (r"\be\.\s?g\.", ["for example"]),
               (r"\betc\.", ["et cetera"]), (r"\bfig\.", ["figure"]), (r"\bdept\.", ["department"]),
               (r"\bmax\.", ["maximum"]), (r"\bmin\.", ["minutes", "minimum"]), (r"\bfl\.", ["floor"]),
               (r"\bst\.", ["street", "saint"]), (r"\brd\.", ["road"]), (r"\bref\.", ["reference"]),
               (r"\bno\.", ["number"]), (r"\bblvd\.", ["boulevard"]), (r"\bvol\.", ["volume"]),
               (r"\bave\.", ["avenue"]), (r"\bmon\.", ["monday"]), (r"\btue\.", ["tuesday"]),
               (r"\bwed\.", ["wednesday"]), (r"\bthu\.", ["thursday"]), (r"\bfri\.", ["friday"])],
        "de": [(r"\bref\.-nr\.", ["referenznummer"]), (r"\bdr\.", ["doktor"]), (r"\bprof\.", ["professor"]),
               (r"\bnr\.", ["nummer"]), (r"\bbd\.", ["band"]), (r"str\.", ["straße"]), (r"pl\.", ["platz"]),
               (r"abt\.", ["abteilung"]), (r"\babb\.", ["abbildung"]), (r"\bs\.(?=\s*\d)", ["seite"]),
               (r"\busw\.", ["und so weiter"]), (r"\bmt\.", ["mount"]), (r"\bst\.", ["sankt", "straße"]),
               (r"\bmax\.", ["maximale", "maximal", "maximum", "maximalen"]), (r"\bca\.", ["circa", "zirka"]),
               (r"\bfr\.", ["frau", "freitag"]), (r"\bhr\.", ["herr"]), (r"\bkpt\.", ["kapitän"]),
               (r"\bmo\.", ["montag"]), (r"\bdi\.", ["dienstag"]), (r"\bmi\.", ["mittwoch"]),
               (r"\bmin\.", ["minuten"]), (r"\bvorauss\.", ["voraussichtliche", "voraussichtlich"]),
               (r"\bd\.\s?h\.", ["das heißt"]), (r"\bz\.\s?b\.", ["zum beispiel"]), (r"\bbzw\.", ["beziehungsweise"]),
               (r"\bog\b", ["obergeschoss"])]}
MONTHS = {"en": ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
                 "november", "december"],
          "de": ["januar", "februar", "märz", "april", "mai", "juni", "juli", "august", "september", "oktober",
                 "november", "dezember"]}
DAYS = {"en": "monday|tuesday|wednesday|thursday|friday|saturday|sunday",
        "de": "montag|dienstag|mittwoch|donnerstag|freitag|samstag|sonntag"}
TO = {"en": "to", "de": "bis"}
FRACTION_WORDS = {
    "en": [(r"\b(?:a|one|1)[ -](?:quarter|fourth)\b", " 1/4 "), (r"\b(?:three|3)[ -](?:quarters?|fourths?)\b", " 3/4 "),
           (r"\b(?:a|one|1)[ -]third\b", " 1/3 "), (r"\b(?:two|2)[ -]thirds?\b", " 2/3 "),
           (r"\b(?:a|one|1)[ -]half\b", " 1/2 ")],
    "de": [(r"\b(?:ein|eine|einem|einen|1)\s?viertel\b", " 1/4 "), (r"\b(?:drei|3)\s?viertel\b", " 3/4 "),
           (r"\b(?:ein|eine|einem|einen|1)\s?drittel\b", " 1/3 "), (r"\b(?:zwei|2)\s?drittel\b", " 2/3 "),
           (r"\b(?:eineinhalb|anderthalb)\b", " 1 1/2 ")]}
FRACTION_VALUE = {(1, 2): .5, (1, 4): .25, (3, 4): .75, (1, 3): .33, (2, 3): .67, (1, 8): .125}


def _date(lang, d, m, y=None):
    """Canonical date; '§' keeps the parts apart when digit groups are joined later."""
    d, m = int(d), int(m)
    if not (1 <= d <= 31 and 1 <= m <= 12):
        return None
    month = MONTHS[lang][m - 1]
    parts = [month, str(d)] if lang == "en" else [str(d), month]
    return "§" + "§".join(parts + ([y] if y else [])) + "§"


def _written_dates(m, lang):
    """2027-06-30, 30.06.2027, 14/03, 02/10/2026 -> every correct reading."""
    g = m.groupdict()
    if g.get("iso_y"):
        parts, nat = [g["iso_y"], g["iso_m"], g["iso_d"]], [_date(lang, g["iso_d"], g["iso_m"], g["iso_y"])]
    elif g.get("dot_a"):
        parts = [v for v in (g["dot_a"], g["dot_b"], g["dot_y"]) if v]
        nat = [_date(lang, g["dot_a"], g["dot_b"], g["dot_y"])]
    else:
        a, b, y = g["sl_a"], g["sl_b"], g["sl_y"]
        if not y and not a.startswith("0") and not b.startswith("0") and (int(a), int(b)) in FRACTION_VALUE:
            return [m.group(0)]                                       # 1/4, 3/4: a fraction, not a date
        parts = [v for v in (a, b, y) if v]
        nat = [_date(lang, a, b, y), _date(lang, b, a, y)]            # D/M and M/D
        if not y and len(b) == 2 and 1 <= int(a) <= 12:                # card expiry 08/27 = August 2027
            nat.append("§" + "§".join([MONTHS[lang][int(a) - 1], "20" + b] if lang == "en"
                                      else [MONTHS[lang][int(a) - 1], "20" + b]) + "§")
    # reading the digits out ("seven, oh four, nineteen ninety") also gets every number across: accept it too
    return list(dict.fromkeys([x for x in nat if x] + ["§" + "§".join(parts) + "§", "".join(parts)]))


DATE_RE = {
    "en": r"\b(?P<iso_y>\d{4})-(?P<iso_m>\d{1,2})-(?P<iso_d>\d{1,2})\b"
          r"|(?<![\d.])(?P<dot_a>\d{1,2})\.(?P<dot_b>\d{1,2})\.(?P<dot_y>\d{4})(?!\d)"
          r"|(?<![\d/])(?P<sl_a>\d{1,2})/(?P<sl_b>\d{1,2})(?:/(?P<sl_y>\d{4}|\d{2}))?(?![\d/])",
    "de": r"\b(?P<iso_y>\d{4})-(?P<iso_m>\d{1,2})-(?P<iso_d>\d{1,2})\b"
          r"|(?<![\d.])(?P<dot_a>\d{1,2})\.(?P<dot_b>\d{1,2})\.(?P<dot_y>\d{4})?(?![\d])",
}


def _expand(t, rules, cap=16):
    """Apply (pattern, fn(match) -> [replacements]) rules; several replacements branch into several texts."""
    outs = [t]
    for pat, fn in rules:
        nxt = []
        for s in outs:
            ms = list(re.finditer(pat, s))
            if not ms:
                nxt.append(s)
                continue
            pieces, last = [], 0
            for mm in ms:
                pieces.append((s[last:mm.start()], fn(mm)))
                last = mm.end()
            for combo in itertools.product(*[opts for _, opts in pieces]):
                nxt.append("".join(pre + c for (pre, _), c in zip(pieces, combo)) + s[last:])
                if len(nxt) >= cap:
                    break
        outs = list(dict.fromkeys(nxt))[:cap]
    return outs


def _pre(text, lang):
    t = " " + text.lower() + " "
    for a, b in (("’", "'"), ("−", "-"), ("–", "-"), ("—", " - "), ("⁄", "/"), (" ", " "), (" ", " "),
                 ("½", " 1/2"), ("¼", " 1/4"), ("¾", " 3/4"), ("⅓", " 1/3"), ("⅔", " 2/3"), ("km/h", "kmh"),
                 ("us$", "$")):
        t = t.replace(a, b)
    t = re.sub(r"\bchf\s?(\d[\d.,]*)", r"\1 swiss francs", t)
    t = re.sub(r"\((\d+)\)", r" \1 ", t)                                # +1 (415) 555 -> +1 415 555
    under, dot = ("underscore", "dot") if lang == "en" else ("unterstrich", "punkt")
    t = re.sub(r"(?<=\w)_(?=\w)", f" {under} ", t)                      # report_final.pdf, read out
    t = re.sub(r"(?<=[a-z0-9])\.(?=[a-z]{2,4}\b)", f" {dot} ", t)
    if lang == "en":
        t = re.sub(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)-(?=[a-z])", r"\1 ", t)
        t = re.sub(r"\b([ap])\.\s?m\.(?!\w)", r"\1m", t)                # p.m. -> pm
        t = re.sub(r"(\d)\s?([ap]m)\b", r"\1 \2", t)                   # 8am -> 8 am
    return t


def _canon(t: str, lang: str) -> list[str]:
    from text_to_num import alpha2digit

    if lang == "de":                                                   # 10.00 Uhr (judge) = 10:00 Uhr (text)
        t = re.sub(r"\b(\d{1,2})\.(\d{2})(?=(?:\s*-\s*\d{1,2}[.:]\d{2})?\s*uhr)", r"\1:\2", t)
        t = re.sub(r"\b(\d{1,2}):00(\s*uhr)?\b", r"\1 uhr", t)        # 10:00 (Uhr) -> 10 uhr, as it is said
        t = re.sub(r"\b(\d{1,2}):(\d{2})(\s*uhr)?\b", r"\1 uhr \2", t)  # 14:30 (Uhr) -> 14 uhr 30
    t = re.sub(r"(\d)[.:,]00(?![\d]|[.:]\d)", r"\1", t)                 # 10:00 -> 10, $42.00 -> $42
    t = re.sub(r"(?<![\w\d])-(?=[€$£]?\d)", " minus ", t)              # -3.5 -> minus 3.5
    suffix = {"bn": "billion", "b": "billion", "billion": "billion", "m": "million", "million": "million",
              "k": "thousand", "thousand": "thousand"}
    t = re.sub(r"([€$£])\s?(\d[\d.,]*)\s?(bn|b|billion|m|million|k|thousand)?(?![a-z])",
               lambda m: f" {m.group(2)} {suffix.get(m.group(3) or '', '')} {m.group(1)} ", t)  # €3.5bn -> 3.5 billion €
    t = re.sub(r"\b(\d+) +(?:thousand|tausend)\b", r"\g<1>000", t)    # 85k = 85 thousand = 85,000
    t = re.sub(r"\b(\d{1,2}) +hundred\b", lambda m: str(int(m.group(1)) * 100), t)  # 20 hundred = 2000
    t = re.sub(r"\b(millions?|billions?|millionen|milliarden?)\b", r"qq\1qq", t)  # keep "6 million" a word
    sep, dec = (",", ".") if lang == "en" else (".", ",")
    t = re.sub(rf"(?<=\d)\{sep}(?=\d{{3}}(?!\d))", "", t)              # thousands: 1,250 / 1.250
    t = re.sub(rf"(?<=\d){re.escape(dec)}(?=\d)", ".", t)              # decimal mark -> "."
    for pat, rep in FRACTION_WORDS[lang]:
        t = re.sub(pat, rep, t)
    for sym, word in SYMBOLS[lang]:
        t = t.replace(sym, word)
    units = UNIT_AFTER_NUMBER[lang]
    t = re.sub(r"(\d)\s?(" + "|".join(map(re.escape, units)) + r")(?![a-z0-9äöüß])", lambda m: f"{m.group(1)} {units[m.group(2)]}", t)
    t = alpha2digit(t, lang, threshold=0)                              # also single digits and ordinals: second -> 2nd
    t = re.sub(r"qq(\w+?)qq", r"\1", t)
    t = re.sub(r"(?<=[a-zäöüß])-(?=[a-zäöüß])", "", t)                 # check-in = checkin
    for pat, rep in FRACTION_WORDS[lang]:
        t = re.sub(pat, rep, t)
    t = re.sub(r"\b(\d+) (?:thousand|tausend)\b", r"\g<1>000", t)
    for _ in range(2):
        t = re.sub(r"(\d) (?:point|komma) (\d)", r"\1.\2", t)          # three point five -> 3.5
    # "1,234 euros and 56 cents" -> "1234.56 euros"
    t = re.sub(r"(\d) (euros?|dollars?|pounds?) (?:and |und )?(\d{1,2}) (?:cents?|pence)\b", r"\1.\3 \2", t)
    t = re.sub(r"\b(\d+) ?(?:and |und )?(\d)/(\d)\b",                    # 1 1/2 -> 1.5
               lambda m: f"{int(m.group(1)) + FRACTION_VALUE[(int(m.group(2)), int(m.group(3)))]:g}"
               if (int(m.group(2)), int(m.group(3))) in FRACTION_VALUE else m.group(0), t)
    t = re.sub(r"(?<![\d.])(\d)/(\d)(?![\d/])",
               lambda m: f"{FRACTION_VALUE.get((int(m.group(1)), int(m.group(2))), m.group(0))}", t)

    def chains(m):  # 3-5 is a range; 555-0132, 65-882-1904, 2026/0917/44 are one number read in groups
        parts = re.split(r"\s?[-/]\s?", m.group(0))
        if "/" not in m.group(0) and len(parts) == 2 and not any(len(p) > 1 and p.startswith("0") for p in parts):
            return f" {parts[0]} {TO[lang]} {parts[1]} "
        return "".join(parts)
    t = re.sub(r"\d+(?:\.\d+)*(?:\s?[-/]\s?\d+(?:\.\d+)*)+", chains, t)
    t = re.sub(rf"\b({DAYS[lang]})\s?-\s?({DAYS[lang]})\b", rf"\1 {TO[lang]} \2", t)
    months = "|".join(MONTHS[lang])
    if lang == "en":                                                   # 14th of march / march 14 -> §march§14§
        t = re.sub(rf"\b(?:the )?(\d{{1,2}})(?:st|nd|rd|th)? (?:of )?({months})\b", r"§\2§\1§", t)
        t = re.sub(rf"(?<!§)\b({months}) (?:the )?(\d{{1,2}})(?:st|nd|rd|th)?\b(?!§)", r"§\1§\2§", t)
    else:
        t = re.sub(rf"\b(\d{{1,2}})\.? ({months})\b", r"§\1§\2§", t)
    t = re.sub(r"§[ ,]+(\d{4})\b", r"§\1§", t)                          # ... , 2027 -> year
    t = re.sub(r"(\d+)(?:st|nd|rd|th)\b", r"§\1§", t)                  # 3rd -> 3, never glued to a neighbour
    if lang == "de":
        t = re.sub(r"(\d+)\.(?=\s+[a-zäöüß])", r"§\1§", t)            # 2. Platz -> 2 platz
    t = re.sub(r"\b\d{1,2}(?:[.:][0-5]\d)+(?!\d|\.\d)", lambda m: re.sub(r"[.:]", "", m.group(0)), t)  # 10.30 = 10:30
    for _ in range(3):
        t = re.sub(r"(?<=\d)(?: +|[':])(?=\d)", "", t)                 # digit groups: 020 7946 0018 -> 02079460018
    t = t.replace("§", " ")
    out = []
    for w in re.findall(r"[a-zäöüßàâçéèêëîïôûùœ']+|\d+(?:\.\d+)*", t):
        if w[0].isdigit():
            i, _, f = w.partition(".")
            out.append((i.lstrip("0") or "0") + (f".{f}" if f else ""))
        elif w in FILLER[lang]:
            continue
        else:
            w = SPELLING[lang].get(w, w)
            out.extend(UNITS[lang].get(w, w).split())
    return out


def normalise_variants(text: str, lang: str, heard: bool = False) -> list[list[str]]:
    """Every correct reading of `text`, normalised to tokens (number words -> digits, symbols -> words)."""
    rules = [(DATE_RE[lang], lambda m: _written_dates(m, lang))]
    rules += [(pat, lambda m, opts=opts: [f" {o} " for o in opts]) for pat, opts in ABBR[lang]]
    if lang == "en":  # 14:00 is "fourteen" or "fourteen hundred"
        rules.append((r"(?<![\d:])(\d{1,2}):00\b(?!:)", lambda m: [m.group(0), m.group(1) + "00"]))
    # durations: 2:03:45 and 48:12 (not a clock time) may be read "2 hours, 3 minutes and 45 seconds"
    dur = {"en": ("hours", "minutes", "seconds", "and"), "de": ("stunden", "minuten", "sekunden", "und")}[lang]
    rules.append((r"(?<![\d:.])(\d{1,2}):(\d{2}):(\d{2})(?![\d:])",
                  lambda m: [m.group(0)] + [f" {m.group(1)} {dur[0]} {m.group(2)} {dur[1]} {a}{m.group(3)} {dur[2]} "
                                            for a in ("", dur[3] + " ")]))
    rules.append((r"(?<![\d:.])(2[4-9]|[3-9]\d):(\d{2})(?![\d:])",
                  lambda m: [m.group(0)] + [f" {m.group(1)} {dur[1]} {a}{m.group(2)} {dur[2]} " for a in ("", dur[3] + " ")]))
    if heard:  # the judge writes "1-42" for "one forty-two", "one to forty-two" and "one, forty-two"
        rules.append((r"(?<![\d.-])(\d+)-(\d+)(?![\d-]|\.\d)",
                      lambda m: [f" {m.group(1)} {TO[lang]} {m.group(2)} ", m.group(1) + m.group(2),
                                 f"§{m.group(1)}§{m.group(2)}§"]))
        rules.append((r"(?<![\d.-])\d+(?:-\d+){2,}(?![\d-])",
                      lambda m: [m.group(0), "§" + m.group(0).replace("-", "§") + "§"]))
        # digit groups written with commas or dots ("44,7700,900,456"): the digits still arrive
        rules.append((r"(?<![\d.,])\d+(?:([.,])\d+)(?:\1\d+)+(?![\d]|[.,]\d)",
                      lambda m: [m.group(0), re.sub(r"[.,]", "", m.group(0))]))
        # and "10, 30" for "ten ... thirty" read with a pause: the digits still arrive
        rules.append((r"(?<=[\da-z]), (?=\d)", lambda m: [", ", " "]))
    outs = []
    for v in _expand(_pre(text, lang), rules):
        toks = _canon(v, lang)
        if toks not in outs:
            outs.append(toks)
    return outs


def normalise(text: str, lang: str) -> list[str]:
    return normalise_variants(text, lang)[0]


def numbers(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t[0].isdigit()]


def _edits(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def score_pair(text: str, heard: str, lang: str) -> dict:
    """Pick the reading of the text closest to what the judge heard, then score that pair."""
    best = None
    for rn in normalise_variants(text, lang):
        for hn in normalise_variants(heard, lang, heard=True):
            key = (_edits(rn, hn), numbers(rn) != numbers(hn))
            if best is None or key < best[0]:
                best = (key, rn, hn)
    _, rn, hn = best
    return {"ref_norm": rn, "hyp_norm": hn, "has_numbers": bool(numbers(rn)), "numbers_ok": numbers(rn) == numbers(hn)}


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


def rescore(run_dir: Path):
    """Re-score saved runs (text + what the judge heard) with the current normaliser; no audio needed."""
    summ = {}
    sf = run_dir / "summary.jsonl"
    for line in sf.read_text(encoding="utf-8").splitlines():
        s = json.loads(line)
        summ[slug(s["model"])] = s
    for f in sorted(run_dir.glob("*.jsonl")):
        if f.name == "summary.jsonl":
            continue
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()]
        for r in rows:
            r.update(score_pair(r["text"], r["heard"], LANG[r["language"]]))
        f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        if f.stem in summ:
            summ[f.stem]["scores"] = score_rows(rows)
            print(f.stem, json.dumps({k: v["headline"] for k, v in summ[f.stem]["scores"].items()}))
    sf.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in summ.values()), encoding="utf-8")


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
                    rows.append({"item_id": c["item_id"], "language": lang, "category": c["category"],
                                 "text": c["sentence"], "heard": h, **score_pair(c["sentence"], h, LANG[lang])})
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
    p.add_argument("--rescore", metavar="RUN_DIR", help="re-score a saved run directory with the current normaliser")
    a = p.parse_args()
    rescore(Path(a.rescore)) if a.rescore else run(a)


if __name__ == "__main__":
    main()
