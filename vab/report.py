"""Turn everything under results/ into Markdown tables and PNG charts.

    python -m vab.report --results results --out report

Writes ``report/RESULTS.md`` and ``report/*.png``. Charts are static (for READMEs and posts);
every chart has its numbers in a table directly underneath.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

# Validated categorical order (identity) and one-hue blue ramp (ordered conditions).
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
SEQ = {"clean": "#86b6ef", "phone": "#2a78d6", "phone_noise": "#104281"}
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6b68", "#e6e6e3", "#fcfcfb"


def _jsonl(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _style(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def cell(text: str) -> str:
    """Labels contain ' | ' separators, which would split a Markdown table cell."""
    return text.replace(" | ", " · ").replace("|", "/")


def short(model: str) -> str:
    return model.split(":", 1)[-1].split("@")[0].split("/")[-1]


def asr_section(res: Path, out: Path, plt) -> list[str]:
    md = []
    for gpu_dir in sorted((res / "asr_accuracy").glob("*")):
        rows = {}
        for r in _jsonl(gpu_dir / "summary.jsonl"):
            rows[(r["model"], r["corpus"], r["condition"])] = r  # last run wins
        models = sorted({k[0] for k in rows}, key=lambda m: rows.get((m, "fleurs_de", "phone"), {"wer": 9})["wer"])
        for corpus in sorted({k[1] for k in rows}):
            conds = [c for c in SEQ if any((m, corpus, c) in rows for m in models)]
            md += [f"\n### {corpus}, WER / CER ({gpu_dir.name})\n",
                   "| model | " + " | ".join(f"{c} WER | {c} CER" for c in conds) + " | RTF (phone) |",
                   "|---|" + "---:|---:|" * len(conds) + "---:|"]
            for m in models:
                cells = []
                for c in conds:
                    r = rows.get((m, corpus, c))
                    cells += [f"{r['wer']:.1%}", f"{r['cer']:.1%}"] if r else ["", ""]
                rtf = rows.get((m, corpus, "phone"), {}).get("rtf", "")
                md.append(f"| `{short(m)}` | " + " | ".join(cells) + f" | {rtf} |")
            fig, ax = plt.subplots(figsize=(9, 4.2), dpi=160, facecolor=SURFACE)
            w = 0.8 / len(conds)
            for j, c in enumerate(conds):
                xs = [i + (j - (len(conds) - 1) / 2) * w for i in range(len(models))]
                ys = [100 * rows[(m, corpus, c)]["wer"] if (m, corpus, c) in rows else 0 for m in models]
                ax.bar(xs, ys, width=w - 0.03, color=SEQ[c], label=c.replace("_", " + "), zorder=2)
            ax.set_xticks(range(len(models)), [short(m) for m in models], rotation=20, ha="right", fontsize=8, color=INK)
            _style(ax, f"Word error rate on {corpus}: clean vs. phone line vs. phone + noise", "WER %")
            ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
            fig.tight_layout()
            name = f"wer_{corpus}_{gpu_dir.name}.png"
            fig.savefig(out / name, facecolor=SURFACE)
            plt.close(fig)
            md.append(f"\n![WER {corpus}]({name})\n")
    return md


def halluc_section(res: Path, out: Path, plt) -> list[str]:
    md = []
    for gpu_dir in sorted((res / "hallucination").glob("*")):
        rows = {r["model"] + r["channel"]: r for r in _jsonl(gpu_dir / "summary.jsonl")}.values()
        rows = sorted(rows, key=lambda r: -r["pct_clips_with_text"])
        gated = any("gated_pct_clips_with_text" in r for r in rows)
        md += [f"\n### Hallucination on non-speech ({gpu_dir.name})\n",
               "| model | channel | clips with text | chars / clip |" + (" with VAD gate |" if gated else "") + " most common outputs |",
               "|---|---|---:|---:|" + ("---:|" if gated else "") + "---|"]
        for r in rows:
            top = ", ".join(f"“{t}” ×{n}" for t, n in r["top_outputs"][:3])
            g = f" {r.get('gated_pct_clips_with_text', '')}% |" if gated else ""
            md.append(f"| `{short(r['model'])}` | {r['channel']} | {r['pct_clips_with_text']}% | {r['chars_per_clip']} |{g} {top} |")
        for f in gpu_dir.glob("vad_gate_*.json"):
            v = json.loads(f.read_text())
            md.append(f"\nSilero VAD gate (threshold {v['threshold']}): lets through {v['noise_clips_passed_pct']}% "
                      f"of noise clips and wrongly drops {v['speech_utts_rejected_pct']}% of "
                      f"{v['speech_utts_checked']} real phone-quality speech utterances.\n")
        fig, ax = plt.subplots(figsize=(9, 3.8), dpi=160, facecolor=SURFACE)
        names = [short(r["model"]) for r in rows]
        ax.bar(range(len(rows)), [r["pct_clips_with_text"] for r in rows], width=0.38 if gated else 0.6,
               color=CAT[0], label="no gate", zorder=2)
        if gated:
            ax.bar([i + 0.4 for i in range(len(rows))], [r.get("gated_pct_clips_with_text", 0) for r in rows],
                   width=0.38, color=CAT[1], label="behind Silero VAD", zorder=2)
            ax.legend(frameon=False, fontsize=8)
        for i, r in enumerate(rows):
            ax.text(i, r["pct_clips_with_text"] + 1.5, f"{r['pct_clips_with_text']:.0f}%", ha="center", fontsize=8, color=INK)
        ax.set_xticks([i + (0.2 if gated else 0) for i in range(len(rows))], names, rotation=20, ha="right", fontsize=8, color=INK)
        ax.set_ylim(0, 105)
        _style(ax, "Share of no-speech clips that produce a transcript", "% of clips")
        fig.tight_layout()
        name = f"hallucination_{gpu_dir.name}.png"
        fig.savefig(out / name, facecolor=SURFACE)
        plt.close(fig)
        md.append(f"\n![hallucination]({name})\n")
    return md


def backend_section(res: Path, out: Path, plt) -> list[str]:
    md = []
    for gpu_dir in sorted((res / "whisper_backends").glob("*")):
        rows = list({r["model"] + r["backend"]: r for r in _jsonl(gpu_dir / "results.jsonl")}.values())
        for model in sorted({r["model"] for r in rows}):
            crashed = [r for r in rows if r["model"] == model and not r["latency_ms"]]
            rs = [r for r in rows if r["model"] == model and r["latency_ms"]]
            if not rs:
                continue
            lengths = list(rs[0]["latency_ms"])
            bss = list(rs[0]["throughput"])
            md += [f"\n### `{short(model)}` backends, median latency ms, batch 1 ({gpu_dir.name})\n",
                   "| backend | " + " | ".join(f"{s} s" for s in lengths) + " | ms/token | "
                   + " | ".join(f"bs{b} audio-s/s" for b in bss) + " | GPU MB | note |",
                   "|---|" + "---:|" * (len(lengths) + 1 + len(bss)) + "---:|---|"]
            for r in rs:
                tp = [str(v) if isinstance(v, str) else str(v["audio_s_per_s"]) for v in r["throughput"].values()]
                md.append(f"| {r['backend']} | " + " | ".join(str(r["latency_ms"][s]) for s in lengths)
                          + f" | {r['ms_per_token']} | " + " | ".join(tp) + f" | {r['gpu_mem_mb']} | {r['note']} |")
            for r in crashed:
                md.append(f"| {r['backend']} | " + " | ".join("—" for _ in lengths) + " | — | "
                          + " | ".join("—" for _ in bss) + f" | — | {r['note']} |")
            fig, ax = plt.subplots(figsize=(8, 4), dpi=160, facecolor=SURFACE)
            for i, r in enumerate(rs):
                xs = [int(s) for s in lengths]
                ax.plot(xs, [r["latency_ms"][s] for s in lengths], color=CAT[i % len(CAT)], linewidth=2,
                        marker="o", markersize=5, label=r["backend"], zorder=2)
                ax.annotate(r["backend"], (xs[-1], r["latency_ms"][lengths[-1]]), xytext=(6, 0),
                            textcoords="offset points", va="center", fontsize=8, color=INK)
            ax.set_xticks([int(s) for s in lengths])
            ax.set_ylim(bottom=0)
            ax.set_xlabel("clip length (s)", color=MUTED)
            _style(ax, f"{short(model)}: latency by backend (batch 1, median)", "ms")
            ax.legend(frameon=False, fontsize=8, loc="upper left")
            fig.tight_layout()
            name = f"backends_{short(model)}_{gpu_dir.name}.png"
            fig.savefig(out / name, facecolor=SURFACE)
            plt.close(fig)
            md.append(f"\n![backends]({name})\n")
    return md


def llm_section(res: Path) -> list[str]:
    files = sorted((res / "llm_latency").glob("*.json"))
    quality = {json.loads(f.read_text())["label"]: json.loads(f.read_text())
               for f in sorted((res / "llm_quality").glob("*.json"))}
    if not files and not quality:
        return []
    md = ["\n### LLM for a German phone agent (single stream, thinking off)\n",
          "| config | t1 ms | TTFT ms | decode tok/s | L200 ms | agent prompt tokens | TTFT cold ms | TTFT warm ms "
          "| tool calls correct | time to tool call p50 ms | punct F1 | case acc | words changed |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for f in files:
        r = json.loads(f.read_text())
        m, a, t = r["micro"], r["agent_turn"], r["tools"]
        q = quality.pop(r["label"], None)
        qc = (f"{q['punct_f1']:.1%} | {q['case_acc']:.1%} | {q['words_changed']:.1%}" if q else " | | ")
        md.append(f"| {cell(r['label'])} | {m['t1_ms']} | {m['ttft_ms']} | {m['decode_tok_s']} | {m['L200_ms']} | "
                  f"{a['prompt_tokens']} | {a['ttft_cold_ms']} | {a['ttft_warm_ms']} | {t['correct']}/{t['cases']} | "
                  f"{t['time_to_tool_call_p50_ms']} | {qc} |")
    for label, q in quality.items():  # quality runs without a latency run
        md.append(f"| {cell(label)} |" + " |" * 9 + f" {q['punct_f1']:.1%} | {q['case_acc']:.1%} | {q['words_changed']:.1%} |")
    for f in sorted((res / "llm_failures").glob("*.json")):
        r = json.loads(f.read_text())
        last = [l for l in r["error"].splitlines() if l.strip()][-1:] or [""]
        md.append(f"| {cell(r['label'])} | could not start: `{last[0][:120]}` |" + " |" * 11)
    if quality or any((res / "llm_quality").glob("*.json")):
        md.append("\nPost-processing quality: restore punctuation and capitalisation of 200 lower-cased FLEURS German "
                  "sentences. *words changed* is the WER between input and output words; above 0 means the model "
                  "rewrote what the caller said.\n")
    return md


CASE_NAMES = {"simple": "case 1 · answer from context", "tool1": "case 2 · tool call, 1 argument",
              "tool10": "case 3 · tool call, 10 arguments"}


def context_section(res: Path, out: Path, plt) -> list[str]:
    files = sorted((res / "llm_context").glob("*.json"))
    if not files:
        return []
    runs = [json.loads(f.read_text()) for f in files]
    md = ["\n## Turn latency vs. context length (single stream)\n",
          "End-to-end p50 per turn. *warm* = context already cached, new question; *cold* = nothing cached. "
          "✅ = within budget (300 / 500 / 3000 ms). `valid` counts responses with the right answer or the exact "
          "tool call.\n"]
    for state in ("warm", "cold"):
        for case, name in CASE_NAMES.items():
            sizes = sorted({r["size"] for run in runs for r in run["rows"] if r["case"] == case and r["state"] == state})
            if not sizes:
                continue
            md += [f"\n### {state}, {name}\n", "| config | " + " | ".join(f"{s // 1024}K" for s in sizes) + " |",
                   "|---|" + "---:|" * len(sizes)]
            for run in runs:
                cells = []
                for s in sizes:
                    r = next((x for x in run["rows"] if x["size"] == s and x["case"] == case and x["state"] == state), None)
                    if not r or r["e2e_p50_ms"] is None:
                        cells.append("—")
                        continue
                    v = r["e2e_p50_ms"]
                    txt = f"{v:.0f} ms" if v < 1000 else f"{v / 1000:.2f} s"
                    cells.append(txt + (" ✅" if r["meets_budget"] else "") + ("" if r["valid"] == r["n"] else f" ({r['valid']}/{r['n']} valid)"))
                md.append(f"| {cell(run['label'])} | " + " | ".join(cells) + " |")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), dpi=160, facecolor=SURFACE, sharex=True)
    for ax, (case, name) in zip(axes, CASE_NAMES.items()):
        for i, run in enumerate(runs[: len(CAT)]):
            pts = sorted((r["size"], r["e2e_p50_ms"]) for r in run["rows"]
                         if r["case"] == case and r["state"] == "warm" and r["e2e_p50_ms"] is not None)
            if pts:
                ax.plot([p[0] / 1024 for p in pts], [p[1] for p in pts], color=CAT[i], linewidth=2, marker="o",
                        markersize=5, label=re.sub(r"^llama\.cpp \S+ ", "", run["label"].split(" | ")[0]) + " · thinking " + run["label"].rsplit("thinking ", 1)[-1], zorder=2)
        ax.axhline(BUDGETS[case], color=MUTED, linewidth=1, linestyle="--", zorder=1)
        ax.annotate(f"budget {BUDGETS[case]} ms", (1, BUDGETS[case]), xycoords=("axes fraction", "data"),
                    xytext=(0, 4), textcoords="offset points", ha="right", fontsize=7, color=MUTED)
        ks = sorted({r["size"] // 1024 for run in runs for r in run["rows"]})
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks, [f"{k}K" for k in ks])
        ax.minorticks_off()
        ax.set_xlabel("context length", color=MUTED)
        ax.set_ylim(bottom=0)
        _style(ax, name.split(" · ")[1], "ms, warm, p50")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=min(len(labels), 4))
    fig.tight_layout(rect=(0, 0.08 + 0.04 * (len(labels) > 4), 1, 1))
    fig.savefig(out / "llm_context_warm.png", facecolor=SURFACE)
    plt.close(fig)
    md.append("\n![warm turn latency vs context](llm_context_warm.png)\n")
    return md


BUDGETS = {"simple": 300, "tool1": 500, "tool10": 3000}


def tts_section(res: Path, out: Path, plt) -> list[str]:
    md = []
    for gpu_dir in sorted((res / "tts_eval").glob("*")):
        f = gpu_dir / "summary.jsonl"
        if not f.exists():
            continue
        rows = list({r["model"]: r for r in _jsonl(f)}.values())
        langs = sorted({l for r in rows for l in r["scores"]})
        md += [f"\n### Reading structured data aloud: TTS Hard Cases, ASR round trip ({gpu_dir.name})\n",
               "Judge: " + rows[0]["judge"] + ". *numbers exact* = share of sentences whose numbers all survive "
               "synthesis and transcription. Headline excludes math symbols, file names/URLs, alphanumeric codes and "
               "short replies, where an ASR judge is unreliable.\n",
               "| model | " + " | ".join(f"{l} WER | {l} numbers exact" for l in langs) + " | × real time | device |",
               "|---|" + "---:|---:|" * len(langs) + "---:|---|"]
        rows.sort(key=lambda r: r["scores"].get("EN", r["scores"].get(langs[0]))["headline"]["wer"])
        for r in rows:
            cells = []
            for l in langs:
                h = r["scores"].get(l, {}).get("headline")
                cells += [f"{h['wer']:.1%}", f"{h['numbers_exact']:.1%}" if h["numbers_exact"] is not None else "—"] \
                    if h else ["—", "—"]
            note = f" ({r['speed_note']})" if r.get("speed_note") else ""
            md.append(f"| {r['name']} | " + " | ".join(cells) + f" | {r['rtf_x_realtime']}{note} | {r['device']} |")
        for failed in sorted(gpu_dir.glob("*.failed")):
            md.append(f"| `{failed.stem}` | could not load: `{failed.read_text().splitlines()[-1][:100]}` |"
                      + " |" * (2 * len(langs) + 1))
        # per-category chart for each language: where does each model fail?
        for lang in langs:
            md += _tts_chart(rows, lang, gpu_dir.name, out, plt)
    return md


def _tts_chart(rows, lang, tag, out, plt) -> list[str]:
    rr = [r for r in rows if lang in r["scores"]]
    if rr:
        cats = sorted(rr[0]["scores"][lang]["by_category"])
        fig, ax = plt.subplots(figsize=(11, 4.4), dpi=160, facecolor=SURFACE)
        w = 0.8 / len(rr)
        for j, r in enumerate(rr[: len(CAT)]):
            ys = [100 * r["scores"][lang]["by_category"][c]["wer"] for c in cats]
            ax.bar([i + (j - (len(rr) - 1) / 2) * w for i in range(len(cats))], ys, width=w - 0.02, color=CAT[j],
                   label=r["name"], zorder=2)
        ax.set_xticks(range(len(cats)), [c.replace("_", " ") for c in cats], rotation=35, ha="right", fontsize=7,
                      color=INK)
        _style(ax, f"Word error rate by category after a Whisper round trip ({lang})", "WER %")
        ax.legend(frameon=False, fontsize=8, ncol=min(len(rr), 4), loc="upper left")
        fig.tight_layout()
        name = f"tts_categories_{lang}_{tag}.png"
        fig.savefig(out / name, facecolor=SURFACE)
        plt.close(fig)
        return [f"\n![TTS by category, {lang}]({name})\n"]
    return []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="report")
    a = p.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    md = ["# Results\n", "Generated by `python -m vab.report`. Raw per-utterance outputs are in `results/`.\n"]
    md += asr_section(res, out, plt) + halluc_section(res, out, plt) + backend_section(res, out, plt) + llm_section(res)
    md += context_section(res, out, plt) + tts_section(res, out, plt)
    (out / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", out / "RESULTS.md")


if __name__ == "__main__":
    main()
