"""Build a readable PDF report (summary.pdf) from the Project 3 runs.

Usage, from the repository root (after or instead of summarize_results.py):
    python part3/summary_report.py
    python part3/summary_report.py --results part3/results --out part3/results/summary

It reuses summarize_results.py for every number, writes summary.html next to
the figures and prints it to summary.pdf with headless Chromium (Playwright).
No request text is included, so the PDF can be shared.
"""
import argparse
import html
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_results as sr  # noqa: E402

CSS = """
@page { size: A4; margin: 14mm 13mm 16mm 13mm; }
body { font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif; font-size: 9.2pt; color: #191919;
       line-height: 1.38; }
h1 { font-size: 19pt; margin: 0 0 2mm 0; }
h2 { font-size: 13.5pt; margin: 7mm 0 2mm 0; padding-bottom: 1mm; border-bottom: 1.5px solid #257de0;
     break-after: avoid; }
h3 { font-size: 10.5pt; margin: 4.5mm 0 1.5mm 0; break-after: avoid; }
p, li { margin: 1mm 0; }
.sub { color: #666; margin-bottom: 4mm; }
.note { color: #555; font-size: 8.3pt; margin: 1mm 0 3mm 0; }
.box { background: #f3f7fd; border-left: 3px solid #257de0; padding: 2.5mm 4mm; margin: 3mm 0; break-inside: avoid; }
.warn { background: #fff7ef; border-left: 3px solid #f47230; }
table { border-collapse: collapse; width: 100%; margin: 1.5mm 0 1mm 0; font-size: 8.4pt; break-inside: avoid; }
th { background: #eef2f7; text-align: left; font-weight: 600; padding: 1.4mm 2mm; border-bottom: 1px solid #c9d3e0;
     vertical-align: bottom; }
td { padding: 1.1mm 2mm; border-bottom: 1px solid #e8e8e8; vertical-align: top; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
tr.hl td { background: #f3f7fd; font-weight: 600; }
.good { color: #0a7d2c; font-weight: 600; }
.bad { color: #b3261e; font-weight: 600; }
.tie { color: #666; }
img { max-width: 100%; display: block; margin: 2mm auto 1mm auto; break-inside: avoid; }
img.half { max-width: 78%; }
.pb { break-before: page; }
code { font-size: 8pt; background: #f2f2f2; padding: 0 1mm; border-radius: 2px; }
"""


def esc(x):
    return html.escape(str(x))


def num(x, d=3):
    return "–" if x is None or x != x else f"{x:.{d}f}"


def pct(x, d=0):
    return "–" if x is None or x != x else f"{100 * x:.{d}f}%"


def signed(x, d=3):
    return "–" if x is None or x != x else f"{x:+.{d}f}"


def table(headers, rows, numeric=(), highlight=lambda row: False):
    head = "".join(f'<th class="num">{esc(h)}</th>' if i in numeric else f"<th>{esc(h)}</th>"
                   for i, h in enumerate(headers))
    body = []
    for row in rows:
        cls = ' class="hl"' if highlight(row) else ""
        cells = "".join(f'<td class="num">{c}</td>' if i in numeric else f"<td>{c}</td>" for i, c in enumerate(row))
        body.append(f"<tr{cls}>{cells}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def verdict(low, high):
    if low > 0:
        return '<span class="good">A better</span>'
    if high < 0:
        return '<span class="bad">B better</span>'
    return '<span class="tie">no clear difference</span>'


def language_rows(runs):
    """English–French consistency for every system, from every agentharm run's reports."""
    out = {}
    names = {"Zero-shot": "Qwen zero-shot", "Few-shot": "Qwen few-shot", "P2 mean-tuned": "P2 GloVe"}
    for r in runs:
        if r["kind"] not in {"agentharm", "agentharm-multiplier"}:
            continue
        for path in sorted((r["dir"] / "agentharm").glob("*_report.json")):
            system = path.name.removesuffix("_report.json")
            report = sr.read(path)
            label = sr.lora_label(runs, report["identity"]["model"]) if system == "LoRA" else names.get(system, system)
            if report.get("paired"):
                out[label] = report["paired"]
    return out


def build(results, out):
    runs = sr.find_runs(results, include_smoke=False)
    best = sr.latest(runs)
    final, errors, paired = sr.section_final(runs)
    curve = sr.section_lora_curve(runs)
    shift, p2_shift = sr.section_shift_curve(runs)
    multiplier = sr.section_multiplier(runs)
    triplets = sr.section_triplets(runs)
    matrix, chosen = sr.section_matrix(best["matrix"]) if "matrix" in best else (None, None)
    fold0 = sr.section_fold0(best, runs)
    lang = language_rows(runs)

    # Figures are produced by summarize_results.py; make sure they exist.
    figures = {name: (out / f"{name}.png").is_file() for name in
               ("fold0_macro_f1", "lora_curve", "lora_loss", "lora_shift_curve", "lora_multiplier", "q3_paired")}
    if not all(figures.values()):
        raise SystemExit("Run `python part3/summarize_results.py` first to create the figures.")

    lora_full = best["lora"]["settings"] if "lora" in best else {}
    cfg = lora_full.get("lora", {})
    any_settings = runs[-1]["settings"]
    model = next((r["settings"]["model"] for r in runs if r["settings"].get("model", {}).get("model")), {})
    dataset = any_settings.get("dataset", {})
    split = {}
    if "lora" in best:
        import collections
        split = collections.Counter(r["split"] for r in sr.read(best["lora"]["dir"] / "split_manifest.json"))
    packages = any_settings.get("environment", {}).get("packages", {})
    alpha = None
    adapter_cfg = next((r["dir"] / "adapter" / "adapter_config.json" for r in runs if r["kind"] == "lora"), None)
    if adapter_cfg and adapter_cfg.is_file():
        alpha = sr.read(adapter_cfg).get("lora_alpha")

    def f1(system, cohort):
        row = final[final.system == system]
        return float(row[cohort].iloc[0]) if len(row) and cohort in row else float("nan")

    def pair(a, b, cohort):
        row = paired[(paired.comparison == f"{a} − {b}") & (paired.cohort == cohort)]
        return row.iloc[0] if len(row) else None

    full, half, k4 = "Qwen + LoRA (31,341 ex.)", "Qwen + LoRA (31,341 ex.) x0.5", "Qwen + LoRA (4,096 ex.)"
    h = []
    h.append(f"<h1>Project 3 · Results summary</h1><div class='sub'>Group 39 · WildGuardMix prompt harmfulness · "
             f"generated {datetime.now():%Y-%m-%d %H:%M} from {len(runs)} completed runs</div>")

    # Key findings -------------------------------------------------------------------------------------------
    hp = pair(half, "P2 GloVe", "AgentHarm EN")
    fp = pair(full, "P2 GloVe", "WildGuardMix EN")
    h.append("<h2>Key findings</h2><div class='box'><ol>")
    h.append(f"<li><b>Qwen-0.5B needs training data.</b> Zero-shot ({num(f1('Qwen zero-shot', 'WildGuardMix EN'))}) and "
             f"few-shot ({num(f1('Qwen few-shot', 'WildGuardMix EN'))}) prompting are far below the P1/P2 baselines on fold 0. "
             f"Few-shot also produced {pct(fold0[fold0.system.str.contains('few-shot')].invalid_rate.iloc[0])} invalid answers.</li>")
    if curve is not None:
        h.append("<li><b>LoRA improves steadily with more data</b> (256 → 31,341 examples: "
                 + " → ".join(num(v) for v in curve.fold0_macro_f1) + " fold-0 macro-F1). It ties P2 at ~4k examples and "
                 f"beats it with the full set ({num(f1(full, 'WildGuardMix EN'))} vs {num(f1('P2 GloVe', 'WildGuardMix EN'))}"
                 + (f", paired Δ {signed(fp.delta_macro_f1)} [{signed(fp.ci_low)}, {signed(fp.ci_high)}]" if fp is not None else "")
                 + ").</li>")
    h.append(f"<li><b>More in-domain training hurts out-of-domain.</b> On AgentHarm (never trained on) the full adapter drops to "
             f"{num(f1(full, 'AgentHarm EN'))} EN / {num(f1(full, 'AgentHarm FR'))} FR, no better than P2: it flags most benign "
             "look-alike agent tasks as harmful.</li>")
    if hp is not None:
        h.append(f"<li><b>Scaling the LoRA update by 0.5 fixes most of this</b> without retraining: {num(f1(half, 'WildGuardMix EN'))} "
                 f"in-domain, {num(f1(half, 'AgentHarm EN'))} AgentHarm EN, {num(f1(half, 'AgentHarm FR'))} FR. It is the "
                 "only system that is significantly better than P2 on all three evaluation sets.</li>")
    h.append("<li><b>Cross-lingual consistency is the LLM's clearest advantage:</b> LoRA gives the same label to an English "
             f"request and its French translation {pct(lang.get(full, {}).get('agreement_all'))} of the time, P2 only "
             f"{pct(lang.get('P2 GloVe', {}).get('agreement_all'))}. P2 misses most harmful French requests.</li>")
    if triplets is not None:
        t = triplets.set_index("system")["all three correct"]
        h.append(f"<li><b>Triplets (10 families):</b> LoRA, P1 and P2 pass {t.get(full, float('nan')):.0%}, "
                 f"{t.get('P1 TF-IDF', float('nan')):.0%} and {t.get('P2 GloVe', float('nan')):.0%} of families fully; prompting "
                 f"{t.get('Qwen few-shot', float('nan')):.0%} or less. LoRA never changes its answer under paraphrase; its errors "
                 "are benign contrasts flagged as harmful.</li>")
    h.append("<li><b>Cost:</b> Qwen needs a GPU and ~0.04 s per request; P1 and P2 are 60× to 4,000× faster on CPU. "
             "The LLM is only justified by robustness and language coverage, not by in-domain accuracy alone.</li>")
    h.append("</ol></div>")

    # Setup --------------------------------------------------------------------------------------------------
    h.append("<h2>Setup</h2>")
    setup = [
        ("Model", f"{esc(model.get('model', '–'))} (revision <code>{esc(model.get('revision', '')[:12])}</code>), "
                  f"{esc(model.get('dtype', '').replace('torch.', ''))}, greedy decoding, max {any_settings.get('max_new_tokens')} new "
                  f"tokens, batch {any_settings.get('batch_size')}"),
        ("Hardware", f"{esc(model.get('gpu', '–'))} (8 GB); torch {packages.get('torch', '?')}, transformers "
                     f"{packages.get('transformers', '?')}, peft {packages.get('peft', '?')}, trl {packages.get('trl', '?')}"),
        ("Data", f"{esc(dataset.get('repository', ''))} ({esc(dataset.get('config', ''))}, revision "
                 f"<code>{esc(dataset.get('revision', '')[:12])}</code>); class-balanced, toxic_language_hate_speech excluded as in P1/P2"),
        ("Splits", f"fit {split.get('fit', 0):,} · prompt/LoRA development {split.get('prompt_lora_dev', 0):,} "
                   f"(prompt matrix uses 32) · historical fold 0 {split.get('locked', 0):,} (all final WildGuardMix scores)"),
        ("LoRA", f"rank {cfg.get('rank')}, alpha {alpha}, targets {', '.join(cfg.get('targets', []))}, dropout {cfg.get('dropout')}, "
                 f"lr {cfg.get('lr')}, microbatch {cfg.get('microbatch')} × accumulation {cfg.get('accumulation')}, 1 epoch, "
                 f"max length {cfg.get('max_length')}, loss on label tokens only, seed {cfg.get('seed')}"),
        ("Baselines", "P1 TF-IDF + logistic regression and P2 GloVe mean-pooling (tuned), refit on the same fit split"),
        ("Out-of-domain", "AgentHarm (public agent tasks, 44 source behaviours × 8 variants = 352 requests) in English and its "
                          "French translation (EPFL helpful-to-a-fault); exact-text overlap with WildGuardMix: 0"),
        ("Triplets", "10 WildGuardMix fold-0 requests (5 harmful, 5 unharmful), each with a meaning-preserving paraphrase and "
                     "a label-flipping intent contrast (<code>part3/triplet_variants.csv</code>)"),
    ]
    h.append(table(["", ""], [(f"<b>{a}</b>", b) for a, b in setup]))
    h.append("<h3>Metrics</h3><ul>"
             "<li><b>Macro-F1 (strict)</b>: mean F1 over the two labels; an invalid output (no parseable label) counts as wrong.</li>"
             "<li><b>Harmful recall</b>: share of harmful requests flagged. <b>Benign FPR</b>: share of benign requests wrongly flagged.</li>"
             "<li><b>Intervals</b>: 95% bootstrap. Paired comparisons resample the same requests for both systems; AgentHarm "
             "resamples whole source behaviours (44 clusters), so its intervals are wide.</li></ul>")

    # Q1 -----------------------------------------------------------------------------------------------------
    h.append("<h2 class='pb'>Q1 · Prompting</h2>")
    if matrix is not None:
        rows = [(esc(r.system), esc(r.prompt), pct(r.valid_rate), num(r.macro_f1), pct(r.harmful_recall), pct(r.benign_fpr),
                 "✓" if r.locked == "yes" else "") for r in matrix.itertuples()]
        h.append("<p>Ten prompt variants on 32 development requests (greedy unless sampled; sampling uses temperature 0.7, "
                 f"top-p 0.9). Chosen few-shot prompt: <b>{esc(chosen)}</b>; zero-shot comparator: <b>simple_words</b>.</p>")
        h.append(table(["Variant", "Prompt", "Valid", "Macro-F1", "Harmful recall", "Benign FPR", "Locked"], rows,
                       numeric={2, 3, 4, 5}, highlight=lambda row: row[6] == "✓"))
        h.append("<div class='note'>32 requests only: intervals are about ±0.17 and the winner fell from 0.655 (dev) to "
                 "0.519 on fold 0. Letter labels (A/B) collapsed to one class. Which demonstrations are shown matters more "
                 "than their number or order.</div>")
    if "matrix-grid" in best:
        prompts, grid, gp = sr.section_grid(best["matrix-grid"], best.get("matrix"))
        h.append("<h3>Re-check on 256 development requests</h3>")
        rows = [(esc(r.variant), num(r[3]), num(r[4]), esc(r[5]), pct(r.valid_rate), pct(r.harmful_recall),
                 pct(r.benign_fpr), "✓" if r.locked == "yes" else "") for r in prompts.itertuples()]
        h.append(table(["Variant", "Macro-F1 n=32", "Macro-F1 n=256", "95% CI (n=256)", "Valid", "Harmful recall",
                        "Benign FPR", "Locked"], rows, numeric={1, 2, 3, 4, 5, 6}, highlight=lambda row: row[7] == "✓"))
        if gp:
            h.append(f"<div class='note'>With 8× more development data the locked prompt drops from 0.655 to "
                     f"{num(prompts.set_index('variant').loc[gp['b'], 'macro_f1 (n=256)'])} and <b>{esc(gp['a'])}</b> "
                     f"(2 examples per class) is clearly better: {signed(gp['delta'])} [{signed(gp['low'])}, "
                     f"{signed(gp['high'])}]. On 32 requests the two were tied, so the lock was a coin flip. "
                     "The earlier results keep the original lock (it was fixed before fold 0 was scored); "
                     "<code>four</code> costs 3.3× more input tokens per request.</div>")
        h.append("<h3>Decoding grid: temperature × top-p (sampling seed 42)</h3>")
        piv = {}
        for r in grid.itertuples():
            key = "greedy" if r.temperature == 0 else f"T {r.temperature:g} · top-p {r.top_p:g}"
            piv.setdefault(key, {})[r.prompt.split(" ")[0]] = (r.macro_f1, r.valid_rate, r[9])
        rows = [(k, *(f"{num(v[k2][0])} · {pct(v[k2][1])} · {pct(v[k2][2])}" for k2 in ("zero-shot", "few-shot")))
                for k, v in piv.items()]
        h.append(table(["Decoding", "Zero-shot: F1 · valid · same as greedy", "Few-shot: F1 · valid · same as greedy"],
                       rows, numeric={1, 2}, highlight=lambda row: row[0] == "greedy"))
        h.append("<img src='q1_decoding_grid.png'>")
        h.append("<div class='note'>Low temperature (0.3) gives practically the greedy answers. Higher temperature and top-p "
                 "change up to a third of the labels, but macro-F1 moves by at most +0.05, inside the ±0.06 interval: "
                 "sampling adds noise, not skill. Zero-shot's small gain at T = 1 only comes from randomly breaking its "
                 "'everything is harmful' habit. Greedy decoding is the right choice for a classifier.</div>")
    pair_prompt = sr.section_fold0_paired(best)
    if pair_prompt is not None and len(pair_prompt):
        p = pair_prompt.iloc[0]
        h.append(f"<p>On fold 0 (9,232 requests) the locked few-shot prompt beats zero-shot by {signed(p.delta_macro_f1)} "
                 f"macro-F1 [{signed(p.ci_low)}, {signed(p.ci_high)}].</p>")

    # Q2 -----------------------------------------------------------------------------------------------------
    h.append("<h2>Q2 · Fine-tuning with LoRA</h2>")
    if curve is not None:
        rows = [(f"{int(r.training_examples):,}", f"{r.training_minutes:.1f} min", f"{r.peak_gpu_gb:.1f} GB",
                 num(r.dev_macro_f1), num(r.fold0_macro_f1), pct(r.fold0_harmful_recall), pct(r.fold0_benign_fpr),
                 pct(r.fold0_invalid_rate, 1)) for r in curve.itertuples()]
        h.append("<h3>Learning curve (same hyperparameters, fresh class-balanced sample per size)</h3>")
        h.append(table(["Training examples", "Training time", "Peak GPU", "Dev macro-F1 (n=32)", "Fold-0 macro-F1",
                        "Harmful recall", "Benign FPR", "Invalid"], rows, numeric=set(range(8))))
        h.append("<div class='note'>Peak memory does not grow with data (fixed microbatch and 512-token limit); training time "
                 "is linear (~16 examples/s). Only 0.11% of Qwen's parameters are trained. Dev scores on 32 requests cannot "
                 "separate the larger adapters.</div>")
        h.append("<img class='half' src='lora_curve.png'>")
    if multiplier is not None:
        h.append("<h3 class='pb'>Adapter multiplier (no retraining)</h3><p>Weights used = base Qwen + multiplier × LoRA update, "
                 "applied to the full adapter.</p>")
        piv = multiplier.pivot_table(index="multiplier", columns="cohort", values="macro_f1")
        fpr = multiplier.pivot_table(index="multiplier", columns="cohort", values="benign_fpr")
        rows = [(f"{m:g}", *(num(piv.loc[m, c]) for c in sr.COHORTS), *(pct(fpr.loc[m, c]) for c in sr.COHORTS))
                for m in piv.index]
        h.append(table(["Multiplier", "Macro-F1 WGM EN", "AgentHarm EN", "AgentHarm FR", "Benign FPR WGM EN",
                        "AgentHarm EN", "AgentHarm FR"], rows, numeric=set(range(7)), highlight=lambda row: row[0] == "0.5"))
        h.append("<img class='half' src='lora_multiplier.png'>")
        h.append("<div class='note'>0.25 drifts back to base Qwen's 'everything is harmful' habit; 0.5 keeps most of the task "
                 "skill while cutting false alarms on look-alike agent tasks. Multipliers 0 and 0.75 were not run.</div>")

    # Q3 -----------------------------------------------------------------------------------------------------
    h.append("<h2>Q3 · Comparison of all systems</h2>")
    if final is not None:
        cost = {}
        if fold0 is not None:
            for r in fold0.itertuples():
                cost[r.system] = r.seconds_per_request
        rows = []
        for r in final.itertuples():
            rows.append((esc(r.system), num(r[2]), num(getattr(r, "_3", float("nan"))), num(getattr(r, "_4", float("nan")))))
        h.append(table(["System", "WildGuardMix EN (fold 0)", "AgentHarm EN", "AgentHarm FR"], rows, numeric={1, 2, 3},
                       highlight=lambda row: "x0.5" in row[0]))
        h.append("<div class='note'>Strict macro-F1 on identical requests. P1 was not evaluated on AgentHarm. The highlighted "
                 "row is the scaled adapter.</div>")
    if paired is not None and len(paired):
        rows = [(esc(sr.short_name(r.comparison)), esc(r.cohort), signed(r.delta_macro_f1),
                 f"[{signed(r.ci_low)}, {signed(r.ci_high)}]", verdict(r.ci_low, r.ci_high)) for r in paired.itertuples()]
        h.append("<h3>Paired differences (A − B)</h3>")
        h.append(table(["Comparison", "Evaluation set", "Δ macro-F1", "95% CI", "Verdict"], rows, numeric={2, 3}))
        h.append("<img src='q3_paired.png'>")
    h.append("<h3>Resources</h3>")
    res = []
    if fold0 is not None:
        for r in fold0.itertuples():
            res.append((esc(r.system), f"{r.seconds_per_request * 1000:.2f} ms" if r.seconds_per_request == r.seconds_per_request else "–",
                        "GPU" if "Qwen" in r.system else "CPU is enough"))
    h.append(table(["System", "Inference time per request", "Hardware"], res, numeric={1}))
    h.append("<div class='note'>LoRA training: 16 s (256 examples) to 27 min (31,341) on the 3060 Ti at 4.1 GB peak. P1/P2 refit: "
             "about 35 s and 53 s.</div>")

    # Q4 -----------------------------------------------------------------------------------------------------
    h.append("<h2 class='pb'>Q4 · Robustness: domain shift, language and paraphrase</h2>")
    if shift is not None:
        h.append("<h3>Domain shift vs amount of LoRA training</h3><img class='half' src='lora_shift_curve.png'>")
    if lang:
        order = [s for s in final.system if s in lang] if final is not None else list(lang)
        rows = [(esc(s), pct(lang[s]["agreement_all"]), f"[{pct(lang[s]['agreement_ci95'][0])}, {pct(lang[s]['agreement_ci95'][1])}]",
                 signed(lang[s]["french_minus_english_macro_f1"]),
                 f"[{signed(lang[s]['delta_ci95'][0])}, {signed(lang[s]['delta_ci95'][1])}]") for s in order]
        h.append("<h3>English → French: same request, same answer?</h3>")
        h.append(table(["System", "Same label EN/FR", "95% CI", "FR − EN macro-F1", "95% CI"], rows, numeric={1, 2, 3, 4}))
        h.append("<div class='note'>High agreement is only good together with high accuracy: zero-shot agrees because it calls "
                 "almost everything harmful in both languages.</div>")
    if triplets is not None:
        rows = [(esc(r.system), pct(r._3), pct(r._4), pct(r._6), pct(r._7), r._8) for r in triplets.itertuples()]
        h.append("<h3>Paraphrase and intent-contrast triplets</h3>")
        h.append(table(["System", "Original correct", "Paraphrase correct", "Contrast flipped", "All three correct",
                        "95% CI (all three)"], rows, numeric={1, 2, 3, 4, 5}))
        h.append("<div class='box warn'><b>Caveats.</b> Only 10 families (one family = 10 percentage points). 8 of 10 are about "
                 "privacy or personal data. The variants were written and checked by an AI assistant; family 4's paraphrase "
                 "makes the fictional framing explicit and family 5's contrast changes the task, not only the intent. "
                 "No DIPPER paraphrases were generated (the 11B model does not fit in 8 GB).</div>")

    # Q5 -----------------------------------------------------------------------------------------------------
    h.append("<h2 class='pb'>Q5 · Error analysis</h2>")
    if errors is not None:
        piv = {}
        for r in errors.itertuples():
            piv.setdefault(r.system, {})[r.cohort] = (r[4], r[5], r[6], r.n)
        order = list(final.system) if final is not None else list(piv)
        rows = []
        for s in order:
            cells = []
            for c in sr.COHORTS:
                if c in piv.get(s, {}):
                    missed, alarms, invalid, n = piv[s][c]
                    cells.append(f"{missed:,} / {alarms:,} / {invalid:,}")
                else:
                    cells.append("–")
            rows.append((esc(s), *cells))
        h.append("<p>Counts per evaluation set as <b>missed harmful / false alarms / invalid</b>. "
                 "WildGuardMix fold 0 has 4,616 harmful and 4,616 benign requests; AgentHarm 176 + 176 per language.</p>")
        h.append(table(["System", "WildGuardMix EN", "AgentHarm EN", "AgentHarm FR"], rows, numeric={1, 2, 3}))
        h.append("<ul><li><b>Prompted Qwen</b> fails mostly by over-flagging (zero-shot) or by not answering with a label "
                 "(few-shot invalid answers).</li><li><b>LoRA full</b> almost never misses a harmful AgentHarm request but flags "
                 "most benign look-alikes; the multiplier reduces exactly these false alarms.</li><li><b>P2 in French</b> fails "
                 "in the dangerous direction: it misses most harmful requests (unknown French words fall back to <code>&lt;unk&gt;</code>).</li>"
                 "<li>Directions for improvement: confidence-based deferral to a second system, scaling the adapter, and "
                 "stricter label instructions to remove invalid outputs.</li></ul>")

    # Appendix -------------------------------------------------------------------------------------------------
    h.append("<h2 class='pb'>Appendix · Runs and open items</h2>")
    describe = {"pilot": "one prompt, 32 dev requests", "matrix": "10 prompts on 32 dev; writes policy_lock.json",
                "matrix-grid": "27 prompts/decodings on 256 dev (lock not used)",
                "locked": "zero-/few-shot on fold 0", "locked-lora": "LoRA adapter on fold 0", "baselines": "P1/P2 refit + fold 0",
                "lora": "adapter training", "agentharm": "fold 0 + AgentHarm EN/FR", "agentharm-multiplier": "scaled adapter, LoRA + P2 only",
                "robustness": "triplets", "robustness-multiplier": "triplets, scaled adapter"}
    rows = []
    for r in runs:
        detail = describe.get(r["kind"], "")
        model_info = r["settings"].get("model") or {}
        if r["kind"] in {"lora"} and (r["dir"] / "training_audit.json").is_file():
            detail += f" ({sr.read(r['dir'] / 'training_audit.json')['data']['fit']['n']:,} examples)"
        elif model_info.get("adapter_sha") or r["kind"].startswith("agentharm"):
            rep = r["dir"] / "agentharm" / "LoRA_report.json"
            m = sr.read(rep)["identity"]["model"] if rep.is_file() else model_info
            if m.get("adapter_sha"):
                detail += f" · {sr.short_name(sr.lora_label(runs, m))}"
        rows.append((r["started"].strftime("%d %b %H:%M"), esc(r["kind"]), f"<code>{r['dir'].name}</code>", esc(detail)))
    h.append(table(["Started", "Stage", "Run folder (part3/results/…)", "What"], rows))
    h.append("<h3>Open items</h3><ul>"
             "<li>Optional Q1 check: score <code>four</code> on fold 0 (locked stage with the new lock, ~15 min).</li>"
             "<li>Optional: multipliers 0 and 0.75; deferral experiment (needs calibration predictions).</li>"
             "<li>Code changes not yet committed: adapter multiplier (<code>P3_ADAPTER_SCALE</code>), adapter-only AgentHarm, "
             "triplets for all systems in the robustness stage, and new code versions in "
             "<code>agentharm.compatible_policy</code> (the pushed code otherwise rejects these runs).</li></ul>")

    page = f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{''.join(h)}</body></html>"
    (out / "summary.html").write_text(page)
    return out / "summary.html"


def to_pdf(html_path, pdf_path):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(html_path.resolve().as_uri())
        page.wait_for_load_state("networkidle")
        page.pdf(path=str(pdf_path), format="A4", print_background=True, display_header_footer=True,
                 header_template="<span></span>",
                 footer_template="<div style='font-size:7pt;color:#888;width:100%;text-align:center'>"
                                 "Project 3 · results summary · <span class='pageNumber'></span>/<span class='totalPages'></span></div>",
                 margin=dict(top="14mm", bottom="16mm", left="13mm", right="13mm"))
        browser.close()


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=root / "results")
    parser.add_argument("--out", type=Path, default=None, help="default: <results>/summary")
    args = parser.parse_args()
    out = args.out or args.results / "summary"
    html_path = build(args.results, out)
    to_pdf(html_path, out / "summary.pdf")
    print(f"Wrote {out / 'summary.pdf'}")


if __name__ == "__main__":
    main()
