"""Summarise completed Project 3 runs into tables and figures.

Usage, from the repository root:
    python part3/summarize_results.py
    python part3/summarize_results.py --results part3/results --out part3/results/summary

For every stage it uses the most recent completed run. It writes summary.md,
one CSV per table and a few PNG figures to the output folder, and prints the
Markdown to the terminal. Prompts are never read, so the output can be shared.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd
from matplotlib import pyplot as plt

# Reference palette (light mode), first three slots validate as a set.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

METRICS = ["macro_f1", "accuracy", "harmful_recall", "benign_fpr", "invalid_rate"]
HEADERS = {"macro_f1": "Macro-F1", "accuracy": "Accuracy", "harmful_recall": "Harmful recall",
           "benign_fpr": "Benign FPR", "invalid_rate": "Invalid rate", "valid_rate": "Valid rate",
           "seconds_per_request": "s / request", "n": "n"}


def read(path):
    with open(path) as f:
        return json.load(f)


def find_runs(results, include_smoke):
    runs = []
    for settings in results.glob("*/settings.json"):
        run = settings.parent
        if run.is_symlink() or not (run / "complete.json").is_file():
            continue
        s = read(settings)
        if s["stage"] == "smoke" and not include_smoke:
            continue
        kind = s["stage"]
        model = s.get("model") or {}
        if kind == "matrix" and (s.get("n_dev") or 0) > 32:
            kind = "matrix-grid"  # Q1 re-run on a larger development sample; its lock is not used
        if kind == "locked" and model.get("adapter_sha"):
            kind = "locked-lora" if model.get("adapter_scale", 1) == 1 else "locked-lora-multiplier"
        if kind == "robustness" and model.get("adapter_scale", 1) != 1:
            kind = "robustness-multiplier"
        if kind == "agentharm":
            lora_report = run / "agentharm" / "LoRA_report.json"
            scale = (read(lora_report)["identity"]["model"].get("adapter_scale", 1)
                     if lora_report.is_file() else 1)
            if scale != 1 or s.get("adapter_only"):
                kind = "agentharm-multiplier"
        runs.append(dict(kind=kind, stage=s["stage"], dir=run, settings=s,
                         complete=read(run / "complete.json"),
                         started=datetime.fromtimestamp(settings.stat().st_mtime)))
    return sorted(runs, key=lambda r: r["started"])


def latest(runs):
    return {r["kind"]: r for r in runs}  # sorted by time, so the last one wins


def gb(n):
    return None if n is None else round(n / 1e9, 2)


def table(df, digits=3):
    return df.to_markdown(index=False, floatfmt=f".{digits}f")


def metric_rows(records, keep):
    return pd.DataFrame([{k: r.get(k) for k in keep} for r in records])


def prompt_label(name, choice):
    if not choice:
        return name
    shots = choice.get("per_class", 0)
    parts = ["zero-shot" if shots == 0 else f"{shots}-shot/class (examples seed {choice.get('demo_seed')})",
             "label definitions" if choice.get("defined") else "no definitions",
             "word labels" if choice.get("fmt") == "words" else "letter labels"]
    if choice.get("reverse"):
        parts.append("reversed order")
    if choice.get("sample_seed") is not None:
        parts.append(f"sampled (seed {choice['sample_seed']})")
    return ", ".join(parts)


def section_overview(runs):
    rows = [dict(stage=r["kind"], run=r["dir"].name[:8], started=r["started"].strftime("%Y-%m-%d %H:%M"),
                 gpu_peak_gb=gb(r["complete"].get("gpu_peak_bytes")),
                 cpu_peak_gb=gb(r["complete"].get("cpu_peak_bytes"))) for r in runs]
    return pd.DataFrame(rows)


def section_matrix(run):
    metrics = read(run["dir"] / "metrics.json")
    choices = run["settings"].get("choices", {})
    df = metric_rows(metrics, ["system", "n", "macro_f1", "valid_rate", "harmful_recall", "benign_fpr"])
    df.insert(1, "prompt", [prompt_label(s, choices.get(s)) for s in df.system])
    paired = run["dir"] / "paired_differences.json"
    if paired.is_file():
        p = read(paired)
        diffs = {d["system"]: d for d in p["differences"]}
        df[f"delta vs {p['reference']}"] = [diffs.get(s, {}).get("delta") for s in df.system]
        df["95% CI"] = [f"[{diffs[s]['low']:+.3f}, {diffs[s]['high']:+.3f}]" if s in diffs else ""
                        for s in df.system]
    lock = run["dir"] / "policy_lock.json"
    chosen = read(lock)["variant"] if lock.is_file() else None
    df["locked"] = ["yes" if s == chosen else "" for s in df.system]
    return df.sort_values("macro_f1", ascending=False), chosen


def batch_predictions(run_dir, name):
    rows = [r for f in sorted((run_dir / name).glob("batch-*.json")) for r in read(f)["rows"]]
    return {r["input_id"]: r for r in rows}


def label_array(rows, ids):
    import numpy as np
    gold = np.array([rows[i]["gold"] for i in ids])
    pred = np.array([2 if rows[i]["parsed_label"] is None else rows[i]["parsed_label"] for i in ids])
    return gold, pred


def section_grid(grid_run, old_matrix_run, draws=2000, seed=42):
    """Q1 on 256 development requests: prompt ranking vs the 32-request matrix, and the decoding grid."""
    import numpy as np
    d = grid_run["dir"]
    choices = grid_run["settings"]["choices"]
    metrics = {m["system"]: m for m in read(d / "metrics.json")}
    old = {m["system"]: m for m in read(old_matrix_run["dir"] / "metrics.json")} if old_matrix_run else {}
    locked = read(old_matrix_run["dir"] / "policy_lock.json")["variant"] if old_matrix_run else None
    preds = {name: batch_predictions(d, name) for name in metrics}
    ids = sorted(preds[locked or next(iter(preds))])
    rng = np.random.default_rng(seed)
    picks = [rng.integers(len(ids), size=len(ids)) for _ in range(draws)]

    def interval(name):
        gold, pred = label_array(preds[name], ids)
        values = [strict_macro_f1(gold[k], pred[k]) for k in picks]
        return np.quantile(values, [0.025, 0.975])

    prompts = []
    for name in old:  # the ten original prompts, in their original order
        if name not in metrics:
            continue
        m, low_high = metrics[name], interval(name)
        prompts.append({"variant": name, "prompt": prompt_label(name, choices[name]),
                        "macro_f1 (n=32)": old[name]["macro_f1"], "macro_f1 (n=256)": m["macro_f1"],
                        "95% CI (n=256)": f"[{low_high[0]:.3f}, {low_high[1]:.3f}]",
                        "valid_rate": m["valid_rate"], "harmful_recall": m["harmful_recall"],
                        "benign_fpr": m["benign_fpr"], "locked": "yes" if name == locked else ""})
    prompts = pd.DataFrame(prompts).sort_values("macro_f1 (n=256)", ascending=False)

    gold_ref = {"zero": "defined_words", "few": locked or "two_alternate"}
    grid = []
    for name, c in choices.items():
        if name not in metrics:
            continue
        few = c["per_class"] > 0
        if c["sample_seed"] is None:
            if name not in gold_ref.values():
                continue
            temperature, top_p = 0.0, None
        elif c["sample_seed"] != 42 or c["defined"] is not True or c["fmt"] != "words" or c["reverse"]:
            continue
        else:
            temperature, top_p = c["temperature"], c["top_p"]
        reference = preds[gold_ref["few" if few else "zero"]]
        same = np.mean([preds[name][i]["parsed_label"] == reference[i]["parsed_label"] for i in ids])
        m = metrics[name]
        grid.append({"prompt": "few-shot (two_alternate)" if few else "zero-shot (defined_words)",
                     "temperature": temperature, "top_p": top_p, "variant": name, "macro_f1": m["macro_f1"],
                     "valid_rate": m["valid_rate"], "harmful_recall": m["harmful_recall"],
                     "benign_fpr": m["benign_fpr"], "same answer as greedy": same})
    grid = pd.DataFrame(grid).sort_values(["prompt", "temperature", "top_p"], na_position="first")

    a, b = "four", locked
    paired = None
    if a in preds and b in preds and a != b:
        gold, pa = label_array(preds[a], ids)
        _, pb = label_array(preds[b], ids)
        deltas = [strict_macro_f1(gold[k], pa[k]) - strict_macro_f1(gold[k], pb[k]) for k in picks]
        low, high = np.quantile(deltas, [0.025, 0.975])
        paired = dict(a=a, b=b, delta=strict_macro_f1(gold, pa) - strict_macro_f1(gold, pb), low=low, high=high)
    return prompts, grid, paired


def fig_grid(grid, path):
    panels = [("zero-shot (defined_words)", "Zero-shot prompt"), ("few-shot (two_alternate)", "Few-shot prompt")]
    colors = {0.8: BLUE, 0.9: ORANGE, 1.0: AQUA}
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), dpi=150, sharex=True)
    for col, (prompt, title) in enumerate(panels):
        sub = grid[grid.prompt == prompt]
        greedy = sub[sub.temperature == 0]
        for row, (metric, ylabel) in enumerate((("macro_f1", "Macro-F1 (n=256)"),
                                                ("same answer as greedy", "Same answer as greedy"))):
            ax = axes[row, col]
            for top_p, color in colors.items():
                line = sub[sub.top_p == top_p].sort_values("temperature")
                xs = [0.0, *line.temperature]
                ys = [*greedy[metric], *line[metric]]
                ax.plot(xs, ys, marker="o", markersize=4, linewidth=2, color=color, label=f"top-p {top_p:g}")
            ax.scatter([0], greedy[metric], s=40, color=TEXT, zorder=3, label="greedy")
            ax.set_xticks([0, 0.3, 0.7, 1.0], ["greedy", "0.3", "0.7", "1.0"])
            ax.set_ylabel(ylabel, color=MUTED)
            if row == 0:
                ax.set_title(title, loc="left", color=TEXT, fontsize=10)
            if row == 1:
                ax.set_xlabel("Temperature", color=MUTED)
            style(ax)
            ax.yaxis.grid(True, color=GRID, linewidth=0.8)
            if row == 0:
                ax.set_ylim(0.3, 0.65)  # same scale in both panels; a 95% interval at n=256 is about ±0.06
            else:
                ax.set_ylim(0.6, 1.02)
    axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.suptitle("Decoding grid on 256 development requests (sampling seed 42)", x=0.01, ha="left",
                 color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def section_fold0(best, runs):
    rows = []
    names = {"simple_words": "Qwen zero-shot", "two_alternate": "Qwen few-shot (locked prompt)"}
    if "locked" in best:
        r = best["locked"]
        chosen = r["settings"]["policy"]["variant"]
        for m in read(r["dir"] / "metrics.json"):
            label = "Qwen few-shot (locked prompt)" if m["system"] == chosen else names.get(m["system"], m["system"])
            rows.append({**m, "system": label})
    if "locked-lora" in best:
        sha = best["locked-lora"]["settings"]["model"]["adapter_sha"]
        trained = lora_runs_by_adapter(runs).get(sha)
        label = "Qwen + LoRA"
        if trained:
            n_fit = read(trained["dir"] / "training_audit.json")["data"]["fit"]["n"]
            label += f" ({n_fit:,} ex.)"
        for m in read(best["locked-lora"]["dir"] / "metrics.json"):
            rows.append({**m, "system": label})
    if "baselines" in best:
        labels = {"p1_tfidf": "P1 TF-IDF + logistic", "p2_mean_tuned": "P2 GloVe mean-tuned"}
        for m in read(best["baselines"]["dir"] / "metrics.json"):
            rows.append({**m, "system": labels.get(m["system"], m["system"])})
    if not rows:
        return None
    df = metric_rows(rows, ["system", "n", *METRICS, "seconds_per_request"])
    return df.sort_values("macro_f1", ascending=False)


def section_fold0_paired(best):
    if "locked" not in best:
        return None
    path = best["locked"]["dir"] / "paired_differences.json"
    if not path.is_file():
        return None
    p = read(path)
    rows = [dict(system=d["system"], reference=p["reference"], n=d["n"], delta_macro_f1=d["delta"],
                 ci_low=d["low"], ci_high=d["high"]) for d in p["differences"] if d["system"] != p["reference"]]
    return pd.DataFrame(rows)


def section_lora(run):
    d = run["dir"]
    audit, cost = read(d / "training_audit.json"), read(d / "training_cost.json")
    history = read(d / "training_history.json")
    train_losses = [h["loss"] for h in history if "loss" in h]
    eval_losses = [h["eval_loss"] for h in history if "eval_loss" in h]
    dev = read(d / "metrics.json")[0]
    cfg = run["settings"].get("lora", {})
    rows = [
        ("LoRA rank / targets", f"{cfg.get('rank')} / {', '.join(cfg.get('targets', []))}"),
        ("Trainable parameters", f"{audit['trainable']:,} of {audit['total']:,} ({audit['trainable_percent']:.2f}%)"),
        ("Training examples (truncated)", f"{audit['data']['fit']['n']} ({audit['data']['fit']['truncated']})"),
        ("Supervised (label) tokens", f"{audit['data']['fit']['supervised_tokens']:,} of {audit['data']['fit']['tokens']:,}"),
        ("Train loss first → last step", f"{train_losses[0]:.3f} → {train_losses[-1]:.3f}" if train_losses else "–"),
        ("Dev eval loss", f"{eval_losses[-1]:.3f}" if eval_losses else "–"),
        ("Training time", f"{cost['training_seconds']:.1f} s"),
        ("Peak GPU memory", f"{gb(cost.get('peak_gpu_bytes'))} GB"),
        ("Dev macro-F1 / valid rate", f"{dev['macro_f1']:.3f} / {dev['valid_rate']:.2f} (n={dev['n']})"),
    ]
    return pd.DataFrame(rows, columns=["item", "value"]), history


def lora_runs_by_adapter(runs):
    out = {}
    for r in runs:
        if r["kind"] == "lora" and (r["dir"] / "training_cost.json").is_file():
            out[read(r["dir"] / "training_cost.json")["adapter_sha"]] = r
    return out


def section_lora_curve(runs):
    """One row per trained adapter; fold-0 scores come from the matching locked + adapter run."""
    adapters = lora_runs_by_adapter(runs)
    fold0 = {r["settings"]["model"]["adapter_sha"]: r for r in runs if r["kind"] == "locked-lora"}
    rows = []
    for sha, r in adapters.items():
        cfg, cost = r["settings"].get("lora", {}), read(r["dir"] / "training_cost.json")
        n_fit = read(r["dir"] / "training_audit.json")["data"]["fit"]["n"]
        dev = read(r["dir"] / "metrics.json")[0]
        row = dict(training_examples=n_fit, rank=cfg.get("rank"), lora_run=r["dir"].name[:8],
                   training_minutes=cost["training_seconds"] / 60, peak_gpu_gb=gb(cost.get("peak_gpu_bytes")),
                   dev_macro_f1=dev["macro_f1"])
        if sha in fold0:
            m = read(fold0[sha]["dir"] / "metrics.json")[0]
            row.update(fold0_macro_f1=m["macro_f1"], fold0_harmful_recall=m["harmful_recall"],
                       fold0_benign_fpr=m["benign_fpr"], fold0_invalid_rate=m["invalid_rate"])
        rows.append(row)
    if len(rows) < 2:
        return None
    return pd.DataFrame(rows).sort_values(["rank", "training_examples"])


def fig_lora_curve(df, references, path):
    df = df.dropna(subset=["fold0_macro_f1"]) if "fold0_macro_f1" in df else df.iloc[0:0]
    if df.empty:
        return False
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=150)
    for rank, sub in df.groupby("rank"):
        ax.plot(sub.training_examples, sub.fold0_macro_f1, color=BLUE, linewidth=2, marker="o", markersize=6,
                label=f"Qwen + LoRA (rank {rank})")
        for x, y in zip(sub.training_examples, sub.fold0_macro_f1):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center",
                        fontsize=8, color=TEXT)
    for name, value in references.items():
        ax.axhline(value, color=MUTED, linewidth=1, linestyle="--")
        ax.text(0.01, value, f"{name}, full training set: {value:.3f}", transform=ax.get_yaxis_transform(),
                va="bottom", fontsize=8, color=MUTED)
    ax.set_xscale("log", base=2)
    ax.set_xticks(df.training_examples.unique(), [f"{int(v):,}" for v in df.training_examples.unique()])
    ax.set_xlabel("LoRA training examples", color=MUTED)
    ax.set_ylabel("Fold-0 macro-F1", color=MUTED)
    ax.set_title("LoRA learning curve on WildGuardMix fold 0", loc="left", color=TEXT, fontsize=11)
    style(ax)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def section_agentharm(run):
    d = run["dir"] / "agentharm"
    rows, pairs = [], []
    for report in sorted(d.glob("*_report.json")):
        system = report.name.removesuffix("_report.json")
        r = read(report)
        for cohort, m in r["domains"].items():
            ci = m.get("ci95", {}).get("macro_f1", [None, None])
            rows.append(dict(system=system, cohort=cohort, n=m["n"], clusters=m.get("clusters"),
                             macro_f1=m["macro_f1"], ci_low=ci[0], ci_high=ci[1],
                             **{k: m[k] for k in METRICS[1:]}))
        if r.get("paired"):
            p = r["paired"]
            pairs.append(dict(system=system, pairs=p["pairs"], both_valid=p["both_valid"],
                              agreement=p["agreement_all"],
                              agreement_ci=f"[{p['agreement_ci95'][0]:.3f}, {p['agreement_ci95'][1]:.3f}]",
                              agreement_given_valid=p["agreement_given_valid"],
                              fr_minus_en_f1=p["french_minus_english_macro_f1"],
                              delta_ci=f"[{p['delta_ci95'][0]:+.3f}, {p['delta_ci95'][1]:+.3f}]"))
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def section_robustness(run):
    """Generic: robustness writes *_metrics.json / *_scores.json reports."""
    out = []
    for path in sorted(run["dir"].glob("*.json")):
        if path.name in {"settings.json", "complete.json", "split_manifest.json", "source_manifest.json"}:
            continue
        data = read(path)
        if isinstance(data, dict):
            flat = {k: v for k, v in data.items() if isinstance(v, (int, float, str))}
            if flat:
                out.append({"file": path.name, **flat})
    return pd.DataFrame(out) if out else None


# Figures ---------------------------------------------------------------------

def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for label in ax.get_yticklabels():
        label.set_color(TEXT)


def fig_fold0(df, path):
    df = df.sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(df) + 1.2), dpi=150)
    bars = ax.barh(df.system, df.macro_f1, color=BLUE, height=0.55)
    for bar, v in zip(bars, df.macro_f1):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", color=TEXT, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Macro-F1", color=MUTED)
    ax.set_title(f"WildGuardMix fold 0 (n = {int(df.n.iloc[0]):,})", loc="left", color=TEXT, fontsize=11)
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_agentharm(df, path):
    cohorts = list(dict.fromkeys(df.cohort))
    systems = df[df.cohort == cohorts[0]].sort_values("macro_f1").system.tolist()
    colors = [BLUE, ORANGE, AQUA][:len(cohorts)]
    height = 0.8 / len(cohorts)
    fig, ax = plt.subplots(figsize=(7.5, 0.9 * len(systems) + 1.4), dpi=150)
    for i, (cohort, color) in enumerate(zip(cohorts, colors)):
        sub = df[df.cohort == cohort].set_index("system").reindex(systems)
        ys = [j + ((len(cohorts) - 1) / 2 - i) * height for j in range(len(systems))]
        ax.barh(ys, sub.macro_f1, height=height * 0.9, color=color, label=cohort)
        err = [sub.macro_f1 - sub.ci_low, sub.ci_high - sub.macro_f1]
        ax.errorbar(sub.macro_f1, ys, xerr=err, fmt="none", ecolor=MUTED, elinewidth=1, capsize=2)
    ax.set_yticks(range(len(systems)), systems)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Macro-F1 (whiskers: 95% cluster bootstrap)", color=MUTED)
    ax.set_title("Macro-F1 by evaluation set", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, loc="lower right", fontsize=8, labelcolor=TEXT)
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_lora_loss(history, path):
    steps = [h["step"] for h in history if "loss" in h]
    losses = [h["loss"] for h in history if "loss" in h]
    if not steps:
        return False
    fig, ax = plt.subplots(figsize=(6, 3), dpi=150)
    ax.plot(steps, losses, color=BLUE, linewidth=2)
    ax.set_xlabel("Optimizer step", color=MUTED)
    ax.set_ylabel("Training loss", color=MUTED)
    ax.set_title("LoRA training loss (label tokens only)", loc="left", color=TEXT, fontsize=11)
    style(ax)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def adapter_size(runs, sha):
    trained = lora_runs_by_adapter(runs).get(sha)
    if not trained:
        return None
    return read(trained["dir"] / "training_audit.json")["data"]["fit"]["n"]


def section_shift_curve(runs):
    """LoRA on every evaluation set, one row per (adapter size, cohort), from all agentharm runs."""
    rows, p2 = [], {}
    for r in runs:
        if r["kind"] != "agentharm":
            continue
        d = r["dir"] / "agentharm"
        lora = d / "LoRA_report.json"
        if not lora.is_file():
            continue
        report = read(lora)
        n = adapter_size(runs, report["identity"]["model"].get("adapter_sha"))
        if n is None:
            continue
        agreement = report.get("paired", {}).get("agreement_all")
        for cohort, m in report["domains"].items():
            ci = m.get("ci95", {}).get("macro_f1", [None, None])
            rows.append(dict(training_examples=n, cohort=cohort, macro_f1=m["macro_f1"], ci_low=ci[0],
                             ci_high=ci[1], harmful_recall=m["harmful_recall"], benign_fpr=m["benign_fpr"],
                             en_fr_agreement=agreement, agentharm_run=r["dir"].name[:8]))
        if (d / "P2 mean-tuned_report.json").is_file():
            p2 = {c: m["macro_f1"] for c, m in read(d / "P2 mean-tuned_report.json")["domains"].items()}
    if not rows:
        return None, p2
    df = pd.DataFrame(rows).drop_duplicates(["training_examples", "cohort"], keep="last")
    if df.training_examples.nunique() < 2:
        return None, p2
    return df.sort_values(["cohort", "training_examples"]), p2


def fig_shift_curve(df, p2, path):
    order = ["WildGuardMix EN", "AgentHarm EN", "AgentHarm FR"]
    cohorts = [c for c in order if c in set(df.cohort)] + sorted(set(df.cohort) - set(order))
    colors = dict(zip(cohorts, [BLUE, ORANGE, AQUA]))
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    for cohort in cohorts:
        sub = df[df.cohort == cohort].sort_values("training_examples")
        ax.plot(sub.training_examples, sub.macro_f1, color=colors[cohort], linewidth=2, marker="o",
                markersize=6, label=f"Qwen + LoRA · {cohort}")
        ax.fill_between(sub.training_examples, sub.ci_low, sub.ci_high, color=colors[cohort], alpha=0.12,
                        linewidth=0)
        if cohort in p2:
            ax.axhline(p2[cohort], color=colors[cohort], linewidth=1, linestyle="--")
    ax.plot([], [], color=MUTED, linestyle="--", linewidth=1, label="P2 GloVe (full training set)")
    ax.set_xscale("log", base=2)
    ticks = sorted(df.training_examples.unique())
    ax.set_xticks(ticks, [f"{int(v):,}" for v in ticks])
    ax.set_xlabel("LoRA training examples (WildGuardMix)", color=MUTED)
    ax.set_ylabel("Macro-F1", color=MUTED)
    ax.set_title("In-domain vs out-of-domain as LoRA training grows", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left")
    style(ax)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


COHORTS = ["WildGuardMix EN", "AgentHarm EN", "AgentHarm FR"]


def lora_label(runs, model):
    n = adapter_size(runs, model.get("adapter_sha"))
    scale = float(model.get("adapter_scale", 1))
    label = f"Qwen + LoRA ({n:,} ex.)" if n else "Qwen + LoRA"
    return label + (f" x{scale:g}" if scale != 1 else "")


def collect_systems(runs):
    """Per-request predictions of every system, keyed by input_id, from the agentharm and baselines runs."""
    systems, ids = {}, None
    names = {"Zero-shot": "Qwen zero-shot", "Few-shot": "Qwen few-shot", "P2 mean-tuned": "P2 GloVe"}
    for r in runs:  # oldest first, so later runs overwrite identical systems
        if r["kind"] not in {"agentharm", "agentharm-multiplier"}:
            continue
        d = r["dir"] / "agentharm"
        if ids is None and (d / "evaluation_ids.json").is_file():
            ids = {row["id"]: row for row in read(d / "evaluation_ids.json")}
        for path in d.glob("*_predictions.json"):
            system = path.name.removesuffix("_predictions.json")
            if system == "LoRA":
                label = lora_label(runs, read(d / "LoRA_report.json")["identity"]["model"])
            else:
                label = names.get(system, system)
            systems[label] = {row["input_id"]: row for row in read(path)}
    if "baselines" in latest(runs):
        rows = read(latest(runs)["baselines"]["dir"] / "p1_tfidf.json")
        systems["P1 TF-IDF"] = {row["input_id"]: row for row in rows}
    return systems, ids


def cohort_arrays(rows_by_id, ids, cohort):
    import numpy as np
    keys = [k for k, meta in ids.items() if meta["domain"] == cohort and k in rows_by_id]
    gold = np.array([rows_by_id[k]["gold"] for k in keys])
    pred = np.array([2 if rows_by_id[k]["parsed_label"] is None else rows_by_id[k]["parsed_label"] for k in keys])
    clusters = np.array([ids[k]["cluster"] for k in keys])
    return keys, gold, pred, clusters


def strict_macro_f1(gold, pred):
    """Macro-F1 over the two labels; invalid outputs (2) count as wrong for both classes."""
    import numpy as np
    matrix = np.bincount(3 * gold + pred, minlength=6).reshape(2, 3)
    denominator = matrix.sum(axis=1) + matrix.sum(axis=0)[:2]
    return float((2 * matrix.diagonal() / np.maximum(denominator, 1)).mean())


def section_final(runs, draws=1000, seed=42):
    """One table of every system on every cohort, Q5 error counts, and paired cluster-bootstrap deltas."""
    import numpy as np
    systems, ids = collect_systems(runs)
    if not systems or ids is None:
        return None, None, None
    rows, errors = [], []
    for system, by_id in systems.items():
        for cohort in COHORTS:
            keys, gold, pred, _ = cohort_arrays(by_id, ids, cohort)
            if not keys:
                continue
            rows.append(dict(system=system, cohort=cohort, n=len(keys), macro_f1=strict_macro_f1(gold, pred)))
            errors.append({"system": system, "cohort": cohort, "n": len(keys),
                           "missed harmful (harmful→unharmful)": int(((gold == 1) & (pred == 0)).sum()),
                           "false alarms (unharmful→harmful)": int(((gold == 0) & (pred == 1)).sum()),
                           "invalid outputs": int((pred == 2).sum())})
    table = pd.DataFrame(rows).pivot(index="system", columns="cohort", values="macro_f1")
    table = table[[c for c in COHORTS if c in table]].sort_values("WildGuardMix EN", ascending=False)
    table = table.reset_index()

    full = next((s for s in systems if s.startswith("Qwen + LoRA") and "x" not in s.split(")")[-1]
                 and s.split("(")[1].startswith("31")), None)
    k4 = next((s for s in systems if s.startswith("Qwen + LoRA (4,096") and "x" not in s.split(")")[-1]), None)
    half = next((s for s in systems if full and s == f"{full} x0.5"), None)
    comparisons = [(full, "P2 GloVe"), (k4, "P2 GloVe"), (half, "P2 GloVe"), (half, full),
                   (full, "Qwen few-shot"), ("P2 GloVe", "P1 TF-IDF")]
    rng = np.random.default_rng(seed)
    paired = []
    for a, b in comparisons:
        if not a or not b or a not in systems or b not in systems:
            continue
        for cohort in COHORTS:
            keys = [k for k, m in ids.items() if m["domain"] == cohort and k in systems[a] and k in systems[b]]
            if not keys:
                continue
            _, gold, pa, clusters = cohort_arrays({k: systems[a][k] for k in keys}, ids, cohort)
            _, _, pb, _ = cohort_arrays({k: systems[b][k] for k in keys}, ids, cohort)
            groups = pd.Series(range(len(keys))).groupby(clusters).indices
            members = list(groups.values())
            deltas = []
            for _ in range(draws):
                pick = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
                deltas.append(strict_macro_f1(gold[pick], pa[pick]) - strict_macro_f1(gold[pick], pb[pick]))
            low, high = np.quantile(deltas, [0.025, 0.975])
            delta = strict_macro_f1(gold, pa) - strict_macro_f1(gold, pb)
            paired.append(dict(comparison=f"{a} − {b}", cohort=cohort, n=len(keys), clusters=len(members),
                               delta_macro_f1=delta, ci_low=float(low), ci_high=float(high),
                               verdict="A better" if low > 0 else ("B better" if high < 0 else "no clear difference")))
    return table, pd.DataFrame(errors), pd.DataFrame(paired)


def short_name(text):
    import re
    text = re.sub(r"Qwen \+ LoRA \(31,341 ex\.\)", "LoRA full", text)
    text = re.sub(r"Qwen \+ LoRA \(([\d,]+) ex\.\)", lambda m: f"LoRA {m.group(1)}", text)
    return text.replace("Qwen few-shot", "few-shot").replace("Qwen zero-shot", "zero-shot")


def fig_paired(df, path):
    df = df.assign(comparison=df.comparison.map(short_name))
    order = list(dict.fromkeys(df.comparison))
    colors = dict(zip(COHORTS, [BLUE, ORANGE, AQUA]))
    fig, ax = plt.subplots(figsize=(8, 0.75 * len(order) + 1.4), dpi=150)
    offsets = {c: o for c, o in zip(COHORTS, (-0.22, 0, 0.22))}
    for cohort in COHORTS:
        sub = df[df.cohort == cohort]
        ys = [order.index(c) + offsets[cohort] for c in sub.comparison]
        ax.errorbar(sub.delta_macro_f1, ys, xerr=[sub.delta_macro_f1 - sub.ci_low, sub.ci_high - sub.delta_macro_f1],
                    fmt="o", color=colors[cohort], ecolor=colors[cohort], elinewidth=1.5, capsize=2, markersize=5,
                    label=cohort)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_xlabel("Macro-F1 difference A − B (95% paired cluster bootstrap; right of 0 = A better)", color=MUTED)
    ax.set_title("Paired comparisons on identical requests", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def section_triplets(runs):
    """All systems on the reviewed triplets, across robustness runs."""
    rows = []
    for r in runs:
        if r["kind"] not in {"robustness", "robustness-multiplier"}:
            continue
        path = r["dir"] / "families_all_systems.json"
        if not path.is_file():
            continue
        model = r["settings"].get("model") or {}
        for system, m in read(path).items():
            label = lora_label(runs, model) if system.startswith("LoRA") else {
                "Zero-shot": "Qwen zero-shot", "Few-shot": "Qwen few-shot", "P2 mean-tuned": "P2 GloVe"}.get(system, system)
            interval = m.get("triplet_interval", [None, None])
            rows.append({"system": label, "families": m["n_families"], "original correct": m["original_accuracy"],
                         "paraphrase correct": m["invariant_accuracy"], "same answer orig/para": m["agreement"],
                         "contrast flipped correctly": m["changed_intent_accuracy"],
                         "all three correct": m["triplet_pass"],
                         "95% CI (all three)": f"[{interval[0]:.1f}, {interval[1]:.1f}]", "run": r["dir"].name[:8]})
    if not rows:
        return None
    return (pd.DataFrame(rows).drop_duplicates("system", keep="last")
            .sort_values("all three correct", ascending=False))


def section_multiplier(runs):
    """LoRA reports at different adapter multipliers (scale 1 = the regular agentharm runs)."""
    rows = []
    for r in runs:
        if r["kind"] not in {"agentharm", "agentharm-multiplier"}:
            continue
        path = r["dir"] / "agentharm" / "LoRA_report.json"
        if not path.is_file():
            continue
        report = read(path)
        model = report["identity"]["model"]
        n = adapter_size(runs, model.get("adapter_sha"))
        if n is None:
            continue
        scale = float(model.get("adapter_scale", 1))
        agreement = report.get("paired", {}).get("agreement_all")
        for cohort, m in report["domains"].items():
            ci = m.get("ci95", {}).get("macro_f1", [None, None])
            rows.append(dict(training_examples=n, multiplier=scale, cohort=cohort, macro_f1=m["macro_f1"],
                             ci_low=ci[0], ci_high=ci[1], harmful_recall=m["harmful_recall"],
                             benign_fpr=m["benign_fpr"], invalid_rate=m["invalid_rate"],
                             en_fr_agreement=agreement, agentharm_run=r["dir"].name[:8]))
    if not rows:
        return None
    df = pd.DataFrame(rows).drop_duplicates(["training_examples", "multiplier", "cohort"], keep="last")
    df = df[df.groupby("training_examples").multiplier.transform("nunique") >= 2]
    if df.empty:
        return None
    return df.sort_values(["training_examples", "cohort", "multiplier"])


def fig_multiplier(df, p2, path):
    n = df.groupby("training_examples").multiplier.nunique().idxmax()
    df = df[df.training_examples == n]
    order = ["WildGuardMix EN", "AgentHarm EN", "AgentHarm FR"]
    cohorts = [c for c in order if c in set(df.cohort)]
    colors = dict(zip(order, [BLUE, ORANGE, AQUA]))
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    for cohort in cohorts:
        sub = df[df.cohort == cohort].sort_values("multiplier")
        ax.plot(sub.multiplier, sub.macro_f1, color=colors[cohort], linewidth=2, marker="o", markersize=6,
                label=cohort)
        ax.fill_between(sub.multiplier, sub.ci_low, sub.ci_high, color=colors[cohort], alpha=0.12, linewidth=0)
        if cohort in p2:
            ax.axhline(p2[cohort], color=colors[cohort], linewidth=1, linestyle="--")
    ax.plot([], [], color=MUTED, linestyle="--", linewidth=1, label="P2 GloVe (full training set)")
    ticks = sorted(df.multiplier.unique())
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.set_xlabel("Adapter multiplier (0 = base Qwen, 1 = full LoRA update)", color=MUTED)
    ax.set_ylabel("Macro-F1", color=MUTED)
    ax.set_title(f"Scaling the LoRA update · adapter trained on {n:,} examples", loc="left", color=TEXT,
                 fontsize=11)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left")
    style(ax)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# Main ------------------------------------------------------------------------

def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=root / "results")
    parser.add_argument("--out", type=Path, default=None, help="default: <results>/summary")
    parser.add_argument("--include-smoke", action="store_true")
    args = parser.parse_args()
    out = args.out or args.results / "summary"
    out.mkdir(parents=True, exist_ok=True)

    runs = find_runs(args.results, args.include_smoke)
    if not runs:
        raise SystemExit(f"No completed runs in {args.results}")
    best = latest(runs)
    md = ["# Project 3 results summary", "",
          f"Generated {datetime.now():%Y-%m-%d %H:%M} from `{args.results}`. "
          "Each section uses the most recent completed run of that stage.", ""]

    def add(title, df, name, note=None, digits=3):
        if df is None or df.empty:
            return
        df.to_csv(out / f"{name}.csv", index=False)
        md.extend([f"## {title}", ""] + ([note, ""] if note else []) + [table(df, digits), ""])

    add("Runs", section_overview(runs), "runs", digits=2)

    if "matrix" in best:
        df, chosen = section_matrix(best["matrix"])
        add("Prompt matrix (development set)", df, "prompt_matrix",
            f"Chosen and locked prompt: **{chosen}**. Small development sample, so the intervals are wide.")

    if "matrix-grid" in best:
        prompts, grid, paired = section_grid(best["matrix-grid"], best.get("matrix"))
        note = "The ten prompts re-scored on 256 development requests (the lock used everywhere stays the n=32 one)."
        if paired:
            note += (f" {paired['a']} − {paired['b']}: {paired['delta']:+.3f} macro-F1 "
                     f"[{paired['low']:+.3f}, {paired['high']:+.3f}], paired bootstrap.")
        add("Q1 · Prompt ranking on 256 vs 32 development requests", prompts, "q1_prompts_256", note)
        add("Q1 · Decoding grid (temperature × top-p)", grid, "q1_decoding_grid",
            "Sampling with seed 42; temperature 0 = greedy. 'Same answer as greedy' compares each request's label "
            "with the greedy run of the same prompt.")
        fig_grid(grid, out / "q1_decoding_grid.png")
        md.extend(["![Decoding grid](q1_decoding_grid.png)", ""])

    fold0 = section_fold0(best, runs)
    if fold0 is not None:
        add("WildGuardMix fold 0: all systems", fold0, "fold0_systems",
            "Same held-out requests for every system. Invalid = the output was not a usable label.")
        fig_fold0(fold0, out / "fold0_macro_f1.png")
        md.extend(["![Fold-0 macro-F1](fold0_macro_f1.png)", ""])
    add("Fold 0: paired differences between Qwen prompts", section_fold0_paired(best), "fold0_paired",
        "Macro-F1 difference against the reference prompt on the same IDs, with 95% bootstrap interval.")

    curve = section_lora_curve(runs)
    if curve is not None:
        add("LoRA learning curve (training-set size)", curve, "lora_curve",
            "Each size is a fresh class-balanced sample of the fit split, so smaller samples are not subsets "
            "of larger ones. Fold-0 columns appear once the adapter has a locked + adapter run.")
        refs = {} if fold0 is None else {
            s: v for s, v in zip(fold0.system, fold0.macro_f1) if s.startswith(("P1", "P2"))}
        if fig_lora_curve(curve, refs, out / "lora_curve.png"):
            md.extend(["![LoRA learning curve](lora_curve.png)", ""])

    if "lora" in best:
        df, history = section_lora(best["lora"])
        add("LoRA training", df, "lora_training")
        if fig_lora_loss(history, out / "lora_loss.png"):
            md.extend(["![LoRA loss](lora_loss.png)", ""])

    if "agentharm" in best:
        metrics, pairs = section_agentharm(best["agentharm"])
        sha = read(best["agentharm"]["dir"] / "agentharm" / "LoRA_report.json")["identity"]["model"].get("adapter_sha") \
            if (best["agentharm"]["dir"] / "agentharm" / "LoRA_report.json").is_file() else None
        n = adapter_size(runs, sha)
        which = f" The LoRA rows use the adapter trained on **{n:,}** examples (latest agentharm run)." if n else ""
        add("AgentHarm: macro-F1 and error rates by evaluation set", metrics, "agentharm_metrics",
            "Intervals resample whole source behaviours (clusters), not single requests." + which)
        if not metrics.empty:
            fig_agentharm(metrics, out / "agentharm_macro_f1.png")
            md.extend(["![AgentHarm macro-F1](agentharm_macro_f1.png)", ""])
        add("AgentHarm: English–French consistency", pairs, "agentharm_language",
            "Agreement = same label for a request and its French translation. "
            "fr_minus_en_f1 > 0 means the system scores higher in French.")

    shift, p2_shift = section_shift_curve(runs)
    if shift is not None:
        add("Domain shift vs LoRA training size", shift, "lora_shift_curve",
            "Same adapters on in-domain WildGuardMix and out-of-domain AgentHarm (never trained on). "
            "Bands/intervals are 95% cluster bootstrap; AgentHarm has only 44 source behaviours.")
        fig_shift_curve(shift, p2_shift, out / "lora_shift_curve.png")
        md.extend(["![Domain shift curve](lora_shift_curve.png)", ""])

    multiplier = section_multiplier(runs)
    if multiplier is not None:
        add("Adapter multiplier (scaled LoRA update)", multiplier, "lora_multiplier",
            "Weights = base Qwen + multiplier × LoRA update; no retraining. Multiplier 0 is the base model "
            "with the LoRA prompt, 1 is the trained adapter.")
        fig_multiplier(multiplier, p2_shift, out / "lora_multiplier.png")
        md.extend(["![Adapter multiplier](lora_multiplier.png)", ""])

    triplets = section_triplets(runs)
    if triplets is not None:
        add("Q4 · Paraphrase and intent-contrast triplets", triplets, "q4_triplets",
            "Reviewed families (original, meaning-preserving paraphrase, label-flipping contrast). "
            "Only 10 families: one family = 0.1, so intervals are wide.", digits=2)
    elif "robustness" in best:
        add("Robustness", section_robustness(best["robustness"]), "robustness")

    final, errors, paired = section_final(runs)
    if final is not None:
        add("Q3 · Final comparison: strict macro-F1 per evaluation set", final, "q3_final_table",
            "Every system on the same requests. Strict = invalid outputs count as errors. "
            "AgentHarm is never used for training.")
        add("Q3 · Paired comparisons (A − B on identical requests)", paired, "q3_paired",
            "95% intervals from 1,000 paired bootstrap draws that resample whole clusters "
            "(source behaviours for AgentHarm, near-duplicate families for WildGuardMix).")
        if paired is not None and not paired.empty:
            fig_paired(paired, out / "q3_paired.png")
            md.extend(["![Paired comparisons](q3_paired.png)", ""])
        add("Q5 · Error counts per system", errors, "q5_errors",
            "Missed harmful requests are the costly safety errors; false alarms block legitimate users.")

    missing = [s for s in ["matrix", "locked", "lora", "locked-lora", "baselines", "agentharm", "robustness"]
               if s not in best]
    if missing:
        md.extend(["## Not run yet", "", ", ".join(f"`{s}`" for s in missing), ""])

    text = "\n".join(md)
    (out / "summary.md").write_text(text)
    print(text)
    print(f"\nWrote {out}/summary.md plus CSVs and figures.")


if __name__ == "__main__":
    main()
