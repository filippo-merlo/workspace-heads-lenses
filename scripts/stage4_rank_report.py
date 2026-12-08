"""Report for the rank-cutoff editing variant, from the saved records only.

Reads ``results/stage4_rank/edit_{lens}.jsonl`` (written by
``scripts/stage4_edit.py --rank-cutoffs``) and writes ``results/stage4_rank/report.json``
and ``results/stage4_rank/tables.md``, and ``results/stage4_rank/fig_rank_cutoff.{pdf,png}``:
success against the mean number of edited heads, one point per cutoff, beside the
fixed-count curve of the main run (``results/stage4/report.json``).

Counting follows ``scripts/stage4_report.py``: a trial counts when it was not dropped and
the clean answer is the top word; it succeeds when the success answer becomes the top
word. Verbal report keeps only the categories whose clean answer is one of the category's
own candidates. A trial in which no head passes the cutoff runs unedited and counts as a
failure; the number of such trials is reported.

Usage: python scripts/stage4_rank_report.py
"""

from __future__ import annotations

import json
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from stage4_report import LABELS, STYLE, TASKS, counts  # noqa: E402

from whlens.config import REPO_ROOT, load_config
from whlens.items import ITEMS_DIR
from whlens.lenses import LENS_NAMES

VARIANTS = {"verbal_report": ["main", "unrelated"], "replacement": ["main", "answer", "unrelated"]}


def main() -> None:
    config = load_config()
    cutoffs, alphas = config["editing"]["rank_cutoffs"], config["editing"]["rank_cutoff_alphas"]
    results = REPO_ROOT / "results" / "stage4_rank"
    rows = {lens: [json.loads(line) for line in (results / f"edit_{lens}.jsonl").open()] for lens in LENS_NAMES}

    members = {c: {w.lower() for w in words}
               for c, words in json.loads((ITEMS_DIR / "verbal-report.json").read_text())["candidates"].items()}
    answers = {r["item"]: r["selection_concept"] for r in rows["logit"] if r["task"] == "verbal_report"}
    kept = {c for c, a in answers.items() if a.lower() in members[c]}
    for lens in LENS_NAMES:
        rows[lens] = [r for r in rows[lens] if r["task"] != "verbal_report" or r["item"] in kept]

    report: dict = {"kept_categories": sorted(kept), "cutoffs": cutoffs, "alphas": alphas, "editing": {}}
    for lens in LENS_NAMES:
        out = report["editing"][lens] = {}
        for task, variants in VARIANTS.items():
            for alpha in alphas:
                for k in cutoffs:
                    for variant in variants:
                        c = counts(rows[lens], task=task, variant=variant, alpha=alpha, rank_cutoff=k)
                        chosen = [r for r in rows[lens] if not r["dropped"] and r["eligible"] and r["task"] == task
                                  and r["variant"] == variant and r["alpha"] == alpha and r["rank_cutoff"] == k]
                        heads = [r["n_heads"] for r in chosen]
                        edited = [r["edit_norm"] for r in chosen if r["n_heads"] > 0]
                        c |= {"median_heads": statistics.median(heads), "mean_heads": statistics.mean(heads), "min_heads": min(heads),
                              "max_heads": max(heads), "no_head_trials": sum(h == 0 for h in heads),
                              "mean_edit_norm_edited": sum(edited) / len(edited) if edited else None}
                        out[f"{task}/{variant}/a{alpha:g}/k{k}"] = c
    (results / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")

    ed = report["editing"]
    lines = ["# Rank-cutoff editing\n",
             f"Heads: every head in blocks {config['editing']['band_first']}–{config['editing']['band_last']} whose "
             "readout ranks the source concept at or above the cutoff k. Successes out of counted trials; heads = "
             "median [min–max] edited heads per trial; none = trials with no head at the cutoff (unedited, counted "
             "as failures); size = mean edit size over trials with at least one head.\n"]
    for task in VARIANTS:
        for alpha in alphas:
            n = ed["logit"][f"{task}/main/a{alpha:g}/k{cutoffs[0]}"]["n"]
            lines += [f"\n## {TASKS[task]}, alpha = {alpha:g} (of {n})\n",
                      "| Lens | k | Success | Heads | None | Size | " +
                      " | ".join(v.capitalize() for v in VARIANTS[task][1:]) + " |",
                      "|---|---:|---:|---|---:|---:|" + "---:|" * (len(VARIANTS[task]) - 1)]
            for lens in LENS_NAMES:
                for k in cutoffs:
                    m = ed[lens][f"{task}/main/a{alpha:g}/k{k}"]
                    size = "–" if m["mean_edit_norm_edited"] is None else f"{m['mean_edit_norm_edited']:.2f}"
                    controls = [str(ed[lens][f"{task}/{v}/a{alpha:g}/k{k}"]["hits"]) for v in VARIANTS[task][1:]]
                    lines.append(f"| {LABELS[lens]} | {k} | {m['hits']} | {m['median_heads']:g} "
                                 f"[{m['min_heads']}–{m['max_heads']}] | {m['no_head_trials']} | {size} | "
                                 + " | ".join(controls) + " |")
    (results / "tables.md").write_text("\n".join(lines) + "\n")
    figure(report, config, results)
    print("\n".join(lines))


def figure(report: dict, config: dict, results) -> None:
    """Success against mean edited heads: rank cutoffs (solid) and the main run's fixed counts (faint)."""
    main_run = json.loads((REPO_ROOT / "results" / "stage4" / "report.json").read_text())["editing"]
    head_counts, n_main = config["editing"]["head_counts_curve"], config["editing"]["n_heads"]
    ed, cutoffs = report["editing"], report["cutoffs"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True, sharey="row")
    for row, task in enumerate(TASKS):
        for col, alpha in enumerate(report["alphas"]):
            ax = axes[row, col]
            for lens in LENS_NAMES:
                color, style = STYLE[lens]
                cells = [ed[lens][f"{task}/main/a{alpha:g}/k{k}"] for k in cutoffs]
                ax.plot([c["mean_heads"] for c in cells], [100 * c["rate"] for c in cells], color=color,
                        linestyle=style, linewidth=2, marker="o", markersize=4, label=LABELS[lens])
                if alpha == 1:
                    curve = main_run[lens][f"{task}/curve"]
                    ax.plot(head_counts, [100 * curve[str(n)]["rate"] for n in head_counts], color=color,
                            linestyle=style, linewidth=1, alpha=0.35)
                else:
                    ax.plot([n_main], [100 * main_run[lens][f"{task}/main/alpha2"]["rate"]], color=color,
                            marker="s", markersize=5, alpha=0.5, linestyle="none")
            ax.set_xscale("log", base=2)
            ax.set_xticks([1, 4, 16, 64], ["1", "4", "16", "64"])
            n = ed["logit"][f"{task}/main/a{alpha:g}/k{cutoffs[0]}"]["n"]
            ax.set_title(f"{TASKS[task]}, $\\alpha = {alpha:g}$ ({n} trials)", fontsize=9)
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        axes[row, 0].set_ylabel("Success (%)")
    for ax in axes[1]:
        ax.set_xlabel("Edited heads (mean per trial)")
    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=7, handlelength=3.5)
    fig.text(0.5, 0.005, "Bold: rank cutoff k = 1, 5, 10, 50, 100, 500 (left to right). Faint lines (alpha 1) and "
             "squares (alpha 2): fixed head counts of the main run.", ha="center", fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(results / "fig_rank_cutoff.pdf")
    fig.savefig(results / "fig_rank_cutoff.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
