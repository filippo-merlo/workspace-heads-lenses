"""Report for the rank-cutoff editing variant, from the saved records only.

Reads ``results/stage4_rank/edit_{lens}.jsonl`` (written by
``scripts/stage4_edit.py --rank-cutoffs``) and writes ``results/stage4_rank/report.json``
and ``results/stage4_rank/tables.md``.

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

from stage4_report import LABELS, TASKS, counts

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
                        c |= {"median_heads": statistics.median(heads), "min_heads": min(heads),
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
    print("\n".join(lines))


if __name__ == "__main__":
    main()
