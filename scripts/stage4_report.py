"""Stage 4 report: tables and figures from the saved records only.

Reads ``results/stage4/read.json`` and ``results/stage4/edit_{lens}.jsonl`` and writes
``results/stage4/report.json``, ``results/stage4/tables.md``, the two figures in
``paper/figures`` and the bodies of the paper's tables in ``paper/tables`` (one
``tabular`` per file; captions live in the paper). A trial counts when it was not dropped and the clean answer is the top
word; it succeeds when the success answer becomes the top word.

Verbal report keeps only the categories whose clean answer (the source concept) is one of
that category's own candidates, ignoring case. With the raw prompt, some categories are
answered with a word that is not a member (such as "what"), and swapping that word out
does not test a concept; those categories are listed in ``report.json`` and left out.

Usage: python scripts/stage4_report.py
"""

from __future__ import annotations

import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from whlens.config import REPO_ROOT, load_config  # noqa: E402
from whlens.items import ITEMS_DIR  # noqa: E402
from whlens.lenses import LENS_NAMES  # noqa: E402

LABELS = {"logit": "Logit", "j_pre": "J-pre", "j_post": "J-post", "r_pre": "R-pre", "r_post": "R-post",
          "jpp_post": "J++-post"}
# Hue = backward rule, line style = fit point; Logit is a neutral reference line.
STYLE = {"logit": ("#3a3a3a", ":"), "j_pre": ("#257de0", "--"), "j_post": ("#257de0", "-"),
         "r_pre": ("#f47230", "--"), "r_post": ("#f47230", "-"), "jpp_post": ("#00b894", "-")}
TASKS = {"verbal_report": "Verbal report", "replacement": "Intermediate replacement"}


def counts(rows, **match) -> dict:
    chosen = [r for r in rows if not r["dropped"] and r["eligible"] and all(r[k] == v for k, v in match.items())]
    hits = sum(r["success_word_rank"] == 1 for r in chosen)
    norms = [r["edit_norm"] for r in chosen]
    return {"hits": hits, "n": len(chosen), "rate": hits / len(chosen) if chosen else None,
            "mean_edit_norm": sum(norms) / len(norms) if norms else None,
            "n_distinct_top_words": len(Counter(r["edited_top_word"] for r in chosen)),
            "most_common_top_word": Counter(r["edited_top_word"] for r in chosen).most_common(1)}


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}"


def same_n(values: list[int]) -> int:
    """Every lens is scored on the same trials, so the counts of trials must agree."""
    if len(set(values)) != 1:
        raise ValueError(f"lenses were scored on different numbers of trials: {values}")
    return values[0]


def tabular(columns: str, header: list[str], rows: list[list[str]]) -> str:
    lines = [f"\\begin{{tabular}}{{{columns}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(row) + " \\\\" for row in rows]
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def write_latex_tables(report: dict, config: dict, out_dir) -> None:
    """Table bodies for the paper, from ``report`` only."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rd, ed = report["reading"], report["editing"]
    n_heads, curve_counts = config["editing"]["n_heads"], config["editing"]["head_counts_curve"]
    sets = config["items"]["reading_sets"]
    hits = lambda c: str(c["hits"])  # noqa: E731
    n_vr = same_n([ed[lens]["verbal_report/main"]["n"] for lens in LENS_NAMES])
    n_ir = same_n([ed[lens]["replacement/main"]["n"] for lens in LENS_NAMES])
    tables = {
        "main": tabular("@{}lrrrrrr@{}",
                        ["Lens", "Pass@1 (\\%)", "Chance (\\%)", f"VR (of {n_vr})", f"IR (of {n_ir})", "Size VR", "Size IR"],
                        [[LABELS[l], pct(rd[l]["pass1"]["macro"]), pct(rd[l]["chance"]["macro"]),
                          hits(ed[l]["verbal_report/main"]), hits(ed[l]["replacement/main"]),
                          f"{ed[l]['verbal_report/main']['mean_edit_norm']:.2f}", f"{ed[l]['replacement/main']['mean_edit_norm']:.2f}"]
                         for l in LENS_NAMES]),
        "controls": tabular("@{}lrrr@{}",
                            ["Lens", f"IR answer swap (of {n_ir})", f"IR unrelated (of {n_ir})", f"VR unrelated (of {n_vr})"],
                            [[LABELS[l], hits(ed[l]["replacement/answer"]), hits(ed[l]["replacement/unrelated"]),
                              hits(ed[l]["verbal_report/unrelated"])] for l in LENS_NAMES]),
        "alpha2": tabular("@{}lrrrr@{}",
                          ["Lens", f"VR (of {n_vr})", f"IR (of {n_ir})", "Size VR", "Size IR"],
                          [[LABELS[l], hits(ed[l]["verbal_report/main/alpha2"]), hits(ed[l]["replacement/main/alpha2"]),
                            f"{ed[l]['verbal_report/main/alpha2']['mean_edit_norm']:.2f}",
                            f"{ed[l]['replacement/main/alpha2']['mean_edit_norm']:.2f}"] for l in LENS_NAMES]),
        "per_set": tabular("@{}l" + "r" * len(sets) + "@{}",
                           ["Lens"] + [f"{s} (of {same_n([rd[l]['pass1'][s]['n'] for l in LENS_NAMES])})" for s in sets],
                           [[LABELS[l]] + [str(rd[l]["pass1"][s]["hits"]) for s in sets] for l in LENS_NAMES]),
        "head_types": tabular("@{}lrrrr@{}",
                              ["Lens", "All heads", "DeltaNet only", "Attention only", "Attention share of edited heads"],
                              [[LABELS[l], pct(rd[l]["pass1"]["macro"]), pct(rd[l]["deltanet_only"]["macro"]),
                                pct(rd[l]["attention_only"]["macro"]), pct(ed[l]["share_attention_heads_edited"])]
                               for l in LENS_NAMES]),
        "splits": tabular("@{}l" + "r" * len(rd[LENS_NAMES[0]]["splits"]) + "@{}",
                          ["Lens"] + [f"Split {s}" for s in rd[LENS_NAMES[0]]["splits"]],
                          [[LABELS[l]] + [pct(v) for v in rd[l]["splits"].values()] for l in LENS_NAMES]),
        "curve": tabular("@{}ll" + "r" * len(curve_counts) + "@{}",
                         ["Lens", "Task"] + [str(n) for n in curve_counts],
                         [[LABELS[l], task] + [hits(ed[l][f"{key}/curve"][n]) for n in curve_counts]
                          for l in LENS_NAMES for key, task in (("verbal_report", "VR"), ("replacement", "IR"))]),
    }
    if n_heads not in curve_counts:
        raise ValueError("the main head count must be on the curve")
    for name, body in tables.items():
        (out_dir / f"{name}.tex").write_text(body)


def main() -> None:
    config = load_config()
    edit_config = config["editing"]
    results = REPO_ROOT / "results" / "stage4"
    figures = REPO_ROOT / "paper" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    read = json.loads((results / "read.json").read_text())
    main_split = read["splits"][str(config["items"]["split_seeds"][0])]
    edits = {lens: [json.loads(line) for line in open(results / f"edit_{lens}.jsonl")] for lens in LENS_NAMES}
    members = {c: {w.lower() for w in words}
               for c, words in json.loads((ITEMS_DIR / "verbal-report.json").read_text())["candidates"].items()}
    answers = {r["item"]: r["selection_concept"] for r in edits[LENS_NAMES[0]] if r["task"] == "verbal_report"}
    for lens in LENS_NAMES:  # the answer depends only on the clean pass, so it is the same for every lens
        assert {r["item"]: r["selection_concept"] for r in edits[lens] if r["task"] == "verbal_report"} == answers
    kept = sorted(c for c, a in answers.items() if a.lower() in members[c])
    left_out = {c: a for c, a in sorted(answers.items()) if c not in kept}
    edits = {lens: [r for r in rows if r["task"] != "verbal_report" or r["item"] in kept] for lens, rows in edits.items()}
    n_main, alpha = edit_config["n_heads"], edit_config["alpha"]

    report = {"reading": {}, "editing": {},
              "verbal_report_categories": {"kept": {c: answers[c] for c in kept}, "left_out": left_out}}
    for lens in LENS_NAMES:
        r = main_split[lens]
        report["reading"][lens] = {k: r[k] for k in ("pass1", "chance", "deltanet_only", "attention_only")}
        report["reading"][lens]["per_block"] = r["per_block_pass1_macro"]
        report["reading"][lens]["splits"] = {s: read["splits"][s][lens]["pass1"]["macro"] for s in read["splits"]}
        rows = edits[lens]
        e = {}
        for task in TASKS:
            variants = ["main", "unrelated"] + (["answer"] if task == "replacement" else [])
            for variant in variants:
                e[f"{task}/{variant}"] = counts(rows, task=task, variant=variant, alpha=alpha, n_heads=n_main)
            e[f"{task}/main/alpha2"] = counts(rows, task=task, variant="main", alpha=2.0, n_heads=n_main)
            e[f"{task}/curve"] = {n: counts(rows, task=task, variant="main", alpha=alpha, n_heads=n)
                                  for n in edit_config["head_counts_curve"]}
        chosen = [r for r in rows if r["alpha"] == alpha and r["n_heads"] == n_main and not r["dropped"]
                  and r["variant"] == "main"]
        attention_blocks = set(config["model"]["attention_blocks"])
        heads = [tuple(h) for r in chosen for h in r["heads"]]
        e["share_attention_heads_edited"] = sum(b in attention_blocks for b, _ in heads) / len(heads)
        e["n_skipped_heads"] = sum(len(r["skipped_heads"]) for r in chosen)
        report["editing"][lens] = e
    (results / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))

    lines = [f"# Stage 4 tables\n\nReading: main split test pairs, pass@1 of the best of 896 heads (%), "
             f"mean over the five sets. Editing: alpha = {alpha}, {n_main} heads in blocks "
             f"{edit_config['band_first']}–{edit_config['band_last']}; successes out of counted trials. "
             f"Verbal report: the {len(kept)} categories whose clean answer is a member; left out "
             + ", ".join(f"{c} (\"{a}\")" for c, a in left_out.items()) + ".\n",
             "| Lens | Reading pass@1 | Chance | Verbal report | Intermediate replacement | Edit norm (VR / IR) |",
             "|---|---|---|---|---|---|"]
    for lens in LENS_NAMES:
        rd, e = report["reading"][lens], report["editing"][lens]
        vr, ir = e["verbal_report/main"], e["replacement/main"]
        lines.append(f"| {LABELS[lens]} | {pct(rd['pass1']['macro'])} | {pct(rd['chance']['macro'])} | "
                     f"{vr['hits']}/{vr['n']} | {ir['hits']}/{ir['n']} | "
                     f"{vr['mean_edit_norm']:.2f} / {ir['mean_edit_norm']:.2f} |")
    lines += ["\n## Controls (same heads)\n", "| Lens | IR answer swap | IR unrelated | VR unrelated |", "|---|---|---|---|"]
    for lens in LENS_NAMES:
        e = report["editing"][lens]
        lines.append(f"| {LABELS[lens]} | {e['replacement/answer']['hits']}/{e['replacement/answer']['n']} | "
                     f"{e['replacement/unrelated']['hits']}/{e['replacement/unrelated']['n']} | "
                     f"{e['verbal_report/unrelated']['hits']}/{e['verbal_report/unrelated']['n']} |")
    sets = config["items"]["reading_sets"]
    lines += ["\n## Reading per set (hits/pairs)\n", "| Lens | " + " | ".join(sets) + " |", "|---" * (len(sets) + 1) + "|"]
    for lens in LENS_NAMES:
        p = report["reading"][lens]["pass1"]
        lines.append(f"| {LABELS[lens]} | " + " | ".join(f"{p[s]['hits']}/{p[s]['n']}" for s in sets) + " |")
    lines += ["\n## Reading with DeltaNet heads only and attention heads only (pass@1 %)\n",
              "| Lens | All heads | DeltaNet only | Attention only |", "|---|---|---|---|"]
    for lens in LENS_NAMES:
        rd = report["reading"][lens]
        lines.append(f"| {LABELS[lens]} | {pct(rd['pass1']['macro'])} | {pct(rd['deltanet_only']['macro'])} | "
                     f"{pct(rd['attention_only']['macro'])} |")
    split_ids = list(read["splits"])
    lines += ["\n## Reading on the five dev/test splits (pass@1 %)\n", "| Lens | " + " | ".join(f"split {s}" for s in split_ids) + " |",
              "|---" * (len(split_ids) + 1) + "|"]
    for lens in LENS_NAMES:
        lines.append(f"| {LABELS[lens]} | " + " | ".join(pct(report['reading'][lens]['splits'][s]) for s in split_ids) + " |")
    lines += [f"\n## Editing at alpha = 2, {n_main} heads\n", "| Lens | Verbal report | Intermediate replacement | Edit norm (VR / IR) |", "|---|---|---|---|"]
    for lens in LENS_NAMES:
        e = report["editing"][lens]
        vr, ir = e["verbal_report/main/alpha2"], e["replacement/main/alpha2"]
        lines.append(f"| {LABELS[lens]} | {vr['hits']}/{vr['n']} | {ir['hits']}/{ir['n']} | "
                     f"{vr['mean_edit_norm']:.2f} / {ir['mean_edit_norm']:.2f} |")
    lines += ["\n## Editing against the number of heads, alpha = 1 (successes/trials)\n",
              "| Lens | Task | " + " | ".join(str(n) for n in edit_config["head_counts_curve"]) + " |",
              "|---|---" + "|---" * len(edit_config["head_counts_curve"]) + "|"]
    for lens in LENS_NAMES:
        for task in TASKS:
            curve = report["editing"][lens][f"{task}/curve"]
            lines.append(f"| {LABELS[lens]} | {TASKS[task]} | " + " | ".join(f"{c['hits']}/{c['n']}" for c in curve.values()) + " |")
    lines += ["\n## Checks\n", "| Lens | Share of attention heads edited | Heads skipped (near-parallel) | Distinct edited top words, VR / IR |",
              "|---|---|---|---|"]
    for lens in LENS_NAMES:
        e = report["editing"][lens]
        lines.append(f"| {LABELS[lens]} | {pct(e['share_attention_heads_edited'])} | {e['n_skipped_heads']} | "
                     f"{e['verbal_report/main']['n_distinct_top_words']} / {e['replacement/main']['n_distinct_top_words']} |")
    (results / "tables.md").write_text("\n".join(lines) + "\n")
    write_latex_tables(report, config, REPO_ROOT / "paper" / "tables")

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#3a3a3a", "xtick.color": "#5a5a5a",
                         "ytick.color": "#5a5a5a"})
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for lens in LENS_NAMES:
        color, style = STYLE[lens]
        values = [100 * v for v in report["reading"][lens]["per_block"]]
        ax.plot(range(len(values)), values, color=color, linestyle=style, linewidth=2, label=LABELS[lens])
    ax.set_xlabel("Block")
    ax.set_ylabel("Pass@1 of the best head in the block (%)")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.legend(frameon=False, ncol=3, loc="upper left", handlelength=3.5)
    fig.tight_layout()
    fig.savefig(figures / "fig1_reading_by_block.pdf")
    fig.savefig(figures / "fig1_reading_by_block.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    head_counts = edit_config["head_counts_curve"]
    for ax, task in zip(axes, TASKS, strict=True):
        for lens in LENS_NAMES:
            color, style = STYLE[lens]
            curve = report["editing"][lens][f"{task}/curve"]
            ax.plot(head_counts, [100 * curve[n]["rate"] for n in head_counts], color=color, linestyle=style,
                    linewidth=2, marker="o", markersize=4, label=LABELS[lens])
        ax.set_xscale("log", base=2)
        ax.set_xticks(head_counts, [str(n) for n in head_counts])
        ax.set_title(TASKS[task], fontsize=9)
        ax.set_xlabel("Edited heads")
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    axes[0].set_ylabel("Success (%)")
    axes[0].legend(frameon=False, loc="upper left", handlelength=3.5)
    fig.tight_layout()
    fig.savefig(figures / "fig2_editing_vs_heads.pdf")
    fig.savefig(figures / "fig2_editing_vs_heads.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
