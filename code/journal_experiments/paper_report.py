"""Rebuild the empirical tables, figure series and reported examples from the run records."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from table3_results import FAMILIES, SCOPES, summarize, write_table

LABELS = ("Base score", "Edge-weight", "Joint")
COLORS = ("#3978aa", "#cf721e", "#438667")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def groups(rows, *keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def values(rows, key):
    return [float(r[key]) for r in rows]


def output_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def effectiveness(root, out):
    path = root / "qe_effectiveness_adam_three_seeds/runs.csv"
    rows = read(path)
    for r in rows:
        for k in ("first_ok", "valid", "attempts"):
            r[k] = int(r[k])
        for k in ("l1", "l2", "first_seconds", "runtime_seconds"):
            r[k] = float(r[k]) if r[k] else None
    summary = summarize(rows)
    write_table(summary, out / "table3.tex")
    output_csv(out / "table3.csv", summary)
    gaps = []
    for family in FAMILIES:
        # Each graph has one target shared by all scopes, seeds and methods.
        subset = [abs(float(r["initial"])-float(r["target"])) for r in rows
                  if r["family"] == family and r["method"] == "adam"
                  and r["scope"] == "base" and r["seed"] == "2026"]
        assert len(subset) == 100
        q1, median, q3 = np.quantile(subset, [.25, .5, .75])
        gaps.append(dict(family=family, median=median, q1=q1, q3=q3))
    output_csv(out / "initial_target_gaps.csv", gaps)
    iterations, supplementary = [], []
    for family, folder, filename in (
        ("acyclic", "effectiveness_acyclic_depth7_adam_lr0p01", "effectiveness_runs.csv"),
        ("cyclic", "effectiveness_cyclic_qe_adam_lr0p01", "effectiveness_cyclic_runs.csv"),
    ):
        for (semantics, scope), runs in groups(read(root/folder/filename), "semantics", "scope").items():
            valid = [r for r in runs if r["success"] == "True"]
            iterations.append(dict(experiment="effectiveness", family=family, semantics=semantics,
                                   scope=scope, iterations=statistics.mean(values(runs, "iterations"))))
            if semantics != "qe":
                supplementary.append(dict(semantics=semantics, scope=scope, validity=len(valid)/len(runs),
                    l1=statistics.mean(values(valid, "l1_distance")), l2=statistics.mean(values(valid, "l2_distance")),
                    seconds=statistics.mean(values(runs, "runtime_seconds"))))
    output_csv(out / "appendix_effectiveness.csv", supplementary)
    return iterations


def scalability(root, out, iterations):
    retries = []
    for family in FAMILIES:
        acyclic = family == "acyclic"
        runs = read(root/f"scalability_{family}_qe_adam_lr0p01"/f"scalability_{family}_runs.csv")
        eligible = [r for r in runs if r["eligible"] == "True"]
        assert len(eligible) == 3 * (2099 if acyclic else 997)
        for (scope,), group in groups(eligible, "scope").items():
            iterations.append(dict(experiment="scalability", family=family, semantics="qe", scope=scope,
                                   iterations=statistics.mean(values(group, "iterations"))))
        distributions = []
        keys = ("scope", "branching", "depth") if acyclic else ("scope", "arguments")
        for key, group in groups(eligible, *keys).items():
            times = values(group, "runtime_seconds")
            q1, median, q3 = np.quantile(times, [.25, .5, .75])
            distributions.append(dict(zip(keys, key)) | dict(count=len(times), mean=np.mean(times),
                median=median, q1=q1, q3=q3, successes=sum(r["success"] == "True" for r in group)))
        output_csv(out / f"scalability_{family}.csv", distributions)
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True, layout="constrained")
        for ax, scope, title in zip(axes, SCOPES, LABELS):
            ax.set(title=title, yscale="log")
            rows = [r for r in distributions if r["scope"] == scope]
            if acyclic:
                for b in (4, 3, 2):
                    g = sorted((r for r in rows if int(r["branching"]) == b), key=lambda r:int(r["depth"]))
                    x = [int(r["depth"]) for r in g]
                    color = COLORS[b-2]
                    ax.fill_between(x, values(g,"q1"), values(g,"q3"), color=color, alpha=.13)
                    ax.plot(x, values(g,"mean"), ["o-","s--","^-."][b-2], color=color,
                            label=["Binary","Ternary","Quaternary"][b-2], zorder=8-b, ms=4)
                ax.set_xticks(range(2,9))
            else:
                g = sorted(rows, key=lambda r:int(r["arguments"]))
                x = [int(r["arguments"]) for r in g]
                ax.plot(x, values(g, "mean"), "o-", label="Mean", ms=4)
                ax.plot(x, values(g, "median"), "s--", label="Median", ms=4)
                ax.fill_between(x, values(g,"q1"), values(g,"q3"), alpha=.16, label="IQR")
                ax.set_xticks([100,400,700,1000])
                if scope == "edge":
                    peak = max(g, key=lambda r:r["mean"])
                    ax.annotate(f'{peak["mean"]:.3f} s', (int(peak["arguments"]), peak["mean"]),
                                xytext=(-38,5), textcoords="offset points", fontsize=9)
        axes[0].legend(fontsize=9)
        axes[0].set_ylabel("First-attempt runtime (s)")
        fig.supxlabel("Tree depth" if acyclic else "Number of arguments")
        fig.savefig(out / f"scalability_{family}.pdf")
        plt.close(fig)
        counts = read(root/f"scalability_retries_{family}_qe_adam_lr0p01"/"cumulative_validity.csv")
        retries.extend(r for r in counts if r["scope"] == "edge" and int(r["attempt_budget"]) <= 4)
    output_csv(out / "appendix_restarts.csv", retries)
    output_csv(out / "iteration_counts.csv", iterations)


def robustness(root, out):
    fig, axes = plt.subplots(2, 3, figsize=(10,5.4), sharex=True, sharey="row", layout="constrained")
    series = []
    for col, (family, stat) in enumerate((("acyclic","mean"), ("cyclic","mean"), ("cyclic","median"))):
        rows = read(root/f"robustness_{family}_qe_adam_lr0p01"/f"robustness_{family}_runs.csv")
        axes[0,col].set_title(f"{family.capitalize()} EW-QBAFs\n{stat.capitalize()}")
        for i, scope in enumerate(SCOPES):
            points = []
            for (eps,), group in groups([r for r in rows if r["scope"] == scope], "epsilon").items():
                valid1 = [r for r in group if r["original_success"] == r["perturbed_success"] == "True"]
                valid2 = [r for r in group if r["original_success"] == r.get("noisy_well_defined","True") == "True"]
                metric = np.mean if stat == "mean" else np.median
                explanation = values(valid1,"explanation_mae")
                row = dict(family=family, scope=scope, statistic=stat, epsilon=float(eps),
                           explanation=metric(explanation), strength=metric(values(valid2,"strength_difference")),
                           explanation_p90=np.quantile(explanation,.9), valid_pairs=len(valid1), valid_noisy=len(valid2))
                series.append(row)
                points.append(row)
            points.sort(key=lambda r:r["epsilon"])
            for j,key in enumerate(("explanation","strength")):
                axes[j,col].loglog(values(points,"epsilon"), values(points,key), color=COLORS[i],
                    marker=("o","s","^")[i], markevery=(i,3), linestyle=("-","--","-.")[i], label=LABELS[i])
    axes[0,0].legend(fontsize=9)
    axes[0,0].set_ylabel("Explanation difference")
    axes[1,0].set_ylabel("Strength difference")
    fig.supxlabel("Perturbation magnitude $e$")
    fig.savefig(out/"robustness.pdf")
    plt.close(fig)
    output_csv(out/"robustness.csv", series)


def cases(source, out):
    runs = read(source/"argllm_contestability/cases.csv")
    totals = []
    for (sem,), group in groups(runs,"semantics").items():
        errors = [r for r in group if r["initially_incorrect"] == "1"]
        totals.append(dict(semantics="REB" if sem=="euler" else sem, eligible=len(group), errors=len(errors),
            first=sum(r["attempts"]=="1" and r["success"]=="1" for r in errors),
            corrected=sum(r["success"]=="1" for r in errors)))
    output_csv(out/"fact_checking.csv", totals)
    example = next(r for r in runs if (r["semantics"], r["dataset"], r["depth"], r["source_index"])
                   == ("dfquad","TruthfulClaim","2","159"))
    neural = read(source/"neural_joint_contest/independent_repairs.csv")
    model = json.loads((source/"neural_joint_contest/summary.json").read_text())
    product = next(r for r in read(source/"hu_liu_qbafs/summary.csv") if r["product"]=="Canon G3")
    canon = json.loads((source/"hu_liu_qbafs/canon_fixed_preference_contest.json").read_text())
    case_results = dict(fact_checking_example=example, canon_initial=product["qe_topic_strength"],
        canon_modified=canon["final_strength"], canon_iterations=canon["iterations"],
        mlp_accuracy=model["accuracy_before_repair"]["test"], mlp_corrected=sum(r["corrected"]=="True" for r in neural),
        mlp_example=next(r for r in neural if r["dataset_row_index_zero_based"]=="456"))
    (out/"case_results.json").write_text(json.dumps(case_results, indent=2),encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    args = parser.parse_args()
    root = args.source / "journal_experiments"
    out = Path("reports") / args.source.name
    out.mkdir(parents=True, exist_ok=True)
    iterations = effectiveness(root, out)
    scalability(root, out, iterations)
    robustness(root, out)
    cases(args.source, out)
    print(out.resolve())


if __name__ == "__main__":
    main()
