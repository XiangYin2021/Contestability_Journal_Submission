"""Run the KR-2024-aligned acyclic scalability experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

from experiment_common import SEMANTICS, SCOPES, bag_index, solve_with_restarts
from generate_structures import generate_trees
from unified_contestability import (
    Semantics,
    edge_weight_bounds,
    evaluate_strength,
    load_bags,
)


def summarise(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[int, int, str, str], list[dict[str, object]]] = {}
    for row in rows:
        key = (
            int(row["branching"]),
            int(row["depth"]),
            str(row["semantics"]),
            str(row["scope"]),
        )
        groups.setdefault(key, []).append(row)

    summaries: list[dict[str, object]] = []
    for (branching, depth, semantics, scope), group in sorted(groups.items()):
        eligible = [row for row in group if bool(row["eligible"])]
        successful = [row for row in eligible if bool(row["success"])]
        runtimes = [float(row["runtime_seconds"]) for row in eligible]
        iterations = [int(row["iterations"]) for row in eligible]
        summaries.append(
            {
                "branching": branching,
                "depth": depth,
                "arguments": int(group[0]["arguments"]),
                "edges": int(group[0]["edges"]),
                "semantics": semantics,
                "scope": scope,
                "generated_instances": len(group),
                "eligible_instances": len(eligible),
                "excluded_trivial": len(group) - len(eligible),
                "validity": (
                    sum(bool(row["success"]) for row in eligible) / len(eligible)
                    if eligible
                    else None
                ),
                "first_attempt_validity": (
                    sum(bool(row["first_attempt_success"]) for row in eligible)
                    / len(eligible)
                    if eligible
                    else None
                ),
                "runtime_mean": statistics.fmean(runtimes) if runtimes else None,
                "runtime_median": statistics.median(runtimes) if runtimes else None,
                "runtime_q25": (
                    statistics.quantiles(runtimes, n=4, method="inclusive")[0]
                    if len(runtimes) > 1
                    else (runtimes[0] if runtimes else None)
                ),
                "runtime_q75": (
                    statistics.quantiles(runtimes, n=4, method="inclusive")[2]
                    if len(runtimes) > 1
                    else (runtimes[0] if runtimes else None)
                ),
                "iterations_mean": (
                    statistics.fmean(iterations) if iterations else None
                ),
                "iterations_median": (
                    statistics.median(iterations) if iterations else None
                ),
                "successful_instances": len(successful),
            }
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", type=Path, default=Path("results/journal_experiments/data/trees")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--branching", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--depths", type=int, nargs="+", default=list(range(1, 9)))
    parser.add_argument(
        "--semantics", choices=SEMANTICS, nargs="+", default=["qe"]
    )
    parser.add_argument("--structure-seed", type=int, default=1)
    parser.add_argument("--edge-seed", type=int, default=2026)
    parser.add_argument("--restart-seed", type=int, default=2024)
    parser.add_argument("--step", type=float, default=0.01)
    parser.add_argument(
        "--step-policy", choices=("fixed", "adaptive", "adam"), default="adam"
    )
    parser.add_argument("--delta", type=float, default=0.1)
    parser.add_argument("--max-iterations", type=int, default=1000)
    parser.add_argument("--max-attempts", type=int, default=10)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    raw_path = args.output / "scalability_acyclic_runs.csv"
    summary_path = args.output / "scalability_acyclic_summary.csv"
    rows: list[dict[str, object]] = []

    def write_checkpoint() -> None:
        if not rows:
            return
        with raw_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summaries = summarise(rows)
        with summary_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)

    for branching in args.branching:
        for depth in args.depths:
            directory = args.data / f"b{branching}" / f"d{depth}"
            paths = sorted(directory.glob("*.bag"), key=bag_index)
            if len(paths) != args.count:
                paths = generate_trees(
                    directory,
                    branching,
                    depth,
                    args.count,
                    args.structure_seed,
                )
            bags = load_bags(paths, args.edge_seed)
            for instance_index, (path, qbaf) in enumerate(bags):
                topic = qbaf.names.index("0")
                for semantics in args.semantics:
                    initial_strength = evaluate_strength(qbaf, topic, semantics)
                    lower, upper = edge_weight_bounds(qbaf, topic, semantics)
                    desired = (lower + upper) / 2.0
                    eligible = abs(initial_strength - desired) > 1e-12
                    for scope_index, scope in enumerate(SCOPES):
                        row: dict[str, object] = {
                            "instance": path.name,
                            "branching": branching,
                            "depth": depth,
                            "arguments": len(qbaf.names),
                            "edges": len(qbaf.edges),
                            "semantics": semantics,
                            "scope": scope,
                            "lower_bound": lower,
                            "upper_bound": upper,
                            "desired_strength": desired,
                            "initial_strength": initial_strength,
                            "eligible": eligible,
                        }
                        if eligible:
                            run = solve_with_restarts(
                                qbaf,
                                topic,
                                desired,
                                semantics,
                                scope,
                                step=args.step,
                                delta=args.delta,
                                max_iterations=args.max_iterations,
                                max_attempts=args.max_attempts,
                                step_policy=args.step_policy,
                                restart_seed=(
                                    args.restart_seed
                                    + 1_000_000 * branching
                                    + 10_000 * depth
                                    + 100 * instance_index
                                    + 10 * SEMANTICS.index(semantics)
                                    + scope_index
                                ),
                            )
                            row.update(
                                {
                                    "success": run.result.success,
                                    "first_attempt_success": run.first_attempt_success,
                                    "attempts": run.attempts,
                                    "iterations": run.total_iterations,
                                    "backtracks": run.total_backtracks,
                                    "runtime_seconds": run.runtime_seconds,
                                    "l1_distance": run.result.l1_distance,
                                    "l2_distance": run.result.l2_distance,
                                    "termination": run.result.termination,
                                }
                            )
                        else:
                            row.update(
                                {
                                    "success": False,
                                    "first_attempt_success": False,
                                    "attempts": 0,
                                    "iterations": 0,
                                    "backtracks": 0,
                                    "runtime_seconds": 0.0,
                                    "l1_distance": 0.0,
                                    "l2_distance": 0.0,
                                    "termination": "excluded_trivial",
                                }
                            )
                        rows.append(row)
            config_rows = [
                row
                for row in rows
                if int(row["branching"]) == branching and int(row["depth"]) == depth
            ]
            eligible_rows = [row for row in config_rows if bool(row["eligible"])]
            validity = (
                sum(bool(row["success"]) for row in eligible_rows) / len(eligible_rows)
                if eligible_rows
                else float("nan")
            )
            print(
                f"b={branching}, d={depth}, |A|={len(bags[0][1].names)}: "
                f"eligible={len(eligible_rows)}, validity={validity:.3f}"
            , flush=True)
            write_checkpoint()

    write_checkpoint()

    metadata = {
        "protocol": "KR-2024-aligned tree scalability with three scopes",
        "count_per_configuration": args.count,
        "branching": args.branching,
        "depths": args.depths,
        "semantics": args.semantics,
        "scopes": list(SCOPES),
        "desired_strength": "midpoint of edge-weight attainable bounds",
        "step_policy": args.step_policy,
        "step": args.step,
        "adam_objective": "0.5 * (topic_strength - desired_strength)^2",
        "adam_betas": [0.9, 0.999],
        "adam_epsilon": 1e-8,
        "parameter_constraints": "projection to [0,1] after every update",
        "delta": args.delta,
        "max_iterations": args.max_iterations,
        "max_attempts": args.max_attempts,
        "structure_seed": args.structure_seed,
        "edge_seed": args.edge_seed,
        "restart_seed": args.restart_seed,
        "depth_one_note": (
            "Depth-one trees have no edges; their attainable midpoint equals "
            "the initial strength and they are excluded as trivial."
        ),
    }
    (args.output / "scalability_acyclic_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Raw results: {raw_path.resolve()}")
    print(f"Summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
