"""Run the paired effectiveness experiment on sparse cyclic EW-QBAFs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

from cyclic_contestability import evaluate_cyclic
from cyclic_experiment_common import cycle_breaking_target, solve_cyclic_with_restarts
from experiment_common import SCOPES, SEMANTICS, bag_index
from generate_structures import generate_cyclic_benchmarks
from unified_contestability import load_bags


def summarise(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["semantics"]), str(row["scope"])), []).append(row)
    summaries: list[dict[str, object]] = []
    for (semantics, scope), group in sorted(groups.items()):
        eligible = [row for row in group if bool(row["eligible"])]
        successes = [row for row in eligible if bool(row["success"])]

        def mean(field: str, source=successes):
            return statistics.fmean(float(row[field]) for row in source) if source else None

        def median(field: str, source=successes):
            return statistics.median(float(row[field]) for row in source) if source else None

        summaries.append(
            {
                "semantics": semantics,
                "scope": scope,
                "instances": len(group),
                "well_defined_instances": sum(bool(row["initial_well_defined"]) for row in group),
                "eligible_instances": len(eligible),
                "validity": sum(bool(row["success"]) for row in eligible) / len(eligible)
                if eligible
                else None,
                "first_attempt_validity": sum(
                    bool(row["first_attempt_success"]) for row in eligible
                )
                / len(eligible)
                if eligible
                else None,
                "l1_mean": mean("l1_distance"),
                "l1_median": median("l1_distance"),
                "l2_mean": mean("l2_distance"),
                "l2_median": median("l2_distance"),
                "runtime_mean": mean("runtime_seconds", eligible),
                "runtime_median": median("runtime_seconds", eligible),
                "iterations_mean": mean("iterations", eligible),
                "iterations_median": median("iterations", eligible),
                "attempts_mean": mean("attempts", eligible),
                "attempts_max": max((int(row["attempts"]) for row in eligible), default=0),
            }
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", type=Path, default=Path("results/journal_experiments/data/cyclic/n100")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--arguments", type=int, default=100)
    parser.add_argument("--structure-seed", type=int, default=1)
    parser.add_argument("--edge-seed", type=int, default=2026)
    parser.add_argument("--order-seed", type=int, default=31415)
    parser.add_argument("--restart-seed", type=int, default=2024)
    parser.add_argument("--semantics", choices=SEMANTICS, nargs="+", default=["qe"])
    parser.add_argument("--step", type=float, default=0.01)
    parser.add_argument("--delta", type=float, default=0.1)
    parser.add_argument("--max-iterations", type=int, default=1000)
    parser.add_argument("--max-attempts", type=int, default=10)
    parser.add_argument("--convergence-tolerance", type=float, default=1e-8)
    parser.add_argument("--max-semantics-iterations", type=int, default=10_000)
    args = parser.parse_args()

    paths = sorted(args.data.glob("*.bag"), key=bag_index)
    if len(paths) != args.count:
        paths = generate_cyclic_benchmarks(
            args.data, args.arguments, args.count, args.structure_seed
        )
    bags = load_bags(paths, args.edge_seed)
    rows: list[dict[str, object]] = []
    for instance_index, (path, qbaf) in enumerate(bags):
        topic = qbaf.names.index("0")
        for semantics in args.semantics:
            target = cycle_breaking_target(
                qbaf,
                topic,
                semantics,
                order_seed=args.order_seed + instance_index,
            )
            initial = evaluate_cyclic(
                qbaf,
                topic,
                semantics,
                tolerance=args.convergence_tolerance,
                max_semantics_iterations=args.max_semantics_iterations,
            )
            eligible = initial.converged and abs(initial.strength - target.desired) > 1e-12
            for scope_index, scope in enumerate(SCOPES):
                row: dict[str, object] = {
                    "instance": path.name,
                    "arguments": len(qbaf.names),
                    "edges": len(qbaf.edges),
                    "semantics": semantics,
                    "scope": scope,
                    "topic": qbaf.names[topic],
                    "initial_well_defined": initial.converged,
                    "initial_semantics_iterations": initial.iterations,
                    "initial_residual": initial.residual,
                    "lower_bound": target.lower,
                    "upper_bound": target.upper,
                    "desired_strength": target.desired,
                    "initial_strength": initial.strength,
                    "kept_edges": target.kept_edges,
                    "removed_edges": target.removed_edges,
                    "eligible": eligible,
                }
                if eligible:
                    run = solve_cyclic_with_restarts(
                        qbaf,
                        topic,
                        target,
                        semantics,
                        scope,
                        step=args.step,
                        delta=args.delta,
                        max_iterations=args.max_iterations,
                        max_attempts=args.max_attempts,
                        restart_seed=(
                            args.restart_seed
                            + 10_000 * instance_index
                            + 100 * SEMANTICS.index(semantics)
                            + scope_index
                        ),
                        convergence_tolerance=args.convergence_tolerance,
                        max_semantics_iterations=args.max_semantics_iterations,
                    )
                    row.update(
                        {
                            "success": run.result.success,
                            "first_attempt_success": run.first_attempt_success,
                            "attempts": run.attempts,
                            "iterations": run.total_iterations,
                            "backtracks": run.total_backtracks,
                            "final_strength": run.result.final_strength,
                            "termination": run.result.termination,
                            "l1_distance": run.result.l1_distance,
                            "l2_distance": run.result.l2_distance,
                            "runtime_seconds": run.runtime_seconds,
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
                            "final_strength": initial.strength,
                            "termination": "ill_defined_initial"
                            if not initial.converged
                            else "excluded_trivial",
                            "l1_distance": 0.0,
                            "l2_distance": 0.0,
                            "runtime_seconds": 0.0,
                        }
                    )
                rows.append(row)
        print(f"Completed cyclic effectiveness {instance_index + 1}/{len(bags)}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    raw_path = args.output / "effectiveness_cyclic_runs.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries = summarise(rows)
    summary_path = args.output / "effectiveness_cyclic_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    metadata = {
        "protocol": "KR-2024-aligned sparse cyclic effectiveness with three scopes",
        "instances": len(bags),
        "arguments": args.arguments,
        "relations": "exactly one per argument",
        "topic": "sink argument 0 with a directed cycle among its ancestors",
        "desired_strength": "midpoint of a cycle-breaking attainable interval",
        "semantics": args.semantics,
        "scopes": list(SCOPES),
        "optimizer": "projected Adam",
        "step": args.step,
        "delta": args.delta,
        "max_iterations": args.max_iterations,
        "max_attempts": args.max_attempts,
        "convergence_tolerance": args.convergence_tolerance,
        "max_semantics_iterations": args.max_semantics_iterations,
        "structure_seed": args.structure_seed,
        "edge_seed": args.edge_seed,
        "order_seed": args.order_seed,
        "restart_seed": args.restart_seed,
    }
    (args.output / "effectiveness_cyclic_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Raw results: {raw_path.resolve()}")
    print(f"Summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
