"""Run the KR-2024-aligned scalability experiment on cyclic EW-QBAFs."""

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
    groups: dict[tuple[int, str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault(
            (int(row["arguments"]), str(row["semantics"]), str(row["scope"])),
            [],
        ).append(row)

    summaries: list[dict[str, object]] = []
    for (arguments, semantics, scope), group in sorted(groups.items()):
        eligible = [row for row in group if bool(row["eligible"])]
        successful = [row for row in eligible if bool(row["success"])]
        runtimes = [float(row["runtime_seconds"]) for row in eligible]
        iterations = [int(row["iterations"]) for row in eligible]
        summaries.append(
            {
                "arguments": arguments,
                "edges_mean": statistics.fmean(float(row["edges"]) for row in group),
                "semantics": semantics,
                "scope": scope,
                "generated_instances": len(group),
                "well_defined_instances": sum(
                    bool(row["initial_well_defined"]) for row in group
                ),
                "eligible_instances": len(eligible),
                "excluded_instances": len(group) - len(eligible),
                "validity": (
                    sum(bool(row["success"]) for row in eligible) / len(eligible)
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
                "iterations_mean": statistics.fmean(iterations) if iterations else None,
                "iterations_median": statistics.median(iterations) if iterations else None,
                "successful_instances": len(successful),
            }
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", type=Path, default=Path("results/journal_experiments/data/cyclic")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument(
        "--arguments", type=int, nargs="+", default=list(range(100, 1001, 100))
    )
    parser.add_argument("--semantics", choices=SEMANTICS, nargs="+", default=["qe"])
    parser.add_argument("--structure-seed", type=int, default=1)
    parser.add_argument("--edge-seed", type=int, default=2026)
    parser.add_argument("--order-seed", type=int, default=31415)
    parser.add_argument("--restart-seed", type=int, default=2024)
    parser.add_argument("--step", type=float, default=0.01)
    parser.add_argument("--delta", type=float, default=0.1)
    parser.add_argument("--max-iterations", type=int, default=1000)
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=1,
        help="Use one run by default so scalability is not conflated with restarts.",
    )
    parser.add_argument("--convergence-tolerance", type=float, default=1e-8)
    parser.add_argument("--max-semantics-iterations", type=int, default=10_000)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    raw_path = args.output / "scalability_cyclic_runs.csv"
    summary_path = args.output / "scalability_cyclic_summary.csv"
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

    for number_of_arguments in args.arguments:
        directory = args.data / f"n{number_of_arguments}"
        paths = sorted(directory.glob("*.bag"), key=bag_index)
        if len(paths) != args.count:
            paths = generate_cyclic_benchmarks(
                directory, number_of_arguments, args.count, args.structure_seed
            )
        bags = load_bags(paths, args.edge_seed)
        size_rows: list[dict[str, object]] = []
        for instance_index, (path, qbaf) in enumerate(bags):
            topic = qbaf.names.index("0")
            for semantics in args.semantics:
                target = cycle_breaking_target(
                    qbaf,
                    topic,
                    semantics,
                    order_seed=args.order_seed + 100_000 * number_of_arguments + instance_index,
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
                                + 1_000_000 * number_of_arguments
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
                                "attempts": 0,
                                "iterations": 0,
                                "backtracks": 0,
                                "runtime_seconds": 0.0,
                                "l1_distance": 0.0,
                                "l2_distance": 0.0,
                                "termination": "ill_defined_initial"
                                if not initial.converged
                                else "excluded_trivial",
                            }
                        )
                    rows.append(row)
                    size_rows.append(row)
        eligible_rows = [row for row in size_rows if bool(row["eligible"])]
        validity = (
            sum(bool(row["success"]) for row in eligible_rows) / len(eligible_rows)
            if eligible_rows
            else float("nan")
        )
        print(
            f"cyclic |A|={number_of_arguments}: eligible={len(eligible_rows)}, "
            f"validity={validity:.3f}",
            flush=True,
        )
        write_checkpoint()

    write_checkpoint()
    metadata = {
        "protocol": "KR-2024-aligned sparse cyclic scalability with three scopes",
        "count_per_configuration": args.count,
        "arguments": args.arguments,
        "relations": "exactly one per argument",
        "topic": "sink argument 0 with a directed cycle among its ancestors",
        "semantics": args.semantics,
        "scopes": list(SCOPES),
        "desired_strength": "midpoint of a cycle-breaking attainable interval",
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
    (args.output / "scalability_cyclic_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Raw results: {raw_path.resolve()}")
    print(f"Summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
