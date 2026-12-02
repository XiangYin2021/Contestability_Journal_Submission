"""Run the KR-2024-aligned robustness experiment on cyclic EW-QBAFs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

from cyclic_contestability import evaluate_cyclic
from cyclic_experiment_common import (
    cycle_breaking_target,
    evaluate_solution,
    solve_cyclic_with_restarts,
)
from experiment_common import (
    SCOPES,
    SEMANTICS,
    bag_index,
    perturb_scope,
    scope_difference,
)
from generate_structures import generate_cyclic_benchmarks
from unified_contestability import load_bags


DEFAULT_EPSILONS = [10.0**power for power in range(-8, 0)]


def summarise(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, float], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault(
            (str(row["semantics"]), str(row["scope"]), float(row["epsilon"])),
            [],
        ).append(row)
    summaries: list[dict[str, object]] = []
    for (semantics, scope, epsilon), group in sorted(groups.items()):
        valid_metric1 = [
            row
            for row in group
            if bool(row["original_success"]) and bool(row["perturbed_success"])
        ]
        valid_metric2 = [
            row
            for row in group
            if bool(row["original_success"]) and bool(row["noisy_well_defined"])
        ]

        def values(name: str, source: list[dict[str, object]]) -> list[float]:
            return [float(row[name]) for row in source]

        metric1 = values("explanation_mae", valid_metric1)
        metric1_l1 = values("explanation_l1", valid_metric1)
        metric1_l2 = values("explanation_l2", valid_metric1)
        metric2 = values("strength_difference", valid_metric2)
        summaries.append(
            {
                "semantics": semantics,
                "scope": scope,
                "epsilon": epsilon,
                "instances": len(group),
                "original_validity": sum(bool(row["original_success"]) for row in group)
                / len(group),
                "perturbed_validity": sum(bool(row["perturbed_success"]) for row in group)
                / len(group),
                "noisy_well_defined_rate": sum(
                    bool(row["noisy_well_defined"]) for row in group
                )
                / len(group),
                "metric1_instances": len(valid_metric1),
                "explanation_mae_mean": statistics.fmean(metric1) if metric1 else None,
                "explanation_mae_median": statistics.median(metric1) if metric1 else None,
                "explanation_l1_mean": statistics.fmean(metric1_l1) if metric1_l1 else None,
                "explanation_l2_mean": statistics.fmean(metric1_l2) if metric1_l2 else None,
                "metric2_instances": len(valid_metric2),
                "strength_difference_mean": statistics.fmean(metric2) if metric2 else None,
                "strength_difference_median": statistics.median(metric2) if metric2 else None,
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
    parser.add_argument("--semantics", choices=SEMANTICS, nargs="+", default=["qe"])
    parser.add_argument("--epsilons", type=float, nargs="+", default=DEFAULT_EPSILONS)
    parser.add_argument("--structure-seed", type=int, default=1)
    parser.add_argument("--edge-seed", type=int, default=2026)
    parser.add_argument("--order-seed", type=int, default=31415)
    parser.add_argument("--restart-seed", type=int, default=2024)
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
                seed = (
                    args.restart_seed
                    + 10_000 * instance_index
                    + 100 * SEMANTICS.index(semantics)
                    + scope_index
                )
                original_run = None
                original_solution = qbaf.copy()
                original_evaluation = initial
                if eligible:
                    original_run = solve_cyclic_with_restarts(
                        qbaf,
                        topic,
                        target,
                        semantics,
                        scope,
                        step=args.step,
                        delta=args.delta,
                        max_iterations=args.max_iterations,
                        max_attempts=args.max_attempts,
                        restart_seed=seed,
                        convergence_tolerance=args.convergence_tolerance,
                        max_semantics_iterations=args.max_semantics_iterations,
                    )
                    original_solution, original_evaluation = evaluate_solution(
                        qbaf,
                        original_run.result,
                        topic,
                        semantics,
                        convergence_tolerance=args.convergence_tolerance,
                        max_semantics_iterations=args.max_semantics_iterations,
                    )

                for epsilon in args.epsilons:
                    perturbed_input = perturb_scope(qbaf, scope, epsilon)
                    perturbed_run = None
                    perturbed_solution = perturbed_input.copy()
                    if eligible:
                        perturbed_run = solve_cyclic_with_restarts(
                            perturbed_input,
                            topic,
                            target,
                            semantics,
                            scope,
                            step=args.step,
                            delta=args.delta,
                            max_iterations=args.max_iterations,
                            max_attempts=args.max_attempts,
                            restart_seed=seed,
                            convergence_tolerance=args.convergence_tolerance,
                            max_semantics_iterations=args.max_semantics_iterations,
                        )
                        perturbed_solution, _ = evaluate_solution(
                            perturbed_input,
                            perturbed_run.result,
                            topic,
                            semantics,
                            convergence_tolerance=args.convergence_tolerance,
                            max_semantics_iterations=args.max_semantics_iterations,
                        )

                    explanation_mae, explanation_l1, explanation_l2 = scope_difference(
                        original_solution, perturbed_solution, scope
                    )
                    noisy_solution = perturb_scope(original_solution, scope, epsilon)
                    noisy_evaluation = evaluate_cyclic(
                        noisy_solution,
                        topic,
                        semantics,
                        tolerance=args.convergence_tolerance,
                        max_semantics_iterations=args.max_semantics_iterations,
                    )
                    original_success = bool(
                        original_run is not None
                        and original_run.result.success
                        and original_evaluation.converged
                    )
                    perturbed_success = bool(
                        perturbed_run is not None and perturbed_run.result.success
                    )
                    strength_difference = (
                        abs(noisy_evaluation.strength - original_evaluation.strength)
                        if original_success and noisy_evaluation.converged
                        else float("nan")
                    )
                    rows.append(
                        {
                            "instance": path.name,
                            "arguments": len(qbaf.names),
                            "edges": len(qbaf.edges),
                            "semantics": semantics,
                            "scope": scope,
                            "epsilon": epsilon,
                            "desired_strength": target.desired,
                            "eligible": eligible,
                            "original_success": original_success,
                            "perturbed_success": perturbed_success,
                            "original_attempts": original_run.attempts
                            if original_run is not None
                            else 0,
                            "perturbed_attempts": perturbed_run.attempts
                            if perturbed_run is not None
                            else 0,
                            "explanation_mae": explanation_mae,
                            "explanation_l1": explanation_l1,
                            "explanation_l2": explanation_l2,
                            "original_solution_strength": original_evaluation.strength,
                            "noisy_well_defined": noisy_evaluation.converged,
                            "noisy_solution_strength": noisy_evaluation.strength,
                            "strength_difference": strength_difference,
                        }
                    )
        print(f"Completed cyclic robustness {instance_index + 1}/{len(bags)}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    raw_path = args.output / "robustness_cyclic_runs.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries = summarise(rows)
    summary_path = args.output / "robustness_cyclic_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    metadata = {
        "protocol": "KR-2024-aligned sparse cyclic robustness with three scopes",
        "instances": len(bags),
        "arguments": args.arguments,
        "relations": "exactly one per argument",
        "topic": "sink argument 0 with a directed cycle among its ancestors",
        "semantics": args.semantics,
        "scopes": list(SCOPES),
        "epsilons": args.epsilons,
        "perturbation": "add epsilon to every modifiable parameter and clip to [0,1]",
        "metric1_primary": "mean absolute parameter difference",
        "metric2": "absolute topic-strength difference after noisy execution",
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
    (args.output / "robustness_cyclic_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Raw results: {raw_path.resolve()}")
    print(f"Summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
