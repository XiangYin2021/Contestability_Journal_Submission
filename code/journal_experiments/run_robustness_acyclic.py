"""Run the KR-2024-aligned robustness experiment for all three scopes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

from experiment_common import (
    SEMANTICS,
    SCOPES,
    bag_index,
    perturb_scope,
    result_qbaf,
    scope_difference,
    solve_with_restarts,
)
from unified_contestability import (
    edge_weight_bounds,
    evaluate_strength,
    load_bags,
)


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
        valid_metric2 = [row for row in group if bool(row["original_success"])]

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
                "original_validity": sum(
                    bool(row["original_success"]) for row in group
                )
                / len(group),
                "perturbed_validity": sum(
                    bool(row["perturbed_success"]) for row in group
                )
                / len(group),
                "metric1_instances": len(valid_metric1),
                "explanation_mae_mean": statistics.fmean(metric1)
                if metric1
                else None,
                "explanation_mae_median": statistics.median(metric1)
                if metric1
                else None,
                "explanation_l1_mean": statistics.fmean(metric1_l1)
                if metric1_l1
                else None,
                "explanation_l2_mean": statistics.fmean(metric1_l2)
                if metric1_l2
                else None,
                "metric2_instances": len(valid_metric2),
                "strength_difference_mean": statistics.fmean(metric2)
                if metric2
                else None,
                "strength_difference_median": statistics.median(metric2)
                if metric2
                else None,
            }
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bags", type=Path, default=Path("bags"))
    parser.add_argument("--pattern", default="binary_tree_*.bag")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--semantics", choices=SEMANTICS, nargs="+", default=["qe"]
    )
    parser.add_argument("--epsilons", type=float, nargs="+", default=DEFAULT_EPSILONS)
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

    paths = sorted(args.bags.glob(args.pattern), key=bag_index)
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths:
        raise FileNotFoundError(f"No BAG files match {args.bags / args.pattern}")
    bags = load_bags(paths, args.edge_seed)

    rows: list[dict[str, object]] = []
    for instance_index, (path, qbaf) in enumerate(bags):
        topic = qbaf.names.index("0")
        for semantics in args.semantics:
            lower, upper = edge_weight_bounds(qbaf, topic, semantics)
            desired = (lower + upper) / 2.0
            for scope_index, scope in enumerate(SCOPES):
                seed = (
                    args.restart_seed
                    + 10_000 * instance_index
                    + 100 * SEMANTICS.index(semantics)
                    + scope_index
                )
                original_run = solve_with_restarts(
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
                    restart_seed=seed,
                )
                original_solution = result_qbaf(qbaf, original_run.result)
                original_solution_strength = evaluate_strength(
                    original_solution, topic, semantics
                )
                for epsilon in args.epsilons:
                    perturbed_input = perturb_scope(qbaf, scope, epsilon)
                    perturbed_run = solve_with_restarts(
                        perturbed_input,
                        topic,
                        desired,
                        semantics,
                        scope,
                        step=args.step,
                        delta=args.delta,
                        max_iterations=args.max_iterations,
                        max_attempts=args.max_attempts,
                        step_policy=args.step_policy,
                        restart_seed=seed,
                    )
                    perturbed_solution = result_qbaf(
                        perturbed_input, perturbed_run.result
                    )
                    explanation_mae, explanation_l1, explanation_l2 = (
                        scope_difference(
                            original_solution, perturbed_solution, scope
                        )
                    )

                    noisy_solution = perturb_scope(
                        original_solution, scope, epsilon
                    )
                    noisy_strength = evaluate_strength(
                        noisy_solution, topic, semantics
                    )
                    rows.append(
                        {
                            "instance": path.name,
                            "arguments": len(qbaf.names),
                            "edges": len(qbaf.edges),
                            "semantics": semantics,
                            "scope": scope,
                            "epsilon": epsilon,
                            "desired_strength": desired,
                            "original_success": original_run.result.success,
                            "perturbed_success": perturbed_run.result.success,
                            "original_attempts": original_run.attempts,
                            "perturbed_attempts": perturbed_run.attempts,
                            "explanation_mae": explanation_mae,
                            "explanation_l1": explanation_l1,
                            "explanation_l2": explanation_l2,
                            "original_solution_strength": original_solution_strength,
                            "noisy_solution_strength": noisy_strength,
                            "strength_difference": abs(
                                noisy_strength - original_solution_strength
                            ),
                        }
                    )
        print(f"Completed robustness instance {instance_index + 1}/{len(bags)}")

    args.output.mkdir(parents=True, exist_ok=True)
    raw_path = args.output / "robustness_acyclic_runs.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summaries = summarise(rows)
    summary_path = args.output / "robustness_acyclic_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    metadata = {
        "protocol": "KR-2024-aligned robustness generalised to three scopes",
        "instances": len(bags),
        "semantics": args.semantics,
        "scopes": list(SCOPES),
        "epsilons": args.epsilons,
        "perturbation": (
            "add epsilon to every modifiable parameter, as in KR 2024, then "
            "clip to [0,1]"
        ),
        "metric1_primary": "mean absolute parameter difference",
        "metric1_additional": ["L1", "L2"],
        "metric2": "absolute topic-strength difference after noisy execution",
        "desired_strength": "midpoint of edge-weight attainable bounds",
        "step_policy": args.step_policy,
        "step": args.step,
        "adam_objective": "0.5 * (topic_strength - desired_strength)^2",
        "adam_betas": [0.9, 0.999],
        "adam_epsilon": 1e-8,
        "parameter_constraints": "projection to [0,1] after every update",
        "delta": args.delta,
        "edge_seed": args.edge_seed,
        "restart_seed": args.restart_seed,
    }
    (args.output / "robustness_acyclic_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Raw results: {raw_path.resolve()}")
    print(f"Summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
