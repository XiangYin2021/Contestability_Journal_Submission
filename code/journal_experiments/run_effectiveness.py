"""Run the paired three-scope effectiveness experiment on acyclic EW-QBAFs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import time

import numpy as np

from unified_contestability import (
    Scope,
    Semantics,
    edge_weight_bounds,
    find_contestability_solution,
    intervention_extreme,
    load_bags,
)


SEMANTICS: tuple[Semantics, ...] = ("qe", "reb", "dfquad")
SCOPES: tuple[Scope, ...] = ("base", "edge", "joint")


def _summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["semantics"]), str(row["scope"])), []).append(row)

    summaries: list[dict[str, object]] = []
    for (semantics, scope), group in sorted(groups.items()):
        successes = [row for row in group if bool(row["success"])]
        summaries.append(
            {
                "semantics": semantics,
                "scope": scope,
                "instances": len(group),
                "validity": sum(bool(row["success"]) for row in group) / len(group),
                "first_attempt_validity": sum(
                    bool(row["first_attempt_success"]) for row in group
                )
                / len(group),
                "l1_mean": statistics.fmean(float(row["l1_distance"]) for row in successes)
                if successes
                else None,
                "l1_median": statistics.median(float(row["l1_distance"]) for row in successes)
                if successes
                else None,
                "l2_mean": statistics.fmean(float(row["l2_distance"]) for row in successes)
                if successes
                else None,
                "l2_median": statistics.median(float(row["l2_distance"]) for row in successes)
                if successes
                else None,
                "runtime_mean": statistics.fmean(float(row["runtime_seconds"]) for row in group),
                "runtime_median": statistics.median(float(row["runtime_seconds"]) for row in group),
                "iterations_mean": statistics.fmean(int(row["iterations"]) for row in group),
                "iterations_median": statistics.median(int(row["iterations"]) for row in group),
                "backtracks_mean": statistics.fmean(int(row["backtracks"]) for row in group),
                "attempts_mean": statistics.fmean(int(row["attempts"]) for row in group),
                "attempts_max": max(int(row["attempts"]) for row in group),
            }
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bags", type=Path, default=Path("bags"))
    parser.add_argument("--pattern", default="binary_tree_*.bag")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--edge-seed", type=int, default=2026)
    parser.add_argument(
        "--edge-weight-mode", choices=("random", "unit"), default="random"
    )
    parser.add_argument(
        "--desired-policy", choices=("edge-midpoint", "fixed"), default="edge-midpoint"
    )
    parser.add_argument("--desired-strength", type=float, default=0.5)
    parser.add_argument("--semantics", choices=SEMANTICS, nargs="+", default=list(SEMANTICS))
    parser.add_argument("--scopes", choices=SCOPES, nargs="+", default=list(SCOPES))
    parser.add_argument("--step", type=float, default=0.01)
    parser.add_argument(
        "--step-policy", choices=("fixed", "adaptive", "adam"), default="adam"
    )
    parser.add_argument("--delta", type=float, default=0.1)
    parser.add_argument("--max-iterations", type=int, default=1000)
    parser.add_argument("--max-attempts", type=int, default=10)
    parser.add_argument("--restart-seed", type=int, default=2024)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def bag_index(path: Path) -> tuple[int, str]:
        suffix = path.stem.rsplit("_", 1)[-1]
        return (int(suffix), path.name) if suffix.isdigit() else (10**12, path.name)

    paths = sorted(args.bags.glob(args.pattern), key=bag_index)
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths:
        raise FileNotFoundError(f"No BAG files match {args.bags / args.pattern}")

    bags = load_bags(paths, args.edge_seed)
    if args.edge_weight_mode == "unit":
        for _, qbaf in bags:
            qbaf.edge_weights.fill(1.0)
    rows: list[dict[str, object]] = []
    for instance_index, (bag_path, qbaf) in enumerate(bags):
        topic = qbaf.names.index("0") if "binary_tree" in bag_path.stem else len(qbaf.names) - 1
        for semantics in args.semantics:
            lower_bound, upper_bound = edge_weight_bounds(qbaf, topic, semantics)
            desired_strength = (
                (lower_bound + upper_bound) / 2.0
                if args.desired_policy == "edge-midpoint"
                else args.desired_strength
            )
            for scope_index, scope in enumerate(args.scopes):
                start = time.perf_counter()
                result = None
                attempts = 0
                total_iterations = 0
                total_backtracks = 0
                first_attempt_success = False
                restart_rng = np.random.default_rng(
                    args.restart_seed
                    + 10_000 * instance_index
                    + 100 * SEMANTICS.index(semantics)
                    + scope_index
                )
                while attempts < args.max_attempts:
                    attempts += 1
                    starting_point = None
                    if attempts > 1:
                        restart_kind = (attempts - 2) % 3
                        if restart_kind == 0:
                            starting_point = qbaf.copy()
                            if scope in {"base", "joint"}:
                                starting_point.base_scores = restart_rng.uniform(
                                    0.0, 1.0, len(qbaf.names)
                                )
                            if scope in {"edge", "joint"}:
                                starting_point.edge_weights = restart_rng.uniform(
                                    0.0, 1.0, len(qbaf.edges)
                                )
                        elif restart_kind == 1:
                            starting_point = intervention_extreme(
                                qbaf, topic, scope, upper=True
                            )
                        else:
                            starting_point = intervention_extreme(
                                qbaf, topic, scope, upper=False
                            )
                    result = find_contestability_solution(
                        qbaf,
                        topic,
                        desired_strength,
                        semantics,
                        scope,
                        step=args.step,
                        step_policy=args.step_policy,
                        delta=args.delta,
                        max_iterations=args.max_iterations,
                        starting_point=starting_point,
                    )
                    total_iterations += result.iterations
                    total_backtracks += result.backtracks
                    if attempts == 1:
                        first_attempt_success = result.success
                    if result.success:
                        break
                assert result is not None
                runtime = time.perf_counter() - start
                rows.append(
                    {
                        "instance": bag_path.name,
                        "arguments": len(qbaf.names),
                        "edges": len(qbaf.edges),
                        "semantics": semantics,
                        "scope": scope,
                        "lower_bound": lower_bound,
                        "upper_bound": upper_bound,
                        "desired_strength": desired_strength,
                        "initial_strength": result.initial_strength,
                        "final_strength": result.final_strength,
                        "success": result.success,
                        "first_attempt_success": first_attempt_success,
                        "attempts": attempts,
                        "iterations": total_iterations,
                        "final_attempt_iterations": result.iterations,
                        "backtracks": total_backtracks,
                        "termination": result.termination,
                        "l1_distance": result.l1_distance,
                        "l2_distance": result.l2_distance,
                        "runtime_seconds": runtime,
                    }
                )

    args.output.mkdir(parents=True, exist_ok=True)
    raw_path = args.output / "effectiveness_runs.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summaries = _summary(rows)
    summary_csv_path = args.output / "effectiveness_summary.csv"
    with summary_csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    metadata = {
        "bag_directory": str(args.bags.resolve()),
        "pattern": args.pattern,
        "instances": len(bags),
        "edge_seed": args.edge_seed,
        "edge_weight_mode": args.edge_weight_mode,
        "desired_policy": args.desired_policy,
        "fixed_desired_strength": (
            args.desired_strength if args.desired_policy == "fixed" else None
        ),
        "step": args.step,
        "step_policy": args.step_policy,
        "adam_objective": "0.5 * (topic_strength - desired_strength)^2",
        "adam_betas": [0.9, 0.999],
        "adam_epsilon": 1e-8,
        "parameter_constraints": "projection to [0,1] after every update",
        "delta": args.delta,
        "max_iterations": args.max_iterations,
        "max_attempts": args.max_attempts,
        "restart_seed": args.restart_seed,
        "restart_policy": "original, random, upper extreme, lower extreme",
        "semantics": args.semantics,
        "scopes": args.scopes,
        "summary": summaries,
    }
    metadata_path = args.output / "effectiveness_summary.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(json.dumps(summaries, indent=2))
    print(f"Raw results: {raw_path.resolve()}")
    print(f"Summary: {summary_csv_path.resolve()}")


if __name__ == "__main__":
    main()
