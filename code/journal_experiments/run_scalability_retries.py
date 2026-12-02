"""Supplement existing single-attempt scalability runs with logged restarts.

Only initially unsuccessful, eligible cases are rerun.  The existing restart
helpers and solvers are reused unchanged, including their seed formulae.  Each
failed first attempt is reproduced before the existing restart cycle continues.
Original benchmark files and first-attempt timing figures are never overwritten.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys
import time
from unittest.mock import patch

import numpy as np

import experiment_common
from experiment_common import SCOPES, SEMANTICS, bag_index
from unified_contestability import edge_weight_bounds, evaluate_strength, load_bags


def is_true(value: str) -> bool:
    return value.strip().lower() == "true"


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def directional_valid(initial: float, strength: float, target: float, delta: float) -> bool:
    """Independent check of the directional stopping condition (1e-12 tolerance)."""
    if not np.isfinite(strength):
        return False
    lower, upper = (target, target + delta) if initial < target else (target - delta, target)
    return lower - 1e-12 <= strength <= upper + 1e-12


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("acyclic", "cyclic"), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-attempts", type=int, default=10)
    args = parser.parse_args()
    if args.max_attempts < 2:
        parser.error("The supplement must allow at least one restart")
    if args.source.resolve() == args.output.resolve():
        parser.error("Supplement output must differ from the original benchmark")

    source_csv = args.source / f"scalability_{args.kind}_runs.csv"
    source_meta = args.source / f"scalability_{args.kind}_metadata.json"
    metadata = json.loads(source_meta.read_text(encoding="utf-8"))
    if int(metadata["max_attempts"]) != 1:
        raise ValueError("Expected a single-attempt source benchmark")
    if metadata.get("step_policy", "adam") != "adam":
        raise ValueError("Expected Adam in the source benchmark")
    with source_csv.open(encoding="utf-8", newline="") as stream:
        baseline = list(csv.DictReader(stream))
    failures = [r for r in baseline if is_true(r["eligible"]) and not is_true(r["success"])]
    if any(int(r["attempts"]) != 1 for r in failures):
        raise ValueError("An unsuccessful source case did not use exactly one attempt")

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "solutions").mkdir(exist_ok=True)
    step = float(metadata["step"])
    delta = float(metadata["delta"])
    max_iterations = int(metadata["max_iterations"])
    traces: list[dict] = []
    cases: list[dict] = []

    backend = experiment_common
    solver_name = "find_contestability_solution"
    if args.kind == "cyclic":
        import cyclic_experiment_common
        from cyclic_contestability import evaluate_cyclic

        backend = cyclic_experiment_common
        solver_name = "find_cyclic_contestability_solution"
    raw_solver = getattr(backend, solver_name)
    initial_metadata = {
        "kind": args.kind,
        "source_csv": str(source_csv.resolve()),
        "source_csv_sha256": file_hash(source_csv),
        "source_metadata_sha256": file_hash(source_meta),
        "source_settings": metadata,
        "max_total_attempts": args.max_attempts,
        "max_iterations_per_attempt": max_iterations,
        "restart_policy": "unchanged existing helper: original, uniform, upper, lower, repeat",
        "first_attempt_replayed": True,
        "first_attempt_runtime_figures_unchanged": True,
        "python": sys.version,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "solver_hashes": {
            name: file_hash(Path(__file__).with_name(name))
            for name in ("unified_contestability.py", "experiment_common.py",
                         "cyclic_contestability.py", "cyclic_experiment_common.py")
        },
        "expected_failed_cases": len(failures),
    }
    if args.kind == "cyclic":
        import torch
        initial_metadata["torch"] = torch.__version__
    (args.output / "metadata.json").write_text(
        json.dumps(initial_metadata, indent=2), encoding="utf-8"
    )

    cached_group = None
    bag_lookup = {}
    for number, row in enumerate(failures, start=1):
        group = ((int(row["branching"]), int(row["depth"]))
                 if args.kind == "acyclic" else (int(row["arguments"]),))
        if group != cached_group:
            directory = (args.data / f"b{group[0]}" / f"d{group[1]}"
                         if args.kind == "acyclic" else args.data / f"n{group[0]}")
            paths = sorted(directory.glob("*.bag"), key=bag_index)
            if len(paths) != int(metadata["count_per_configuration"]):
                raise ValueError(f"Unexpected instance count in {directory}")
            # Load the complete original ordered group, not just failed files:
            # edge weights are assigned by one sequential RNG per group.
            bag_lookup = {path.name: (index, path, qbaf)
                          for index, (path, qbaf) in enumerate(
                              load_bags(paths, int(metadata["edge_seed"])))}
            cached_group = group
        index, path, qbaf = bag_lookup[row["instance"]]
        topic = qbaf.names.index("0")
        scope, semantics = row["scope"], row["semantics"]
        target_value = float(row["desired_strength"])
        original_value = float(row["initial_strength"])
        target = None
        if args.kind == "acyclic":
            initial_value = evaluate_strength(qbaf, topic, semantics)
            lower, upper = edge_weight_bounds(qbaf, topic, semantics)
            restart_seed = (int(metadata["restart_seed"]) + 1_000_000 * group[0]
                            + 10_000 * group[1] + 100 * index
                            + 10 * SEMANTICS.index(semantics) + SCOPES.index(scope))
        else:
            target = backend.cycle_breaking_target(
                qbaf, topic, semantics,
                order_seed=int(metadata["order_seed"]) + 100_000 * group[0] + index,
            )
            lower, upper = target.lower, target.upper
            evaluation = evaluate_cyclic(
                qbaf, topic, semantics,
                tolerance=float(metadata["convergence_tolerance"]),
                max_semantics_iterations=int(metadata["max_semantics_iterations"]),
            )
            if not evaluation.converged:
                raise AssertionError("Source case no longer converges")
            initial_value = evaluation.strength
            restart_seed = (int(metadata["restart_seed"]) + 1_000_000 * group[0]
                            + 10_000 * index + 100 * SEMANTICS.index(semantics)
                            + SCOPES.index(scope))
        if not np.isclose(initial_value, original_value, rtol=0, atol=1e-12):
            raise AssertionError(f"Original strength mismatch for {path.name}")
        for actual, expected in ((lower, float(row["lower_bound"])),
                                 (upper, float(row["upper_bound"])),
                                 ((lower + upper) / 2, target_value)):
            if not np.isclose(actual, expected, rtol=0, atol=1e-12):
                raise AssertionError(f"Target reconstruction mismatch for {path.name}")

        local_trace = []

        def recorded_solver(*solver_args, **solver_kwargs):
            started = time.perf_counter()
            result = raw_solver(*solver_args, **solver_kwargs)
            attempt = len(local_trace) + 1
            valid = directional_valid(original_value, result.final_strength, target_value, delta)
            if bool(result.success) != valid:
                raise AssertionError("Solver flag differs from directional validity check")
            if not np.array_equal(result.base_scores, qbaf.base_scores) and scope == "edge":
                raise AssertionError("Edge-only search changed base scores")
            if (np.any(~np.isfinite(result.base_scores))
                    or np.any(~np.isfinite(result.edge_weights))
                    or np.any((result.base_scores < 0) | (result.base_scores > 1))
                    or np.any((result.edge_weights < 0) | (result.edge_weights > 1))):
                raise AssertionError("Returned values violate the parameter domain")
            trace = {
                "kind": args.kind, "instance": path.name, "scope": scope,
                "arguments": len(qbaf.names), "attempt": attempt,
                "restart_kind": ("original" if attempt == 1
                                 else ("uniform", "upper", "lower")[(attempt - 2) % 3]),
                "success": result.success, "iterations": result.iterations,
                "final_strength": result.final_strength,
                "desired_strength": target_value, "initial_strength": original_value,
                "termination": result.termination, "backtracks": result.backtracks,
                "runtime_seconds": time.perf_counter() - started,
            }
            local_trace.append(trace)
            traces.append(trace)
            print(f"{args.kind} {number}/{len(failures)} {path.name} "
                  f"attempt={attempt} start={trace['restart_kind']} "
                  f"success={result.success} iterations={result.iterations}", flush=True)
            write_csv(args.output / "attempts.csv", traces)
            return result

        kwargs = dict(step=step, delta=delta, max_iterations=max_iterations,
                      max_attempts=args.max_attempts, restart_seed=restart_seed)
        # Instrument only the solver call, leaving the helper's restart policy
        # and its RNG sequence untouched.  The wrapper is local to this process.
        with patch.object(backend, solver_name, new=recorded_solver):
            if args.kind == "acyclic":
                run = backend.solve_with_restarts(
                    qbaf, topic, target_value, semantics, scope,
                    step_policy="adam", **kwargs,
                )
            else:
                run = backend.solve_cyclic_with_restarts(
                    qbaf, topic, target, semantics, scope,
                    convergence_tolerance=float(metadata["convergence_tolerance"]),
                    max_semantics_iterations=int(metadata["max_semantics_iterations"]),
                    **kwargs,
                )
        first = local_trace[0]
        if (first["success"] or first["termination"] != row["termination"]
                or first["iterations"] != int(row["iterations"])):
            raise AssertionError(f"Failed first attempt not reproduced: {path.name}")
        candidate = qbaf.copy()
        candidate.base_scores = run.result.base_scores.copy()
        candidate.edge_weights = run.result.edge_weights.copy()
        if args.kind == "acyclic":
            verified_strength = evaluate_strength(candidate, topic, semantics)
            converged = True
            verification_residual = 0.0
        else:
            verified = evaluate_cyclic(
                candidate, topic, semantics,
                tolerance=float(metadata["convergence_tolerance"]),
                max_semantics_iterations=int(metadata["max_semantics_iterations"]),
            )
            verified_strength, converged = verified.strength, verified.converged
            verification_residual = verified.residual
        verified_valid = converged and directional_valid(
            original_value, verified_strength, target_value, delta
        )
        if bool(run.result.success) != bool(verified_valid):
            raise AssertionError("Final solution failed independent forward verification")
        if run.result.success:
            np.savez_compressed(
                args.output / "solutions" / f"{path.stem}_{scope}.npz",
                base_scores=candidate.base_scores, edge_weights=candidate.edge_weights,
                original_base_scores=qbaf.base_scores,
                original_edge_weights=qbaf.edge_weights,
                names=np.asarray(qbaf.names),
                edge_sources=np.asarray([e.source for e in qbaf.edges]),
                edge_targets=np.asarray([e.target for e in qbaf.edges]),
                edge_polarities=np.asarray([e.polarity for e in qbaf.edges]),
                topic=topic, initial_strength=original_value,
                desired_strength=target_value, final_strength=verified_strength,
            )
        cases.append({
            "kind": args.kind, "instance": path.name, "scope": scope,
            "arguments": len(qbaf.names), "edges": len(qbaf.edges),
            "branching": row.get("branching", ""), "depth": row.get("depth", ""),
            "source_bag_sha256": file_hash(path), "restart_seed": restart_seed,
            "first_attempt_reproduced": True, "first_termination": row["termination"],
            "success_after_restarts": run.result.success,
            "total_attempts": run.attempts, "restarts": run.attempts - 1,
            "total_iterations": run.total_iterations,
            "extra_iterations": run.total_iterations - first["iterations"],
            "initial_strength": original_value, "desired_strength": target_value,
            "verified_strength": verified_strength,
            "verification_converged": converged,
            "verification_residual": verification_residual,
            "verified_valid": bool(verified_valid),
            "termination": run.result.termination,
            "supplement_runtime_seconds": run.runtime_seconds,
        })
        write_csv(args.output / "retry_cases.csv", cases)

    summaries, curves = [], []
    for scope in SCOPES:
        cohort = [r for r in baseline if r["scope"] == scope and is_true(r["eligible"])]
        originals_solved = sum(is_true(r["success"]) for r in cohort)
        retried = [r for r in cases if r["scope"] == scope]
        recovered = [r for r in retried if r["success_after_restarts"]]
        attempt_counts = [1] * originals_solved + [r["total_attempts"] for r in retried]
        summaries.append({
            "kind": args.kind, "scope": scope, "eligible_instances": len(cohort),
            "first_attempt_successes": originals_solved,
            "first_attempt_validity": originals_solved / len(cohort),
            "retried_instances": len(retried), "recovered_instances": len(recovered),
            "final_successes": originals_solved + len(recovered),
            "final_validity": (originals_solved + len(recovered)) / len(cohort),
            "remaining_failures": len(cohort) - originals_solved - len(recovered),
            "max_total_attempts_observed": max(attempt_counts),
            "max_restarts_observed": max(attempt_counts) - 1,
            "mean_attempts_all_instances": statistics.fmean(attempt_counts),
            "median_attempts_all_instances": statistics.median(attempt_counts),
            "recovered_attempt_distribution": dict(sorted(Counter(
                r["total_attempts"] for r in recovered).items())),
        })
        for budget in range(1, args.max_attempts + 1):
            successes = originals_solved + sum(r["total_attempts"] <= budget for r in recovered)
            curves.append({"kind": args.kind, "scope": scope, "attempt_budget": budget,
                           "successful_instances": successes,
                           "eligible_instances": len(cohort), "validity": successes / len(cohort)})
    write_csv(args.output / "summary.csv", [
        {k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in s.items()}
        for s in summaries
    ])
    write_csv(args.output / "cumulative_validity.csv", curves)
    result_summary = {"complete": len(cases) == len(failures), "scopes": summaries}
    (args.output / "summary.json").write_text(
        json.dumps(result_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(result_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
