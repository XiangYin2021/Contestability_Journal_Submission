"""Independently forward-check the saved scalability restart solutions."""

from __future__ import annotations

import argparse
from collections import deque
import csv
from decimal import Decimal, localcontext
import hashlib
import json
from pathlib import Path

import numpy as np

from unified_contestability import EWQBAF, Edge


def decimal_qe(qbaf: EWQBAF, topic: int) -> Decimal:
    """Independent QE forward pass using 60-digit decimal arithmetic."""
    with localcontext() as context:
        context.prec = 60
        parents = [[] for _ in qbaf.names]
        children = [[] for _ in qbaf.names]
        degree = [0] * len(qbaf.names)
        for index, edge in enumerate(qbaf.edges):
            parents[edge.target].append(index)
            children[edge.source].append(edge.target)
            degree[edge.target] += 1
        queue = deque(i for i, d in enumerate(degree) if d == 0)
        strengths = [Decimal(0)] * len(qbaf.names)
        processed = 0
        while queue:
            argument = queue.popleft()
            aggregate = sum(
                (Decimal(qbaf.edges[i].polarity)
                 * strengths[qbaf.edges[i].source]
                 * Decimal.from_float(float(qbaf.edge_weights[i]))
                 for i in parents[argument]), Decimal(0),
            )
            base = Decimal.from_float(float(qbaf.base_scores[argument]))
            squared = aggregate * aggregate
            strengths[argument] = (
                base + (1 - base) * squared / (1 + squared)
                if aggregate > 0 else base / (1 + squared)
            )
            processed += 1
            for child in children[argument]:
                degree[child] -= 1
                if degree[child] == 0:
                    queue.append(child)
        if processed != len(qbaf.names):
            raise ValueError("The independent acyclic audit encountered a cycle")
        return +strengths[topic]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("acyclic", "cyclic"), required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.results / "metadata.json").read_text(encoding="utf-8"))
    summary = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))
    if not summary["complete"]:
        raise AssertionError("The supplementary experiment is incomplete")
    if hashlib.sha256(Path(metadata["source_csv"]).read_bytes()).hexdigest() != metadata["source_csv_sha256"]:
        raise AssertionError("The original benchmark CSV was modified")
    source_metadata_path = Path(metadata["source_csv"]).with_name(
        f"scalability_{args.kind}_metadata.json"
    )
    if hashlib.sha256(source_metadata_path.read_bytes()).hexdigest() != metadata["source_metadata_sha256"]:
        raise AssertionError("The original benchmark metadata was modified")
    for name, expected_hash in metadata["solver_hashes"].items():
        if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != expected_hash:
            raise AssertionError(f"An existing solver or restart helper was modified: {name}")
    with (args.results / "retry_cases.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (args.results / "attempts.csv").open(encoding="utf-8", newline="") as stream:
        attempts = list(csv.DictReader(stream))
    keys = [(r["instance"], r["scope"]) for r in rows]
    if len(set(keys)) != len(keys) or len(rows) != metadata["expected_failed_cases"]:
        raise AssertionError("Duplicate or missing failed-case records")
    if any(int(r["iterations"]) > metadata["max_iterations_per_attempt"] for r in attempts):
        raise AssertionError("An attempt exceeded the declared iteration limit")
    outcomes = []
    for row in rows:
        if row["success_after_restarts"] != "True":
            outcomes.append({"instance": row["instance"], "success": False})
            continue
        saved = args.results / "solutions" / f"{Path(row['instance']).stem}_{row['scope']}.npz"
        with np.load(saved, allow_pickle=False) as data:
            edges = tuple(Edge(int(u), int(v), int(p)) for u, v, p in zip(
                data["edge_sources"], data["edge_targets"], data["edge_polarities"]
            ))
            qbaf = EWQBAF(tuple(data["names"].tolist()), data["base_scores"].copy(),
                          edges, data["edge_weights"].copy())
            if row["scope"] == "edge" and not np.array_equal(data["base_scores"], data["original_base_scores"]):
                raise AssertionError("A saved edge-only solution changed base scores")
            for values in (qbaf.base_scores, qbaf.edge_weights):
                if np.any(~np.isfinite(values)) or np.any((values < 0) | (values > 1)):
                    raise AssertionError("A saved solution violates its domain")
            topic = int(data["topic"])
            original = float(data["initial_strength"])
            target = Decimal.from_float(float(data["desired_strength"]))
            if args.kind == "acyclic":
                strength = decimal_qe(qbaf, topic)
                residual = None
            else:
                from cyclic_contestability import evaluate_cyclic
                evaluated = evaluate_cyclic(qbaf, topic, "qe", tolerance=1e-10,
                                             max_semantics_iterations=10_000)
                if not evaluated.converged:
                    raise AssertionError("A saved cyclic solution failed the tighter convergence check")
                strength = Decimal.from_float(evaluated.strength)
                residual = evaluated.residual
            delta = Decimal.from_float(float(metadata["source_settings"]["delta"]))
            lower, upper = (target, target + delta) if original < float(target) else (target - delta, target)
            valid = lower - Decimal("1e-12") <= strength <= upper + Decimal("1e-12")
            if not valid:
                raise AssertionError(f"Independent directional check failed: {row['instance']}")
            outcomes.append({"instance": row["instance"], "scope": row["scope"],
                             "success": True, "independent_strength": str(strength),
                             "tight_convergence_residual": residual})
    report = {
        "original_benchmark_unchanged": True,
        "existing_solvers_and_restart_helpers_unchanged": True,
        "failed_cases_recorded": len(rows),
        "successfully_verified_solutions": sum(r["success"] for r in outcomes),
        "all_attempts_within_iteration_limit": True,
        "acyclic_check": "independent 60-digit decimal QE evaluation" if args.kind == "acyclic" else None,
        "cyclic_check": "forward evaluation with tighter 1e-10 convergence tolerance" if args.kind == "cyclic" else None,
        "directional_numerical_tolerance": "1e-12",
        "solutions": outcomes,
    }
    (args.results / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "solutions"}, indent=2))


if __name__ == "__main__":
    main()
