"""Shared protocol helpers for the journal experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from unified_contestability import (
    EWQBAF,
    Scope,
    SearchResult,
    Semantics,
    StepPolicy,
    find_contestability_solution,
    intervention_extreme,
)


SEMANTICS: tuple[Semantics, ...] = ("qe", "reb", "dfquad")
SCOPES: tuple[Scope, ...] = ("base", "edge", "joint")


@dataclass(frozen=True)
class AttemptResult:
    result: SearchResult
    attempts: int
    total_iterations: int
    total_backtracks: int
    first_attempt_success: bool
    runtime_seconds: float


def bag_index(path: Path) -> tuple[int, str]:
    suffix = path.stem.rsplit("_", 1)[-1]
    return (int(suffix), path.name) if suffix.isdigit() else (10**12, path.name)


def topic_index(qbaf: EWQBAF) -> int:
    return qbaf.names.index("0") if "0" in qbaf.names else len(qbaf.names) - 1


def solve_with_restarts(
    qbaf: EWQBAF,
    topic: int,
    desired_strength: float,
    semantics: Semantics,
    scope: Scope,
    *,
    step: float,
    delta: float,
    max_iterations: int,
    max_attempts: int,
    restart_seed: int,
    step_policy: StepPolicy = "adam",
) -> AttemptResult:
    """Run the unified algorithm using the fixed reproducible restart cycle."""

    start = time.perf_counter()
    restart_rng = np.random.default_rng(restart_seed)
    result: SearchResult | None = None
    attempts = 0
    total_iterations = 0
    total_backtracks = 0
    first_attempt_success = False

    while attempts < max_attempts:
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
            step=step,
            step_policy=step_policy,
            delta=delta,
            max_iterations=max_iterations,
            starting_point=starting_point,
        )
        total_iterations += result.iterations
        total_backtracks += result.backtracks
        if attempts == 1:
            first_attempt_success = result.success
        if result.success:
            break

    assert result is not None
    return AttemptResult(
        result=result,
        attempts=attempts,
        total_iterations=total_iterations,
        total_backtracks=total_backtracks,
        first_attempt_success=first_attempt_success,
        runtime_seconds=time.perf_counter() - start,
    )


def result_qbaf(qbaf: EWQBAF, result: SearchResult) -> EWQBAF:
    candidate = qbaf.copy()
    candidate.base_scores = result.base_scores.copy()
    candidate.edge_weights = result.edge_weights.copy()
    return candidate


def perturb_scope(qbaf: EWQBAF, scope: Scope, epsilon: float) -> EWQBAF:
    """Add the KR-2024 per-parameter perturbation and clip to [0,1]."""

    perturbed = qbaf.copy()
    if scope in {"base", "joint"}:
        perturbed.base_scores = np.clip(
            perturbed.base_scores + epsilon, 0.0, 1.0
        )
    if scope in {"edge", "joint"}:
        perturbed.edge_weights = np.clip(
            perturbed.edge_weights + epsilon, 0.0, 1.0
        )
    return perturbed


def scope_difference(
    first: EWQBAF, second: EWQBAF, scope: Scope
) -> tuple[float, float, float]:
    components: list[np.ndarray] = []
    if scope in {"base", "joint"}:
        components.append(second.base_scores - first.base_scores)
    if scope in {"edge", "joint"}:
        components.append(second.edge_weights - first.edge_weights)
    difference = np.concatenate(components)
    return (
        float(np.mean(np.abs(difference))),
        float(np.linalg.norm(difference, ord=1)),
        float(np.linalg.norm(difference, ord=2)),
    )
