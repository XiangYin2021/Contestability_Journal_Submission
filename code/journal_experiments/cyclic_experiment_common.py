"""Shared design and protocol helpers for the cyclic experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import time

import numpy as np

from cyclic_contestability import evaluate_cyclic, find_cyclic_contestability_solution
from experiment_common import AttemptResult
from unified_contestability import (
    EWQBAF,
    Scope,
    SearchResult,
    Semantics,
    edge_weight_extrema,
    evaluate_strength,
)


@dataclass(frozen=True)
class CyclicTarget:
    lower: float
    upper: float
    desired: float
    lower_witness: EWQBAF
    upper_witness: EWQBAF
    kept_edges: int
    removed_edges: int


def cycle_breaking_target(
    qbaf: EWQBAF, topic: int, semantics: Semantics, *, order_seed: int
) -> CyclicTarget:
    """Return a computable attainable interval witnessed by an acyclic subgraph."""

    rng = random.Random(order_seed)
    non_topic = [argument for argument in range(len(qbaf.names)) if argument != topic]
    rng.shuffle(non_topic)
    order = non_topic + [topic]
    position = {argument: index for index, argument in enumerate(order)}
    kept_indices = [
        index
        for index, edge in enumerate(qbaf.edges)
        if position[edge.source] < position[edge.target]
    ]
    if not kept_indices:
        raise ValueError("Cycle breaking removed every edge")
    acyclic = EWQBAF(
        names=qbaf.names,
        base_scores=qbaf.base_scores.copy(),
        edges=tuple(qbaf.edges[index] for index in kept_indices),
        edge_weights=qbaf.edge_weights[kept_indices].copy(),
    )
    minimum, maximum = edge_weight_extrema(acyclic, topic)
    minimum_strength = evaluate_strength(minimum, topic, semantics)
    maximum_strength = evaluate_strength(maximum, topic, semantics)

    minimum_full = qbaf.copy()
    maximum_full = qbaf.copy()
    minimum_full.edge_weights.fill(0.0)
    maximum_full.edge_weights.fill(0.0)
    minimum_full.edge_weights[kept_indices] = minimum.edge_weights
    maximum_full.edge_weights[kept_indices] = maximum.edge_weights

    # The full configurations still contain the removed relations, but their
    # zero weights make their fixed-point computations identical to those of
    # the acyclic subgraph.  Check this construction here so that an invalid
    # target can never silently enter an experiment.
    minimum_check = evaluate_cyclic(minimum_full, topic, semantics)
    maximum_check = evaluate_cyclic(maximum_full, topic, semantics)
    if not minimum_check.converged or not maximum_check.converged:
        raise RuntimeError("A cycle-breaking endpoint failed to converge")
    if not np.isclose(minimum_check.strength, minimum_strength, atol=1e-7):
        raise RuntimeError("The lower cycle-breaking endpoint is inconsistent")
    if not np.isclose(maximum_check.strength, maximum_strength, atol=1e-7):
        raise RuntimeError("The upper cycle-breaking endpoint is inconsistent")

    if minimum_strength <= maximum_strength:
        lower, upper = minimum_strength, maximum_strength
        lower_witness, upper_witness = minimum_full, maximum_full
    else:
        lower, upper = maximum_strength, minimum_strength
        lower_witness, upper_witness = maximum_full, minimum_full
    desired = (lower + upper) / 2.0

    base_witness = qbaf.copy()
    base_witness.base_scores.fill(0.0)
    base_witness.base_scores[topic] = desired
    base_check = evaluate_cyclic(base_witness, topic, semantics)
    joint_witness = base_witness.copy()
    joint_witness.edge_weights.fill(0.0)
    joint_check = evaluate_cyclic(joint_witness, topic, semantics)
    if not base_check.converged or not np.isclose(base_check.strength, desired, atol=1e-7):
        raise RuntimeError("The base-score target witness is inconsistent")
    if not joint_check.converged or not np.isclose(joint_check.strength, desired, atol=1e-7):
        raise RuntimeError("The joint target witness is inconsistent")
    return CyclicTarget(
        lower=lower,
        upper=upper,
        desired=desired,
        lower_witness=lower_witness,
        upper_witness=upper_witness,
        kept_edges=len(kept_indices),
        removed_edges=len(qbaf.edges) - len(kept_indices),
    )


def base_extreme(qbaf: EWQBAF, topic: int, *, upper: bool) -> EWQBAF:
    candidate = qbaf.copy()
    candidate.base_scores.fill(0.0)
    candidate.base_scores[topic] = 1.0 if upper else 0.0
    return candidate


def joint_extreme(qbaf: EWQBAF, topic: int, *, upper: bool) -> EWQBAF:
    candidate = base_extreme(qbaf, topic, upper=upper)
    candidate.edge_weights.fill(0.0)
    return candidate


def cyclic_restart(
    qbaf: EWQBAF,
    topic: int,
    scope: Scope,
    target: CyclicTarget,
    attempt: int,
    rng: np.random.Generator,
) -> EWQBAF | None:
    if attempt == 1:
        return None
    restart_kind = (attempt - 2) % 3
    if restart_kind == 0:
        candidate = qbaf.copy()
        if scope in {"base", "joint"}:
            candidate.base_scores = rng.uniform(0.0, 1.0, len(qbaf.names))
        if scope in {"edge", "joint"}:
            candidate.edge_weights = rng.uniform(0.0, 1.0, len(qbaf.edges))
        return candidate
    upper = restart_kind == 1
    if scope == "base":
        return base_extreme(qbaf, topic, upper=upper)
    if scope == "edge":
        return target.upper_witness if upper else target.lower_witness
    return joint_extreme(qbaf, topic, upper=upper)


def solve_cyclic_with_restarts(
    qbaf: EWQBAF,
    topic: int,
    target: CyclicTarget,
    semantics: Semantics,
    scope: Scope,
    *,
    step: float,
    delta: float,
    max_iterations: int,
    max_attempts: int,
    restart_seed: int,
    convergence_tolerance: float,
    max_semantics_iterations: int,
) -> AttemptResult:
    start = time.perf_counter()
    restart_rng = np.random.default_rng(restart_seed)
    result: SearchResult | None = None
    attempts = 0
    total_iterations = 0
    total_backtracks = 0
    first_attempt_success = False
    while attempts < max_attempts:
        attempts += 1
        starting_point = cyclic_restart(
            qbaf, topic, scope, target, attempts, restart_rng
        )
        result = find_cyclic_contestability_solution(
            qbaf,
            topic,
            target.desired,
            semantics,
            scope,
            step=step,
            delta=delta,
            max_iterations=max_iterations,
            starting_point=starting_point,
            convergence_tolerance=convergence_tolerance,
            max_semantics_iterations=max_semantics_iterations,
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


def evaluate_solution(
    qbaf: EWQBAF,
    result: SearchResult,
    topic: int,
    semantics: Semantics,
    *,
    convergence_tolerance: float,
    max_semantics_iterations: int,
):
    candidate = qbaf.copy()
    candidate.base_scores = result.base_scores.copy()
    candidate.edge_weights = result.edge_weights.copy()
    evaluation = evaluate_cyclic(
        candidate,
        topic,
        semantics,
        tolerance=convergence_tolerance,
        max_semantics_iterations=max_semantics_iterations,
    )
    return candidate, evaluation
