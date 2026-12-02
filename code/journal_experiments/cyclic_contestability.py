"""Contestability utilities for cyclic EW-QBAFs.

Strengths are first iterated to convergence without recording an automatic-
differentiation graph.  A converged computation is then rerun for exactly the
observed number of iterations and differentiated once in reverse mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
import torch

from unified_contestability import (
    EWQBAF,
    Scope,
    SearchResult,
    Semantics,
    solved_delta,
)


@dataclass(frozen=True)
class CyclicEvaluation:
    converged: bool
    strength: float
    iterations: int
    residual: float
    base_gradients: np.ndarray | None = None
    edge_gradients: np.ndarray | None = None


@lru_cache(maxsize=None)
def _edge_tensors(
    number_of_arguments: int, edges: tuple
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del number_of_arguments
    return (
        torch.tensor([edge.source for edge in edges], dtype=torch.long),
        torch.tensor([edge.target for edge in edges], dtype=torch.long),
        torch.tensor([edge.polarity for edge in edges], dtype=torch.float64),
    )


def _aggregate(
    state: torch.Tensor,
    weights: torch.Tensor,
    qbaf: EWQBAF,
    semantics: Semantics,
) -> torch.Tensor:
    sources, targets, polarities = _edge_tensors(len(qbaf.names), qbaf.edges)
    if semantics in {"qe", "reb", "mlp"}:
        contributions = polarities * weights * state[sources]
        return torch.zeros(len(qbaf.names), dtype=torch.float64).index_add(
            0, targets, contributions
        )

    if semantics != "dfquad":
        raise ValueError(f"Unknown semantics: {semantics}")
    factors = 1.0 - state[sources] * weights
    attack_mask = polarities < 0.0
    support_mask = polarities > 0.0
    attack_product = torch.ones(len(qbaf.names), dtype=torch.float64).scatter_reduce(
        0,
        targets[attack_mask],
        factors[attack_mask],
        reduce="prod",
        include_self=True,
    )
    support_product = torch.ones(len(qbaf.names), dtype=torch.float64).scatter_reduce(
        0,
        targets[support_mask],
        factors[support_mask],
        reduce="prod",
        include_self=True,
    )
    return attack_product - support_product


def _influence(
    base_scores: torch.Tensor, aggregate: torch.Tensor, semantics: Semantics
) -> torch.Tensor:
    if semantics == "qe":
        influence = aggregate.square() / (1.0 + aggregate.square())
        return torch.where(
            aggregate > 0.0,
            base_scores + influence * (1.0 - base_scores),
            base_scores - influence * base_scores,
        )
    if semantics == "reb":
        exponential = torch.exp(torch.clamp(aggregate, min=-700.0, max=700.0))
        return 1.0 - (1.0 - base_scores.square()) / (
            1.0 + base_scores * exponential
        )
    if semantics == "dfquad":
        return torch.where(
            aggregate > 0.0,
            base_scores + aggregate * (1.0 - base_scores),
            base_scores + aggregate * base_scores,
        )
    if semantics == "mlp":
        clipped = torch.clamp(base_scores, 1e-10, 1.0 - 1e-10)
        return torch.sigmoid(torch.logit(clipped) + aggregate)
    raise ValueError(f"Unknown semantics: {semantics}")


def _iterate_once(
    state: torch.Tensor,
    base_scores: torch.Tensor,
    weights: torch.Tensor,
    qbaf: EWQBAF,
    semantics: Semantics,
) -> torch.Tensor:
    return _influence(
        base_scores, _aggregate(state, weights, qbaf, semantics), semantics
    )


def evaluate_cyclic(
    qbaf: EWQBAF,
    topic: int,
    semantics: Semantics,
    *,
    tolerance: float = 1e-8,
    max_semantics_iterations: int = 10_000,
    gradients: bool = False,
) -> CyclicEvaluation:
    """Evaluate a cyclic EW-QBAF and optionally differentiate its iterations."""

    with torch.no_grad():
        base_scores = torch.tensor(qbaf.base_scores, dtype=torch.float64)
        weights = torch.tensor(qbaf.edge_weights, dtype=torch.float64)
        state = base_scores.clone()
        residual = math.inf
        converged = False
        iteration = 0
        for iteration in range(1, max_semantics_iterations + 1):
            next_state = _iterate_once(
                state, base_scores, weights, qbaf, semantics
            )
            if not torch.isfinite(next_state).all():
                break
            residual = float(torch.max(torch.abs(next_state - state)).item())
            state = next_state
            if residual <= tolerance:
                converged = True
                break
        strength = float(state[topic].item()) if torch.isfinite(state[topic]) else math.nan

    if not converged or not gradients:
        return CyclicEvaluation(
            converged=converged,
            strength=strength,
            iterations=iteration,
            residual=residual,
        )

    differentiable_base = torch.tensor(
        qbaf.base_scores, dtype=torch.float64, requires_grad=True
    )
    differentiable_weights = torch.tensor(
        qbaf.edge_weights, dtype=torch.float64, requires_grad=True
    )
    differentiable_state = differentiable_base
    for _ in range(iteration):
        differentiable_state = _iterate_once(
            differentiable_state,
            differentiable_base,
            differentiable_weights,
            qbaf,
            semantics,
        )
    topic_strength = differentiable_state[topic]
    topic_strength.backward()
    if differentiable_base.grad is None or differentiable_weights.grad is None:
        raise RuntimeError("Automatic differentiation did not produce gradients")
    return CyclicEvaluation(
        converged=True,
        strength=float(topic_strength.detach().item()),
        iterations=iteration,
        residual=residual,
        base_gradients=differentiable_base.grad.detach().numpy().copy(),
        edge_gradients=differentiable_weights.grad.detach().numpy().copy(),
    )


def _distance(
    original: EWQBAF, candidate: EWQBAF, scope: Scope
) -> tuple[float, float]:
    components: list[np.ndarray] = []
    if scope in {"base", "joint"}:
        components.append(candidate.base_scores - original.base_scores)
    if scope in {"edge", "joint"}:
        components.append(candidate.edge_weights - original.edge_weights)
    difference = np.concatenate(components)
    return (
        float(np.linalg.norm(difference, ord=1)),
        float(np.linalg.norm(difference, ord=2)),
    )


def find_cyclic_contestability_solution(
    qbaf: EWQBAF,
    topic: int,
    desired_strength: float,
    semantics: Semantics,
    scope: Scope,
    *,
    step: float = 0.01,
    delta: float = 0.1,
    max_iterations: int = 1000,
    starting_point: EWQBAF | None = None,
    convergence_tolerance: float = 1e-8,
    max_semantics_iterations: int = 10_000,
    max_convergence_backtracks: int = 12,
    adam_beta1: float = 0.9,
    adam_beta2: float = 0.999,
    adam_epsilon: float = 1e-8,
) -> SearchResult:
    """Run projected Adam with unrolled gradients on a cyclic EW-QBAF."""

    if step <= 0.0:
        raise ValueError("The Adam learning rate must be positive")
    candidate = qbaf.copy() if starting_point is None else starting_point.copy()
    initial = evaluate_cyclic(
        qbaf,
        topic,
        semantics,
        tolerance=convergence_tolerance,
        max_semantics_iterations=max_semantics_iterations,
    )
    current = evaluate_cyclic(
        candidate,
        topic,
        semantics,
        tolerance=convergence_tolerance,
        max_semantics_iterations=max_semantics_iterations,
    )
    initial_strength = initial.strength
    current_strength = current.strength
    iterations = 0
    convergence_backtracks = 0
    termination = "maximum_iterations"

    if not initial.converged:
        termination = "ill_defined_initial"
    elif not current.converged:
        termination = "ill_defined_start"

    base_first = np.zeros(len(qbaf.names), dtype=float)
    base_second = np.zeros(len(qbaf.names), dtype=float)
    edge_first = np.zeros(len(qbaf.edges), dtype=float)
    edge_second = np.zeros(len(qbaf.edges), dtype=float)

    while (
        initial.converged
        and current.converged
        and not solved_delta(
            initial_strength, current_strength, desired_strength, delta
        )
        and iterations < max_iterations
    ):
        evaluation = evaluate_cyclic(
            candidate,
            topic,
            semantics,
            tolerance=convergence_tolerance,
            max_semantics_iterations=max_semantics_iterations,
            gradients=True,
        )
        if not evaluation.converged:
            termination = "ill_defined_iterate"
            current = evaluation
            break
        assert evaluation.base_gradients is not None
        assert evaluation.edge_gradients is not None
        current_strength = evaluation.strength
        residual = current_strength - desired_strength
        base_loss_gradients = residual * evaluation.base_gradients
        edge_loss_gradients = residual * evaluation.edge_gradients
        gradient_norm_squared = 0.0
        if scope in {"base", "joint"}:
            gradient_norm_squared += float(
                np.dot(base_loss_gradients, base_loss_gradients)
            )
        if scope in {"edge", "joint"}:
            gradient_norm_squared += float(
                np.dot(edge_loss_gradients, edge_loss_gradients)
            )
        if gradient_norm_squared <= 1e-24:
            termination = "stationary_point"
            break

        adam_iteration = iterations + 1
        next_base_first = (
            adam_beta1 * base_first + (1.0 - adam_beta1) * base_loss_gradients
        )
        next_base_second = (
            adam_beta2 * base_second
            + (1.0 - adam_beta2) * np.square(base_loss_gradients)
        )
        next_edge_first = (
            adam_beta1 * edge_first + (1.0 - adam_beta1) * edge_loss_gradients
        )
        next_edge_second = (
            adam_beta2 * edge_second
            + (1.0 - adam_beta2) * np.square(edge_loss_gradients)
        )
        base_direction = (
            next_base_first / (1.0 - adam_beta1**adam_iteration)
        ) / (
            np.sqrt(next_base_second / (1.0 - adam_beta2**adam_iteration))
            + adam_epsilon
        )
        edge_direction = (
            next_edge_first / (1.0 - adam_beta1**adam_iteration)
        ) / (
            np.sqrt(next_edge_second / (1.0 - adam_beta2**adam_iteration))
            + adam_epsilon
        )

        accepted = False
        scale = 1.0
        proposal = candidate
        proposal_evaluation = current
        for backtrack in range(max_convergence_backtracks + 1):
            proposal = candidate.copy()
            if scope in {"base", "joint"}:
                proposal.base_scores = np.clip(
                    candidate.base_scores - scale * step * base_direction,
                    0.0,
                    1.0,
                )
            if scope in {"edge", "joint"}:
                proposal.edge_weights = np.clip(
                    candidate.edge_weights - scale * step * edge_direction,
                    0.0,
                    1.0,
                )
            if np.array_equal(proposal.base_scores, candidate.base_scores) and np.array_equal(
                proposal.edge_weights, candidate.edge_weights
            ):
                break
            proposal_evaluation = evaluate_cyclic(
                proposal,
                topic,
                semantics,
                tolerance=convergence_tolerance,
                max_semantics_iterations=max_semantics_iterations,
            )
            if proposal_evaluation.converged:
                accepted = True
                convergence_backtracks += backtrack
                break
            scale *= 0.5

        if not accepted:
            termination = (
                "boundary_configuration"
                if np.array_equal(proposal.base_scores, candidate.base_scores)
                and np.array_equal(proposal.edge_weights, candidate.edge_weights)
                else "ill_defined_proposal"
            )
            break
        candidate = proposal
        current = proposal_evaluation
        current_strength = current.strength
        base_first, base_second = next_base_first, next_base_second
        edge_first, edge_second = next_edge_first, next_edge_second
        iterations += 1

    success = bool(
        initial.converged
        and current.converged
        and solved_delta(
            initial_strength, current_strength, desired_strength, delta
        )
    )
    if success:
        termination = "solved"
    l1_distance, l2_distance = _distance(qbaf, candidate, scope)
    return SearchResult(
        success=success,
        initial_strength=initial_strength,
        final_strength=current_strength,
        desired_strength=desired_strength,
        iterations=iterations,
        backtracks=convergence_backtracks,
        termination=termination,
        base_scores=candidate.base_scores.copy(),
        edge_weights=candidate.edge_weights.copy(),
        l1_distance=l1_distance,
        l2_distance=l2_distance,
    )
