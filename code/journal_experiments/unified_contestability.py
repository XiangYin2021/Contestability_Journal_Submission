"""Exact-gradient utilities for the journal-paper contestability experiments.

The implementation is deliberately independent of the two archived conference
implementations.  It supports the three intervention scopes with one algorithm
and computes all relevant derivatives in one reverse pass through an acyclic
EW-QBAF.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import math
import random
import re
from typing import Iterable, Literal

import numpy as np


Scope = Literal["base", "edge", "joint"]
Semantics = Literal["qe", "reb", "dfquad", "mlp"]
StepPolicy = Literal["fixed", "adaptive", "adam"]


@dataclass(frozen=True)
class Edge:
    source: int
    target: int
    polarity: int


@dataclass
class EWQBAF:
    names: tuple[str, ...]
    base_scores: np.ndarray
    edges: tuple[Edge, ...]
    edge_weights: np.ndarray

    def __post_init__(self) -> None:
        if len(self.names) != len(self.base_scores):
            raise ValueError("names and base_scores must have the same length")
        if len(self.edges) != len(self.edge_weights):
            raise ValueError("edges and edge_weights must have the same length")
        if np.any((self.base_scores < 0.0) | (self.base_scores > 1.0)):
            raise ValueError("base scores must lie in [0,1]")
        if np.any((self.edge_weights < 0.0) | (self.edge_weights > 1.0)):
            raise ValueError("edge weights must lie in [0,1]")

    def copy(self) -> "EWQBAF":
        return EWQBAF(
            self.names,
            self.base_scores.copy(),
            self.edges,
            self.edge_weights.copy(),
        )


@dataclass(frozen=True)
class SearchResult:
    success: bool
    initial_strength: float
    final_strength: float
    desired_strength: float
    iterations: int
    backtracks: int
    termination: str
    base_scores: np.ndarray
    edge_weights: np.ndarray
    l1_distance: float
    l2_distance: float


_ARGUMENT_RE = re.compile(r"arg\(([^,]+),\s*([0-9.eE+-]+)\)\.")
_RELATION_RE = re.compile(r"(att|sup)\(([^,]+),\s*([^\)]+)\)\.")


def load_bag(path: str | Path, edge_rng: random.Random) -> EWQBAF:
    """Load an unweighted conference-code BAG and assign reproducible weights."""

    argument_rows: list[tuple[str, float]] = []
    relation_rows: list[tuple[str, str, str]] = []
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        argument_match = _ARGUMENT_RE.fullmatch(line)
        if argument_match:
            argument_rows.append(
                (argument_match.group(1).strip(), float(argument_match.group(2)))
            )
            continue
        relation_match = _RELATION_RE.fullmatch(line)
        if relation_match:
            relation_rows.append(
                (
                    relation_match.group(1),
                    relation_match.group(2).strip(),
                    relation_match.group(3).strip(),
                )
            )
            continue
        raise ValueError(f"Cannot parse line in {path}: {raw_line}")

    names = tuple(name for name, _ in argument_rows)
    name_to_index = {name: index for index, name in enumerate(names)}
    if len(name_to_index) != len(names):
        raise ValueError(f"Duplicate argument name in {path}")

    edges: list[Edge] = []
    weights: list[float] = []
    for relation, source, target in relation_rows:
        edges.append(
            Edge(
                source=name_to_index[source],
                target=name_to_index[target],
                polarity=1 if relation == "sup" else -1,
            )
        )
        weights.append(round(edge_rng.uniform(0.0, 1.0), 2))

    return EWQBAF(
        names=names,
        base_scores=np.asarray([score for _, score in argument_rows], dtype=float),
        edges=tuple(edges),
        edge_weights=np.asarray(weights, dtype=float),
    )


def topological_order(qbaf: EWQBAF) -> list[int]:
    number_of_arguments = len(qbaf.names)
    indegree = [0] * number_of_arguments
    children: list[list[int]] = [[] for _ in range(number_of_arguments)]
    for edge in qbaf.edges:
        indegree[edge.target] += 1
        children[edge.source].append(edge.target)

    queue = [argument for argument, degree in enumerate(indegree) if degree == 0]
    order: list[int] = []
    cursor = 0
    while cursor < len(queue):
        argument = queue[cursor]
        cursor += 1
        order.append(argument)
        for child in children[argument]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)

    if len(order) != number_of_arguments:
        raise ValueError("Exact reverse-pass gradients currently require an acyclic EW-QBAF")
    return order


def _incoming_edges(qbaf: EWQBAF) -> list[list[int]]:
    incoming: list[list[int]] = [[] for _ in qbaf.names]
    for edge_index, edge in enumerate(qbaf.edges):
        incoming[edge.target].append(edge_index)
    return incoming


@lru_cache(maxsize=None)
def _levelized_structure(
    number_of_arguments: int, edges: tuple[Edge, ...]
) -> tuple[
    tuple[np.ndarray, ...],
    tuple[np.ndarray, ...],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Return reusable topological levels and edge arrays for a DAG."""

    indegree = np.zeros(number_of_arguments, dtype=np.int64)
    children: list[list[int]] = [[] for _ in range(number_of_arguments)]
    for edge in edges:
        indegree[edge.target] += 1
        children[edge.source].append(edge.target)

    frontier = np.flatnonzero(indegree == 0)
    levels: list[np.ndarray] = []
    visited = 0
    while frontier.size:
        levels.append(frontier)
        visited += int(frontier.size)
        next_frontier: list[int] = []
        for argument in frontier:
            for child in children[int(argument)]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    next_frontier.append(child)
        frontier = np.asarray(next_frontier, dtype=np.int64)
    if visited != number_of_arguments:
        raise ValueError("Exact reverse-pass gradients currently require an acyclic EW-QBAF")

    node_levels = np.empty(number_of_arguments, dtype=np.int64)
    for level_index, level in enumerate(levels):
        node_levels[level] = level_index
    sources = np.asarray([edge.source for edge in edges], dtype=np.int64)
    targets = np.asarray([edge.target for edge in edges], dtype=np.int64)
    polarities = np.asarray([edge.polarity for edge in edges], dtype=float)
    edge_levels = node_levels[targets] if len(edges) else np.asarray([], dtype=np.int64)
    level_edges = tuple(
        np.flatnonzero(edge_levels == level_index)
        for level_index in range(len(levels))
    )
    return tuple(levels), level_edges, sources, targets, polarities


def _sum_forward(
    qbaf: EWQBAF, semantics: Semantics
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[np.ndarray, ...],
    tuple[np.ndarray, ...],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Vectorised forward pass for weighted-sum aggregation semantics."""

    levels, level_edges, sources, targets, polarities = _levelized_structure(
        len(qbaf.names), qbaf.edges
    )
    strengths = np.zeros(len(qbaf.names), dtype=float)
    base_derivatives = np.zeros(len(qbaf.names), dtype=float)
    aggregate_derivatives = np.zeros(len(qbaf.names), dtype=float)
    aggregates = np.zeros(len(qbaf.names), dtype=float)

    for nodes, edge_indices in zip(levels, level_edges):
        if edge_indices.size:
            np.add.at(
                aggregates,
                targets[edge_indices],
                polarities[edge_indices]
                * qbaf.edge_weights[edge_indices]
                * strengths[sources[edge_indices]],
            )
        base = qbaf.base_scores[nodes]
        aggregate = aggregates[nodes]

        if semantics == "qe":
            squared = aggregate * aggregate
            influence = squared / (1.0 + squared)
            positive = aggregate > 0.0
            strengths[nodes] = np.where(
                positive,
                base + influence * (1.0 - base),
                base - influence * base,
            )
            base_derivatives[nodes] = 1.0 - influence
            influence_derivative = 2.0 * aggregate / ((1.0 + squared) ** 2)
            aggregate_derivatives[nodes] = np.where(
                positive,
                influence_derivative * (1.0 - base),
                -influence_derivative * base,
            )
        elif semantics == "reb":
            exponential = np.exp(np.clip(aggregate, -700.0, 700.0))
            numerator = 1.0 - base * base
            denominator = 1.0 + base * exponential
            strengths[nodes] = 1.0 - numerator / denominator
            base_derivatives[nodes] = (
                2.0 * base * denominator + numerator * exponential
            ) / (denominator * denominator)
            aggregate_derivatives[nodes] = (
                numerator * base * exponential / (denominator * denominator)
            )
        elif semantics == "mlp":
            epsilon = 1e-10
            clipped_base = np.clip(base, epsilon, 1.0 - epsilon)
            logits = np.log(clipped_base / (1.0 - clipped_base)) + aggregate
            strengths[nodes] = 1.0 / (
                1.0 + np.exp(-np.clip(logits, -700.0, 700.0))
            )
            aggregate_derivatives[nodes] = strengths[nodes] * (1.0 - strengths[nodes])
            interior = (base > epsilon) & (base < 1.0 - epsilon)
            base_derivatives[nodes] = np.where(
                interior,
                aggregate_derivatives[nodes]
                / (clipped_base * (1.0 - clipped_base)),
                0.0,
            )
        else:
            raise ValueError(f"Sum forward pass does not support {semantics}")

    return (
        strengths,
        base_derivatives,
        aggregate_derivatives,
        levels,
        level_edges,
        sources,
        targets,
        polarities,
    )


def _sum_strength_and_gradients(
    qbaf: EWQBAF, topic: int, semantics: Semantics
) -> tuple[float, np.ndarray, np.ndarray]:
    (
        strengths,
        base_derivatives,
        aggregate_derivatives,
        levels,
        level_edges,
        sources,
        targets,
        polarities,
    ) = _sum_forward(qbaf, semantics)

    adjoints = np.zeros(len(qbaf.names), dtype=float)
    base_gradients = np.zeros(len(qbaf.names), dtype=float)
    edge_gradients = np.zeros(len(qbaf.edges), dtype=float)
    adjoints[topic] = 1.0
    for nodes, edge_indices in zip(reversed(levels), reversed(level_edges)):
        base_gradients[nodes] += adjoints[nodes] * base_derivatives[nodes]
        if edge_indices.size:
            aggregate_adjoints = (
                adjoints[targets[edge_indices]]
                * aggregate_derivatives[targets[edge_indices]]
            )
            edge_gradients[edge_indices] += (
                aggregate_adjoints
                * polarities[edge_indices]
                * strengths[sources[edge_indices]]
            )
            np.add.at(
                adjoints,
                sources[edge_indices],
                aggregate_adjoints
                * polarities[edge_indices]
                * qbaf.edge_weights[edge_indices],
            )
    return strengths[topic], base_gradients, edge_gradients


def _product_and_exclusions(values: list[float]) -> tuple[float, list[float]]:
    if not values:
        return 1.0, []
    prefix = [1.0] * (len(values) + 1)
    suffix = [1.0] * (len(values) + 1)
    for index, value in enumerate(values):
        prefix[index + 1] = prefix[index] * value
    for index in range(len(values) - 1, -1, -1):
        suffix[index] = suffix[index + 1] * values[index]
    exclusions = [prefix[index] * suffix[index + 1] for index in range(len(values))]
    return prefix[-1], exclusions


def _aggregate_with_derivatives(
    qbaf: EWQBAF,
    incoming_indices: list[int],
    strengths: np.ndarray,
    semantics: Semantics,
) -> tuple[float, list[float], list[float]]:
    if semantics in {"qe", "reb", "mlp"}:
        aggregate = 0.0
        strength_derivatives: list[float] = []
        weight_derivatives: list[float] = []
        for edge_index in incoming_indices:
            edge = qbaf.edges[edge_index]
            weight = qbaf.edge_weights[edge_index]
            aggregate += edge.polarity * weight * strengths[edge.source]
            strength_derivatives.append(edge.polarity * weight)
            weight_derivatives.append(edge.polarity * strengths[edge.source])
        return aggregate, strength_derivatives, weight_derivatives

    if semantics != "dfquad":
        raise ValueError(f"Unknown semantics: {semantics}")

    attack_positions = [
        position
        for position, edge_index in enumerate(incoming_indices)
        if qbaf.edges[edge_index].polarity == -1
    ]
    support_positions = [
        position
        for position, edge_index in enumerate(incoming_indices)
        if qbaf.edges[edge_index].polarity == 1
    ]
    attack_factors = [
        1.0
        - strengths[qbaf.edges[incoming_indices[position]].source]
        * qbaf.edge_weights[incoming_indices[position]]
        for position in attack_positions
    ]
    support_factors = [
        1.0
        - strengths[qbaf.edges[incoming_indices[position]].source]
        * qbaf.edge_weights[incoming_indices[position]]
        for position in support_positions
    ]
    attack_product, attack_exclusions = _product_and_exclusions(attack_factors)
    support_product, support_exclusions = _product_and_exclusions(support_factors)

    strength_derivatives = [0.0] * len(incoming_indices)
    weight_derivatives = [0.0] * len(incoming_indices)
    for local_index, position in enumerate(attack_positions):
        edge_index = incoming_indices[position]
        edge = qbaf.edges[edge_index]
        exclusion = attack_exclusions[local_index]
        strength_derivatives[position] = -qbaf.edge_weights[edge_index] * exclusion
        weight_derivatives[position] = -strengths[edge.source] * exclusion
    for local_index, position in enumerate(support_positions):
        edge_index = incoming_indices[position]
        edge = qbaf.edges[edge_index]
        exclusion = support_exclusions[local_index]
        strength_derivatives[position] = qbaf.edge_weights[edge_index] * exclusion
        weight_derivatives[position] = strengths[edge.source] * exclusion

    return attack_product - support_product, strength_derivatives, weight_derivatives


def _influence_with_derivatives(
    base_score: float, aggregate: float, semantics: Semantics
) -> tuple[float, float, float]:
    if semantics == "qe":
        scaled_square = aggregate * aggregate
        influence = scaled_square / (1.0 + scaled_square)
        influence_derivative = 2.0 * aggregate / ((1.0 + scaled_square) ** 2)
        if aggregate > 0.0:
            strength = base_score + influence * (1.0 - base_score)
            aggregate_derivative = influence_derivative * (1.0 - base_score)
        else:
            strength = base_score - influence * base_score
            aggregate_derivative = -influence_derivative * base_score
        return strength, 1.0 - influence, aggregate_derivative

    if semantics == "reb":
        exponential = math.exp(max(-700.0, min(700.0, aggregate)))
        numerator = 1.0 - base_score * base_score
        denominator = 1.0 + base_score * exponential
        strength = 1.0 - numerator / denominator
        base_derivative = (
            2.0 * base_score * denominator + numerator * exponential
        ) / (denominator * denominator)
        aggregate_derivative = (
            numerator * base_score * exponential / (denominator * denominator)
        )
        return strength, base_derivative, aggregate_derivative

    if semantics == "dfquad":
        if aggregate > 0.0:
            return (
                base_score + aggregate * (1.0 - base_score),
                1.0 - aggregate,
                1.0 - base_score,
            )
        return (
            base_score + aggregate * base_score,
            1.0 + aggregate,
            base_score,
        )

    if semantics == "mlp":
        epsilon = 1e-10
        clipped_base = max(epsilon, min(1.0 - epsilon, base_score))
        logit = math.log(clipped_base / (1.0 - clipped_base))
        z = logit + aggregate
        if z >= 0.0:
            exp_negative = math.exp(-z)
            strength = 1.0 / (1.0 + exp_negative)
        else:
            exp_positive = math.exp(z)
            strength = exp_positive / (1.0 + exp_positive)
        aggregate_derivative = strength * (1.0 - strength)
        if epsilon < base_score < 1.0 - epsilon:
            base_derivative = aggregate_derivative / (base_score * (1.0 - base_score))
        else:
            base_derivative = 0.0
        return strength, base_derivative, aggregate_derivative

    raise ValueError(f"Unknown semantics: {semantics}")


def strength_and_gradients(
    qbaf: EWQBAF, topic: int, semantics: Semantics
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return topic strength and all exact base-score/edge-weight gradients."""

    if semantics in {"qe", "reb", "mlp"}:
        return _sum_strength_and_gradients(qbaf, topic, semantics)

    order = topological_order(qbaf)
    incoming = _incoming_edges(qbaf)
    strengths = np.zeros(len(qbaf.names), dtype=float)
    base_derivatives = np.zeros(len(qbaf.names), dtype=float)
    aggregate_derivatives = np.zeros(len(qbaf.names), dtype=float)
    aggregate_strength_derivatives: list[list[float]] = [
        [] for _ in qbaf.names
    ]
    aggregate_weight_derivatives: list[list[float]] = [[] for _ in qbaf.names]

    for argument in order:
        aggregate, d_aggregate_d_strength, d_aggregate_d_weight = (
            _aggregate_with_derivatives(
                qbaf, incoming[argument], strengths, semantics
            )
        )
        strength, d_strength_d_base, d_strength_d_aggregate = (
            _influence_with_derivatives(
                qbaf.base_scores[argument], aggregate, semantics
            )
        )
        strengths[argument] = strength
        base_derivatives[argument] = d_strength_d_base
        aggregate_derivatives[argument] = d_strength_d_aggregate
        aggregate_strength_derivatives[argument] = d_aggregate_d_strength
        aggregate_weight_derivatives[argument] = d_aggregate_d_weight

    strength_adjoints = np.zeros(len(qbaf.names), dtype=float)
    base_gradients = np.zeros(len(qbaf.names), dtype=float)
    edge_gradients = np.zeros(len(qbaf.edges), dtype=float)
    strength_adjoints[topic] = 1.0

    for argument in reversed(order):
        strength_adjoint = strength_adjoints[argument]
        base_gradients[argument] += strength_adjoint * base_derivatives[argument]
        aggregate_adjoint = strength_adjoint * aggregate_derivatives[argument]
        for position, edge_index in enumerate(incoming[argument]):
            edge = qbaf.edges[edge_index]
            strength_adjoints[edge.source] += (
                aggregate_adjoint
                * aggregate_strength_derivatives[argument][position]
            )
            edge_gradients[edge_index] += (
                aggregate_adjoint
                * aggregate_weight_derivatives[argument][position]
            )

    return strengths[topic], base_gradients, edge_gradients


def evaluate_strength(qbaf: EWQBAF, topic: int, semantics: Semantics) -> float:
    if semantics in {"qe", "reb", "mlp"}:
        strengths, *_ = _sum_forward(qbaf, semantics)
        return float(strengths[topic])
    order = topological_order(qbaf)
    incoming = _incoming_edges(qbaf)
    strengths = np.zeros(len(qbaf.names), dtype=float)
    for argument in order:
        aggregate, _, _ = _aggregate_with_derivatives(
            qbaf, incoming[argument], strengths, semantics
        )
        strength, _, _ = _influence_with_derivatives(
            qbaf.base_scores[argument], aggregate, semantics
        )
        strengths[argument] = strength
    return strengths[topic]


def edge_weight_extrema(qbaf: EWQBAF, topic: int) -> tuple[EWQBAF, EWQBAF]:
    """Return the lower/upper edge configurations used in the 2026 paper."""
    maximum_qbaf = qbaf.copy()
    minimum_qbaf = qbaf.copy()
    for edge_index, edge in enumerate(qbaf.edges):
        maximum_qbaf.edge_weights[edge_index] = 1.0 if edge.polarity == 1 else 0.0
        if edge.target == topic:
            minimum_qbaf.edge_weights[edge_index] = (
                0.0 if edge.polarity == 1 else 1.0
            )
        else:
            minimum_qbaf.edge_weights[edge_index] = (
                1.0 if edge.polarity == 1 else 0.0
            )

    return minimum_qbaf, maximum_qbaf


def intervention_extreme(
    qbaf: EWQBAF, topic: int, scope: Scope, *, upper: bool
) -> EWQBAF:
    """Return a lower- or upper-attainability restart for one scope."""

    if scope == "edge":
        minimum_qbaf, maximum_qbaf = edge_weight_extrema(qbaf, topic)
        return maximum_qbaf if upper else minimum_qbaf

    candidate = qbaf.copy()
    candidate.base_scores.fill(0.0)
    if upper:
        candidate.base_scores[topic] = 1.0
    if scope == "joint":
        candidate.edge_weights.fill(0.0)
    return candidate


def edge_weight_bounds(
    qbaf: EWQBAF, topic: int, semantics: Semantics
) -> tuple[float, float]:
    """Compute the lower/upper attainable bounds used in the 2026 paper."""

    minimum_qbaf, maximum_qbaf = edge_weight_extrema(qbaf, topic)

    lower = evaluate_strength(minimum_qbaf, topic, semantics)
    upper = evaluate_strength(maximum_qbaf, topic, semantics)
    return min(lower, upper), max(lower, upper)


def solved_delta(
    initial_strength: float,
    candidate_strength: float,
    desired_strength: float,
    delta: float,
    numerical_tolerance: float = 1e-12,
) -> bool:
    if initial_strength < desired_strength:
        return (
            desired_strength - numerical_tolerance
            <= candidate_strength
            <= desired_strength + delta + numerical_tolerance
        )
    if initial_strength > desired_strength:
        return (
            desired_strength - delta - numerical_tolerance
            <= candidate_strength
            <= desired_strength + numerical_tolerance
        )
    return True


def _distance(
    initial_base_scores: np.ndarray,
    initial_edge_weights: np.ndarray,
    final_base_scores: np.ndarray,
    final_edge_weights: np.ndarray,
    scope: Scope,
) -> tuple[float, float]:
    components: list[np.ndarray] = []
    if scope in {"base", "joint"}:
        components.append(final_base_scores - initial_base_scores)
    if scope in {"edge", "joint"}:
        components.append(final_edge_weights - initial_edge_weights)
    vector = np.concatenate(components) if components else np.asarray([], dtype=float)
    return float(np.linalg.norm(vector, ord=1)), float(np.linalg.norm(vector, ord=2))


def find_contestability_solution(
    qbaf: EWQBAF,
    topic: int,
    desired_strength: float,
    semantics: Semantics,
    scope: Scope,
    *,
    step: float = 0.01,
    step_policy: StepPolicy = "adam",
    delta: float = 0.01,
    max_iterations: int = 1000,
    starting_point: EWQBAF | None = None,
    backtracking_factor: float = 0.5,
    max_backtracks: int = 25,
    adam_beta1: float = 0.9,
    adam_beta2: float = 0.999,
    adam_epsilon: float = 1e-8,
    fixed_base_indices: Iterable[int] = (),
    fixed_edge_indices: Iterable[int] = (),
) -> SearchResult:
    """Run the unified algorithm with fixed, target-aware, or Adam updates."""

    if step_policy not in {"fixed", "adaptive", "adam"}:
        raise ValueError(f"Unknown step policy: {step_policy}")
    if step <= 0.0:
        raise ValueError("The updating step must be positive")
    if not 0.0 <= adam_beta1 < 1.0 or not 0.0 <= adam_beta2 < 1.0:
        raise ValueError("Adam beta parameters must lie in [0,1)")
    if adam_epsilon <= 0.0:
        raise ValueError("Adam epsilon must be positive")

    candidate = qbaf.copy() if starting_point is None else starting_point.copy()
    if candidate.names != qbaf.names or candidate.edges != qbaf.edges:
        raise ValueError("The starting point must use the original arguments and edges")
    fixed_base = np.zeros(len(qbaf.names), dtype=bool)
    fixed_edge = np.zeros(len(qbaf.edges), dtype=bool)
    for index in fixed_base_indices:
        fixed_base[index] = True
    for index in fixed_edge_indices:
        fixed_edge[index] = True
    candidate.base_scores[fixed_base] = qbaf.base_scores[fixed_base]
    candidate.edge_weights[fixed_edge] = qbaf.edge_weights[fixed_edge]
    initial_base_scores = qbaf.base_scores.copy()
    initial_edge_weights = qbaf.edge_weights.copy()
    initial_strength = evaluate_strength(qbaf, topic, semantics)
    current_strength = evaluate_strength(candidate, topic, semantics)
    iterations = 0
    backtracks = 0
    termination = "maximum_iterations"
    adam_base_first_moment = np.zeros(len(qbaf.names), dtype=float)
    adam_base_second_moment = np.zeros(len(qbaf.names), dtype=float)
    adam_edge_first_moment = np.zeros(len(qbaf.edges), dtype=float)
    adam_edge_second_moment = np.zeros(len(qbaf.edges), dtype=float)

    while (
        not solved_delta(
            initial_strength, current_strength, desired_strength, delta
        )
        and iterations < max_iterations
    ):
        current_strength, base_gradients, edge_gradients = strength_and_gradients(
            candidate, topic, semantics
        )
        base_gradients[fixed_base] = 0.0
        edge_gradients[fixed_edge] = 0.0
        direction = 1.0 if desired_strength > current_strength else -1.0
        gradient_norm_squared = 0.0
        if scope in {"base", "joint"}:
            gradient_norm_squared += float(np.dot(base_gradients, base_gradients))
        if scope in {"edge", "joint"}:
            gradient_norm_squared += float(np.dot(edge_gradients, edge_gradients))
        if gradient_norm_squared <= 1e-24:
            termination = "stationary_point"
            break

        if step_policy == "adam":
            # Standard Adam applied to
            # 0.5 * (sigma(topic) - desired_strength)^2.
            residual = current_strength - desired_strength
            proposal = candidate.copy()
            adam_iteration = iterations + 1
            if scope in {"base", "joint"}:
                base_loss_gradients = residual * base_gradients
                adam_base_first_moment = (
                    adam_beta1 * adam_base_first_moment
                    + (1.0 - adam_beta1) * base_loss_gradients
                )
                adam_base_second_moment = (
                    adam_beta2 * adam_base_second_moment
                    + (1.0 - adam_beta2) * np.square(base_loss_gradients)
                )
                base_first_unbiased = adam_base_first_moment / (
                    1.0 - adam_beta1**adam_iteration
                )
                base_second_unbiased = adam_base_second_moment / (
                    1.0 - adam_beta2**adam_iteration
                )
                proposal.base_scores = np.clip(
                    candidate.base_scores
                    - step
                    * base_first_unbiased
                    / (np.sqrt(base_second_unbiased) + adam_epsilon),
                    0.0,
                    1.0,
                )
                proposal.base_scores[fixed_base] = qbaf.base_scores[fixed_base]
            if scope in {"edge", "joint"}:
                edge_loss_gradients = residual * edge_gradients
                adam_edge_first_moment = (
                    adam_beta1 * adam_edge_first_moment
                    + (1.0 - adam_beta1) * edge_loss_gradients
                )
                adam_edge_second_moment = (
                    adam_beta2 * adam_edge_second_moment
                    + (1.0 - adam_beta2) * np.square(edge_loss_gradients)
                )
                edge_first_unbiased = adam_edge_first_moment / (
                    1.0 - adam_beta1**adam_iteration
                )
                edge_second_unbiased = adam_edge_second_moment / (
                    1.0 - adam_beta2**adam_iteration
                )
                proposal.edge_weights = np.clip(
                    candidate.edge_weights
                    - step
                    * edge_first_unbiased
                    / (np.sqrt(edge_second_unbiased) + adam_epsilon),
                    0.0,
                    1.0,
                )
                proposal.edge_weights[fixed_edge] = qbaf.edge_weights[fixed_edge]
            if np.array_equal(proposal.base_scores, candidate.base_scores) and np.array_equal(
                proposal.edge_weights, candidate.edge_weights
            ):
                termination = "boundary_configuration"
                break
            candidate = proposal
            current_strength = evaluate_strength(candidate, topic, semantics)
            iterations += 1
            continue

        trial_step = step
        if step_policy == "adaptive":
            target_step = abs(desired_strength - current_strength) / gradient_norm_squared
            trial_step = min(step, target_step)

        accepted = False
        current_error = abs(desired_strength - current_strength)
        trials = 1 if step_policy == "fixed" else max_backtracks + 1
        for trial in range(trials):
            proposal = candidate.copy()
            if scope in {"base", "joint"}:
                proposal.base_scores = np.clip(
                    candidate.base_scores + direction * trial_step * base_gradients,
                    0.0,
                    1.0,
                )
                proposal.base_scores[fixed_base] = qbaf.base_scores[fixed_base]
            if scope in {"edge", "joint"}:
                proposal.edge_weights = np.clip(
                    candidate.edge_weights + direction * trial_step * edge_gradients,
                    0.0,
                    1.0,
                )
                proposal.edge_weights[fixed_edge] = qbaf.edge_weights[fixed_edge]
            proposed_strength = evaluate_strength(proposal, topic, semantics)
            proposed_error = abs(desired_strength - proposed_strength)
            if (
                step_policy == "fixed"
                or solved_delta(
                    initial_strength, proposed_strength, desired_strength, delta
                )
                or proposed_error < current_error - 1e-15
            ):
                candidate = proposal
                current_strength = proposed_strength
                accepted = True
                break
            trial_step *= backtracking_factor
            backtracks += 1

        if not accepted:
            termination = "line_search_failed"
            break
        iterations += 1

    success = solved_delta(
        initial_strength, current_strength, desired_strength, delta
    )
    if success:
        termination = "solved"
    l1_distance, l2_distance = _distance(
        initial_base_scores,
        initial_edge_weights,
        candidate.base_scores,
        candidate.edge_weights,
        scope,
    )
    return SearchResult(
        success=success,
        initial_strength=initial_strength,
        final_strength=current_strength,
        desired_strength=desired_strength,
        iterations=iterations,
        backtracks=backtracks,
        termination=termination,
        base_scores=candidate.base_scores.copy(),
        edge_weights=candidate.edge_weights.copy(),
        l1_distance=l1_distance,
        l2_distance=l2_distance,
    )


def finite_difference_gradients(
    qbaf: EWQBAF,
    topic: int,
    semantics: Semantics,
    epsilon: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference implementation used only to test the exact reverse pass."""

    base_gradients = np.zeros(len(qbaf.names), dtype=float)
    edge_gradients = np.zeros(len(qbaf.edges), dtype=float)
    for index in range(len(qbaf.names)):
        plus = qbaf.copy()
        minus = qbaf.copy()
        plus.base_scores[index] += epsilon
        minus.base_scores[index] -= epsilon
        base_gradients[index] = (
            evaluate_strength(plus, topic, semantics)
            - evaluate_strength(minus, topic, semantics)
        ) / (2.0 * epsilon)
    for index in range(len(qbaf.edges)):
        plus = qbaf.copy()
        minus = qbaf.copy()
        plus.edge_weights[index] += epsilon
        minus.edge_weights[index] -= epsilon
        edge_gradients[index] = (
            evaluate_strength(plus, topic, semantics)
            - evaluate_strength(minus, topic, semantics)
        ) / (2.0 * epsilon)
    return base_gradients, edge_gradients


def load_bags(
    paths: Iterable[str | Path], edge_seed: int
) -> list[tuple[Path, EWQBAF]]:
    edge_rng = random.Random(edge_seed)
    return [(Path(path), load_bag(path, edge_rng)) for path in paths]
