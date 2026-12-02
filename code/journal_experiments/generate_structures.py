"""Generate the tree and sparse cyclic structures used in the experiments."""

from __future__ import annotations

from pathlib import Path
import random


def generate_trees(
    output: Path,
    branching: int,
    depth: int,
    count: int,
    seed: int,
    prefix: str | None = None,
) -> list[Path]:
    if branching < 2 or depth < 1:
        raise ValueError("branching must be at least 2 and depth at least 1")
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    number_of_arguments = (branching**depth - 1) // (branching - 1)
    paths: list[Path] = []
    prefix = prefix or f"tree_b{branching}_d{depth}"
    for instance in range(count):
        path = output / f"{prefix}_{instance}.bag"
        lines = [
            f"arg({argument}, {round(rng.uniform(0.0, 1.0), 2)})."
            for argument in range(number_of_arguments)
        ]
        for argument in range(1, number_of_arguments):
            parent = (argument - 1) // branching
            relation = "att" if rng.choice((True, False)) else "sup"
            lines.append(f"{relation}({argument}, {parent}).")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        paths.append(path)
    return paths


def generate_cyclic_benchmarks(
    output: Path,
    number_of_arguments: int,
    count: int,
    seed: int,
) -> list[Path]:
    """Generate sparse cyclic benchmarks with a non-feedback topic argument.

    The construction follows the KR-2024 ratio of one relation per argument.
    Argument 0 is the topic (equivalently, a randomly designated argument that
    is relabelled as 0).  It has no outgoing relation, at least one incoming
    relation, and a directed cycle among its ancestors.  These requirements
    preserve genuine cyclic dependence while making a common target known to
    be attainable under base-score, edge-weight, and joint interventions.
    """

    if number_of_arguments < 4:
        raise ValueError("cyclic benchmarks require at least four arguments")
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + 1_000_003 * number_of_arguments)
    paths: list[Path] = []
    for instance in range(count):
        cycle_nodes = rng.sample(range(1, number_of_arguments), 3)
        edges: set[tuple[int, int]] = {
            (cycle_nodes[0], cycle_nodes[1]),
            (cycle_nodes[1], cycle_nodes[2]),
            (cycle_nodes[2], cycle_nodes[0]),
            (cycle_nodes[0], 0),
        }
        while len(edges) < number_of_arguments:
            source = rng.randrange(1, number_of_arguments)
            target = rng.randrange(number_of_arguments)
            edges.add((source, target))

        lines = [
            f"arg({argument}, {round(rng.uniform(0.0, 1.0), 2)})."
            for argument in range(number_of_arguments)
        ]
        for source, target in sorted(edges):
            relation = "att" if rng.choice((True, False)) else "sup"
            lines.append(f"{relation}({source}, {target}).")
        path = output / f"cyclic_n{number_of_arguments}_{instance}.bag"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        paths.append(path)
    return paths


def prepare_effectiveness_trees(output: Path) -> None:
    """Recover the original 100 named binary trees. The digest ignores platform newlines."""
    import hashlib
    paths = [output / f"binary_tree_{i}.bag" for i in range(100)]
    if not any(p.exists() for p in paths):
        generate_trees(output, 2, 7, 100, 1, prefix="binary_tree")
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_text(encoding="utf-8").encode("utf-8"))
    if digest.hexdigest() != "73cc65aa2052f2757b834c6552291042c9ae80fa312e5c0723f1fbc6c5990ebb":
        raise ValueError(f"Input tree set differs from the paper at {output}")
