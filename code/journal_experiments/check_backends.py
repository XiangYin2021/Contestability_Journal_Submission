"""Compare NumPy analytical gradients with PyTorch autodiff on the 100 shared trees."""
import json
from pathlib import Path

import numpy as np
import torch

from cyclic_contestability import evaluate_cyclic
from experiment_common import bag_index
from unified_contestability import load_bags, strength_and_gradients


def main():
    paths = sorted(Path("bags").glob("binary_tree_*.bag"), key=bag_index)
    if len(paths) != 100:
        raise ValueError("Expected the 100 effectiveness trees")
    torch.set_num_threads(1)
    errors = {s: np.zeros(3) for s in ("qe", "reb", "dfquad")}
    for _, graph in load_bags(paths, 2026):
        topic = graph.names.index("0")
        for semantics, maxima in errors.items():
            value, base, edge = strength_and_gradients(graph, topic, semantics)
            check = evaluate_cyclic(graph, topic, semantics, gradients=True, tolerance=0)
            if not check.converged:
                raise RuntimeError("Acyclic propagation failed to stabilise")
            maxima[:] = np.maximum(maxima, [abs(value - check.strength),
                np.max(abs(base - check.base_gradients)), np.max(abs(edge - check.edge_gradients))])
    results = {s: dict(zip(("strength", "base_gradient", "edge_gradient"), v.tolist())) for s, v in errors.items()}
    output = Path("results/backend_differences.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(output.read_text())
    if any(max(values) >= 1e-15 for values in errors.values()):
        raise RuntimeError("Maximum difference exceeds the reported precision")


if __name__ == "__main__":
    main()
