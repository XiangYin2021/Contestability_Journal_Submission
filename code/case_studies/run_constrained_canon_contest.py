"""Run an edge-only Canon G3 contest with two user-fixed preferences."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "journal_experiments"))

from unified_contestability import (  # noqa: E402
    EWQBAF,
    Edge,
    evaluate_strength,
    find_contestability_solution,
)


def load_json_qbaf(path: Path) -> EWQBAF:
    payload = json.loads(path.read_text(encoding="utf-8"))
    arguments = payload["arguments"]
    name_to_index = {
        argument["id"]: index for index, argument in enumerate(arguments)
    }
    edges = tuple(
        Edge(
            source=name_to_index[relation["source"]],
            target=name_to_index[relation["target"]],
            polarity=1 if relation["type"] == "support" else -1,
        )
        for relation in payload["relations"]
    )
    return EWQBAF(
        names=tuple(argument["label"] for argument in arguments),
        base_scores=np.asarray(
            [argument["base_score"] for argument in arguments], dtype=float
        ),
        edges=edges,
        edge_weights=np.asarray(
            [relation["weight"] for relation in payload["relations"]], dtype=float
        ),
    )


def main() -> None:
    source = ROOT / "results" / "hu_liu_qbafs" / "canon_g3.ewqbaf.json"
    output = (
        ROOT
        / "results"
        / "hu_liu_qbafs"
        / "canon_fixed_preference_contest.json"
    )
    qbaf = load_json_qbaf(source)
    topic = qbaf.names.index("Canon G3")

    fixed_values = {"battery": 0.0, "picture": 1.0}
    fixed_edge_indices: list[int] = []
    for edge_index, edge in enumerate(qbaf.edges):
        source_name = qbaf.names[edge.source]
        if source_name in fixed_values:
            qbaf.edge_weights[edge_index] = fixed_values[source_name]
            fixed_edge_indices.append(edge_index)

    if len(fixed_edge_indices) != len(fixed_values):
        found = {qbaf.names[qbaf.edges[index].source] for index in fixed_edge_indices}
        raise ValueError(f"Missing fixed edges: {set(fixed_values) - found}")

    initial_weights = qbaf.edge_weights.copy()
    initial_strength = evaluate_strength(qbaf, topic, "qe")
    result = find_contestability_solution(
        qbaf,
        topic,
        desired_strength=0.49,
        semantics="qe",
        scope="edge",
        step=0.02,
        step_policy="adam",
        delta=0.01,
        max_iterations=1000,
        fixed_edge_indices=fixed_edge_indices,
    )

    changes = []
    for edge_index, edge in enumerate(qbaf.edges):
        before = float(initial_weights[edge_index])
        after = float(result.edge_weights[edge_index])
        if abs(after - before) > 1e-12 or edge_index in fixed_edge_indices:
            changes.append(
                {
                    "argument": qbaf.names[edge.source],
                    "relation": "support" if edge.polarity == 1 else "attack",
                    "initial_weight_after_user_fix": before,
                    "final_weight": after,
                    "fixed_by_user": edge_index in fixed_edge_indices,
                    "absolute_change": abs(after - before),
                }
            )
    changes.sort(key=lambda row: (-row["absolute_change"], row["argument"]))

    payload = {
        "product": "Canon G3",
        "semantics": "quadratic energy",
        "scope": "edge",
        "optimizer": "Adam",
        "learning_rate": 0.02,
        "desired_strength": 0.49,
        "delta": 0.01,
        "fixed_preferences": fixed_values,
        "initial_strength_after_user_fix": float(initial_strength),
        "success": bool(result.success),
        "final_strength": float(result.final_strength),
        "iterations": int(result.iterations),
        "termination": str(result.termination),
        "l1_distance_from_user_fixed_start": float(result.l1_distance),
        "l2_distance_from_user_fixed_start": float(result.l2_distance),
        "fixed_values_preserved": bool(all(
            abs(result.edge_weights[index] - qbaf.edge_weights[index]) <= 1e-12
            for index in fixed_edge_indices
        )),
        "changed_edges": changes,
    }
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({key: value for key, value in payload.items() if key != "changed_edges"}, indent=2))
    print(f"changed_edges={sum(not row['fixed_by_user'] for row in changes)}")
    print(f"output={output}")


if __name__ == "__main__":
    main()
