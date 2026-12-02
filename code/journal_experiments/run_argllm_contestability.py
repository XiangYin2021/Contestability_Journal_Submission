"""Run the base-score contestability case study on Argumentative LLM QBAFs.

The experiment uses the six GPT-4o-mini result files (three datasets and two
argumentation depths) bundled in the user-provided Argumentative LLM archive.
Instances containing an ``N/A`` argument are excluded.  The topic argument
``db0`` and every edge are fixed; only non-topic base scores may be modified.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import statistics
import time
from typing import Any, Iterable
from zipfile import ZipFile

import numpy as np

from unified_contestability import (
    EWQBAF,
    Edge,
    SearchResult,
    Semantics,
    evaluate_strength,
    find_contestability_solution,
)


DATASET_LABELS = {
    "tqa": "TruthfulClaim",
    "strategy": "StrategyClaim",
    "medqa": "MedClaim",
}
SEMANTICS: tuple[Semantics, ...] = ("dfquad", "qe", "reb")
SEMANTICS_LABELS: dict[Semantics, str] = {
    "dfquad": "dfquad",
    "qe": "qe",
    "reb": "euler",
}
RESULT_PATTERN = re.compile(
    r"(?:^|/)final-test-results/gpt-4o-mini/"
    r"(?P<dataset>tqa|strategy|medqa)/"
    r"AM-gabriel_UE-analyst_V-False_D-(?P<depth>[12])\.json$"
)


def _is_na_argument(argument: dict[str, Any]) -> bool:
    text = str(argument.get("argument", "")).strip().upper()
    return text == "N/A"


def qbaf_from_bag(bag: dict[str, Any]) -> tuple[EWQBAF, int]:
    rows = bag["arguments"]
    names = tuple(rows)
    name_to_index = {name: index for index, name in enumerate(names)}
    edges: list[Edge] = []
    for source, target in bag["attacks"]:
        edges.append(Edge(name_to_index[source], name_to_index[target], -1))
    for source, target in bag["supports"]:
        edges.append(Edge(name_to_index[source], name_to_index[target], 1))
    qbaf = EWQBAF(
        names=names,
        base_scores=np.asarray(
            [float(rows[name]["initial_weight"]) for name in names], dtype=float
        ),
        edges=tuple(edges),
        edge_weights=np.ones(len(edges), dtype=float),
    )
    return qbaf, name_to_index["db0"]


def load_cases(archive: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    with ZipFile(archive) as bundle:
        members: list[tuple[str, str, int]] = []
        for member in bundle.namelist():
            match = RESULT_PATTERN.search(member.replace("\\", "/"))
            if match:
                members.append(
                    (member, match.group("dataset"), int(match.group("depth")))
                )
        if len(members) != 6:
            raise ValueError(
                f"Expected six GPT-4o-mini result files, found {len(members)}"
            )
        for member, dataset_key, depth in sorted(
            members, key=lambda row: (row[1], row[2])
        ):
            payload = json.loads(bundle.read(member))
            for source_index, record in enumerate(payload["data"]):
                bag = record["base"]["bag"]
                arguments = list(bag["arguments"].values())
                if any(_is_na_argument(argument) for argument in arguments):
                    continue
                qbaf, topic = qbaf_from_bag(bag)
                if qbaf.base_scores[topic] != 0.5:
                    raise ValueError(
                        f"Expected topic base score 0.5 in {member}, row {source_index}"
                    )
                cases.append(
                    {
                        "dataset": DATASET_LABELS[dataset_key],
                        "dataset_key": dataset_key,
                        "depth": depth,
                        "source_index": source_index,
                        "label": bool(record["valid"]),
                        "stored_dfquad_prediction": float(
                            record["base"]["prediction"]
                        ),
                        "qbaf": qbaf,
                        "topic": topic,
                    }
                )
    return cases


def _prediction(strength: float) -> bool:
    return strength > 0.5


def _candidate_start(
    qbaf: EWQBAF, topic: int, attempt: int, seed: int
) -> EWQBAF | None:
    if attempt == 0:
        return None
    candidate = qbaf.copy()
    rng = np.random.default_rng(seed)
    modifiable = np.ones(len(qbaf.names), dtype=bool)
    modifiable[topic] = False
    if attempt <= 3:
        scales = (0.005, 0.02, 0.08)
        candidate.base_scores[modifiable] = np.clip(
            candidate.base_scores[modifiable]
            + rng.normal(0.0, scales[attempt - 1], np.count_nonzero(modifiable)),
            0.0,
            1.0,
        )
    else:
        candidate.base_scores[modifiable] = rng.uniform(
            0.0, 1.0, np.count_nonzero(modifiable)
        )
    candidate.base_scores[topic] = qbaf.base_scores[topic]
    return candidate


def solve_classification(
    qbaf: EWQBAF,
    topic: int,
    label: bool,
    semantics: Semantics,
    *,
    step: float,
    max_iterations: int,
    max_attempts: int,
    seed: int,
    classification_margin: float,
) -> tuple[SearchResult, int, float]:
    desired = 0.5 + classification_margin if label else 0.5 - classification_margin
    successful: list[tuple[SearchResult, int]] = []
    last_result: SearchResult | None = None
    started = time.perf_counter()
    for attempt in range(max_attempts):
        result = find_contestability_solution(
            qbaf,
            topic,
            desired,
            semantics,
            "base",
            step=step,
            step_policy="adam",
            delta=0.01,
            max_iterations=max_iterations,
            starting_point=_candidate_start(qbaf, topic, attempt, seed + attempt),
            fixed_base_indices=(topic,),
        )
        last_result = result
        if result.base_scores[topic] != qbaf.base_scores[topic]:
            raise RuntimeError("The fixed topic base score was modified")
        if result.success and _prediction(result.final_strength) == label:
            successful.append((result, attempt + 1))
            # The original start is preferred when it succeeds.  Extra starts
            # are used only to escape a stationary point or boundary.
            if attempt == 0:
                break
    if successful:
        result, attempts = min(successful, key=lambda item: item[0].l1_distance)
    else:
        assert last_result is not None
        result, attempts = last_result, max_attempts
    return result, attempts, time.perf_counter() - started


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return statistics.fmean(values) if values else float("nan")


def _median(values: Iterable[float]) -> float:
    values = list(values)
    return statistics.median(values) if values else float("nan")


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    group_keys = sorted(
        {(row["semantics"], row["dataset"], row["depth"]) for row in rows}
    )
    for semantics, dataset, depth in group_keys:
        group = [
            row
            for row in rows
            if row["semantics"] == semantics
            and row["dataset"] == dataset
            and row["depth"] == depth
        ]
        attempted = [row for row in group if row["initially_incorrect"]]
        solved = [row for row in attempted if row["success"]]
        summaries.append(
            {
                "semantics": semantics,
                "dataset": dataset,
                "depth": depth,
                "eligible_qbafs": len(group),
                "initial_errors": len(attempted),
                "initial_accuracy": (len(group) - len(attempted)) / len(group),
                "solved": len(solved),
                "success_rate": len(solved) / len(attempted) if attempted else 1.0,
                "post_accuracy": (len(group) - len(attempted) + len(solved))
                / len(group),
                "mean_l1_distance": _mean(row["l1_distance"] for row in solved),
                "median_l1_distance": _median(row["l1_distance"] for row in solved),
                "mean_l2_distance": _mean(row["l2_distance"] for row in solved),
                "median_l2_distance": _median(row["l2_distance"] for row in solved),
                "mean_changed_arguments": _mean(
                    row["changed_arguments"] for row in solved
                ),
                "median_iterations": _median(row["iterations"] for row in solved),
                "mean_runtime_seconds": _mean(
                    row["runtime_seconds"] for row in attempted
                ),
                "total_runtime_seconds": sum(
                    row["runtime_seconds"] for row in attempted
                ),
            }
        )
    for semantics in SEMANTICS_LABELS.values():
        group = [row for row in rows if row["semantics"] == semantics]
        attempted = [row for row in group if row["initially_incorrect"]]
        solved = [row for row in attempted if row["success"]]
        summaries.append(
            {
                "semantics": semantics,
                "dataset": "ALL",
                "depth": "ALL",
                "eligible_qbafs": len(group),
                "initial_errors": len(attempted),
                "initial_accuracy": (len(group) - len(attempted)) / len(group),
                "solved": len(solved),
                "success_rate": len(solved) / len(attempted) if attempted else 1.0,
                "post_accuracy": (len(group) - len(attempted) + len(solved))
                / len(group),
                "mean_l1_distance": _mean(row["l1_distance"] for row in solved),
                "median_l1_distance": _median(row["l1_distance"] for row in solved),
                "mean_l2_distance": _mean(row["l2_distance"] for row in solved),
                "median_l2_distance": _median(row["l2_distance"] for row in solved),
                "mean_changed_arguments": _mean(
                    row["changed_arguments"] for row in solved
                ),
                "median_iterations": _median(row["iterations"] for row in solved),
                "mean_runtime_seconds": _mean(
                    row["runtime_seconds"] for row in attempted
                ),
                "total_runtime_seconds": sum(
                    row["runtime_seconds"] for row in attempted
                ),
            }
        )
    return summaries


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> None:
    cases = load_cases(args.archive)
    validation_errors = []
    rows: list[dict[str, Any]] = []
    for case_number, case in enumerate(cases):
        qbaf = case["qbaf"]
        topic = case["topic"]
        dfquad = evaluate_strength(qbaf, topic, "dfquad")
        validation_errors.append(abs(dfquad - case["stored_dfquad_prediction"]))
        for semantics in SEMANTICS:
            initial_strength = evaluate_strength(qbaf, topic, semantics)
            initially_incorrect = _prediction(initial_strength) != case["label"]
            result: SearchResult | None = None
            attempts = 0
            runtime = 0.0
            if initially_incorrect:
                result, attempts, runtime = solve_classification(
                    qbaf,
                    topic,
                    case["label"],
                    semantics,
                    step=args.step,
                    max_iterations=args.max_iterations,
                    max_attempts=args.max_attempts,
                    seed=args.seed + 100 * case_number,
                    classification_margin=args.classification_margin,
                )
                final_strength = result.final_strength
                changes = np.abs(result.base_scores - qbaf.base_scores)
                success = result.success and _prediction(final_strength) == case["label"]
            else:
                final_strength = initial_strength
                changes = np.zeros(len(qbaf.names), dtype=float)
                success = True
            rows.append(
                {
                    "semantics": SEMANTICS_LABELS[semantics],
                    "dataset": case["dataset"],
                    "depth": case["depth"],
                    "source_index": case["source_index"],
                    "label": int(case["label"]),
                    "arguments": len(qbaf.names),
                    "modifiable_arguments": len(qbaf.names) - 1,
                    "initial_strength": initial_strength,
                    "initial_prediction": int(_prediction(initial_strength)),
                    "initially_incorrect": int(initially_incorrect),
                    "attempts": attempts,
                    "success": int(success),
                    "final_strength": final_strength,
                    "final_prediction": int(_prediction(final_strength)),
                    "iterations": result.iterations if result else 0,
                    "termination": result.termination if result else "not_required",
                    "l1_distance": result.l1_distance if result else 0.0,
                    "l2_distance": result.l2_distance if result else 0.0,
                    "mean_absolute_change": float(np.mean(changes[:-1]))
                    if topic == len(qbaf.names) - 1
                    else float(np.mean(np.delete(changes, topic))),
                    "maximum_absolute_change": float(np.max(changes)),
                    "changed_arguments": int(np.count_nonzero(changes > 1e-12)),
                    "runtime_seconds": runtime,
                }
            )

    max_validation_error = max(validation_errors)
    if max_validation_error > 1e-10:
        raise RuntimeError(
            "DF-QuAD implementation does not reproduce stored predictions: "
            f"maximum absolute error {max_validation_error}"
        )

    summaries = summarize(rows)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cases.csv", rows)
    write_csv(output / "summary.csv", summaries)
    metadata = {
        "archive": str(args.archive.resolve()),
        "model": "gpt-4o-mini",
        "semantics": list(SEMANTICS_LABELS.values()),
        "scope": "non-topic base scores only",
        "edge_weights": 1.0,
        "topic_base_score": 0.5,
        "classification_rule": "true iff topic strength > 0.5",
        "classification_margin": args.classification_margin,
        "optimizer": "Adam",
        "learning_rate": args.step,
        "maximum_iterations": args.max_iterations,
        "maximum_attempts": args.max_attempts,
        "seed": args.seed,
        "eligible_qbafs": len(cases),
        "excluded_na_qbafs": 3000 - len(cases),
        "dfquad_prediction_validation_max_abs_error": max_validation_error,
        "summaries": summaries,
    }
    (output / "summary.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, allow_nan=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archive", type=Path, default=Path("data/argllm-graphs.zip")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/argllm_contestability")
    )
    parser.add_argument("--step", type=float, default=0.01)
    parser.add_argument("--max-iterations", type=int, default=1000)
    parser.add_argument("--max-attempts", type=int, default=15)
    parser.add_argument("--classification-margin", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20260923)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
