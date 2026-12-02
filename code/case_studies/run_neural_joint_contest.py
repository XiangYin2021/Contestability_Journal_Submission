"""Train a bounded sigmoid MLP and repair its errors by joint contestation.

The measured input sample and output bias are fixed during every repair.
Only hidden-neuron base scores and connection magnitudes may change; signs
are fixed by the trained network. Every erroneous test case starts from the
same trained model, so the independent repairs are not combined.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "journal_experiments"))
from unified_contestability import (  # noqa: E402
    EWQBAF,
    Edge,
    evaluate_strength,
    find_contestability_solution,
    strength_and_gradients,
)

INPUT_COUNT = 8
HIDDEN_COUNT = 32
TOPIC = INPUT_COUNT + HIDDEN_COUNT
MISSING_ZERO_COLUMNS = (1, 2, 3, 4, 5)


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class SigmoidMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Linear(INPUT_COUNT, HIDDEN_COUNT)
        self.output = nn.Linear(HIDDEN_COUNT, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.output(torch.sigmoid(self.hidden(inputs))).squeeze(-1)


def load_and_preprocess(source: Path, seed: int):
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        feature_names = tuple(name for name in reader.fieldnames if name != "Label")
        records = list(reader)
    raw = np.array([[float(row[name]) for name in feature_names] for row in records])
    labels = np.array([int(row["Label"]) for row in records])
    if raw.shape != (768, INPUT_COUNT) or np.bincount(labels).tolist() != [500, 268]:
        raise ValueError("Unexpected Pima dataset dimensions or label counts")
    indices = np.arange(len(labels))
    train_validation, test = train_test_split(
        indices, test_size=0.2, random_state=seed, stratify=labels,
    )
    train, validation = train_test_split(
        train_validation, test_size=0.25, random_state=seed,
        stratify=labels[train_validation],
    )
    processed = raw.copy()
    medians: dict[str, float] = {}
    for column in MISSING_ZERO_COLUMNS:
        observed = raw[train, column]
        observed = observed[observed != 0]
        median = float(np.median(observed))
        medians[feature_names[column]] = median
        processed[processed[:, column] == 0, column] = median
    minimum = processed[train].min(axis=0)
    maximum = processed[train].max(axis=0)
    scaled = np.clip((processed - minimum) / (maximum - minimum), 0.0, 1.0)
    scaled = 0.01 + 0.98 * scaled
    preprocessing = {
        "feature_names": feature_names,
        "zero_as_missing_features": [feature_names[column] for column in MISSING_ZERO_COLUMNS],
        "training_medians": medians,
        "training_minimum": minimum.tolist(),
        "training_maximum": maximum.tolist(),
        "input_range": [0.01, 0.99],
        "split_seed": seed,
        "train_indices_zero_based": train.tolist(),
        "validation_indices_zero_based": validation.tolist(),
        "test_indices_zero_based": test.tolist(),
        "split_sizes": {"train": len(train), "validation": len(validation), "test": len(test)},
        "data_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "all_statistics_fitted_on_training_split": True,
    }
    return raw, scaled, labels, feature_names, train, validation, test, preprocessing


def predict(model: SigmoidMLP, inputs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(model(torch.as_tensor(inputs))).numpy()


def train_model(inputs, labels, train, validation, args):
    model = SigmoidMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.training_rate)
    loss_function = nn.BCEWithLogitsLoss()
    train_inputs = torch.as_tensor(inputs[train])
    train_labels = torch.as_tensor(labels[train], dtype=torch.float64)
    validation_inputs = torch.as_tensor(inputs[validation])
    validation_labels = torch.as_tensor(labels[validation], dtype=torch.float64)
    generator = torch.Generator().manual_seed(args.seed)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    history = []
    stale_epochs = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = torch.randperm(len(train), generator=generator)
        total_loss = 0.0
        for start in range(0, len(train), args.batch_size):
            batch = permutation[start:start + args.batch_size]
            optimizer.zero_grad()
            loss = loss_function(model(train_inputs[batch]), train_labels[batch])
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                model.hidden.weight.clamp_(-1.0, 1.0)
                model.output.weight.clamp_(-1.0, 1.0)
            total_loss += float(loss.detach()) * len(batch)
        model.eval()
        with torch.no_grad():
            validation_loss = float(loss_function(model(validation_inputs), validation_labels))
        history.append({
            "epoch": epoch,
            "training_loss": total_loss / len(train),
            "validation_loss": validation_loss,
        })
        if validation_loss < best_loss - 1e-6:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
        if epoch % 100 == 0:
            print(f"training epoch={epoch} validation_loss={validation_loss:.6f}", flush=True)
        if stale_epochs >= args.patience:
            break
    model.load_state_dict(best_state)
    return model, history, {
        "selected_epoch": best_epoch,
        "executed_epochs": len(history),
        "best_validation_loss": best_loss,
        "selection_criterion": "minimum validation binary cross entropy",
    }


def model_to_qbaf(model: SigmoidMLP, sample: np.ndarray, feature_names) -> EWQBAF:
    hidden_weights = model.hidden.weight.detach().numpy()
    output_weights = model.output.weight.detach().numpy()
    hidden_base = torch.sigmoid(model.hidden.bias).detach().numpy()
    output_base = torch.sigmoid(model.output.bias).detach().numpy()
    edges = []
    weights = []
    for hidden in range(HIDDEN_COUNT):
        for feature in range(INPUT_COUNT):
            signed_weight = float(hidden_weights[hidden, feature])
            edges.append(Edge(feature, INPUT_COUNT + hidden, 1 if signed_weight >= 0 else -1))
            weights.append(abs(signed_weight))
    for hidden in range(HIDDEN_COUNT):
        signed_weight = float(output_weights[0, hidden])
        edges.append(Edge(INPUT_COUNT + hidden, TOPIC, 1 if signed_weight >= 0 else -1))
        weights.append(abs(signed_weight))
    return EWQBAF(
        names=tuple(feature_names) + tuple(f"h{index + 1}" for index in range(HIDDEN_COUNT)) + ("Diabetes",),
        base_scores=np.concatenate([sample, hidden_base, output_base]),
        edges=tuple(edges),
        edge_weights=np.array(weights),
    )


def qbaf_to_model(qbaf: EWQBAF) -> SigmoidMLP:
    if np.any(qbaf.base_scores[INPUT_COUNT:] <= 0.0) or np.any(qbaf.base_scores[INPUT_COUNT:] >= 1.0):
        raise ValueError("A finite-bias sigmoid MLP requires interior non-input base scores")
    model = SigmoidMLP()
    signed = np.array([edge.polarity * weight for edge, weight in zip(qbaf.edges, qbaf.edge_weights)])
    bases = qbaf.base_scores[INPUT_COUNT:]
    biases = np.log(bases / (1.0 - bases))
    with torch.no_grad():
        model.hidden.weight.copy_(torch.from_numpy(signed[:INPUT_COUNT * HIDDEN_COUNT].reshape(HIDDEN_COUNT, INPUT_COUNT)))
        model.output.weight.copy_(torch.from_numpy(signed[INPUT_COUNT * HIDDEN_COUNT:].reshape(1, HIDDEN_COUNT)))
        model.hidden.bias.copy_(torch.from_numpy(biases[:HIDDEN_COUNT]))
        model.output.bias.copy_(torch.from_numpy(biases[HIDDEN_COUNT:]))
    return model


def qbaf_payload(qbaf: EWQBAF) -> dict:
    return {
        "arguments": [{"id": index, "label": name, "base_score": float(qbaf.base_scores[index])}
                      for index, name in enumerate(qbaf.names)],
        "relations": [{"source": edge.source, "target": edge.target,
                       "type": "support" if edge.polarity == 1 else "attack", "weight": float(weight)}
                      for edge, weight in zip(qbaf.edges, qbaf.edge_weights)],
        "topic_index": TOPIC,
        "semantics": "mlp",
    }


def verify_gradients(qbaf: EWQBAF) -> dict:
    _, base_gradient, edge_gradient = strength_and_gradients(qbaf, TOPIC, "mlp")
    bases = torch.tensor(qbaf.base_scores[INPUT_COUNT:], requires_grad=True)
    magnitudes = torch.tensor(qbaf.edge_weights, requires_grad=True)
    polarities = torch.tensor([edge.polarity for edge in qbaf.edges])
    signed = magnitudes * polarities
    hidden_weights = signed[:INPUT_COUNT * HIDDEN_COUNT].reshape(HIDDEN_COUNT, INPUT_COUNT)
    output_weights = signed[INPUT_COUNT * HIDDEN_COUNT:]
    bias = torch.log(bases / (1.0 - bases))
    inputs = torch.tensor(qbaf.base_scores[:INPUT_COUNT])
    hidden = torch.sigmoid(hidden_weights @ inputs + bias[:HIDDEN_COUNT])
    strength = torch.sigmoid(output_weights @ hidden + bias[HIDDEN_COUNT])
    strength.backward()
    base_error = float(np.max(np.abs(base_gradient[INPUT_COUNT:] - bases.grad.numpy())))
    edge_error = float(np.max(np.abs(edge_gradient - magnitudes.grad.numpy())))
    if max(base_error, edge_error) > 1e-10:
        raise AssertionError("The exact EW-QBAF gradients disagree with PyTorch autograd")
    return {"base_gradient_max_absolute_error": base_error, "edge_gradient_max_absolute_error": edge_error}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "pima.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "neural_joint_contest")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--training-rate", type=float, default=0.01)
    parser.add_argument("--contest-rate", type=float, default=0.01)
    parser.add_argument("--delta", type=float, default=0.01)
    parser.add_argument("--max-iterations", type=int, default=1000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True)
    raw, inputs, labels, features, train, validation, test, preprocessing = load_and_preprocess(args.data, args.seed)
    write_json(args.output / "preprocessing.json", preprocessing)
    print(f"split: train={len(train)}, validation={len(validation)}, test={len(test)}", flush=True)
    started = time.perf_counter()
    model, history, training_metadata = train_model(inputs, labels, train, validation, args)
    training_seconds = time.perf_counter() - started
    torch.save(model.state_dict(), args.output / "trained_model.pt")
    write_rows(args.output / "training_history.csv", history)
    probabilities = predict(model, inputs)
    predictions = (probabilities > 0.5).astype(int)
    accuracies = {name: float(np.mean(predictions[indices] == labels[indices]))
                  for name, indices in (("train", train), ("validation", validation), ("test", test))}
    mapping_errors = []
    for row in range(len(inputs)):
        qbaf = model_to_qbaf(model, inputs[row], features)
        mapping_errors.append(abs(evaluate_strength(qbaf, TOPIC, "mlp") - probabilities[row]))
    mapping_max_error = float(max(mapping_errors))
    if mapping_max_error > 1e-10:
        raise AssertionError("The MLP and EW-QBAF do not agree")
    erroneous_indices = test[predictions[test] != labels[test]]
    if not len(erroneous_indices):
        raise ValueError("No erroneous held-out samples to repair")
    # Choose the most confidently wrong case before running any repair.
    representative = int(max(erroneous_indices, key=lambda index: abs(probabilities[index] - 0.5)))
    gradient_validation = verify_gradients(model_to_qbaf(model, inputs[representative], features))
    print(f"selected_epoch={training_metadata['selected_epoch']} accuracy={accuracies} test_errors={len(erroneous_indices)}", flush=True)
    fixed_base_indices = tuple(range(INPUT_COUNT)) + (TOPIC,)
    test_predictions = predictions[test]
    rows = []
    representative_payload = None
    for count, row in enumerate(erroneous_indices, start=1):
        row = int(row)
        qbaf = model_to_qbaf(model, inputs[row], features)
        desired = 0.5001 if labels[row] else 0.4999
        started = time.perf_counter()
        result = find_contestability_solution(
            qbaf, TOPIC, desired_strength=desired, semantics="mlp", scope="joint",
            step=args.contest_rate, step_policy="adam", delta=args.delta,
            max_iterations=args.max_iterations, fixed_base_indices=fixed_base_indices,
        )
        seconds = time.perf_counter() - started
        modified = qbaf.copy()
        modified.base_scores = result.base_scores
        modified.edge_weights = result.edge_weights
        repaired_model = qbaf_to_model(modified)
        repaired_probabilities = predict(repaired_model, inputs[test])
        repaired_predictions = (repaired_probabilities > 0.5).astype(int)
        case_test_position = int(np.flatnonzero(test == row)[0])
        output_error = abs(float(repaired_probabilities[case_test_position]) - result.final_strength)
        fixed_error = float(np.max(np.abs(modified.base_scores[list(fixed_base_indices)] - qbaf.base_scores[list(fixed_base_indices)])))
        if output_error > 1e-10 or fixed_error != 0.0:
            raise AssertionError("Returned model equivalence or fixed-parameter check failed")
        base_difference = modified.base_scores - qbaf.base_scores
        edge_difference = modified.edge_weights - qbaf.edge_weights
        signed_weights = np.array([edge.polarity * weight for edge, weight in zip(modified.edges, modified.edge_weights)])
        other = np.arange(len(test)) != case_test_position
        record = {
            "dataset_row_index_zero_based": row,
            "true_label": int(labels[row]),
            "initial_prediction": int(predictions[row]),
            "initial_strength": float(probabilities[row]),
            "desired_strength": desired,
            "success": bool(result.success),
            "corrected": int(repaired_predictions[case_test_position]) == int(labels[row]),
            "final_strength": float(result.final_strength),
            "final_prediction": int(repaired_predictions[case_test_position]),
            "iterations": int(result.iterations),
            "seconds": seconds,
            "termination": result.termination,
            "hidden_base_l1_distance": float(np.linalg.norm(base_difference[INPUT_COUNT:TOPIC], ord=1)),
            "hidden_base_l2_distance": float(np.linalg.norm(base_difference[INPUT_COUNT:TOPIC])),
            "edge_l1_distance": float(np.linalg.norm(edge_difference, ord=1)),
            "edge_l2_distance": float(np.linalg.norm(edge_difference)),
            "joint_l1_distance": float(result.l1_distance),
            "joint_l2_distance": float(result.l2_distance),
            "changed_hidden_base_scores": int(np.count_nonzero(np.abs(base_difference[INPUT_COUNT:TOPIC]) > 1e-12)),
            "changed_edge_weights": int(np.count_nonzero(np.abs(edge_difference) > 1e-12)),
            "other_correct_to_incorrect": int(np.count_nonzero(other & (test_predictions == labels[test]) & (repaired_predictions != labels[test]))),
            "other_incorrect_to_correct": int(np.count_nonzero(other & (test_predictions != labels[test]) & (repaired_predictions == labels[test]))),
            "other_prediction_changes": int(np.count_nonzero(other & (test_predictions != repaired_predictions))),
            "test_accuracy_after_this_independent_repair": float(np.mean(repaired_predictions == labels[test])),
            "input_and_output_base_scores_preserved": fixed_error == 0.0,
            "maximum_absolute_signed_weight": float(np.max(np.abs(signed_weights))),
            "repaired_model_equivalence_error": float(output_error),
        }
        rows.append(record)
        if row == representative:
            representative_payload = {
                "selection_rule": "most confidently incorrect held-out prediction before contestation",
                "result": record,
                "raw_input": dict(zip(features, raw[row].tolist())),
                "scaled_input": dict(zip(features, inputs[row].tolist())),
                "original_ewqbaf": qbaf_payload(qbaf),
                "modified_ewqbaf": qbaf_payload(modified),
                "hidden_base_score_changes": [{"argument": qbaf.names[index],
                    "base_score": float(qbaf.base_scores[index]),
                    "modified_base_score": float(modified.base_scores[index]),
                    "bias": float(np.log(qbaf.base_scores[index] / (1.0 - qbaf.base_scores[index]))),
                    "modified_bias": float(np.log(modified.base_scores[index] / (1.0 - modified.base_scores[index])))}
                    for index in range(INPUT_COUNT, TOPIC)],
            }
            torch.save(repaired_model.state_dict(), args.output / "representative_repaired_model.pt")
        if count % 10 == 0 or count == len(erroneous_indices):
            print(f"repaired {count}/{len(erroneous_indices)}; successes={sum(record['success'] for record in rows)}", flush=True)
    write_rows(args.output / "independent_repairs.csv", rows)
    write_json(args.output / "representative_case.json", representative_payload)
    write_rows(args.output / "test_predictions.csv", [{
        "dataset_row_index_zero_based": int(row), "true_label": int(labels[row]),
        "initial_strength": float(probabilities[row]), "initial_prediction": int(predictions[row]),
    } for row in test])
    weight_max = max(float(model.hidden.weight.abs().max().detach()), float(model.output.weight.abs().max().detach()))
    summary = {
        "dataset": "Pima Indians Diabetes",
        "dataset_source_local": str(args.data),
        "dataset_source_reference": "https://www.openml.org/search?id=37&type=data",
        "architecture": [INPUT_COUNT, HIDDEN_COUNT, 1],
        "arguments": INPUT_COUNT + HIDDEN_COUNT + 1,
        "edges": INPUT_COUNT * HIDDEN_COUNT + HIDDEN_COUNT,
        "supports": sum(edge.polarity == 1 for edge in qbaf.edges),
        "attacks": sum(edge.polarity == -1 for edge in qbaf.edges),
        "semantics": "MLP-based",
        "split_sizes": preprocessing["split_sizes"],
        "class_counts": np.bincount(labels).tolist(),
        "seed": args.seed,
        "training": {**training_metadata, "optimizer": "Adam", "learning_rate": args.training_rate,
                     "batch_size": args.batch_size, "max_epochs": args.epochs,
                     "patience": args.patience, "loss": "binary cross entropy",
                     "connection_weight_bounds": [-1.0, 1.0], "seconds": training_seconds},
        "accuracy_before_repair": accuracies,
        "maximum_absolute_trained_weight": weight_max,
        "contest": {"optimizer": "Adam", "learning_rate": args.contest_rate,
                    "scope": "joint", "delta": args.delta, "max_iterations": args.max_iterations,
                    "fixed": "all eight input base scores and output base score; trained edge polarities",
                    "modifiable_hidden_base_scores": HIDDEN_COUNT,
                    "modifiable_edge_weights": INPUT_COUNT * HIDDEN_COUNT + HIDDEN_COUNT,
                    "independent_repairs": True, "restarts": 0},
        "initial_test_errors": len(rows),
        "valid_contestability_solutions": sum(record["success"] for record in rows),
        "corrected_predictions": sum(record["corrected"] for record in rows),
        "mean_iterations": float(np.mean([record["iterations"] for record in rows])),
        "median_iterations": float(np.median([record["iterations"] for record in rows])),
        "maximum_iterations": max(record["iterations"] for record in rows),
        "mean_hidden_base_l1_distance": float(np.mean([record["hidden_base_l1_distance"] for record in rows])),
        "mean_edge_l1_distance": float(np.mean([record["edge_l1_distance"] for record in rows])),
        "accuracy_after_individual_repairs_range": [min(record["test_accuracy_after_this_independent_repair"] for record in rows),
                                                   max(record["test_accuracy_after_this_independent_repair"] for record in rows)],
        "mean_other_correct_to_incorrect": float(np.mean([record["other_correct_to_incorrect"] for record in rows])),
        "mean_other_incorrect_to_correct": float(np.mean([record["other_incorrect_to_correct"] for record in rows])),
        "verification": {"all_768_forward_pass_max_absolute_error": mapping_max_error,
                         **gradient_validation,
                         "all_fixed_parameters_preserved": all(record["input_and_output_base_scores_preserved"] for record in rows),
                         "repaired_model_max_equivalence_error": max(record["repaired_model_equivalence_error"] for record in rows)},
        "representative_row_index_zero_based": representative,
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "torch": torch.__version__, "sklearn": sklearn.__version__},
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
