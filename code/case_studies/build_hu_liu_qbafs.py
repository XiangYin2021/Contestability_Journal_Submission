"""Build one flat, single-topic EW-QBAF per Hu--Liu product.

Construction used by the journal case study:

* the topic argument is the product name and has base score 0.5;
* every feature mentioned in at least two distinct reviews is an argument;
* a feature base score is the fraction of reviews that mention it;
* the sign of its mean annotated sentiment determines support/attack; and
* the absolute mean sentiment, divided by three, is the edge weight.

The original annotations use integer sentiment scores in
{-3, -2, -1, +1, +2, +3}.  Features whose mean sentiment is exactly zero
are retained in the audit CSV but omitted from the resulting EW-QBAF because
their relation polarity is undefined.  Single-review features are likewise
audited but omitted because they do not meet the evidence threshold.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path


ANNOTATION_RE = re.compile(r"(?:^|,\s*)([^,\[]+?)\[([+-]\d)\]")


@dataclass
class FeatureEvidence:
    scores: list[int] = field(default_factory=list)
    review_ids: set[int] = field(default_factory=set)


def normalise_feature(raw_feature: str) -> str:
    """Apply only lexical normalisation; do not merge attributes."""

    return " ".join(raw_feature.strip().lower().split())


def parse_product(path: Path) -> tuple[int, dict[str, FeatureEvidence]]:
    features: dict[str, FeatureEvidence] = defaultdict(FeatureEvidence)
    review_id = -1

    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if raw_line.startswith("[t]"):
            review_id += 1

        prefix = raw_line.split("##", 1)[0]
        for match in ANNOTATION_RE.finditer(prefix):
            if review_id < 0:
                raise ValueError(f"Feature annotation before first review in {path}")
            feature = normalise_feature(match.group(1))
            score = int(match.group(2))
            if not -3 <= score <= 3 or score == 0:
                raise ValueError(f"Unexpected sentiment score {score} in {path}")
            evidence = features[feature]
            evidence.scores.append(score)
            evidence.review_ids.add(review_id)

    return review_id + 1, dict(features)


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or "product"


def build_product(
    path: Path, output_dir: Path, minimum_review_count: int
) -> dict[str, object]:
    review_count, evidence_by_feature = parse_product(path)
    if review_count == 0:
        raise ValueError(f"No reviews found in {path}")

    product = path.stem
    slug = slugify(product)
    topic_id = "topic"
    audit_rows: list[dict[str, object]] = []

    for feature, evidence in evidence_by_feature.items():
        mean_sentiment = sum(evidence.scores) / len(evidence.scores)
        normalised_sentiment = mean_sentiment / 3.0
        if mean_sentiment > 0:
            relation = "support"
        elif mean_sentiment < 0:
            relation = "attack"
        else:
            relation = "none"

        if relation == "none":
            exclusion_reason = "zero_mean_sentiment"
        elif len(evidence.review_ids) < minimum_review_count:
            exclusion_reason = f"fewer_than_{minimum_review_count}_reviews"
        else:
            exclusion_reason = ""

        audit_rows.append(
            {
                "feature": feature,
                "review_count": len(evidence.review_ids),
                "mention_count": len(evidence.scores),
                "base_score": len(evidence.review_ids) / review_count,
                "mean_sentiment": mean_sentiment,
                "normalised_sentiment": normalised_sentiment,
                "relation": relation,
                "edge_weight": abs(normalised_sentiment),
                "included": exclusion_reason == "",
                "exclusion_reason": exclusion_reason,
            }
        )

    audit_rows.sort(
        key=lambda row: (
            -int(row["review_count"]),
            -int(row["mention_count"]),
            str(row["feature"]),
        )
    )

    included_rows = [row for row in audit_rows if bool(row["included"])]
    arguments = [
        {
            "id": topic_id,
            "label": product,
            "role": "topic",
            "base_score": 0.5,
        }
    ]
    relations: list[dict[str, object]] = []

    for index, row in enumerate(included_rows, start=1):
        argument_id = f"a{index:03d}"
        arguments.append(
            {
                "id": argument_id,
                "label": row["feature"],
                "role": "feature",
                "base_score": row["base_score"],
                "review_count": row["review_count"],
                "mention_count": row["mention_count"],
            }
        )
        relations.append(
            {
                "source": argument_id,
                "target": topic_id,
                "type": row["relation"],
                "weight": row["edge_weight"],
                "mean_sentiment": row["mean_sentiment"],
            }
        )

    qbaf = {
        "product": product,
        "source_file": path.name,
        "number_of_reviews": review_count,
        "topic_argument": topic_id,
        "construction": {
            "structure": "flat single-topic EW-QBAF",
            "topic_base_score": 0.5,
            "feature_base_score": "number of reviews mentioning the feature / number of product reviews",
            "relation_type": "sign of the mean annotated sentiment",
            "edge_weight": "absolute mean annotated sentiment / 3",
            "feature_merging": "none",
            "minimum_review_count": minimum_review_count,
            "excluded_features": "audited in the feature CSV but omitted",
        },
        "arguments": arguments,
        "relations": relations,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{slug}.ewqbaf.json"
    json_path.write_text(
        json.dumps(qbaf, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    csv_path = output_dir / f"{slug}_features.csv"
    fieldnames = [
        "feature",
        "review_count",
        "mention_count",
        "base_score",
        "mean_sentiment",
        "normalised_sentiment",
        "relation",
        "edge_weight",
        "included",
        "exclusion_reason",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in audit_rows:
            writer.writerow(
                {
                    **row,
                    "base_score": f'{float(row["base_score"]):.6f}',
                    "mean_sentiment": f'{float(row["mean_sentiment"]):.6f}',
                    "normalised_sentiment": f'{float(row["normalised_sentiment"]):.6f}',
                    "edge_weight": f'{float(row["edge_weight"]):.6f}',
                }
            )

    support_count = sum(row["relation"] == "support" for row in included_rows)
    attack_count = sum(row["relation"] == "attack" for row in included_rows)
    neutral_count = sum(row["relation"] == "none" for row in audit_rows)
    weighted_aggregate = sum(
        (1.0 if row["relation"] == "support" else -1.0)
        * float(row["edge_weight"])
        * float(row["base_score"])
        for row in included_rows
    )
    squared_aggregate = weighted_aggregate * weighted_aggregate
    influence = squared_aggregate / (1.0 + squared_aggregate)
    qe_topic_strength = (
        0.5 + influence * 0.5
        if weighted_aggregate > 0.0
        else 0.5 - influence * 0.5
    )
    return {
        "product": product,
        "slug": slug,
        "reviews": review_count,
        "raw_features": len(audit_rows),
        "arguments": len(arguments),
        "relations": len(relations),
        "supports": support_count,
        "attacks": attack_count,
        "zero_mean_features_omitted": neutral_count,
        "low_frequency_features_omitted": sum(
            row["relation"] != "none"
            and int(row["review_count"]) < minimum_review_count
            for row in audit_rows
        ),
        "weighted_aggregate": weighted_aggregate,
        "qe_topic_strength": qe_topic_strength,
        "json": json_path.name,
        "csv": csv_path.name,
        "top_rows": included_rows[:10],
    }


def write_summary(output_dir: Path, summaries: list[dict[str, object]]) -> None:
    summary_csv = output_dir / "summary.csv"
    fieldnames = [
        "product",
        "reviews",
        "raw_features",
        "arguments",
        "relations",
        "supports",
        "attacks",
        "zero_mean_features_omitted",
        "low_frequency_features_omitted",
        "weighted_aggregate",
        "qe_topic_strength",
        "json",
        "csv",
    ]
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            writer.writerow({key: summary[key] for key in fieldnames})

    report_lines = [
        "# Hu--Liu product EW-QBAFs",
        "",
        "Each product is represented by one flat EW-QBAF with one topic argument.",
        "All listed feature arguments have one direct relation to the topic.",
        "",
        "| Product | Reviews | Arguments | Supports | Attacks | Low-frequency omitted | QE topic strength |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        report_lines.append(
            f'| {summary["product"]} | {summary["reviews"]} | '
            f'{summary["arguments"]} | {summary["supports"]} | '
            f'{summary["attacks"]} | {summary["low_frequency_features_omitted"]} | '
            f'{float(summary["qe_topic_strength"]):.3f} |'
        )

    for summary in summaries:
        report_lines.extend(
            [
                "",
                f'## {summary["product"]}',
                "",
                "The ten most frequently mentioned included features are:",
                "",
                "| Feature | Reviews | Base score | Mean sentiment | Relation | Edge weight |",
                "|---|---:|---:|---:|---|---:|",
            ]
        )
        for row in summary["top_rows"]:
            report_lines.append(
                f'| {row["feature"]} | {row["review_count"]} | '
                f'{float(row["base_score"]):.3f} | '
                f'{float(row["mean_sentiment"]):.3f} | {row["relation"]} | '
                f'{float(row["edge_weight"]):.3f} |'
            )

    (output_dir / "report.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )


def validate(output_dir: Path, summaries: list[dict[str, object]]) -> None:
    for summary in summaries:
        payload = json.loads((output_dir / str(summary["json"])).read_text(encoding="utf-8"))
        arguments = payload["arguments"]
        relations = payload["relations"]
        argument_ids = {argument["id"] for argument in arguments}
        if len(argument_ids) != len(arguments):
            raise ValueError(f'Duplicate argument IDs for {summary["product"]}')
        if len(relations) != len(arguments) - 1:
            raise ValueError(f'Non-flat structure for {summary["product"]}')
        for argument in arguments:
            if not 0.0 <= float(argument["base_score"]) <= 1.0:
                raise ValueError(f'Base score outside [0,1] for {summary["product"]}')
        for relation in relations:
            if relation["source"] not in argument_ids or relation["target"] != "topic":
                raise ValueError(f'Invalid relation endpoint for {summary["product"]}')
            if relation["type"] not in {"support", "attack"}:
                raise ValueError(f'Invalid relation type for {summary["product"]}')
            if not 0.0 <= float(relation["weight"]) <= 1.0:
                raise ValueError(f'Edge weight outside [0,1] for {summary["product"]}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/review_annotations"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/hu_liu_qbafs")
    )
    parser.add_argument(
        "--min-reviews",
        type=int,
        default=2,
        help="Minimum number of distinct reviews mentioning an included feature",
    )
    args = parser.parse_args()
    if args.min_reviews < 1:
        raise ValueError("--min-reviews must be at least one")

    product_files = sorted(
        path for path in args.data.glob("*.txt") if path.name.lower() != "readme.txt"
    )
    if len(product_files) != 5:
        raise ValueError(f"Expected five product files, found {len(product_files)}")

    summaries = [
        build_product(path, args.output, args.min_reviews) for path in product_files
    ]
    write_summary(args.output, summaries)
    validate(args.output, summaries)

    for summary in summaries:
        print(
            f'{summary["product"]}: {summary["arguments"]} arguments, '
            f'{summary["supports"]} supports, {summary["attacks"]} attacks, '
            f'{summary["zero_mean_features_omitted"]} zero-mean features omitted'
        )


if __name__ == "__main__":
    main()
