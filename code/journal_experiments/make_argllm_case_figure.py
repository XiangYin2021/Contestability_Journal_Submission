"""Create the Argumentative LLM depth-2 figure, with optional initial values only."""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import math

from experiment_common import result_qbaf
from run_argllm_contestability import load_cases, solve_classification
from unified_contestability import evaluate_strength

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon


OUTPUT = Path(__file__).resolve().parents[2] / "figures/case1.png"
NODE_WIDTH, NODE_HEIGHT = 3.0, 1.55
VALUE_FONT_SIZE = 10.6

POSITIVE_FILL = "#F2F8F1"
POSITIVE_EDGE = "#327D45"
NEGATIVE_FILL = "#FCF3F1"
NEGATIVE_EDGE = "#A4443B"
TOPIC_FILL = "#F5F3EE"
TOPIC_EDGE = "#4B4B4B"
FOREGROUND = "#202124"
MUTED = "#62666B"

NODES = {
    "alpha": {"label": r"$\alpha$", "pos": (6.50, 6.90), "polarity": "topic"},
    "s1": {"label": r"$S_1$", "pos": (3.25, 4.30), "polarity": "positive"},
    "a1": {"label": r"$A_1$", "pos": (9.75, 4.30), "polarity": "negative"},
    "s2": {"label": r"$S_2$", "pos": (1.625, 1.30), "polarity": "positive"},
    "a2": {"label": r"$A_2$", "pos": (4.875, 1.30), "polarity": "negative"},
    "s3": {"label": r"$S_3$", "pos": (8.125, 1.30), "polarity": "positive"},
    "a3": {"label": r"$A_3$", "pos": (11.375, 1.30), "polarity": "negative"},
}

EDGES = (
    ("s1", "alpha", "+"),
    ("a1", "alpha", "-"),
    ("s2", "s1", "+"),
    ("a2", "s1", "-"),
    ("s3", "a1", "+"),
    ("a3", "a1", "-"),
)

def load_node_values():
    cases = load_cases(Path(__file__).resolve().parents[2] / "data/argllm-graphs.zip")
    number, case = next((i, c) for i, c in enumerate(cases)
                        if (c["dataset_key"], c["depth"], c["source_index"]) == ("tqa", 2, 159))
    initial, topic = case["qbaf"], case["topic"]
    result, attempts, _ = solve_classification(initial, topic, case["label"], "dfquad",
        step=0.01, max_iterations=1000, max_attempts=15, seed=20260923+100*number,
        classification_margin=1e-4)
    assert result.success and attempts == 1 and result.iterations == 16
    modified = result_qbaf(initial, result)
    by_prefix = {"": "alpha", "S": "s1", "A": "a1", "SS": "s2", "AS": "a2", "SA": "s3", "AA": "a3"}
    for index, name in enumerate(initial.names):
        node = NODES[by_prefix[name.split("db0")[0]]]
        node["base"] = (initial.base_scores[index], modified.base_scores[index])
        node["strength"] = tuple(evaluate_strength(q, index, "dfquad") for q in (initial, modified))


def palette(polarity: str) -> tuple[str, str]:
    if polarity == "positive":
        return POSITIVE_FILL, POSITIVE_EDGE
    if polarity == "negative":
        return NEGATIVE_FILL, NEGATIVE_EDGE
    return TOPIC_FILL, TOPIC_EDGE


def initial_value(value: float) -> str:
    """Round displayed initial values to two places without changing the data."""
    rounded = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{rounded:.2f}"


def rectangle_boundary(center: tuple[float, float], toward: tuple[float, float]) -> tuple[float, float]:
    dx = toward[0] - center[0]
    dy = toward[1] - center[1]
    scale = min(NODE_WIDTH / (2 * abs(dx)) if dx else math.inf,
                NODE_HEIGHT / (2 * abs(dy)) if dy else math.inf)
    return center[0] + scale * dx, center[1] + scale * dy


def draw_edge(ax: plt.Axes, source_key: str, target_key: str, relation: str) -> None:
    source = NODES[source_key]["pos"]
    target = NODES[target_key]["pos"]
    start = rectangle_boundary(source, target)
    end = rectangle_boundary(target, source)
    # Draw the shaft and head separately: a dashed stroke must not also
    # dash the triangular arrowhead. Work in display coordinates so heads
    # retain the same shape despite the unequal horizontal/vertical scales.
    start_px = ax.transData.transform(start)
    end_px = ax.transData.transform(end)
    dx, dy = end_px - start_px
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    point = ax.figure.dpi / 72.0
    tip = (end_px[0] - 1.8 * point * ux, end_px[1] - 1.8 * point * uy)
    base = (tip[0] - 6.0 * point * ux, tip[1] - 6.0 * point * uy)
    start_trimmed = (start_px[0] + 1.5 * point * ux,
                     start_px[1] + 1.5 * point * uy)
    inverse = ax.transData.inverted()
    shaft_start, shaft_end = inverse.transform((start_trimmed, base))
    color = POSITIVE_EDGE if relation == "+" else NEGATIVE_EDGE
    ax.plot((shaft_start[0], shaft_end[0]), (shaft_start[1], shaft_end[1]),
            color=color, linewidth=1.25,
            linestyle="solid" if relation == "+" else (0, (4, 3)),
            dash_capstyle="butt", solid_capstyle="butt", zorder=1)
    head = inverse.transform((
        tip,
        (base[0] - 2.6 * point * uy, base[1] + 2.6 * point * ux),
        (base[0] + 2.6 * point * uy, base[1] - 2.6 * point * ux),
    ))
    ax.add_patch(Polygon(head, closed=True, facecolor=color,
                         edgecolor="none", zorder=2))


def draw_node(ax: plt.Axes, node: dict[str, object], *, show_modification: bool = True) -> None:
    x, y = node["pos"]
    # Node colors reflect support/attack of the immediate parent, not the
    # possibly reversed indirect influence on the topic argument.
    fill, edge = palette(node["polarity"])
    rectangle = FancyBboxPatch(
        (x - NODE_WIDTH / 2, y - NODE_HEIGHT / 2), NODE_WIDTH, NODE_HEIGHT,
        boxstyle="round,pad=0,rounding_size=0.28", facecolor=fill,
        edgecolor=edge, linewidth=1.25, zorder=3,
    )
    ax.add_patch(rectangle)
    base_before, base_after = node["base"]
    strength_before, strength_after = node["strength"]
    argument = node["label"].strip("$")
    if show_modification:
        base_text = rf"$\tau({argument})$: {base_before:.3f} $\rightarrow$ {base_after:.3f}"
        strength_text = rf"$\sigma({argument})$: {strength_before:.3f} $\rightarrow$ {strength_after:.3f}"
    else:
        # The introduction uses descriptive labels before tau and sigma
        # are formally defined; the case-study view retains the notation.
        base_text = f"Base score: {initial_value(base_before)}"
        strength_text = f"Strength: {initial_value(strength_before)}"
    value_font_size = VALUE_FONT_SIZE if show_modification else 17.5
    label_font_size = 12.0 if show_modification else 19.0
    label_offset = 0.44 if show_modification else 0.48
    strength_offset = 0.42 if show_modification else 0.45
    ax.text(x, y + label_offset, node["label"], ha="center", va="center", fontsize=label_font_size, color=FOREGROUND, zorder=4)
    ax.text(x, y, base_text, ha="center", va="center", fontsize=value_font_size, color=FOREGROUND, zorder=4)
    ax.text(x, y - strength_offset, strength_text, ha="center", va="center", fontsize=value_font_size, color=FOREGROUND, zorder=4)


def draw_graph(ax: plt.Axes, *, show_modification: bool = True) -> None:
    ax.set_xlim(0.0, 13.0)
    ax.set_ylim(0.3, 7.9)
    ax.axis("off")
    if not show_modification:
        ax.set_title("George Lucas directed Return of the Jedi.", fontsize=14)
    for source, target, relation in EDGES:
        draw_edge(ax, source, target, relation)
    for node in NODES.values():
        draw_node(ax, node, show_modification=show_modification)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-only", action="store_true", help="Show only initial base scores and strengths.")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Output PNG path; a matching PDF is also created.")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("--output must have a .png extension")
    load_node_values()
    output = args.output.resolve()
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
        }
    )
    figure = plt.figure(figsize=(7.8, 4.7), facecolor="white")
    ax = figure.add_axes((0.015, 0.02, 0.97, 0.96))
    draw_graph(ax, show_modification=not args.before_only)
    # Preserve the raster style of the supplied figure in the PDF as well.
    ax.set_rasterized(True)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=400, bbox_inches="tight", pad_inches=0.05)
    figure.savefig(output.with_suffix(".pdf"), dpi=400, bbox_inches="tight", pad_inches=0.05)
    plt.close(figure)


if __name__ == "__main__":
    main()
