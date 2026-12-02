"""Draw the complete original Canon G3 EW-QBAF as a publication figure.

The checked-in graph is the only source of feature names, base scores, edge
types, and weights. Nothing is re-estimated or changed by this renderer.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[2]
WIDTH, HEIGHT = 510.0, 424.0
CENTER = (255.0, 210.0)
ROOT_RX, ROOT_RY = 47.0, 33.0
GREEN = colors.HexColor("#327D45")
RED = colors.HexColor("#A4443B")
INK = colors.HexColor("#23272D")
MUTED = colors.HexColor("#515963")
SUPPORT_FILL = colors.HexColor("#F2F8F1")
ATTACK_FILL = colors.HexColor("#FCF3F1")


@dataclass(frozen=True)
class Feature:
    name: str
    base: float
    weight: float
    kind: str
    x: float
    y: float
    width: float = 56.0
    height: float = 30.0

    @property
    def box(self):
        return (
            self.x - self.width / 2,
            self.y - self.height / 2,
            self.x + self.width / 2,
            self.y + self.height / 2,
        )


def register_fonts():
    for name, filename, weight, style in (
        ("Paper", "times.ttf", "normal", "normal"),
        ("PaperBold", "timesbd.ttf", "bold", "normal"),
        ("PaperItalic", "timesi.ttf", "normal", "italic"),
    ):
        font = Path("C:/Windows/Fonts") / filename
        if not font.exists():
            from matplotlib import font_manager
            prop = font_manager.FontProperties(family="STIXGeneral", weight=weight, style=style)
            font = Path(font_manager.findfont(prop))
        pdfmetrics.registerFont(TTFont(name, str(font)))


def overlap(a, b, pad=1.6):
    return not (
        a[2] + pad <= b[0]
        or b[2] + pad <= a[0]
        or a[3] + pad <= b[1]
        or b[3] + pad <= a[1]
    )


def edge_segment(feature):
    dx = CENTER[0] - feature.x
    dy = CENTER[1] - feature.y
    scale = min(feature.width / (2 * abs(dx)), feature.height / (2 * abs(dy)))
    start = (feature.x + scale * dx, feature.y + scale * dy)
    vx, vy = feature.x - CENTER[0], feature.y - CENTER[1]
    root_scale = 1 / math.sqrt((vx / ROOT_RX) ** 2 + (vy / ROOT_RY) ** 2)
    end = (CENTER[0] + root_scale * vx, CENTER[1] + root_scale * vy)
    return start, end


def segment_hits_box(start, end, box):
    low, high = 0.0, 1.0
    for axis in (0, 1):
        direction = end[axis] - start[axis]
        if abs(direction) < 1e-12:
            if not box[axis] <= start[axis] <= box[axis + 2]:
                return False
            continue
        limits = sorted(((box[axis] - start[axis]) / direction,
                         (box[axis + 2] - start[axis]) / direction))
        low, high = max(low, limits[0]), min(high, limits[1])
        if low > high:
            return False
    return True


def arrow(c, start, end, color, dashed=False, thickness=0.66, head=3.7):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    c.saveState()
    c.setStrokeColor(color)
    c.setFillColor(color)
    c.setLineWidth(thickness)
    c.setDash([3.0, 2.0] if dashed else [])
    c.line(start[0], start[1], end[0] - head * 0.6 * ux, end[1] - head * 0.6 * uy)
    c.setDash([])
    p = c.beginPath()
    p.moveTo(*end)
    p.lineTo(end[0] - head * ux - head * 0.43 * uy,
             end[1] - head * uy + head * 0.43 * ux)
    p.lineTo(end[0] - head * ux + head * 0.43 * uy,
             end[1] - head * uy - head * 0.43 * ux)
    p.close()
    c.drawPath(p, stroke=0, fill=1)
    c.restoreState()


def wrap_name(name, font, size, width):
    if pdfmetrics.stringWidth(name, font, size) <= width:
        return [name]
    words = name.split()
    for split in range(1, len(words)):
        lines = [" ".join(words[:split]), " ".join(words[split:])]
        if all(pdfmetrics.stringWidth(s, font, size) <= width for s in lines):
            return lines
    raise ValueError(f"Cannot fit feature name: {name}")


def draw_feature(c, feature):
    color = GREEN if feature.kind == "support" else RED
    highlighted = feature.name in {"battery", "picture"}
    x0, y0, _, _ = feature.box
    c.saveState()
    c.setFillColor(SUPPORT_FILL if feature.kind == "support" else ATTACK_FILL)
    c.setStrokeColor(color)
    c.setLineWidth(1.2 if highlighted else 0.7)
    c.roundRect(x0, y0, feature.width, feature.height, 4.1, stroke=1, fill=1)
    font = "PaperBold" if highlighted else "Paper"
    size = 8.6
    lines = wrap_name(feature.name, font, size, feature.width - 7)
    c.setFillColor(INK)
    c.setFont(font, size)
    if len(lines) == 1:
        c.drawCentredString(feature.x, feature.y + 3.2, lines[0])
    else:
        for j, line in enumerate(lines):
            c.drawCentredString(feature.x, feature.y + 7.9 - 9.4 * j, line)
    c.setFont("Paper", 8.0)
    c.setFillColor(MUTED)
    value_y = feature.y - (10.6 if len(lines) > 1 else 8.7)
    value_text = f"τ(a) = {feature.base:.3f}"
    assert pdfmetrics.stringWidth(value_text, "Paper", 8.0) <= feature.width - 4
    c.drawCentredString(feature.x, value_y, value_text)
    c.restoreState()


def label_positions(features):
    occupied = [f.box for f in features]
    occupied.append((CENTER[0] - ROOT_RX - 5, CENTER[1] - ROOT_RY - 5,
                     CENTER[0] + ROOT_RX + 5, CENTER[1] + ROOT_RY + 5))
    positions = []
    for feature in features:
        start, end = edge_segment(feature)
        text = f"w(r) = {feature.weight:.3f}"
        tw = pdfmetrics.stringWidth(text, "Paper", 7.6)
        selected = None
        for t in (0.18, 0.24, 0.30, 0.36, 0.42, 0.48, 0.54, 0.60):
            x = start[0] + t * (end[0] - start[0])
            y = start[1] + t * (end[1] - start[1])
            box = (x - tw / 2 - 2.4, y - 5.0, x + tw / 2 + 2.4, y + 5.0)
            other_edges_crossing = any(
                segment_hits_box(*edge_segment(other), box)
                for other in features if other.name != feature.name
            )
            if not any(overlap(box, other) for other in occupied) and not other_edges_crossing:
                selected = (feature, text, x, y, box)
                occupied.append(box)
                break
        if selected is None:
            raise ValueError(f"No collision-free weight label for {feature.name}")
        positions.append(selected)
    return positions


def draw_topic(c, topic_base):
    c.saveState()
    c.setFillColor(colors.HexColor("#F4F3EE"))
    c.setStrokeColor(INK)
    c.setLineWidth(1.1)
    c.ellipse(CENTER[0] - ROOT_RX, CENTER[1] - ROOT_RY,
              CENTER[0] + ROOT_RX, CENTER[1] + ROOT_RY, stroke=1, fill=1)
    c.setFillColor(INK)
    c.setFont("PaperBold", 12.0)
    c.drawCentredString(CENTER[0], CENTER[1] + 11.0, "Canon G3")
    c.setFont("PaperItalic", 11.0)
    c.drawString(CENTER[0] - 5.8, CENTER[1] - 3.0, "α")
    c.setFont("PaperItalic", 7.4)
    c.drawString(CENTER[0] + 1.0, CENTER[1] - 5.6, "p")
    segments = (
        ("τ(", "Paper", 8.7, 0.0),
        ("α", "PaperItalic", 8.7, 0.0),
        ("p", "PaperItalic", 6.1, -2.1),
        (f") = {topic_base:.3f}", "Paper", 8.7, 0.0),
    )
    total_width = sum(pdfmetrics.stringWidth(s, font, size)
                      for s, font, size, _ in segments)
    line = c.beginText(CENTER[0] - total_width / 2, CENTER[1] - 17.0)
    for s, font, size, rise in segments:
        line.setFont(font, size)
        line.setRise(rise)
        line.textOut(s)
    c.drawText(line)
    c.restoreState()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path,
                        default=ROOT / "results/hu_liu_qbafs/canon_g3.ewqbaf.json")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/canon_qbaf.pdf")
    args = parser.parse_args()
    data = json.loads(args.source.read_text(encoding="utf-8"))
    by_id = {a["id"]: a for a in data["arguments"]}
    topic = by_id[data["topic_argument"]]
    rows = []
    for relation in data["relations"]:
        assert relation["target"] == topic["id"]
        argument = by_id[relation["source"]]
        rows.append({"name": argument["label"], "base": argument["base_score"],
                     "weight": relation["weight"], "kind": relation["type"]})
    supports = sorted((r for r in rows if r["kind"] == "support"),
                      key=lambda r: (-r["base"], r["name"]))
    attacks = sorted((r for r in rows if r["kind"] == "attack"),
                     key=lambda r: (-r["base"], r["name"]))
    assert len(supports) == 25 and len(attacks) == 7
    top = supports[:8]
    remaining = supports[8:]
    left, right = remaining[:8], remaining[8:16]
    bottom = remaining[16:] + attacks
    assert len(top) == len(left) == len(right) == len(bottom) == 8
    features = []
    for i, row in enumerate(top):
        features.append(Feature(**row, x=44 + 60 * i, y=384))
    for i, row in enumerate(left):
        features.append(Feature(**row, x=45, y=329 - 34.5 * i))
    for i, row in enumerate(right):
        features.append(Feature(**row, x=465, y=329 - 34.5 * i))
    for i, row in enumerate(bottom):
        features.append(Feature(**row, x=44 + 60 * i, y=35))
    assert {f.name for f in features} == {r["name"] for r in rows}
    assert len(features) == len(rows) == 32
    assert {(f.width, f.height) for f in features} == {(56.0, 30.0)}
    for i, feature in enumerate(features):
        assert feature.box[0] >= 0 and feature.box[2] <= WIDTH
        assert feature.box[1] >= 0 and feature.box[3] <= HEIGHT
        assert not any(overlap(feature.box, other.box, pad=0) for other in features[i + 1:])
        for other in features:
            if other.name != feature.name:
                assert not segment_hits_box(*edge_segment(feature), other.box), (
                    f"Edge from {feature.name} passes through {other.name}"
                )
    register_fonts()
    labels = label_positions(features)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(args.output), pagesize=(WIDTH, HEIGHT), pageCompression=1)
    c.setTitle("Canon G3: complete original edge-weighted QBAF")
    c.setAuthor("AIJ journal case study")
    c.setSubject("32 criteria, one topic argument, 25 supports, 7 attacks; original values")
    for feature in features:
        start, end = edge_segment(feature)
        arrow(c, start, end, GREEN if feature.kind == "support" else RED,
              dashed=feature.kind == "attack")
    for feature in features:
        draw_feature(c, feature)
    for feature, text, x, y, box in labels:
        c.setFillColor(colors.white)
        c.roundRect(box[0], box[1], box[2] - box[0], box[3] - box[1],
                    2, stroke=0, fill=1)
        c.setFillColor(GREEN if feature.kind == "support" else RED)
        c.setFont("Paper", 7.6)
        c.drawCentredString(x, y - 2.6, text)
    draw_topic(c, topic["base_score"])
    c.showPage()
    c.save()
    print(json.dumps({"pdf": str(args.output), "feature_arguments": len(features),
                      "topic_arguments": 1, "supports": len(supports),
                      "attacks": len(attacks), "weight_labels": len(labels),
                      "uniform_feature_box_points": [56.0, 30.0],
                      "support_color": "#327D45",
                      "all_original_features_included": True,
                      "initial_weights_only": True}, indent=2))


if __name__ == "__main__":
    main()
