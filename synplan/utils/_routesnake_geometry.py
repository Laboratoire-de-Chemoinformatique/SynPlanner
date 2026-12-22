"""Measured rows, reaction junctions and contour packing for snake layout.

Geometry adapted from Route Inspector (MIT, Copyright 2026 Almaz Gilmullin).
"""

from __future__ import annotations

from dataclasses import dataclass

from .routelayout import Node

ROW_WIDTH_TARGET = 1400.0
ROW_HEIGHT_TARGET = 900.0
PREFERRED_MAX_REACTIONS = 4
LANE_GAP = 20.0
Point = tuple[float, float]


@dataclass
class ReactionDrawing:
    node: Node
    inputs: list[tuple[str, list[Point]]]
    lead: list[Point]
    junction: Point
    wrapped_inputs: frozenset[str] = frozenset()


@dataclass
class RouteForest:
    nodes: list[Node]
    links: list[ReactionDrawing]
    width: float
    height: float
    y: float = 0.0


@dataclass
class RouteRow:
    nodes: list[Node]
    links: list[ReactionDrawing]
    high_depth: int
    low_depth: int
    reaction_span: int
    width: float
    height: float
    forests: list[RouteForest]
    y: float = 0.0


@dataclass
class RouteScene:
    nodes: list[Node]
    links: list[ReactionDrawing]
    rows: list[RouteRow]
    chain: tuple[str, ...]
    width: float
    height: float


def horizontal_overlap(a, b):
    return a[0] <= b[2] and b[0] <= a[2]


def reaction_radius(node) -> float:
    return max(10.5, 3.5 * len(str(getattr(node, "number", "") or "")) + 3)


def contribution(parent, child):
    """Retained mapped heavy atoms, not reactant size or rendered box area."""
    return len(
        getattr(parent, "mapped_atoms", frozenset())
        & getattr(child, "mapped_atoms", frozenset())
    )


def main_child(node, heights):
    return max(
        node.children,
        key=lambda c: (heights[c.key], contribution(node, c)),
    )


def local_links(links) -> list[ReactionDrawing]:
    """Translate upstream connector geometry into the shared drawing format."""
    result = []
    for edge in links:
        node = edge["node"]
        lane, (px, py) = edge["lane"], edge["parent"]
        result.append(
            ReactionDrawing(
                node,
                [
                    (child.key, [(cx, cy), (lane, cy), (lane, py)])
                    for child, (cx, cy) in zip(node.children, edge["children"])
                ],
                [(lane, py), (px, py)],
                (lane, py),
            )
        )
    return result


def _translate(nodes, links, dx, dy):
    def shift(point):
        return point[0] + dx, point[1] + dy

    for node in nodes:
        node.x += dx
        node.y += dy
    for edge in links:
        edge.inputs = [(key, list(map(shift, path))) for key, path in edge.inputs]
        edge.lead = list(map(shift, edge.lead))
        edge.junction = shift(edge.junction)


def _branch_shift(above, below, side, top, bottom, branch_top, branch_bottom):
    if side == "above":
        return above
    if side == "below":
        return below

    def score(shift):
        height = max(bottom, branch_bottom + shift) - min(top, branch_top + shift)
        return height, abs(shift), shift < 0

    return min((above, below), key=score)


def _place_spines(root, heights, *, gap, side):
    """Keep each longest continuation level; pack side trees above or below.

    Even contour slots hold molecule/caption boxes; odd slots hold reaction
    buses and labels. Packing both keeps connectors out of other branches.
    All subtrees are returned with their root centre at zero, so adding a side
    input never displaces the main-chain baseline.
    """

    def deepest(node):
        return (
            max(node.depth, *(deepest(c) for c in node.children))
            if node.children
            else node.depth
        )

    last_depth = deepest(root)

    def merge(upper, lower, other_upper, other_lower, shift=0.0):
        for slot in other_upper:
            upper[slot] = min(upper.get(slot, float("inf")), other_upper[slot] + shift)
            lower[slot] = max(lower.get(slot, -float("inf")), other_lower[slot] + shift)

    def place(node):
        node.y = -node.h / 2
        upper = {2 * node.depth: node.y - node.caption_band}
        lower = {2 * node.depth: node.h / 2 + node.price_band}
        if getattr(node, "carry_from_left", False):
            for slot in range(2 * node.depth, 2 * last_depth + 1):
                upper[slot], lower[slot] = 0.0, 0.0
        if node.children:
            radius = reaction_radius(node)
            upper[2 * node.depth + 1] = -radius
            lower[2 * node.depth + 1] = radius
        members = [node]
        if not node.children:
            return members, upper, lower
        main = main_child(node, heights)
        main_nodes, main_upper, main_lower = place(main)
        members.extend(main_nodes)
        merge(upper, lower, main_upper, main_lower)
        for child in node.children:
            if child is main:
                continue
            side_nodes, side_upper, side_lower = place(child)
            shared = upper.keys() & side_upper.keys()
            above = min(upper[s] - gap - side_lower[s] for s in shared)
            below = max(lower[s] + gap - side_upper[s] for s in shared)

            shift = _branch_shift(
                above,
                below,
                side if len(node.children) == 2 else "greedy",
                min(upper.values()),
                max(lower.values()),
                min(side_upper.values()),
                max(side_lower.values()),
            )
            for descendant in side_nodes:
                descendant.y += shift
            members.extend(side_nodes)
            merge(upper, lower, side_upper, side_lower, shift)
            slot = 2 * node.depth + 1
            upper[slot] = min(upper[slot], shift)
            lower[slot] = max(lower[slot], shift)
        return members, upper, lower

    members, upper, lower = place(root)
    top = min(upper.values())
    for node in members:
        node.y -= top
    return max(lower.values()) - top


def _reflect_row(row, width):
    """Reflect geometry only: molecule artwork and text remain upright."""

    def reflect(point):
        return width - point[0], point[1]

    for node in row.nodes:
        node.x = width - node.x - node.w
    for edge in row.links:
        edge.inputs = [(key, list(map(reflect, path))) for key, path in edge.inputs]
        edge.lead = list(map(reflect, edge.lead))
        edge.junction = reflect(edge.junction)


def place_component(root, heights, *, gap, column_gap, side):
    """Use local reaction gaps and occupied rectangles instead of depth columns.

    Child outputs share a port corridor immediately before their consumer.
    All rectangles, including connector buses, participate in vertical packing.
    The returned geometry changes positions only, never molecule dimensions.
    """

    def horizontal(node, x):
        node.x = x
        for child in node.children:
            horizontal(child, x - column_gap - child.w)

    horizontal(root, 0.0)

    def leftmost(node):
        return (
            min(node.x, *(leftmost(c) for c in node.children))
            if node.children
            else node.x
        )

    entry_left = leftmost(root)

    def move(box, dy):
        return box[0], box[1] + dy, box[2], box[3] + dy

    def place(node):
        node.y = -node.h / 2
        boxes = [
            (
                node.x,
                node.y - node.caption_band,
                node.x + node.w,
                node.h / 2 + node.price_band,
            )
        ]
        if getattr(node, "carry_from_left", False):
            boxes.append((entry_left, 0, node.x, 0))
        members = [node]
        if not node.children:
            return members, boxes
        lane = node.x - 0.58 * column_gap
        radius = reaction_radius(node)
        boxes.append((lane - radius, -radius, lane + radius, radius))
        main = main_child(node, heights)
        main_nodes, main_boxes = place(main)
        members.extend(main_nodes)
        boxes.extend(main_boxes)
        boxes.append((main.x + main.w, -1, node.x, 1))
        for child in node.children:
            if child is main:
                continue
            side_nodes, side_boxes = place(child)
            side_boxes.append((child.x + child.w, -1, lane, 1))
            pairs = [
                (a, b) for a in side_boxes for b in boxes if horizontal_overlap(a, b)
            ]
            above = min(b[1] - gap - a[3] for a, b in pairs)
            below = max(b[3] + gap - a[1] for a, b in pairs)

            shift = _branch_shift(
                above,
                below,
                side if len(node.children) == 2 else "greedy",
                min(b[1] for b in boxes),
                max(b[3] for b in boxes),
                min(b[1] for b in side_boxes),
                max(b[3] for b in side_boxes),
            )
            for n in side_nodes:
                n.y += shift
            members.extend(side_nodes)
            boxes.extend(move(b, shift) for b in side_boxes)
            boxes.append((lane - 1, min(0, shift), lane + 1, max(0, shift)))
        return members, boxes

    members, boxes = place(root)
    left = min(n.x for n in members)
    top = min(b[1] for b in boxes)
    width = root.w - left
    for node in members:
        node.x -= left
        node.y -= top
    return width, max(b[3] for b in boxes) - top
