"""Draws one retrosynthetic route as a single SVG.

Boxed chython depictions on a tidy-tree layout, pale role tints, hairline connectors
and a numbered disc per disconnection, carrying the step's position in the route. A
page showing these must also carry :data:`ROUTE_CSS` and one copy of
:data:`ARROW_DEFS`.
"""

from __future__ import annotations

import re
from copy import copy
from html import escape
from math import cos, isfinite, radians, sin
from typing import TYPE_CHECKING, Any, Literal

from synplan.utils.align2d import align_molecule
from synplan.utils.routelayout import Node, edges, walk
from synplan.utils.routelayout import layout as tree_layout

if TYPE_CHECKING:
    from chython.containers.molecule import MoleculeContainer

RouteLayout = Literal["tree", "snake"]

#: One cleaned geometry per molecule: mapped SMILES -> atom number -> (x, y).
Layouts = dict[str, dict[int, tuple[float, float]]] | None

#: Pill label and click payload per molecule id, for :func:`draw_route`.
Prices = dict[int, tuple[str, str]] | None

__all__ = [
    "ARROW_DEFS",
    "ROLE_STYLE",
    "ROUTE_CSS",
    "Layouts",
    "Prices",
    "RouteLayout",
    "draw_route",
    "draw_route_report_variants",
    "draw_route_variants",
    "drawable_copy",
    "molecule_svg",
    "orient_route",
]

#: Depiction units to px, and the white margin between a depiction and its frame.
PX_PER_UNIT = 26.0
BOX_PAD = 9.0
COUNT_FONT_SIZE = 16.5
COUNT_BAND = COUNT_FONT_SIZE + 3.0  # space above the molecule for the multiplicity
ROW_GAP = 34.0  # 18 for air plus 16 for the caption band above a box
PILL_H = 17.0  # the chip under a box
PILL_GAP = 7.0  # air between the box and its chip
PRICE_BAND = PILL_H + 2 * PILL_GAP  # the chip, with air above and below

#: fill, stroke, stroke width per role.
ROLE_STYLE = {
    "target": ("#f3f6fb", "#94a6cb", 1.6),
    "bb": ("#f3f8f5", "#9dbcae", 1.0),
    "int": ("#ffffff", "#edeff1", 1.0),
    "oos": ("#fdf2f2", "#d06a6a", 1.4),
}
ROLE_CAPTION = {
    "target": ("TARGET", "#41598f"),
    "bb": ("IN STOCK", "#4a7a66"),
    "oos": ("NOT IN STOCK", "#b13b3b"),
}

_FONT = "Inter Tight,system-ui,sans-serif"
ROUTE_CSS = (
    ".sp-link{fill:none;stroke:#c4cbd3;stroke-width:1.5;stroke-linecap:round;"
    "stroke-linejoin:round}"
    ".sp-lead{fill:none;stroke:#c4cbd3;stroke-width:1.5;stroke-linecap:round}"
    f".sp-tag{{font-family:{_FONT};font-size:8.5px;font-weight:700;letter-spacing:.5px}}"
    ".sp-num{text-anchor:middle;dominant-baseline:central;font-weight:700;fill:#fff;"
    f"font-family:{_FONT};font-size:11px}}"
    f".sp-multiplicity{{font-family:{_FONT};font-size:{COUNT_FONT_SIZE}px;font-weight:700;fill:#415169}}"
    ".sp-price>rect{fill:#eef5f1;stroke:#9dbcae;stroke-width:1}"
    f".sp-price>text{{font-family:{_FONT};font-size:11px;font-weight:600;"
    "fill:#37624f;dominant-baseline:central}"
)
ARROW_DEFS = (
    '<marker id="sp-arrow" markerWidth="7" markerHeight="7" refX="5.4" refY="2.6" '
    'orient="auto"><path d="M0.6,0.7 L5.2,2.6 L0.6,4.5" fill="none" stroke="#c4cbd3" '
    'stroke-width="1.1" stroke-linecap="round" stroke-linejoin="round"/></marker>'
)

_VIEWBOX = re.compile(r'viewBox="(-?[\d.]+) (-?[\d.]+) ([\d.]+) ([\d.]+)"')


def _depiction(mol: MoleculeContainer) -> tuple[str, list[float]]:
    svg = mol.depict()
    match = _VIEWBOX.search(svg)
    if match is None:
        raise ValueError(f"chython depiction of {mol} carries no viewBox")
    return svg, [float(v) for v in match.groups()]


def molecule_svg(mol: MoleculeContainer, px: float = 22.0, cap: float = 300.0) -> str:
    """A standalone depiction of ``mol`` at ``px`` per bond, capped at ``cap`` wide."""
    svg, box = _depiction(mol)
    inner = svg[svg.index(">", svg.index("<svg")) + 1 : svg.rindex("</svg>")]
    scale = min(px, cap / box[2]) if box[2] else px
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{box[2] * scale:.0f}" '
        f'height="{box[3] * scale:.0f}" viewBox="{box[0]} {box[1]} {box[2]} {box[3]}">'
        f"{inner}</svg>"
    )


def orient_route(mols: Any, step_deg: int = 5) -> int:
    """Rotate every molecule of the route by one shared angle, in place.

    Alignment fixes each precursor relative to its product; the absolute angle of the
    whole route is still free, so spend it on the shape this layout stacks best —
    smallest summed height, then smallest column width.
    """
    mols = list(mols)
    coords = [[(atom.x, atom.y) for _, atom in mol.atoms()] for mol in mols]
    best = None
    for deg in range(0, 180, step_deg):
        angle = radians(deg)
        c, s = cos(angle), sin(angle)
        height = width = 0.0
        for points in coords:
            xs = [x * c - y * s for x, y in points]
            ys = [x * s + y * c for x, y in points]
            height += max(ys) - min(ys)
            width = max(width, max(xs) - min(xs))
        if best is None or (height, width) < best[0]:
            best = ((height, width), deg)

    deg = best[1]
    if deg:
        angle = radians(deg)
        c, s = cos(angle), sin(angle)
        for mol, points in zip(mols, coords):
            for (_, atom), (x, y) in zip(mol.atoms(), points):
                atom.xy = (x * c - y * s, x * s + y * c)
            # wedges are derived from the coordinates and cached
            mol.__dict__.pop("_wedge_map", None)
            mol.__dict__.pop("__cached_method__repr_svg_", None)
    return deg


def drawable_copy(mol: MoleculeContainer, layouts: Layouts = None) -> MoleculeContainer:
    """A copy of ``mol`` with a layout of its own.

    A route's molecules are the search tree's own objects, and they carry whatever
    coordinates the reactor left on them -- for a precursor, the product's layout with
    the new atoms piled onto one point. Only ``clean2d()`` fixes that, and it mutates,
    so every drawer lays out a copy and leaves the tree's coordinates alone.

    ``clean2d()`` is not deterministic: laying the same molecule out again draws it
    another way. Pass a ``layouts`` dict -- keyed by mapped SMILES, the spelling that
    also fixes the atom numbers this geometry is stored under -- to lay a molecule out
    once and reuse that geometry before aligning each route's drawing copies.
    """
    copy = mol.copy()
    if layouts is None:
        copy.clean2d()
        return copy

    key = format(mol, "m")
    geometry = layouts.get(key)
    if geometry is None:
        copy.clean2d()
        orient_route([copy])  # so a shared molecule brings a settled angle with it
        layouts[key] = {number: (atom.x, atom.y) for number, atom in copy.atoms()}
        return copy

    for number, atom in copy.atoms():
        atom.xy = geometry[number]
    # wedges are derived from the coordinates and cached
    copy.__dict__.pop("_wedge_map", None)
    copy.__dict__.pop("__cached_method__repr_svg_", None)
    return copy


def _drawable_copies(steps: Any, layouts: Layouts) -> dict[int, MoleculeContainer]:
    """One :func:`drawable_copy` per molecule of the route, keyed by original id."""
    copies: dict[int, MoleculeContainer] = {}
    for step in steps:
        for mol in (*step.reaction.reactants, *step.reaction.products):
            if id(mol) not in copies:
                copies[id(mol)] = drawable_copy(mol, layouts)
    return copies


def _route_tree(
    steps: Any,
    unresolved: Any,
    align: bool,
    layouts: Layouts = None,
    prices: Prices = None,
) -> tuple[Node, dict]:
    copies = _drawable_copies(steps, layouts)
    # Align drawing copies, leaving the shared base geometry untouched.
    if align:
        for step in reversed(steps):
            product = copies[id(step.product)]
            for precursor in step.reaction.reactants:
                align_molecule(copies[id(precursor)], product)
        if layouts is None:
            orient_route(copies.values())

    by_product = {
        id(step.product): (number, step) for number, step in enumerate(steps, 1)
    }
    red = {id(mol) for mol in unresolved}
    depicts = {}

    def build(mol: MoleculeContainer, key: str) -> Node:
        # A molecule can occur twice in this tree. Chython gives each drawing
        # its own mask IDs; keep each occurrence's artwork across layout variants.
        svg, box = _depiction(copies[id(mol)])
        inner = svg[svg.index(">", svg.index("<svg")) + 1 : svg.rindex("</svg>")]
        depicts[key] = (inner, box)
        node = Node(key, box[2] * PX_PER_UNIT, box[3] * PX_PER_UNIT)
        node.mapped_atoms = frozenset(
            (number, atom.atomic_number)
            for number, atom in mol.atoms()
            if atom.atomic_number > 1 and getattr(atom, "_parsed_mapping", None)
        )
        offer = prices.get(id(mol)) if prices else None
        node.price_width = 24.0 + 6.4 * len(offer[0]) if offer else 0.0
        node.mol = mol
        made = by_product.get(id(mol))
        if made is None:
            node.role = "oos" if id(mol) in red else "bb"
        else:
            node.number, step = made
            node.role = "int"
            node.children = [
                build(reactant, f"{key}.{index}")
                for index, reactant in enumerate(step.reaction.reactants)
            ]
        return node

    root = build(steps[-1].product, "0")
    root.role = "target"
    return root, depicts


def _collapsed_tree(root: Node, prices: Prices) -> Node | None:
    """Keep the first of each group of identical sibling subtrees for drawing."""
    from chython.algorithms.depict import _render_config

    # Intern child signatures bottom-up. A repeated child contributes to its
    # parent's signature once per occurrence, even if it will draw as one box.
    signatures = {}
    groups_by_path = {}
    mapped = _render_config["mapping"]

    def identify(node):
        groups = {}
        for child in node.children:
            groups.setdefault(identify(child), []).append(child)
        groups_by_path[node.key] = groups
        signature = (
            format(node.mol, "m") if mapped else str(node.mol),
            node.role,
            prices.get(id(node.mol)) if prices else None,
            tuple(sorted((key, len(siblings)) for key, siblings in groups.items())),
        )
        return signatures.setdefault(signature, len(signatures))

    identify(root)
    if not any(
        len(siblings) > 1
        for groups in groups_by_path.values()
        for siblings in groups.values()
    ):
        return None

    def representative(occurrences, multiplicity):
        node = copy(occurrences[0])
        node.multiplicity = multiplicity
        if node.children:
            node.step_numbers = tuple(sorted({item.number for item in occurrences}))
            # Match descendants by signature so reordered precursors still
            # retain the right step numbers across the represented branches.
            node.children = [
                representative(
                    [
                        child
                        for item in occurrences
                        for child in groups_by_path[item.key][key]
                    ],
                    len(siblings),
                )
                for key, siblings in groups_by_path[node.key].items()
            ]
        return node

    return representative([root], 1)


def _geometry_copy(node: Node, box_pad: float) -> Node:
    """Copy the positioning nodes while sharing the source molecules and depictions."""
    placed = copy(node)
    placed.h += 2 * box_pad
    if getattr(node, "multiplicity", 1) > 1:
        placed.h += COUNT_BAND
    else:
        placed.w += 2 * box_pad
    placed.children = [_geometry_copy(child, box_pad) for child in node.children]
    return placed


def _tree_connectors(links):
    parts = []
    badges = []
    for edge in links:
        lane, (px, py) = edge["lane"], edge["parent"]
        for cx, cy in edge["children"]:
            dy = py - cy
            if abs(dy) < 0.5:
                path = f"M{cx:.1f} {cy:.1f} H{lane:.1f}"
            else:
                sign = 1 if dy > 0 else -1
                r = min(16.0, abs(dy) / 2, abs(lane - cx) / 2)
                path = (
                    f"M{cx:.1f} {cy:.1f} H{lane - r:.1f} Q{lane:.1f} {cy:.1f} "
                    f"{lane:.1f} {cy + sign * r:.1f} V{py:.1f}"
                )
            parts.append(f'<path d="{path}" class="sp-link"/>')
        parts.append(
            f'<path d="M{lane:.1f} {py:.1f} H{px:.1f}" class="sp-lead" '
            f'marker-end="url(#sp-arrow)"/>'
        )
        badges.append((lane, py, edge["node"]))
    return parts, badges


def _snake_connectors(links):
    from synplan.utils.routesnake import path_data

    parts = []
    badges = []
    for edge in links:
        for key, points in edge.inputs:
            dash = ' stroke-dasharray="6 4"' if key in edge.wrapped_inputs else ""
            parts.append(
                f'<path d="{path_data(points)}" class="sp-link" '
                f'data-reactant-path="{key}" data-product-path="{edge.node.key}"{dash}/>'
            )
        parts.append(
            f'<path d="{path_data(edge.lead)}" class="sp-lead" '
            f'marker-end="url(#sp-arrow)"/>'
        )
        badges.append((*edge.junction, edge.node))
    return parts, badges


def _to_svg(
    nodes: list[Node],
    depicts: dict,
    connectors: list[str],
    badges: list[tuple[float, float, Node]],
    w: float,
    h: float,
    prices: Prices = None,
    box_pad: float = BOX_PAD,
) -> str:
    top = 16.0  # room for the role caption drawn above a box
    bottom = PRICE_BAND if prices else 0.0  # the last row's pill hangs below h
    margin = 14.0  # frame strokes are centred on the box edge; keep them on the canvas
    width, height = w + 2 * margin, h + top + bottom + 2 * margin
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'xmlns:xlink="http://www.w3.org/1999/xlink" width="{width:.0f}" '
        f'height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}">',
        f'<g transform="translate({margin:.0f},{top + margin:.0f})">',
    ]

    parts.extend(connectors)

    for node in nodes:
        fill, stroke, stroke_width = ROLE_STYLE[node.role]
        occurrence = (
            f' data-molecule-path="{node.key}" data-row="{node.row_index}"'
            if hasattr(node, "row_index")
            else ""
        )
        parts.append(
            f'<rect x="{node.x:.1f}" y="{node.y:.1f}" width="{node.w:.1f}" '
            f'height="{node.h:.1f}" rx="5" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{stroke_width}"{occurrence}/>'
        )
        count_band = 0.0
        x_pad = box_pad
        if getattr(node, "multiplicity", 1) > 1:
            count_band = COUNT_BAND
            x_pad = 0.0
            label = f"\N{MULTIPLICATION SIGN}{node.multiplicity}"
            # Fit unusually long counts inside a narrow molecule's own frame.
            available = max(1.0, node.w - 6.0)
            fit = (
                f' textLength="{available:.1f}" lengthAdjust="spacingAndGlyphs"'
                if len(label) * COUNT_FONT_SIZE * 0.75 > available
                else ""
            )
            parts.append(
                f'<text x="{node.x + node.w - 3:.1f}" y="{node.y + COUNT_FONT_SIZE:.1f}" '
                f'class="sp-multiplicity" text-anchor="end" '
                f'data-multiplicity="{node.multiplicity}"{fit}>{label}</text>'
            )
        inner, box = depicts[node.key]
        parts.append(
            f'<svg x="{node.x + x_pad:.1f}" y="{node.y + box_pad + count_band:.1f}" '
            f'width="{max(1.0, node.w - 2 * x_pad):.1f}" '
            f'height="{max(1.0, node.h - 2 * box_pad - count_band):.1f}" '
            f'viewBox="{box[0]} {box[1]} {box[2]} {box[3]}">{inner}</svg>'
        )
        if node.role in ROLE_CAPTION:
            caption, colour = ROLE_CAPTION[node.role]
            parts.append(
                f'<text x="{node.x + 1:.1f}" y="{node.y - 5:.1f}" class="sp-tag" '
                f'fill="{colour}">{caption}</text>'
            )
        offer = prices.get(id(node.mol)) if prices else None
        if offer:
            label, payload = offer
            pill_y = node.y + node.h + PILL_GAP
            parts.append(
                f'<g class="sp-price" data-offers="{escape(payload, quote=True)}">'
                f'<rect x="{node.x:.1f}" y="{pill_y:.1f}" '
                f'width="{node.price_width:.1f}" height="{PILL_H}" rx="{PILL_H / 2}"/>'
                f'<text x="{node.x + 12:.1f}" y="{pill_y + PILL_H / 2:.1f}">'
                f"{escape(label)}</text></g>"
            )

    for lane, py, node in badges:
        numbers = getattr(node, "step_numbers", ())
        if len(numbers) > 1:
            parts.append(
                f'<g data-step-numbers="{" ".join(map(str, numbers))}">'
                f"<title>Steps {', '.join(map(str, numbers))}</title>"
            )
        parts.append(
            f'<circle cx="{lane:.1f}" cy="{py:.1f}" r="10.5" fill="#2b3440" '
            f'stroke="#ffffff" stroke-width="2"/>'
            f'<text x="{lane:.1f}" y="{py:.1f}" class="sp-num">{node.number}</text>'
        )
        if len(numbers) > 1:
            parts.append("</g>")

    parts.append("</g></svg>")
    return "".join(parts)


def draw_route(
    steps: Any,
    unresolved: Any = (),
    align: bool = True,
    layouts: Layouts = None,
    prices: Prices = None,
    *,
    layout: RouteLayout = "tree",
    compact: bool = True,
    box_pad: float | None = None,
    row_gap: float | None = None,
    col_gap: float | None = None,
    collapse_identical_branches: bool = False,
) -> str:
    """Draw one route.

    Whether a leaf is purchasable is decided by the caller, never here. Which step
    feeds which is read from object identity, so two steps sharing a product SMILES
    still get a disc each.

    :param steps: The route's steps, deepest first; each carries the ``reaction``
        it runs and the ``product`` it disconnects. The disc over the
        disconnection of ``steps[i]`` carries ``i + 1``.
    :param unresolved: The terminal precursors that are not purchasable; they are
        drawn in the ``oos`` role, every other leaf in ``bb``.
    :param align: If True, give every precursor its product's orientation.
    :param layouts: Shared base geometries, laid out once per molecule. Targets keep
        this orientation across cards; precursor copies align to their own product.
        Pass None for a route drawn on its own, which has nothing to share.
    :param prices: ``{id(molecule): (pill label, data-offers payload)}``. Each
        listed molecule gets a small pill under its box, carrying the payload
        verbatim for a page that wants to open something on a click. What a price
        is and where it came from is the caller's business, never this module's.
    :param layout: Use the layered tree or wrap branches in snake rows.
    :param compact: Pack branches more tightly without changing molecule scale.
    :param box_pad: Inner padding in pixels. Grouped boxes apply it vertically only.
    :param row_gap: Vertical gap between subtrees in pixels; overrides the preset.
        Price captions reserve their additional band independently.
    :param col_gap: Horizontal connector gap in pixels; overrides the preset.
    :param collapse_identical_branches: Draw identical sibling subtrees once and
        label their multiplicity. Hover a merged step disc for its original step numbers.
    :return: The SVG, without ``ROUTE_CSS`` or ``ARROW_DEFS``.
    """
    root, depicts = _route_tree(steps, unresolved, align, layouts, prices)
    if collapse_identical_branches:
        root = _collapsed_tree(root, prices) or root
    return _draw_prepared(
        root, depicts, prices, layout, compact, box_pad, row_gap, col_gap
    )


def draw_route_variants(
    steps: Any,
    unresolved: Any = (),
    align: bool = True,
    layouts: Layouts = None,
    prices: Prices = None,
    *,
    collapse_identical_branches: bool = False,
) -> dict[tuple[RouteLayout, bool], str]:
    """Draw all four views using the same oriented molecular artwork."""
    root, depicts = _route_tree(steps, unresolved, align, layouts, prices)
    if collapse_identical_branches:
        root = _collapsed_tree(root, prices) or root
    return _four_views(root, depicts, prices)


def draw_route_report_variants(
    steps: Any,
    unresolved: Any = (),
    align: bool = True,
    layouts: Layouts = None,
    prices: Prices = None,
) -> tuple[
    dict[tuple[RouteLayout, bool], str], dict[tuple[RouteLayout, bool], str] | None
]:
    """Share one set of molecule drawings across a report's expanded and collapsed views."""
    root, depicts = _route_tree(steps, unresolved, align, layouts, prices)
    collapsed = _collapsed_tree(root, prices)
    return _four_views(root, depicts, prices), (
        _four_views(collapsed, depicts, prices) if collapsed is not None else None
    )


def _four_views(root, depicts, prices):
    return {
        (layout, compact): _draw_prepared(root, depicts, prices, layout, compact)
        for layout in ("tree", "snake")
        for compact in (True, False)
    }


def _draw_prepared(
    template: Node,
    depicts: dict,
    prices: Prices,
    layout: RouteLayout,
    compact: bool,
    box_pad: float | None = None,
    row_gap: float | None = None,
    col_gap: float | None = None,
) -> str:
    box_pad = (5.0 if compact else BOX_PAD) if box_pad is None else box_pad
    if not isfinite(box_pad) or box_pad < 0:
        raise ValueError("box_pad must be finite and nonnegative")
    if row_gap is not None and (not isfinite(row_gap) or row_gap < 0):
        raise ValueError("row_gap must be finite and nonnegative")
    if col_gap is not None and (not isfinite(col_gap) or col_gap <= 0):
        raise ValueError("col_gap must be finite and positive")

    root = _geometry_copy(template, box_pad)
    if layout == "tree":
        row_gap = (20.0 if compact else ROW_GAP) if row_gap is None else row_gap
        col_gap = (50.0 if compact else 74.0) if col_gap is None else col_gap
        width, height, col_x, col_w = tree_layout(
            root,
            col_gap=col_gap,
            row_gap=row_gap + (PRICE_BAND if prices else 0.0),
            compact=compact,
        )
        nodes = [root, *walk(root)]
        connectors, badges = _tree_connectors(
            edges(root, col_x, col_w, compact=compact)
        )
    elif layout == "snake":
        from synplan.utils.routesnake import snake_layout

        scene = snake_layout(root, compact=compact, row_gap=row_gap, col_gap=col_gap)
        nodes, width, height = scene.nodes, scene.width, scene.height
        connectors, badges = _snake_connectors(scene.links)
    else:
        raise ValueError(
            f"Unknown route layout {layout!r}; expected 'tree' or 'snake'."
        )
    return _to_svg(nodes, depicts, connectors, badges, width, height, prices, box_pad)
