"""A route is drawn from a layout of its own, and the tree keeps its coordinates.

A route's molecules are the search tree's own objects, carrying whatever the reactor
left on them: a precursor sits where its atoms sat in the product, with every atom the
disconnection added piled on the origin. Drawn as they are, that is a collapsed cage --
a bond three times its neighbours', two atoms on one point, a Boc group folded into a
triangle. The drawer must lay out a copy, and may not write the result back.

The fixture is the coordinate handoff itself, not a search: a Boc-piperidine whose
product is laid out and whose Boc chloride precursor keeps the product's coordinates
with its new chlorine at the origin.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from math import hypot

import pytest
from chython import smiles as read_smiles
from chython.containers.molecule import MoleculeContainer

from synplan.chem.reaction.reactor import Reaction
from synplan.chem.reaction.routes.route import Route, Step

_SVG = "{http://www.w3.org/2000/svg}"

#: chython lays a bond out at 0.825 units and draws it shorter still wherever an atom
#: label clears the line. Anything past this is a molecule that was never laid out.
MAX_BOND = 1.5


def _elements(node):
    for child in node:
        yield child
        yield from _elements(child)


def bond_lengths(svg: str) -> list[float]:
    """Every visible bond line, in depiction units.

    Each molecule sits in its own nested ``<svg viewBox>``, so the numbers inside are
    the molecule's own coordinates whatever the page scales them to. The invisible
    spacers chython emits behind atom labels carry ``stroke="none"``.
    """

    return [
        hypot(
            float(el.get("x2")) - float(el.get("x1")),
            float(el.get("y2")) - float(el.get("y1")),
        )
        for el in _elements(ET.fromstring(svg))
        if el.tag == f"{_SVG}line" and el.get("stroke") != "none"
    ]


def coordinates(mol: MoleculeContainer) -> list[tuple[float, float]]:
    return [(atom.x, atom.y) for _, atom in mol.atoms()]


@pytest.fixture
def boc_piperidine() -> tuple[MoleculeContainer, MoleculeContainer, MoleculeContainer]:
    """``(product, Boc chloride, piperidine)`` with the reactor's coordinates.

    Cutting the carbamate of a laid-out product and hanging a chlorine off the
    carbonyl is exactly what the retro reactor hands back: the two precursors inherit
    the product's plane, and the atom the rule introduced has no place in it.
    """

    product = read_smiles("CC(C)(C)OC(=O)N1CCCCC1")
    product.clean2d()

    cut = product.copy()
    cut.delete_bond(6, 8)  # the C(=O)-N of the carbamate
    cut.add_bond(6, cut.add_atom("Cl"), 1)
    boc_chloride, piperidine = sorted(cut.split(), key=len, reverse=True)
    return product, boc_chloride, piperidine


@pytest.fixture
def route(boc_piperidine) -> Route:
    product, boc_chloride, piperidine = boc_piperidine
    return Route([Step(Reaction([boc_chloride, piperidine], [product]), product)])


def test_the_fixture_really_is_a_collapsed_precursor(boc_piperidine):
    """Without this the rest of the file would pass on a route that was never broken."""

    _, boc_chloride, _ = boc_piperidine
    stretched = [
        hypot(
            boc_chloride.atom(n).x - boc_chloride.atom(m).x,
            boc_chloride.atom(n).y - boc_chloride.atom(m).y,
        )
        for n, m, _ in boc_chloride.bonds()
    ]
    assert max(stretched) > MAX_BOND
    assert len(set(coordinates(boc_chloride))) < len(boc_chloride)  # two on one point


@pytest.mark.parametrize("align", [True, False])
def test_a_drawn_route_has_bonds_of_one_length(route, align):
    lengths = bond_lengths(route.svg(align=align))
    assert lengths, "no bonds were drawn"
    assert max(lengths) <= MAX_BOND


@pytest.mark.parametrize("compact", [False, True])
def test_drawing_leaves_the_route_molecules_where_the_reactor_put_them(route, compact):
    """The tree holds these very objects; the drawer may not relayout them."""

    molecules = [
        mol
        for step in route
        for mol in (*step.reaction.reactants, *step.reaction.products)
    ]
    before = {id(mol): coordinates(mol) for mol in molecules}
    route.svg(compact=compact)
    assert {id(mol): coordinates(mol) for mol in molecules} == before


def test_compact_spacing_preserves_molecule_scale_and_default_rendering(route):
    from synplan.utils.svgslim import content_key

    layouts = {}
    default = route.svg(layouts=layouts, compact=False)
    compact = route.svg(layouts=layouts, compact=True)
    normal_root, compact_root = ET.fromstring(default), ET.fromstring(compact)
    if not all(
        float(compact_root.get(axis)) < float(normal_root.get(axis))
        for axis in ("width", "height")
    ):
        pytest.fail("Compact rendering did not reduce the canvas")
    normal_mols = normal_root.find(f"{_SVG}g").findall(f"{_SVG}svg")
    compact_mols = compact_root.find(f"{_SVG}g").findall(f"{_SVG}svg")
    for normal, smaller in zip(normal_mols, compact_mols, strict=True):
        for dimension in ("viewBox", "width", "height"):
            if normal.get(dimension) != smaller.get(dimension):
                pytest.fail("Compact rendering resized a molecule")
    assert content_key(compact) == content_key(route.svg(layouts=layouts))
    assert content_key(default) == content_key(
        route.svg(layouts=layouts, compact=False)
    )


def test_explicit_spacing_overrides_compact_preset(route):
    from synplan.utils.svgslim import content_key

    layouts = {}
    default = route.svg(layouts=layouts, compact=False)
    overridden = route.svg(
        layouts=layouts, compact=True, box_pad=9, row_gap=34, col_gap=74
    )
    if content_key(default) != content_key(overridden):
        pytest.fail("Explicit spacing did not override the compact preset")


@pytest.mark.parametrize("prices_enabled", [False, True])
def test_compact_boxes_and_captions_do_not_overlap(route, prices_enabled):
    prices = (
        {id(leaf): ("$10/g", "{}") for leaf in route.leaves()}
        if prices_enabled
        else None
    )
    drawing = ET.fromstring(route.svg(compact=True, prices=prices))
    group = drawing.find(f"{_SVG}g")
    boxes = [
        tuple(float(rect.get(value)) for value in ("x", "y", "width", "height"))
        for rect in group.findall(f"{_SVG}rect")
    ]
    # Caption and optional price space are part of each box's vertical footprint.
    band = 31 if prices_enabled else 0
    for index, (x, y, width, height) in enumerate(boxes):
        for xx, yy, ww, hh in boxes[index + 1 :]:
            if (
                x < xx + ww
                and xx < x + width
                and y - 14 < yy + hh + band
                and yy - 14 < y + height + band
            ):
                pytest.fail("Compact boxes or their caption bands overlap")


def test_four_route_views_share_depictions_and_keep_repeated_stock():
    from unittest.mock import patch

    from synplan.utils import routedraw
    from synplan.utils.svgslim import content_key

    # Distinct intermediates have the same SMILES, and every step buys the same
    # stock object. Each occurrence still needs its own box and connecting edge.
    product = read_smiles("CC")
    stock = read_smiles("O")
    steps = []
    for _ in range(10):
        precursor, product = product, read_smiles("CC")
        steps.append(Step(Reaction([precursor, stock], [product]), product))
    route = Route(steps)
    layouts = {}
    prices = {id(stock): ("$10/g", '{"source":"catalogue"}')}
    original = {
        id(mol): coordinates(mol)
        for step in steps
        for mol in (*step.reaction.reactants, step.product)
    }
    with patch.object(routedraw, "_depiction", wraps=routedraw._depiction) as depict:
        views = route.svg_variants(layouts=layouts, prices=prices)
        assert depict.call_count == len(steps) * 2 + 1
    assert views.keys() == {
        (layout, compact) for layout in ("tree", "snake") for compact in (True, False)
    }
    for (layout, compact), drawing in views.items():
        assert content_key(drawing) == content_key(
            route.svg(layout=layout, compact=compact, layouts=layouts, prices=prices)
        )
        xml = ET.fromstring(drawing)
        ids = [node.get("id") for node in xml.iter() if node.get("id")]
        assert len(ids) == len(set(ids))
        assert xml.find(f"{_SVG}defs/{_SVG}marker[@id='sp-arrow']") is not None
        assert len(xml.findall(".//*[@class='sp-num']")) == len(steps)
        assert len(xml.findall(".//*[@class='sp-price']")) == len(steps)
        feeders = xml.findall(".//*[@class='sp-link']")
        leads = xml.findall(".//*[@class='sp-lead']")
        assert len(feeders) == len(steps) * 2
        assert len(leads) == len(steps)
        assert all(path.get("marker-end") == "url(#sp-arrow)" for path in leads)
        assert all(path.get("stroke-dasharray") is None for path in leads)
        if layout == "snake":
            rows = {
                r.attrib["data-molecule-path"]: r.attrib["data-row"]
                for r in xml.findall(f".//{_SVG}rect[@data-molecule-path]")
            }
            assert len(rows) == len(steps) * 2 + 1
            assert len(set(rows.values())) > 1
            for path in feeders:
                child = rows[path.attrib["data-reactant-path"]]
                parent = rows[path.attrib["data-product-path"]]
                assert (path.get("stroke-dasharray") is not None) == (parent != child)
        else:
            assert all(path.get("stroke-dasharray") is None for path in feeders)
    assert original == {
        id(mol): coordinates(mol)
        for step in steps
        for mol in (*step.reaction.reactants, step.product)
    }


def synthesis_step(product, reactants):
    return Step(Reaction(reactants, [product]), product)


def repeated_branch_route():
    # Each CO comes from CN and N. Each CN comes from two C and one O.
    # The second producer lists its reactants in reverse order.
    top = read_smiles("COCO")
    intermediates = [read_smiles("CO"), read_smiles("CO")]
    steps = []
    for index, intermediate in enumerate(intermediates):
        precursor = read_smiles("CN")
        co_reactants = [precursor, read_smiles("N")]
        cn_reactants = [read_smiles(s) for s in ["C", "C", "O"]]
        if index:
            co_reactants.reverse()
            cn_reactants.reverse()
        steps.extend(
            [
                synthesis_step(precursor, cn_reactants),
                synthesis_step(intermediate, co_reactants),
            ]
        )
    return Route([*steps, synthesis_step(top, intermediates)])


def test_nested_repeats_keep_local_counts_and_all_original_step_numbers():
    from synplan.utils.svgslim import content_key

    route = repeated_branch_route()
    original = route.to_json()
    layouts = {}
    expanded = route.svg_variants(layouts=layouts)
    folded = route.svg_variants(layouts=layouts, collapse_identical_branches=True)
    assert expanded.keys() == folded.keys()
    expected_groups = {
        tuple(i for i, step in enumerate(route, 1) if step.product == product)
        for product in (read_smiles("CO"), read_smiles("CN"))
    }
    for (layout, compact), drawing in folded.items():
        detailed = ET.fromstring(expanded[layout, compact])
        assert len(detailed.findall(".//*[@class='sp-link']")) == 12
        assert detailed.find(".//*[@data-multiplicity]") is None
        visible = ET.fromstring(drawing)
        assert len(visible.findall(".//*[@class='sp-link']")) == 5
        assert [node.text for node in visible.findall(".//*[@data-multiplicity]")] == [
            "\N{MULTIPLICATION SIGN}2",
            "\N{MULTIPLICATION SIGN}2",
        ]
        scene = list(visible.find(f"{_SVG}g"))
        for i, label in enumerate(scene):
            if "data-multiplicity" in label.attrib:
                frame, molecule = scene[i - 1], scene[i + 1]
                assert frame.get("x") == molecule.get("x")
                assert frame.get("width") == molecule.get("width")
                assert float(label.attrib["y"]) < float(molecule.attrib["y"])
        associations = visible.findall(".//*[@data-step-numbers]")
        assert {
            tuple(map(int, node.get("data-step-numbers").split()))
            for node in associations
        } == expected_groups
        for node in associations:
            assert node.find(f"{_SVG}title") is not None
        assert len(visible.findall(".//*[@class='sp-num']")) == 3
        assert content_key(drawing) == content_key(
            route.svg(
                layout=layout,
                compact=compact,
                layouts=layouts,
                collapse_identical_branches=True,
            )
        )
    assert route.to_json() == original


@pytest.mark.parametrize("right_leaves", [["C", "N"], ["C", "C", "O"]])
def test_equal_intermediates_with_different_descendants_stay_separate(right_leaves):
    left, right, top = (read_smiles(s) for s in ("CO", "CO", "COCO"))
    route = Route(
        [
            synthesis_step(left, [read_smiles(s) for s in ("C", "O")]),
            synthesis_step(right, [read_smiles(s) for s in right_leaves]),
            synthesis_step(top, [left, right]),
        ]
    )
    drawing = ET.fromstring(route.svg(collapse_identical_branches=True))
    assert len(drawing.findall(".//*[@class='sp-num']")) == len(route)
    assert drawing.find(".//*[@data-step-numbers]") is None


def test_different_stock_role_offers_stereo_and_visible_atom_maps_stay_separate():
    from synplan.chem.reaction.routes.representation.depiction import (
        _temporary_render_config,
    )
    from synplan.utils.routedraw import draw_route

    left, right, top = (
        read_smiles(s) for s in ("[CH3:1][OH:2]", "[CH3:8][OH:9]", "COCO")
    )
    step = synthesis_step(top, [left, right])

    def multiplicities(steps, unresolved=(), prices=None):
        drawing = draw_route(
            steps, unresolved, prices=prices, collapse_identical_branches=True
        )
        return [
            n.text for n in ET.fromstring(drawing).findall(".//*[@data-multiplicity]")
        ]

    with _temporary_render_config(mapping=False):
        assert multiplicities([step]) == ["\N{MULTIPLICATION SIGN}2"]
        assert multiplicities([step], [left]) == []
        prices = {id(left): ("$4", "offer-A"), id(right): ("$4", "offer-B")}
        assert multiplicities([step], prices=prices) == []
        prices[id(right)] = prices[id(left)]
        assert multiplicities([step], prices=prices) == ["\N{MULTIPLICATION SIGN}2"]
        stereo_pair = [read_smiles(s) for s in ("N[C@H](C)O", "N[C@@H](C)O")]
        assert multiplicities([synthesis_step(top, stereo_pair)]) == []
    with _temporary_render_config(mapping=True):
        assert multiplicities([step]) == []


def test_reports_offer_collapsed_view_and_keep_full_step_list(monkeypatch):
    from synplan.utils.visualisation import html_top_routes_cluster, routes_report_html

    route = repeated_branch_route()
    detail = routes_report_html([route], None)
    monkeypatch.setattr(Route, "from_tree", lambda tree, rid: route)
    clustered = html_top_routes_cluster(
        {"1": {"route_ids": [1]}}, None, str(route.target)
    )
    for page in [detail, clustered]:
        assert page.count('id="sp-route-collapse"') == 1
        assert page.count('<div data-branches="collapsed">') == 2
        assert page.count('<div data-branches="expanded">') == 2
        assert page.count('<div data-spacing="compact"><svg') == 4
        assert page.count('<div data-spacing="normal"><svg') == 4
    for number in range(1, len(route) + 1):
        assert detail.count(f'<div class="disc">{number}</div>') == 1


def test_snake_keeps_embedding_and_explicit_spacing(route):
    embedded = ET.fromstring(route.svg(layout="snake", standalone=False))
    assert embedded.find(f"{_SVG}defs") is None
    assert embedded.find(f"{_SVG}style") is None
    roomy = ET.fromstring(
        route.svg(layout="snake", box_pad=14, row_gap=50, col_gap=140)
    )
    assert float(roomy.get("width")) > float(embedded.get("width"))
    with pytest.raises(ValueError, match="layout"):
        route.svg(layout="layered")
