"""Occurrence identity, topology, and accessory clearance in snake drawings."""

from itertools import combinations, pairwise

import pytest

from synplan.utils.routelayout import Node
from synplan.utils.routesnake import snake_layout


def chain(count, *, prefix="main", width=225):
    nodes = [Node(f"{prefix}/{i}", width, 70) for i in range(count)]
    for node in nodes:
        node.mol = object()
        node.role = "int"
    for index, (node, child) in enumerate(pairwise(nodes)):
        node.number = count - 1 - index
        node.children = [child]
    nodes[-1].role = "bb"
    nodes[0].role = "target"
    return nodes


def walk(root):
    yield root
    for child in root.children:
        yield from walk(child)


def assert_topology(scene, root):
    originals = {node.key: node for node in walk(root)}
    nodes = {node.key: node for node in scene.nodes}
    assert len(scene.nodes) == len(originals) == len(nodes)
    assert originals.keys() == nodes.keys()
    assert len(scene.links) == sum(bool(node.children) for node in originals.values())
    for key, node in nodes.items():
        assert node.mol is originals[key].mol
        assert (node.w, node.h) == (originals[key].w, originals[key].h)
    for edge in scene.links:
        product = edge.node
        source = originals[product.key]
        assert product.number == source.number
        assert [key for key, _ in edge.inputs] == [n.key for n in source.children]
        x = product.x + product.w if product.row_index % 2 else product.x
        assert edge.lead[-1] == pytest.approx((x, product.y + product.h / 2))
        assert edge.lead[0] == edge.junction
        for key, path in edge.inputs:
            child = nodes[key]
            x = child.x if child.row_index % 2 else child.x + child.w
            assert path[0] == pytest.approx((x, child.y + child.h / 2))
            assert path[-1] == edge.junction
            assert (key in edge.wrapped_inputs) == (
                child.row_index != product.row_index
            )
        for path in [edge.lead, *(p for _, p in edge.inputs)]:
            for x, y in path:
                assert 0 <= x <= scene.width and 0 <= y <= scene.height
            for (x1, y1), (x2, y2) in pairwise(path):
                assert x1 == x2 or y1 == y2


def test_three_rows_keep_continuous_alternating_synthesis_direction():
    nodes = chain(12)
    root = nodes[0]
    scene = snake_layout(root)
    assert len(scene.rows) >= 3
    assert scene.chain == tuple(n.key for n in nodes)
    assert scene.nodes[0].row_index == 0
    assert_topology(scene, root)
    for edge in scene.links:
        forward = edge.node.row_index % 2 == 0
        assert (edge.lead[-1][0] > edge.lead[0][0]) == forward
        for key, points in edge.inputs:
            if key in edge.wrapped_inputs:
                assert len(points) == 4
                assert (points[1][0] < points[0][0]) == forward
    assert all(n.x == n.y == 0 and not hasattr(n, "row_index") for n in nodes)


@pytest.mark.parametrize("compact", [False, True])
def test_stock_branches_repeated_molecules_and_price_geometry(compact):
    main = chain(11)
    reusable_molecule = object()
    for i, product in enumerate(main[:-1]):
        stock = Node(f"stock/{i}", 36, 34)
        stock.role = "oos" if i % 2 else "bb"
        stock.mol = reusable_molecule
        stock.price_width = 180.0
        product.children.append(stock)
    root = main[0]
    scene = snake_layout(root, compact=compact)
    assert_topology(scene, root)
    assert any(edge.wrapped_inputs for edge in scene.links)
    footprints = []
    for node in scene.nodes:
        width = max(node.w, getattr(node, "price_width", 0))
        caption = 16 if node.role in {"target", "bb", "oos"} else 0
        price = 24 if hasattr(node, "price_width") else 0
        box = (node.x, node.y - caption, node.x + width, node.y + node.h + price)
        assert 0 <= box[0] <= box[2] <= scene.width
        assert 0 <= box[1] <= box[3] <= scene.height
        footprints.append(box)
        if node.mol is reusable_molecule:
            product = next(e.node for e in scene.links if node in e.node.children)
            assert node.row_index == product.row_index
    for a, b in combinations(footprints, 2):
        assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def test_short_synthesized_branch_can_stay_with_its_join():
    main = chain(7, width=160)
    side = chain(4, prefix="side", width=100)
    side[0].role = "int"
    main[0].children.append(side[0])
    scene = snake_layout(main[0])
    assert_topology(scene, main[0])
    by_key = {node.key: node for node in scene.nodes}
    assert all(
        by_key[node.key].row_index == by_key[main[0].key].row_index for node in side
    )
    assert_connectors_clear_boxes(scene)


def assert_connectors_clear_boxes(scene):
    for edge in scene.links:
        for path in [edge.lead, *(p for _, p in edge.inputs)]:
            for a, b in pairwise(path):
                for node in scene.nodes:
                    if a[0] == b[0]:
                        assert not (
                            node.x < a[0] < node.x + node.w
                            and max(min(a[1], b[1]), node.y)
                            < min(max(a[1], b[1]), node.y + node.h)
                        )
                    elif a[1] == b[1]:
                        assert not (
                            node.y < a[1] < node.y + node.h
                            and max(min(a[0], b[0]), node.x)
                            < min(max(a[0], b[0]), node.x + node.w)
                        )


def test_wide_sibling_does_not_cover_noncompact_reaction_bus():
    root, _, join, narrow_parent, leaf = chain(5, width=100)
    wide_leaf = Node("wide", 407, leaf.h)
    narrow_parent.children.append(Node("second", 100, leaf.h))
    join.children.append(wide_leaf)
    scene = snake_layout(root, compact=False)
    assert_connectors_clear_boxes(scene)


def test_shared_heavy_maps_break_an_equal_depth_tie_only():
    root = chain(2)[0]
    original = root.children[0]
    other = Node("other", 75, 58)
    other.mol = object()
    root.children.append(other)
    root.mapped_atoms = {(1, 6), (2, 6), (3, 8)}
    original.mapped_atoms = {(3, 8)}
    other.mapped_atoms = {(1, 6), (2, 6)}
    assert snake_layout(root).chain == (root.key, other.key)
    root.mapped_atoms = set()
    assert snake_layout(root).chain == (root.key, original.key)


def test_one_node_and_explicit_gaps():
    target = chain(1)[0]
    scene = snake_layout(target)
    assert scene.links == []
    assert_topology(scene, target)
    nodes = chain(2)
    root = nodes[0]
    stock = Node("stock", 50, 50)
    stock.mol = object()
    stock.role = "bb"
    root.children.append(stock)
    tight = snake_layout(root, col_gap=55, row_gap=15)
    airy = snake_layout(root, col_gap=110, row_gap=45)
    assert airy.width > tight.width and airy.height > tight.height


def test_horizontal_contours_overlap_at_touching_edges():
    from synplan.utils._routesnake_geometry import horizontal_overlap

    assert horizontal_overlap((0, 0, 2, 1), (2, 3, 5, 4))
    assert not horizontal_overlap((0, 0, 2, 1), (2.1, 0, 5, 1))
