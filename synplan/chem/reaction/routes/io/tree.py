"""Export adapters at the boundary between search trees and detached routes."""

import json

from synplan.chem.reaction.routes.contracts import RouteExportResult


def routes_by_node(tree, route_id=None):
    """Detach winning routes under their terminal node IDs, or select one node."""
    from synplan.chem.reaction.routes.route import Route

    ids = sorted(set(tree.winning_nodes)) if route_id is None else [route_id]
    return {i: Route.from_tree(tree, i) for i in ids}


def export_tree_to_json(tree, file_path: str, route_id=None):
    docs = {i: route.to_json() for i, route in routes_by_node(tree, route_id).items()}
    with open(file_path, "w") as file:
        json.dump(docs, file, indent=2)
    return RouteExportResult(routes=docs, diagnostics=())


def export_tree_to_csv(tree, file_path: str = "routes.csv", route_id=None):
    from synplan.chem.reaction.routes.io import write_routes_csv

    return write_routes_csv(
        {
            i: route.reactions_dict
            for i, route in routes_by_node(tree, route_id).items()
        },
        file_path,
    )
