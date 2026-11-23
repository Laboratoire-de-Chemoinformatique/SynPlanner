#!/usr/bin/env python3
"""Assess a target-keyed route JSON/JSON.GZ collection without reranking."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

from synplan.chem.rdkit_compat import canonical_reactants
from synplan.chem.reaction.routes import Route
from synplan.chem.reaction.routes.quality import ForwardReactionAssessor
from synplan.chem.reaction.routes.quality.forward import proposal_document, proposal_id
from synplan.utils.files import read_json, write_json_atomic


def _collection_routes(collection, *, clear_assessment):
    collection = deepcopy(collection)
    routes, nodes = [], {}
    source_key = object()

    def with_source(node):
        """Tag only the parsing copy; JSON order need not match reactant order."""
        if not isinstance(node, dict):
            return node
        tagged = dict(node)
        if node.get("type") == "reaction":
            tagged["meta"] = {**node.get("meta", {}), source_key: node}
        if node.get("children"):
            tagged["children"] = [with_source(child) for child in node["children"]]
        return tagged

    for target_routes in collection.values():
        trees = (
            target_routes.values() if isinstance(target_routes, dict) else target_routes
        )
        for tree in trees:
            # Reaction reassessment invalidates any aggregate from an earlier run.
            if clear_assessment:
                tree.pop("assessment", None)
            route = Route.from_json(with_source(tree))
            for step in route.steps:
                nodes[id(step.reaction)] = step.reaction.meta.pop(source_key)
            routes.append(route)
    return collection, routes, nodes


def assess_collection(collection, assessor, *, silent=True):
    """Overlay annotations on a copy, preserving every existing JSON field."""
    collection, routes, nodes = _collection_routes(collection, clear_assessment=True)
    for route in assessor.assess(routes, silent=silent):
        for step in route.steps:
            nodes[id(step.reaction)].setdefault("meta", {})["forward_prediction"] = (
                step.forward_prediction
            )
    return collection


def enrich_proposals(collection, cache, fingerprint):
    """Attach references from a historical cache without rescoring or inference."""
    if cache["version"] != 1:
        raise ValueError("Unsupported forward cache version")
    record = cache["models"][fingerprint]
    collection, routes, nodes = _collection_routes(collection, clear_assessment=False)
    inputs = {}
    for route in routes:
        for step in route.steps:
            annotation = (
                nodes[id(step.reaction)].get("meta", {}).get("forward_prediction")
            )
            if annotation is None:
                raise ValueError("Proposal enrichment requires assessed reactions")
            value = None
            if len(step.reaction.reactants) != 1:
                value = canonical_reactants(
                    ".".join(format(m, "") for m in step.reaction.reactants)
                )
                if value not in record["inputs"]:
                    raise ValueError(f"Missing cached prediction for {value}")
                inputs[value] = None
            annotation["proposal_id"] = (
                proposal_id(fingerprint, value) if value is not None else None
            )
    return collection, proposal_document(
        fingerprint, record["identity"], record["inputs"], inputs
    )


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", type=Path, help="Portable model bundle directory")
    mode.add_argument(
        "--from-cache",
        metavar="FINGERPRINT",
        help="Enrich existing scores from this historical cache identity; no inference",
    )
    parser.add_argument(
        "--proposals-output", type=Path, help="Optional linked Top-1 JSON file"
    )
    parser.add_argument(
        "--model-type",
        choices=("chemformer", "chimera", "reactiont5"),
        default="chemformer",
    )
    parser.add_argument("--backend", choices=("onnx", "ckpt"), default="onnx")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cache", type=Path, help="Default: output directory/forward_cache.json"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    cache = args.cache or args.output.parent / "forward_cache.json"
    paths = [args.input, args.output, cache]
    if args.proposals_output:
        paths.append(args.proposals_output)
    if len({p.resolve() for p in paths}) != len(paths):
        parser.error("Input, output, cache and proposals must be separate files")
    if args.from_cache:
        if not args.proposals_output or not args.cache:
            parser.error("--from-cache requires --cache and --proposals-output")
        annotated, proposals = enrich_proposals(
            read_json(args.input), read_json(cache), args.from_cache
        )
        write_json_atomic(args.proposals_output, proposals)
        write_json_atomic(args.output, annotated)
        return
    if args.model_type == "chemformer" and args.backend != "onnx":
        parser.error("Chemformer currently supports only the ONNX backend")
    from synplan.ml.inference import ForwardPredictor

    model = ForwardPredictor(
        args.model,
        model_type=args.model_type,
        backend=args.backend,
        device=args.device,
        threads=args.threads,
    )
    assessor = ForwardReactionAssessor(
        model,
        cache_path=cache,
        batch_size=args.batch_size,
        include_proposal_refs=args.proposals_output is not None,
    )
    annotated = assess_collection(read_json(args.input), assessor, silent=args.quiet)
    if args.proposals_output:
        assessor.write_proposals(args.proposals_output)
    write_json_atomic(args.output, annotated)


if __name__ == "__main__":
    main()
