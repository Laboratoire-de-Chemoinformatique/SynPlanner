"""Parse Chython reaction-rule SMARTS and preserve atom mapping."""

from itertools import chain, count

from chython import smarts as smarts_parser
from chython.containers import ReactionContainer
from chython.files.daylight.tokenize import smarts_tokenize

MAX_REGULAR_ATOM_NUMBER = 10**9


def split_rule_components(smarts_str):
    """Validate the reaction arrow and separate component-local SMARTS."""
    sides = smarts_str.split(">")
    if len(sides) != 3:
        raise ValueError("reaction SMARTS must contain exactly one reaction arrow")
    reactants_str, reagents_str, products_str = sides
    if reagents_str.strip():
        raise ValueError("reaction SMARTS with reagents are not supported")
    if not reactants_str.strip() or not products_str.strip():
        raise ValueError("empty patterns or products")

    return rule_components(reactants_str), rule_components(products_str)


def rule_components(side):
    """Split a side of the rule, retaining component-local CXSMARTS."""
    return tuple(filter(None, map(str.strip, side.split("."))))


def parse_global_rule(smarts_str, component_error):
    """Fallback to side-global CXSMARTS when component parsing fails."""
    reaction_rule = smarts_parser(smarts_str)
    if not isinstance(reaction_rule, ReactionContainer):
        raise ValueError(
            "SMARTS did not parse as ReactionContainer"
        ) from component_error
    if reaction_rule.reagents:
        raise ValueError(
            "reaction SMARTS with reagents are not supported"
        ) from component_error
    return reaction_rule


def parse_reaction_rule(smarts_str: str) -> ReactionContainer:
    """Parse a reaction SMARTS while preserving component-local CXSMARTS.

    Chython serializes reactor components independently, so CXSMARTS atom
    indices in rule files are normally local to the component carrying the
    extension. Prefer that interpretation. If it is invalid, fall back to
    whole-reaction parsing to retain compatibility with side-global CXSMARTS.
    """
    reactant_components, product_components = split_rule_components(smarts_str)

    try:
        reactants = tuple(map(smarts_parser, reactant_components))
        products = tuple(map(smarts_parser, product_components))
    except Exception as component_error:
        if "|" not in smarts_str:
            raise
        reaction_rule = parse_global_rule(smarts_str, component_error)
    else:
        if not reactants or not products:
            raise ValueError("empty patterns or products")
        reaction_rule = ReactionContainer(reactants, products)
    assign_unique_unmapped_atom_numbers(
        reaction_rule, reactant_components, product_components
    )
    return reaction_rule


def assign_unique_unmapped_atom_numbers(
    reaction_rule: ReactionContainer,
    reactant_components: tuple[str, ...],
    product_components: tuple[str, ...],
) -> None:
    """Give originally unmapped atoms unique reaction-wide numbers."""
    queries = (*reaction_rule.reactants, *reaction_rule.products)
    component_texts = (*reactant_components, *product_components)
    component_maps = tuple(component_atom_maps(text) for text in component_texts)
    explicit = filter(None, chain.from_iterable(component_maps))
    fresh = count(max(explicit, default=0) + 1)
    for query, atom_maps in zip(queries, component_maps, strict=True):
        remapping = {
            n: next(fresh)
            for n, explicit_number in zip(query.atoms_numbers, atom_maps, strict=True)
            if not explicit_number
        }
        if not remapping:
            continue
        if max(remapping.values()) > MAX_REGULAR_ATOM_NUMBER:
            raise ValueError("no regular atom numbers remain for unmapped atoms")
        query.remap(remapping)


def component_atom_maps(component: str) -> tuple[int | None, ...]:
    """Return explicit map numbers in component atom order."""
    component_smarts = component.split(maxsplit=1)[0]
    return tuple(
        payload.get("parsed_mapping")
        for token_type, payload in smarts_tokenize(component_smarts)
        if token_type in (0, 8) and isinstance(payload, dict)
    )
