"""Rule parsing preserves explicit atom IDs and allocates disjoint new IDs."""

import pytest

from synplan.chem.reaction.rules.io import parse_reaction_rule


def test_component_local_mapping():
    reaction = parse_reaction_rule("[C:1][O]>>[C:1].[N]")
    numbers = [
        set(molecule.atoms_numbers)
        for molecule in (*reaction.reactants, *reaction.products)
    ]
    assert numbers[0] & numbers[1] == {1}
    assert numbers[0].isdisjoint(numbers[2])
    assert numbers[1].isdisjoint(numbers[2])


def test_parser_still_rejects_reagents():
    with pytest.raises(ValueError, match="reagents are not supported"):
        parse_reaction_rule("[C:1]>[O]>[C:1]")
