"""RouteCGR container class and conversion helpers."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy

from chython.containers import CGRContainer

from synplan.chem.reaction.site_history import remap_rma


class RouteCGRContainer(CGRContainer):
    """CGRContainer subclass used for composed synthetic route CGRs.

    RouteCGRs may contain the route-only transient bond marker
    ``DynamicBond(None, None)``. Chython's default CGR formatter does not know
    how to serialize that state, so this subclass provides a stable textual
    representation (`[.>.]`). SVG renderer wiring is delegated lazily to
    ``route_cgr_depiction.py`` when ``depict()`` is called.
    """

    __slots__ = ()

    def flush_cache(self):
        stereo = self.__dict__.get("route_stereo_steps")
        histories = self.__dict__.get("route_rma_steps")
        super().flush_cache()
        if histories is not None:
            self.route_rma_steps = histories
        if stereo is not None:
            self.route_stereo_steps = stereo

    def _copy_step_data(self, result):
        for name in ("route_stereo_steps", "route_rma_steps"):
            if hasattr(self, name):
                setattr(result, name, deepcopy(getattr(self, name)))
        return result

    def copy(self, **kwargs):
        return self._copy_step_data(super().copy(**kwargs))

    def substructure(self, atoms, **kwargs):
        return self._copy_step_data(super().substructure(atoms, **kwargs))

    def remap(self, mapping, *, copy=False):
        snapshots = None
        if hasattr(self, "route_stereo_steps"):
            from .deconvolution import _source_reactions
            from .stereo import snapshot

            snapshots = {}
            for step, reaction in _source_reactions(self).items():
                for molecule in reaction.molecules():
                    molecule.remap(
                        {n: m for n, m in mapping.items() if molecule.has_atom(n)}
                    )
                reaction.flush_cache()
                snapshots[str(step + 1)] = snapshot(reaction, reaction.compose())
        histories = getattr(self, "route_rma_steps", None)
        result = super().remap(mapping, copy=copy)
        target = result if copy else self
        if snapshots is not None:
            target.route_stereo_steps = snapshots
        if histories is not None:
            target.route_rma_steps = {
                step: remap_rma(history, mapping) for step, history in histories.items()
            }
        return result

    def depict(self, *args, **kwargs):
        from synplan.chem.reaction.routes.representation.depiction import (
            depict_route_cgr,
        )

        return depict_route_cgr(self, *args, **kwargs)

    def _format_bond(self, n, m, adjacency, **kwargs):
        bond = self.bond(n, m)
        if bond.order is None and bond.p_order is None:
            return "[.>.]"
        return super()._format_bond(n, m, adjacency, **kwargs)

    def __getstate__(self):
        return {
            slot: getattr(self, slot)
            for slot in CGRContainer.__slots__
            if hasattr(self, slot)
        }


def enable_route_cgr_container(cgr: CGRContainer) -> RouteCGRContainer:
    """Convert a CGRContainer instance in-place to RouteCGRContainer."""

    cgr.__class__ = RouteCGRContainer
    return cgr


def unwrap_cgr(value):
    """The CGR inside a composition result, or ``value`` if it is one already."""

    if isinstance(value, Mapping) and "cgr" in value:
        return value["cgr"]
    cgr = getattr(value, "cgr", _MISSING)
    return value if cgr is _MISSING else cgr


_MISSING = object()
