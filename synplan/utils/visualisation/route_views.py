"""Offline layout controls shared by route and clustering reports."""

from synplan.utils.routedraw import RouteLayout
from synplan.utils.svgslim import Doc

LAYOUT_CONTROLS = """
<div class="sp-route-controls" role="group" aria-label="Route drawing settings">
  <label>Route layout <select id="sp-route-layout">
    <option value="tree" selected>Tree</option><option value="snake">Snake</option>
  </select></label>
  <label><input id="sp-route-compact" type="checkbox" checked> Compact spacing</label>
  <label class="sp-collapse-control"><input id="sp-route-collapse" type="checkbox"> Collapse identical branches</label>
</div>
"""

# Keep the initial compact tree visible in browsers without :has(). In current
# browsers the native controls work with JavaScript disabled, including file://.
LAYOUT_CSS = """
.sp-route-controls{display:none;align-items:center;gap:1.5rem;flex-wrap:wrap;margin:1rem 0;
font:inherit;color:inherit}
.sp-route-controls label{display:inline-flex;align-items:center;gap:.45rem;margin:0}
.sp-route-controls select{font:inherit;padding:.25rem .4rem;color:inherit;background:white;
border:1px solid #aeb8c2;border-radius:3px}
.sp-route-controls input{margin:0}
.sp-route-views{max-width:100%;min-width:0}
.sp-route-views > [data-layout=snake],.sp-route-views [data-spacing=normal],
.sp-route-views [data-branches=collapsed],.sp-route-controls .sp-collapse-control{display:none}
.sp-route-views [data-spacing] > svg{display:block;max-width:100%;height:auto;margin:auto}
@supports selector(body:has(option:checked)){
.sp-route-controls{display:flex}
body:has(.sp-route-views [data-branches=collapsed]) .sp-collapse-control{display:inline-flex}
body:has(#sp-route-collapse:checked) .sp-route-views [data-branches=expanded]{display:none}
body:has(#sp-route-collapse:checked) .sp-route-views [data-branches=collapsed]{display:block}
body:has(#sp-route-layout option[value=snake]:checked) .sp-route-views > [data-layout=tree],
body:has(#sp-route-compact:not(:checked)) .sp-route-views [data-spacing=compact]{display:none}
body:has(#sp-route-layout option[value=snake]:checked) .sp-route-views > [data-layout=snake],
body:has(#sp-route-compact:not(:checked)) .sp-route-views [data-spacing=normal]{display:block}
}
"""


def route_views(
    variants: dict[tuple[RouteLayout, bool], str],
    doc: Doc,
    collapsed: dict[tuple[RouteLayout, bool], str] | None = None,
) -> str:
    """Place the available route drawings on the page using its shared molecule pool."""

    def spacing_views(views, layout):
        return (
            f'<div data-spacing="compact">{doc.route(views[layout, True])}</div>'
            f'<div data-spacing="normal">{doc.route(views[layout, False])}</div>'
        )

    groups = []
    for layout in ("tree", "snake"):
        content = spacing_views(variants, layout)
        if collapsed is not None:
            content = (
                f'<div data-branches="expanded">{content}</div>'
                f'<div data-branches="collapsed">{spacing_views(collapsed, layout)}</div>'
            )
        groups.append(f'<div data-layout="{layout}">{content}</div>')
    return '<div class="sp-route-views">' + "".join(groups) + "</div>"
