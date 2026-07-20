"""SVG line-and-icon engine schematic (clickable via query params / session)."""

from __future__ import annotations


def _node(x: float, y: float, cid: str, label: str, kind: str, selected: str) -> str:
    fill = {
        "manifold": "#3d6b8c",
        "runner": "#6a8f71",
        "cylinder": "#4a4a4a",
        "valve": "#8b6b4a",
        "combustion": "#8b4513",
        "crank": "#5a5a6e",
        "numerics": "#666666",
        "thermo": "#5b4b8a",
        "boundary": "#5b7c99",
    }.get(kind, "#555")
    stroke = "#111" if cid == selected else "#d1d5db"
    sw = "2.5" if cid == selected else "1.2"
    return f"""
    <a href="?component={cid}" style="cursor:pointer">
      <circle cx="{x}" cy="{y}" r="16" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>
      <text x="{x}" y="{y + 28}" text-anchor="middle" font-size="10"
            fill="#374151" font-family="Segoe UI, Helvetica, Arial, sans-serif">{label}</text>
    </a>
    """


def render_schematic_svg(selected: str) -> str:
    """Full engine schematic with closed-loop recycle."""
    im = (120, 70)
    cond = (750, 70)
    em = (620, 70)
    cyls = [(200, 250), (340, 250), (480, 250), (620, 250)]
    run_i, run_e = (340, 150), (480, 150)
    iv, ev = (120, 340), (280, 340)
    comb, crank, num, thermo = (440, 340), (560, 340), (680, 340), (800, 340)

    lines = f"""
    <!-- IM down to runners / cylinders -->
    <line x1="{im[0]}" y1="{im[1]+12}" x2="{im[0]}" y2="150" stroke="#3b82f6" stroke-width="1.6"/>
    <line x1="{im[0]}" y1="150" x2="{cyls[3][0]}" y2="150" stroke="#3b82f6" stroke-width="1.6"/>
    """
    for cx, cy in cyls:
        lines += f'<line x1="{cx}" y1="150" x2="{cx}" y2="{cy-16}" stroke="#3b82f6" stroke-width="1.5"/>'
        lines += f'<line x1="{cx}" y1="{cy+16}" x2="{cx}" y2="210" stroke="#ef4444" stroke-width="1.5"/>'

    lines += f"""
    <line x1="{cyls[0][0]}" y1="210" x2="{em[0]}" y2="210" stroke="#ef4444" stroke-width="1.6"/>
    <line x1="{em[0]}" y1="210" x2="{em[0]}" y2="{em[1]+12}" stroke="#ef4444" stroke-width="1.6"/>
    <line x1="{em[0]+22}" y1="{em[1]}" x2="{cond[0]-14}" y2="{cond[1]}"
          stroke="#ef4444" stroke-width="2"/>
    <!-- recycle condenser → intake -->
    <path d="M {cond[0]} {cond[1]-16} C {cond[0]} 20, {im[0]} 20, {im[0]} {im[1]-16}"
          fill="none" stroke="#0ea5e9" stroke-width="2" stroke-dasharray="6 3"/>
    <text x="435" y="18" text-anchor="middle" font-size="10" fill="#0284c7"
          font-family="Segoe UI, Helvetica, Arial, sans-serif">recycle (dry gas)</text>
    """

    nodes = []
    nodes.append(_node(*im, "intake_manifold", "Intake manifold", "manifold", selected))
    nodes.append(_node(*em, "exhaust_manifold", "Exhaust manifold", "manifold", selected))
    nodes.append(_node(*cond, "condenser", "Condenser", "manifold", selected))
    nodes.append(_node(*run_i, "intake_runners", "Int. runners", "runner", selected))
    nodes.append(_node(*run_e, "exhaust_runners", "Exh. runners", "runner", selected))
    for i, (cx, cy) in enumerate(cyls, start=1):
        nodes.append(_node(cx, cy, f"cylinder_{i}", f"Cyl {i}", "cylinder", selected))
    nodes.append(_node(*iv, "intake_valve", "Intake valves", "valve", selected))
    nodes.append(_node(*ev, "exhaust_valve", "Exhaust valves", "valve", selected))
    nodes.append(_node(*comb, "combustion", "Wiebe / H2 duration", "combustion", selected))
    nodes.append(_node(*crank, "crankshaft", "Crank / phasing", "crank", selected))
    nodes.append(_node(*num, "numerics", "Numerics", "numerics", selected))
    nodes.append(_node(*thermo, "thermo", "Thermo / inject", "thermo", selected))

    return f"""
    <div style="width:100%;overflow-x:auto;background:#fafafa;border:1px solid #e5e7eb;border-radius:4px;">
      <svg viewBox="0 0 920 390" width="100%" height="360"
           xmlns="http://www.w3.org/2000/svg" role="img"
           aria-label="Engine schematic">
        <text x="12" y="36" font-size="12" fill="#6b7280"
              font-family="Segoe UI, Helvetica, Arial, sans-serif">
          Closed argon loop — blue = intake, red = exhaust, cyan dash = condenser recycle
        </text>
        {lines}
        {''.join(nodes)}
      </svg>
    </div>
    """
