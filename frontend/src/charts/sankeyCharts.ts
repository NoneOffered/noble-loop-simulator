/** Build Plotly Sankey traces from mass/energy balance API payloads. */

export interface SankeyNode {
  label: string;
  color?: string;
}

export interface SankeyLink {
  source: number;
  target: number;
  value: number;
  label?: string;
  color?: string;
}

export interface SankeyPayload {
  chart_id?: string;
  title?: string;
  unit?: string;
  unit_display?: string;
  scale?: number;
  nodes: SankeyNode[];
  links: SankeyLink[];
  notes?: Record<string, string>;
  totals?: Record<string, number | null | undefined>;
}

/** Convert backend Sankey JSON into a Plotly sankey trace (values in display units). */
export function sankeyTrace(payload: SankeyPayload) {
  const scale = payload.scale ?? 1;
  const nodes = payload.nodes ?? [];
  const links = (payload.links ?? []).filter((l) => Number(l.value) > 0);
  return {
    type: 'sankey' as const,
    orientation: 'h' as const,
    arrangement: 'snap' as const,
    node: {
      pad: 18,
      thickness: 16,
      line: { color: '#333333', width: 0.5 },
      label: nodes.map((n) => n.label),
      color: nodes.map((n) => n.color ?? '#85929e'),
      hovertemplate: '%{label}<extra></extra>',
    },
    link: {
      source: links.map((l) => l.source),
      target: links.map((l) => l.target),
      value: links.map((l) => Number(l.value) * scale),
      label: links.map((l) => l.label ?? ''),
      color: links.map((l) => l.color ?? 'rgba(100,100,100,0.35)'),
      hovertemplate:
        '%{source.label} → %{target.label}<br>%{value:.4g} ' +
        (payload.unit_display ?? payload.unit ?? '') +
        '<br>%{customdata}<extra></extra>',
      customdata: links.map((l) => l.label ?? ''),
    },
  };
}

export function formatMassKg(kg: number | null | undefined, digits = 4): string {
  if (kg == null || Number.isNaN(Number(kg))) return '—';
  const v = Number(kg);
  if (Math.abs(v) < 1e-6) return `${(v * 1e6).toFixed(2)} mg`;
  if (Math.abs(v) < 1e-3) return `${(v * 1e3).toFixed(digits)} g`;
  return `${v.toFixed(digits)} kg`;
}

export function formatEnergyJ(J: number | null | undefined, digits = 2): string {
  if (J == null || Number.isNaN(Number(J))) return '—';
  const v = Number(J);
  if (Math.abs(v) >= 1e3) return `${(v / 1e3).toFixed(digits)} kJ`;
  return `${v.toFixed(digits)} J`;
}
