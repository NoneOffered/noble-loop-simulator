/** Plotly map helpers for optimisation speed–load results. */

import type { Data, Layout } from 'plotly.js';
import { PUB_COLORS, styleContourTrace } from './publicationStyle';

export const OPT_MAP_QUANTITIES = [
  { key: 'spark_timing_deg_aTDC', label: 'Spark timing [deg aTDC]', from: 'decision' },
  { key: 'ivo_deg', label: 'IVO [degCA]', from: 'decision' },
  { key: 'ivc_deg', label: 'IVC [degCA]', from: 'decision' },
  { key: 'evo_deg', label: 'EVO [degCA]', from: 'decision' },
  { key: 'evc_deg', label: 'EVC [degCA]', from: 'decision' },
  { key: 'eta_brake_thermal', label: 'Brake efficiency', from: 'objectives', scale: 100 },
  { key: 'BSFC_g_per_kWh', label: 'BSFC [g/kWh]', from: 'objectives' },
  { key: 'brake_torque_Nm', label: 'Brake torque [N·m]', from: 'objectives' },
  { key: 'P_peak_bar', label: 'Peak pressure [bar]', from: 'objectives' },
  { key: 'dP_dtheta_max_bar_per_deg', label: 'max dP/dθ [bar/deg]', from: 'objectives' },
  { key: 'I_max', label: 'Livengood–Wu I_max', from: 'objectives' },
  { key: 'confirmation_error', label: 'Confirmation error', from: 'cell' },
  { key: 'surrogate_uncertainty', label: 'Surrogate uncertainty', from: 'cell' },
] as const;

export type MapQtyDef = {
  key: string;
  label: string;
  from: 'decision' | 'objectives' | 'cell';
  scale?: number;
};

const DECISION_MAP_LABELS: Record<string, string> = {
  spark_timing_deg_aTDC: 'Spark timing [deg aTDC]',
  ivo_deg: 'IVO [degCA]',
  ivc_deg: 'IVC [degCA]',
  evo_deg: 'EVO [degCA]',
  evc_deg: 'EVC [degCA]',
  system_pressure_bar: 'System pressure [bar]',
};

const OBJECTIVE_MAP_DEFAULTS: MapQtyDef[] = [
  { key: 'eta_brake_thermal', label: 'Brake efficiency [%]', from: 'objectives', scale: 100 },
  { key: 'BSFC_g_per_kWh', label: 'BSFC [g/kWh]', from: 'objectives' },
  { key: 'brake_torque_Nm', label: 'Brake torque [N·m]', from: 'objectives' },
  { key: 'P_peak_bar', label: 'Peak pressure [bar]', from: 'objectives' },
  { key: 'dP_dtheta_max_bar_per_deg', label: 'max dP/dθ [bar/deg]', from: 'objectives' },
  { key: 'I_max', label: 'Livengood–Wu I_max', from: 'objectives' },
];

/** Map-review colour axes: every enabled decision + objectives + cell metrics. */
export function buildOptimisedMapQuantities(
  variables: Record<string, unknown>[],
  objectives: Record<string, unknown>[] = [],
): MapQtyDef[] {
  const out: MapQtyDef[] = [];
  const seen = new Set<string>();
  for (const v of variables) {
    if (!v.enabled) continue;
    const key = String(v.key);
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({
      key,
      label: DECISION_MAP_LABELS[key] ?? String(v.label ?? key),
      from: 'decision',
    });
  }
  for (const o of objectives) {
    if (o.enabled === false) continue;
    const key = String(o.metric ?? o.key ?? '');
    if (!key || seen.has(key)) continue;
    seen.add(key);
    const def = OBJECTIVE_MAP_DEFAULTS.find((d) => d.key === key);
    out.push({
      key,
      label: def?.label ?? String(o.label ?? key),
      from: 'objectives',
      scale: def?.scale,
    });
  }
  for (const d of OBJECTIVE_MAP_DEFAULTS) {
    if (seen.has(d.key)) continue;
    seen.add(d.key);
    out.push(d);
  }
  for (const extra of [
    { key: 'confirmation_error', label: 'Confirmation error', from: 'cell' as const },
    { key: 'surrogate_uncertainty', label: 'Surrogate uncertainty', from: 'cell' as const },
  ]) {
    if (seen.has(extra.key)) continue;
    out.push(extra);
  }
  return out;
}

/** Sampling coverage colour axes: cell stats + enabled decisions + objectives. */
export function buildSamplingMapQuantities(
  variables: Record<string, unknown>[],
): MapQtyDef[] {
  const out: MapQtyDef[] = [
    { key: 'feasible_fraction', label: 'Feasible fraction at cell', from: 'cell' },
    { key: 'n_feasible', label: 'Feasible samples at cell', from: 'cell' },
    { key: 'n_samples', label: 'Total samples at cell', from: 'cell' },
  ];
  const seen = new Set(out.map((q) => q.key));
  for (const v of variables) {
    if (!v.enabled) continue;
    const key = String(v.key);
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({
      key,
      label: `${DECISION_MAP_LABELS[key] ?? String(v.label ?? key)} (best feasible)`,
      from: 'decision',
    });
  }
  for (const d of OBJECTIVE_MAP_DEFAULTS) {
    if (seen.has(d.key)) continue;
    seen.add(d.key);
    out.push({
      ...d,
      label: `${d.label} (best feasible)`,
    });
  }
  return out;
}

/** Quantities for the sampling-stage speed–load coverage map (static fallback). */
export const OPT_SAMPLE_MAP_QUANTITIES = [
  { key: 'feasible_fraction', label: 'Feasible fraction at cell', from: 'cell', scale: 1 },
  { key: 'n_feasible', label: 'Feasible samples at cell', from: 'cell', scale: 1 },
  { key: 'n_samples', label: 'Total samples at cell', from: 'cell', scale: 1 },
  { key: 'eta_brake_thermal', label: 'Best η_brake (feasible)', from: 'objectives', scale: 100 },
  { key: 'brake_torque_Nm', label: 'Best brake torque (feasible)', from: 'objectives', scale: 1 },
  { key: 'P_peak_bar', label: 'Best P_peak (feasible)', from: 'objectives', scale: 1 },
  { key: 'dP_dtheta_max_bar_per_deg', label: 'Best max dP/dθ (feasible)', from: 'objectives', scale: 1 },
  { key: 'I_max', label: 'Best I_max (feasible)', from: 'objectives', scale: 1 },
  { key: 'spark_timing_deg_aTDC', label: 'Spark of best feasible', from: 'decision', scale: 1 },
  { key: 'ivc_deg', label: 'IVC of best feasible', from: 'decision', scale: 1 },
  { key: 'evo_deg', label: 'EVO of best feasible', from: 'decision', scale: 1 },
] as const;

/**
 * Collapse case samples onto unique (N, load) cells for a coverage heatmap.
 * Cell is coloured feasible if any sample at that op is feasible; objectives /
 * decision come from the best feasible sample (primary η_brake when present).
 */
export function samplesAsMapCells(
  samples: Record<string, unknown>[],
): Record<string, unknown>[] {
  type Agg = {
    speed_rpm: number;
    load_value: number;
    all: Record<string, unknown>[];
    feasible: Record<string, unknown>[];
  };
  const byKey = new Map<string, Agg>();
  for (const s of samples) {
    const N = Number(s.speed_rpm);
    const L = Number(s.load_value);
    if (!Number.isFinite(N) || !Number.isFinite(L)) continue;
    const key = `${N}|${L}`;
    let g = byKey.get(key);
    if (!g) {
      g = { speed_rpm: N, load_value: L, all: [], feasible: [] };
      byKey.set(key, g);
    }
    g.all.push(s);
    if (String(s.status) === 'feasible') g.feasible.push(s);
  }

  const out: Record<string, unknown>[] = [];
  for (const g of byKey.values()) {
    const nFeas = g.feasible.length;
    const nAll = g.all.length;
    let best: Record<string, unknown> | undefined;
    if (nFeas > 0) {
      best = g.feasible.reduce((a, b) => {
        const ao = (a.outputs as Record<string, number> | undefined) ?? {};
        const bo = (b.outputs as Record<string, number> | undefined) ?? {};
        const ae = Number(ao.eta_brake_thermal);
        const be = Number(bo.eta_brake_thermal);
        if (Number.isFinite(be) && (!Number.isFinite(ae) || be > ae)) return b;
        return a;
      });
    } else {
      best = g.all.find((s) => String(s.status) !== 'pending') ?? g.all[0];
    }
    const outs = (best?.outputs as Record<string, number> | undefined) ?? {};
    const lim =
      nFeas > 0
        ? null
        : (best?.limiting_constraint ??
          g.all.map((s) => s.limiting_constraint).find((x) => x != null) ??
          null);
    out.push({
      speed_rpm: g.speed_rpm,
      load_value: g.load_value,
      status: nFeas > 0 ? 'feasible' : String(best?.status ?? 'incomplete_result'),
      confirmed: false,
      decision_raw: (best?.decision as Record<string, number> | undefined) ?? {},
      decision_smoothed: {},
      decision_confirmed: {},
      objectives: outs,
      limiting_constraint: lim,
      n_samples: nAll,
      n_feasible: nFeas,
      feasible_fraction: nAll > 0 ? nFeas / nAll : 0,
    });
  }
  return out;
}

const GREY = '#bdbdbd';

function cellValue(
  cell: Record<string, unknown>,
  key: string,
  from: string,
  decisionField: 'decision_raw' | 'decision_smoothed' | 'decision_confirmed' = 'decision_raw',
): number | null {
  if (from === 'decision') {
    const d = (cell[decisionField] ?? cell.decision_raw ?? {}) as Record<string, number>;
    const v = d[key];
    return v != null && Number.isFinite(Number(v)) ? Number(v) : null;
  }
  if (from === 'objectives') {
    const o = (cell.objectives ?? {}) as Record<string, number>;
    const v = o[key];
    return v != null && Number.isFinite(Number(v)) ? Number(v) : null;
  }
  const v = cell[key];
  return v != null && Number.isFinite(Number(v)) ? Number(v) : null;
}

/** Cells that should keep the colour scale vs be drawn grey. */
export function mapCellDisplayState(
  cell: Record<string, unknown> | undefined,
  decisionField: 'decision_raw' | 'decision_smoothed' | 'decision_confirmed',
): { coloured: boolean; label: string } {
  if (!cell) return { coloured: false, label: 'missing' };
  const status = String(cell.status ?? '');
  if (status === 'feasible') {
    if (decisionField === 'decision_confirmed' && !cell.confirmed) {
      return { coloured: false, label: 'unconfirmed' };
    }
    return { coloured: true, label: 'feasible' };
  }
  if (status.includes('constraint')) return { coloured: false, label: 'constraint violation' };
  if (status.includes('non_convergence') || status.includes('non-convergence')) {
    return { coloured: false, label: 'non-convergence' };
  }
  if (status.includes('invalid')) return { coloured: false, label: 'invalid' };
  if (status.includes('failure') || status.includes('hpc')) {
    return { coloured: false, label: 'failure' };
  }
  if (status === 'incomplete_result' || status.includes('incomplete')) {
    return { coloured: false, label: 'incomplete' };
  }
  if (status === 'pending') return { coloured: false, label: 'pending' };
  return { coloured: false, label: status || 'infeasible' };
}

/**
 * Full speed–load heatmap: feasible cells on the colour scale; infeasible /
 * failed / unconfirmed / missing cells drawn grey (still on the grid).
 */
export function optimisationHeatmap(
  cells: Record<string, unknown>[],
  quantity: string,
  from: string,
  opts?: {
    scale?: number;
    decisionField?: 'decision_raw' | 'decision_smoothed' | 'decision_confirmed';
    title?: string;
  },
): { data: Data[]; layout: Partial<Layout> } {
  const scale = opts?.scale ?? 1;
  const field = opts?.decisionField ?? 'decision_raw';
  const speeds = [...new Set(cells.map((c) => Number(c.speed_rpm)))]
    .filter(Number.isFinite)
    .sort((a, b) => a - b);
  const loads = [...new Set(cells.map((c) => Number(c.load_value)))]
    .filter(Number.isFinite)
    .sort((a, b) => a - b);

  const greyZ: (number | null)[][] = [];
  const valueZ: (number | null)[][] = [];
  const greyHover: string[][] = [];
  const valueHover: string[][] = [];

  for (const L of loads) {
    const gRow: (number | null)[] = [];
    const vRow: (number | null)[] = [];
    const ghRow: string[] = [];
    const vhRow: string[] = [];
    for (const N of speeds) {
      const cell = cells.find(
        (c) => Number(c.speed_rpm) === N && Number(c.load_value) === L,
      );
      const state = mapCellDisplayState(cell, field);
      const v = cell ? cellValue(cell, quantity, from, field) : null;
      const lim = cell?.limiting_constraint != null ? String(cell.limiting_constraint) : '';
      if (state.coloured && v != null) {
        gRow.push(null);
        vRow.push(v * scale);
        ghRow.push('');
        vhRow.push(
          `N=${N.toFixed(0)} rpm<br>Load=${L.toFixed(2)}<br>${opts?.title ?? quantity}=${(v * scale).toPrecision(4)}<br>${state.label}`,
        );
      } else {
        gRow.push(1);
        vRow.push(null);
        const why = lim ? `${state.label} · limit=${lim}` : state.label;
        ghRow.push(`N=${N.toFixed(0)} rpm<br>Load=${L.toFixed(2)}<br>Grey: ${why}`);
        vhRow.push('');
      }
    }
    greyZ.push(gRow);
    valueZ.push(vRow);
    greyHover.push(ghRow);
    valueHover.push(vhRow);
  }

  const greyTrace: Data = {
    x: speeds,
    y: loads,
    z: greyZ,
    type: 'heatmap',
    colorscale: [
      [0, GREY],
      [1, GREY],
    ],
    showscale: false,
    hoverinfo: 'text',
    text: greyHover,
    hovertemplate: '%{text}<extra></extra>',
    name: 'Infeasible / unavailable',
  };

  const valueTrace = styleContourTrace(
    {
      x: speeds,
      y: loads,
      z: valueZ,
      type: 'heatmap',
      colorscale: 'Viridis',
      colorbar: { title: { text: opts?.title ?? quantity } },
      hoverinfo: 'text',
      text: valueHover,
      hovertemplate: '%{text}<extra></extra>',
      name: 'Feasible',
    } as Data,
    opts?.title ?? quantity,
  );

  return {
    data: [greyTrace, valueTrace],
    layout: {
      title: {
        text: `${opts?.title ?? quantity} (grey = infeasible / unavailable)`,
        font: { size: 13 },
      },
      xaxis: { title: { text: 'Engine speed [rpm]' } },
      yaxis: { title: { text: 'Load [O₂ g/s]' } },
      margin: { t: 44, r: 80, b: 48, l: 56 },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: PUB_COLORS.plotBg ?? '#fff',
      legend: { orientation: 'h', y: -0.18 },
      annotations: [
        {
          text: 'Grey cells: constraint violation, non-convergence, failure, pending, or unconfirmed',
          xref: 'paper',
          yref: 'paper',
          x: 0,
          y: 1.08,
          showarrow: false,
          font: { size: 10, color: '#6f6f6f' },
          xanchor: 'left',
        },
      ],
    },
  };
}

/** Categorical map for limiting constraint (missing cells stay grey). */
export function limitingConstraintMap(
  cells: Record<string, unknown>[],
): { data: Data[]; layout: Partial<Layout>; categories: string[] } {
  const cats = [
    ...new Set(
      cells.map((c) => {
        const status = String(c.status ?? '');
        if (status !== 'feasible') {
          return status || 'infeasible';
        }
        return String(c.limiting_constraint || (c.confirmed ? 'none' : 'unconfirmed'));
      }),
    ),
  ].sort();
  const catIndex = Object.fromEntries(cats.map((c, i) => [c, i]));
  const speeds = [...new Set(cells.map((c) => Number(c.speed_rpm)))]
    .filter(Number.isFinite)
    .sort((a, b) => a - b);
  const loads = [...new Set(cells.map((c) => Number(c.load_value)))]
    .filter(Number.isFinite)
    .sort((a, b) => a - b);

  const greyZ: (number | null)[][] = [];
  const catZ: (number | null)[][] = [];
  for (const L of loads) {
    const gRow: (number | null)[] = [];
    const cRow: (number | null)[] = [];
    for (const N of speeds) {
      const cell = cells.find(
        (c) => Number(c.speed_rpm) === N && Number(c.load_value) === L,
      );
      if (!cell) {
        gRow.push(1);
        cRow.push(null);
        continue;
      }
      const status = String(cell.status ?? '');
      const lab =
        status !== 'feasible'
          ? status || 'infeasible'
          : String(cell.limiting_constraint || (cell.confirmed ? 'none' : 'unconfirmed'));
      if (status !== 'feasible') {
        gRow.push(1);
        cRow.push(null);
      } else {
        gRow.push(null);
        cRow.push(catIndex[lab]);
      }
    }
    greyZ.push(gRow);
    catZ.push(cRow);
  }

  const greyTrace: Data = {
    x: speeds,
    y: loads,
    z: greyZ,
    type: 'heatmap',
    colorscale: [
      [0, GREY],
      [1, GREY],
    ],
    showscale: false,
    hovertemplate: 'N=%{x:.0f}<br>Load=%{y:.2f}<br>Grey: infeasible<extra></extra>',
  };
  const catTrace: Data = {
    x: speeds,
    y: loads,
    z: catZ,
    type: 'heatmap',
    colorscale: 'Portland',
    colorbar: {
      title: { text: 'Limiting constraint' },
      tickmode: 'array',
      tickvals: cats.map((_, i) => i),
      ticktext: cats,
    },
    hovertemplate: 'N=%{x:.0f}<br>Load=%{y:.2f}<br>cat=%{z}<extra></extra>',
  };
  return {
    data: [greyTrace, catTrace],
    categories: cats,
    layout: {
      title: {
        text: 'Limiting constraint (grey = infeasible)',
        font: { size: 13 },
      },
      xaxis: { title: { text: 'Engine speed [rpm]' } },
      yaxis: { title: { text: 'Load [O₂ g/s]' } },
      margin: { t: 40, r: 120, b: 48, l: 56 },
    },
  };
}
