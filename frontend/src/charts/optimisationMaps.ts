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

/** Study grid load axis (map_axes.load_metric) + display remaps for map Y. */
export const LOAD_METRIC_DEFS = [
  {
    id: 'm_o2_g_cycle',
    label: 'O₂ dose [g/cycle]',
    short: 'O₂ load',
    axisTitle: 'Load [O₂ g/cycle]',
    defaultMin: 0.39,
    defaultMax: 0.78,
  },
  {
    id: 'mdot_o2_g_s',
    label: 'O₂ mass flow [g/s] (legacy)',
    short: 'O₂ g/s',
    axisTitle: 'Load [O₂ g/s]',
    defaultMin: 2,
    defaultMax: 13,
  },
  {
    id: 'brake_torque_Nm',
    label: 'Brake torque [N·m]',
    short: 'Brake torque',
    axisTitle: 'Brake torque [N·m]',
    defaultMin: 20,
    defaultMax: 200,
  },
  {
    id: 'BMEP_bar_mean',
    label: 'BMEP [bar]',
    short: 'BMEP',
    axisTitle: 'BMEP [bar]',
    defaultMin: 2,
    defaultMax: 15,
  },
  {
    id: 'IMEP_bar_mean',
    label: 'IMEP [bar]',
    short: 'IMEP',
    axisTitle: 'IMEP [bar]',
    defaultMin: 2,
    defaultMax: 15,
  },
  {
    id: 'brake_power_est_kW',
    label: 'Brake power [kW]',
    short: 'Brake power',
    axisTitle: 'Brake power [kW]',
    defaultMin: 5,
    defaultMax: 80,
  },
] as const;

export type LoadMetricId = (typeof LOAD_METRIC_DEFS)[number]['id'];

/** Map plot Y-axis: study grid load, or remap to a KPI from cell objectives. */
export const MAP_Y_AXIS_OPTIONS = [
  { id: 'load_value', label: 'Study load axis (grid)' },
  { id: 'brake_torque_Nm', label: 'Brake torque [N·m]' },
  { id: 'BMEP_bar_mean', label: 'BMEP [bar]' },
] as const;

export type MapYAxisId = (typeof MAP_Y_AXIS_OPTIONS)[number]['id'];

export function loadMetricDef(metric: string | undefined | null) {
  const id = String(metric || 'm_o2_g_cycle');
  return LOAD_METRIC_DEFS.find((d) => d.id === id) ?? LOAD_METRIC_DEFS[0];
}

export function mapYAxisTitle(yAxis: MapYAxisId, studyLoadMetric?: string | null): string {
  if (yAxis === 'load_value') return loadMetricDef(studyLoadMetric).axisTitle;
  const def = LOAD_METRIC_DEFS.find((d) => d.id === yAxis);
  return def?.axisTitle ?? yAxis;
}

function roundY(v: number): number {
  return Math.round(v * 1e6) / 1e6;
}

/** Y coordinate for a map cell: study load_value, or an objective KPI. */
export function cellMapY(
  cell: Record<string, unknown>,
  yAxis: MapYAxisId = 'load_value',
): number {
  if (yAxis === 'load_value') {
    const L = Number(cell.load_value);
    return Number.isFinite(L) ? roundY(L) : NaN;
  }
  const objs = (cell.objectives as Record<string, unknown> | undefined) ?? {};
  const v = Number(objs[yAxis]);
  if (Number.isFinite(v)) return roundY(v);
  const L = Number(cell.load_value);
  return Number.isFinite(L) ? roundY(L) : NaN;
}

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
  { key: 'P_peak_bar', label: 'Max P_peak at cell', from: 'objectives', scale: 1 },
  { key: 'dP_dtheta_max_bar_per_deg', label: 'Max dP/dθ at cell', from: 'objectives', scale: 1 },
  { key: 'I_max', label: 'Max I_max at cell', from: 'objectives', scale: 1 },
  { key: 'spark_timing_deg_aTDC', label: 'Spark of best feasible', from: 'decision', scale: 1 },
  { key: 'ivc_deg', label: 'IVC of best feasible', from: 'decision', scale: 1 },
  { key: 'evo_deg', label: 'EVO of best feasible', from: 'decision', scale: 1 },
] as const;

/** Metrics where greying constraint violations hides severity (e.g. I_max > 1). */
const COLOUR_DESPITE_CONSTRAINT = new Set([
  'I_max',
  'P_peak_bar',
  'dP_dtheta_max_bar_per_deg',
]);

export function colourMetricDespiteConstraint(quantity: string): boolean {
  return COLOUR_DESPITE_CONSTRAINT.has(quantity);
}

/**
 * Collapse case samples onto unique (N, load) cells for a coverage heatmap.
 * Cell is coloured feasible if any sample at that op is feasible; objectives /
 * decision come from the best feasible sample (primary η_brake when present).
 * Severity metrics (I_max, P_peak, dP/dθ) use the worst value across all samples.
 */
export function samplesAsMapCells(
  samples: Record<string, unknown>[],
  opts: { includeNonconverged?: boolean } = {},
): Record<string, unknown>[] {
  type Agg = {
    speed_rpm: number;
    load_value: number;
    all: Record<string, unknown>[];
    feasible: Record<string, unknown>[];
  };
  const includeNc = Boolean(opts.includeNonconverged);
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
    const st = String(s.status);
    if (st === 'feasible' || (includeNc && st === 'numerical_non_convergence')) {
      g.feasible.push(s);
    }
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
    const outs = { ...((best?.outputs as Record<string, number> | undefined) ?? {}) };
    // Severity metrics: show the worst value across all samples at the cell so
    // I_max > 1 (and similar) remain visible even when a feasible neighbour exists.
    for (const key of COLOUR_DESPITE_CONSTRAINT) {
      let worst: number | null = null;
      for (const s of g.all) {
        const st = String(s.status ?? '');
        if (st === 'pending' || st.includes('incomplete')) continue;
        const o = (s.outputs as Record<string, number> | undefined) ?? {};
        const v = Number(o[key]);
        if (!Number.isFinite(v)) continue;
        if (worst == null || v > worst) worst = v;
      }
      if (worst != null) outs[key] = worst;
    }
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
  opts?: { quantity?: string },
): { coloured: boolean; label: string } {
  if (!cell) return { coloured: false, label: 'missing' };
  const status = String(cell.status ?? '');
  const qty = opts?.quantity ?? '';
  if (status === 'feasible') {
    if (decisionField === 'decision_confirmed' && !cell.confirmed) {
      return { coloured: false, label: 'unconfirmed' };
    }
    return { coloured: true, label: 'feasible' };
  }
  if (status.includes('constraint')) {
    // Keep I_max / peak-P / dP/dθ on the colour scale so values > limit remain visible.
    if (colourMetricDespiteConstraint(qty)) {
      return { coloured: true, label: 'constraint violation' };
    }
    return { coloured: false, label: 'constraint violation' };
  }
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

type ScatterMapPoint = {
  x: number;
  y: number;
  z: number;
  coloured: boolean;
  hover: string;
};

function linspace(a: number, b: number, n: number): number[] {
  if (n <= 1) return [a];
  const out = new Array<number>(n);
  const step = (b - a) / (n - 1);
  for (let i = 0; i < n; i++) out[i] = a + i * step;
  return out;
}

type NormPt = { x: number; y: number; z: number };

/** Monotone-chain convex hull in normalised coordinates (CCW, closed). */
function convexHull(pts: NormPt[]): NormPt[] {
  if (pts.length <= 2) return pts.slice();
  const sorted = [...pts].sort((a, b) => (a.x === b.x ? a.y - b.y : a.x - b.x));
  const cross = (o: NormPt, a: NormPt, b: NormPt) =>
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower: NormPt[] = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2]!, lower[lower.length - 1]!, p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper: NormPt[] = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i]!;
    while (upper.length >= 2 && cross(upper[upper.length - 2]!, upper[upper.length - 1]!, p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

function pointInConvexHull(x: number, y: number, hull: NormPt[]): boolean {
  if (hull.length === 0) return false;
  if (hull.length === 1) return Math.hypot(x - hull[0]!.x, y - hull[0]!.y) < 1e-12;
  if (hull.length === 2) {
    const [a, b] = hull;
    const abx = b!.x - a!.x;
    const aby = b!.y - a!.y;
    const apx = x - a!.x;
    const apy = y - a!.y;
    const cross = abx * apy - aby * apx;
    if (Math.abs(cross) > 1e-9) return false;
    const dot = apx * abx + apy * aby;
    return dot >= -1e-12 && dot <= abx * abx + aby * aby + 1e-12;
  }
  // Hull is CCW; point is inside iff left of every edge (with small tolerance).
  const n = hull.length;
  for (let i = 0; i < n; i++) {
    const a = hull[i]!;
    const b = hull[(i + 1) % n]!;
    const cross = (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
    if (cross < -1e-9) return false;
  }
  return true;
}

type Tri = [number, number, number];

function circumcircle(
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number,
): { x: number; y: number; r2: number } | null {
  const d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
  if (Math.abs(d) < 1e-14) return null;
  const ax2 = ax * ax + ay * ay;
  const bx2 = bx * bx + by * by;
  const cx2 = cx * cx + cy * cy;
  const ux = (ax2 * (by - cy) + bx2 * (cy - ay) + cx2 * (ay - by)) / d;
  const uy = (ax2 * (cx - bx) + bx2 * (ax - cx) + cx2 * (bx - ax)) / d;
  const r2 = (ux - ax) ** 2 + (uy - ay) ** 2;
  return { x: ux, y: uy, r2 };
}

/** Bowyer–Watson Delaunay in normalised coordinates. */
function delaunayTris(pts: NormPt[]): Tri[] {
  if (pts.length < 3) return [];
  const minX = Math.min(...pts.map((p) => p.x));
  const minY = Math.min(...pts.map((p) => p.y));
  const maxX = Math.max(...pts.map((p) => p.x));
  const maxY = Math.max(...pts.map((p) => p.y));
  const dx = maxX - minX || 1;
  const dy = maxY - minY || 1;
  const dmax = Math.max(dx, dy);
  const midX = 0.5 * (minX + maxX);
  const midY = 0.5 * (minY + maxY);
  // Super-triangle well outside the point set.
  const st: NormPt[] = [
    { x: midX - 20 * dmax, y: midY - dmax, z: 0 },
    { x: midX, y: midY + 20 * dmax, z: 0 },
    { x: midX + 20 * dmax, y: midY - dmax, z: 0 },
  ];
  const all = pts.concat(st);
  const n0 = pts.length;
  let tris: Tri[] = [[n0, n0 + 1, n0 + 2]];

  for (let pi = 0; pi < n0; pi++) {
    const p = all[pi]!;
    const bad: Tri[] = [];
    for (const t of tris) {
      const a = all[t[0]]!;
      const b = all[t[1]]!;
      const c = all[t[2]]!;
      const cc = circumcircle(a.x, a.y, b.x, b.y, c.x, c.y);
      if (!cc) continue;
      if ((p.x - cc.x) ** 2 + (p.y - cc.y) ** 2 <= cc.r2 + 1e-14) bad.push(t);
    }
    const edgeCount = new Map<string, number>();
    const edgeKey = (i: number, j: number) => (i < j ? `${i}|${j}` : `${j}|${i}`);
    for (const t of bad) {
      const edges: [number, number][] = [
        [t[0], t[1]],
        [t[1], t[2]],
        [t[2], t[0]],
      ];
      for (const [i, j] of edges) {
        const k = edgeKey(i, j);
        edgeCount.set(k, (edgeCount.get(k) ?? 0) + 1);
      }
    }
    const polygon: [number, number][] = [];
    for (const t of bad) {
      const edges: [number, number][] = [
        [t[0], t[1]],
        [t[1], t[2]],
        [t[2], t[0]],
      ];
      for (const [i, j] of edges) {
        if ((edgeCount.get(edgeKey(i, j)) ?? 0) === 1) polygon.push([i, j]);
      }
    }
    const badSet = new Set(bad);
    tris = tris.filter((t) => !badSet.has(t));
    for (const [i, j] of polygon) tris.push([i, j, pi]);
  }

  return tris.filter((t) => t[0] < n0 && t[1] < n0 && t[2] < n0);
}

function barycentricZ(
  x: number,
  y: number,
  a: NormPt,
  b: NormPt,
  c: NormPt,
): number | null {
  const denom = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y);
  if (Math.abs(denom) < 1e-14) return null;
  const w0 = ((b.y - c.y) * (x - c.x) + (c.x - b.x) * (y - c.y)) / denom;
  const w1 = ((c.y - a.y) * (x - c.x) + (a.x - c.x) * (y - c.y)) / denom;
  const w2 = 1 - w0 - w1;
  // Strict interior / edge of a data triangle only — no exterior fill.
  const eps = -1e-9;
  if (w0 < eps || w1 < eps || w2 < eps) return null;
  return w0 * a.z + w1 * b.z + w2 * c.z;
}

/**
 * True when Y values do not form a shared rectangular load grid (e.g. BMEP /
 * torque remap from an O₂ study grid). Pivot contours are then nearly empty.
 */
export function mapYNeedsResample(
  cells: Record<string, unknown>[],
  yAxis: MapYAxisId,
): boolean {
  if (yAxis !== 'load_value') return true;
  const speeds = [...new Set(cells.map((c) => Number(c.speed_rpm)))].filter(Number.isFinite);
  const loads = [...new Set(cells.map((c) => cellMapY(c, yAxis)))].filter(Number.isFinite);
  const n = cells.filter((c) => {
    const N = Number(c.speed_rpm);
    const Y = cellMapY(c, yAxis);
    return Number.isFinite(N) && Number.isFinite(Y);
  }).length;
  if (speeds.length < 2 || loads.length < 2 || n < 4) return false;
  // Dense rectangle: unique-Y × unique-N ≈ number of cells (allow holes).
  return speeds.length * loads.length > 1.5 * n;
}

/**
 * Linear triangulation resample onto a regular mesh (like scipy ``griddata``
 * method='linear'). Mesh cells outside the Delaunay / convex hull stay null —
 * no extrapolated fringe above/below the run-point cloud.
 */
export function idwResampleToGrid(
  pts: { x: number; y: number; z: number }[],
  opts?: { nX?: number; nY?: number; power?: number; maxDist?: number },
): { xs: number[]; ys: number[]; z: (number | null)[][] } {
  // ``power`` / ``maxDist`` kept for call-site compatibility; linear hull fill is used.
  void opts?.power;
  void opts?.maxDist;
  if (!pts.length) return { xs: [], ys: [], z: [] };
  const xsRaw = pts.map((p) => p.x);
  const ysRaw = pts.map((p) => p.y);
  const xMin = Math.min(...xsRaw);
  const xMax = Math.max(...xsRaw);
  const yMin = Math.min(...ysRaw);
  const yMax = Math.max(...ysRaw);
  const nX = Math.max(24, opts?.nX ?? Math.min(72, Math.max(32, new Set(xsRaw).size * 6)));
  const nY = Math.max(24, opts?.nY ?? 48);
  const xs = linspace(xMin, xMax, nX);
  const ys = linspace(yMin, yMax, nY);
  const dx = xMax - xMin || 1;
  const dy = yMax - yMin || 1;

  // Deduplicate coincident (x,y) — keep mean z.
  const byKey = new Map<string, { x: number; y: number; z: number; n: number }>();
  for (const p of pts) {
    const k = `${p.x}|${p.y}`;
    const cur = byKey.get(k);
    if (!cur) byKey.set(k, { x: p.x, y: p.y, z: p.z, n: 1 });
    else {
      cur.z += p.z;
      cur.n += 1;
    }
  }
  const uniq = [...byKey.values()].map((p) => ({
    x: (p.x - xMin) / dx,
    y: (p.y - yMin) / dy,
    z: p.z / p.n,
  }));

  if (uniq.length < 3) {
    // Too few points for a triangle — only mark exact sample locations.
    const z: (number | null)[][] = ys.map(() => xs.map(() => null));
    for (const p of uniq) {
      const ix = xs.findIndex((x) => Math.abs((x - xMin) / dx - p.x) < 1e-9);
      const iy = ys.findIndex((y) => Math.abs((y - yMin) / dy - p.y) < 1e-9);
      if (ix >= 0 && iy >= 0) z[iy]![ix] = p.z;
    }
    return { xs, ys, z };
  }

  const hull = convexHull(uniq);
  const tris = delaunayTris(uniq);
  const z: (number | null)[][] = [];
  for (const y of ys) {
    const row: (number | null)[] = [];
    const yn = (y - yMin) / dy;
    for (const x of xs) {
      const xn = (x - xMin) / dx;
      if (!pointInConvexHull(xn, yn, hull)) {
        row.push(null);
        continue;
      }
      let val: number | null = null;
      for (const t of tris) {
        const a = uniq[t[0]]!;
        const b = uniq[t[1]]!;
        const c = uniq[t[2]]!;
        val = barycentricZ(xn, yn, a, b, c);
        if (val != null) break;
      }
      row.push(val);
    }
    z.push(row);
  }
  return { xs, ys, z };
}

/**
 * Full speed–load map: feasible cells on the colour scale; infeasible /
 * failed / unconfirmed / missing cells drawn grey (still on the grid).
 *
 * ``style: 'contour'`` draws feasible values as Plotly contours (with lines)
 * over the same grey infeasible mask.
 *
 * When the Y-axis is remapped to a KPI (BMEP / torque) the points are no longer
 * rectangular — values are linearly resampled onto a regular mesh inside the
 * Delaunay hull only (no exterior extrapolation) and run points are overlaid.
 */
export function optimisationHeatmap(
  cells: Record<string, unknown>[],
  quantity: string,
  from: string,
  opts?: {
    scale?: number;
    decisionField?: 'decision_raw' | 'decision_smoothed' | 'decision_confirmed';
    title?: string;
    style?: 'heatmap' | 'contour';
    yAxis?: MapYAxisId;
    studyLoadMetric?: string | null;
  },
): { data: Data[]; layout: Partial<Layout> } {
  const scale = opts?.scale ?? 1;
  const field = opts?.decisionField ?? 'decision_raw';
  const plotStyle = opts?.style ?? 'heatmap';
  const yAxis = opts?.yAxis ?? 'load_value';
  const yTitle = mapYAxisTitle(yAxis, opts?.studyLoadMetric);
  const qtyTitle = opts?.title ?? quantity;
  const kindLabel = plotStyle === 'contour' ? 'contour' : 'heatmap';

  const scatterPts: ScatterMapPoint[] = [];
  for (const c of cells) {
    const N = Number(c.speed_rpm);
    const Y = cellMapY(c, yAxis);
    if (!Number.isFinite(N) || !Number.isFinite(Y)) continue;
    const state = mapCellDisplayState(c, field, { quantity });
    const v = cellValue(c, quantity, from, field);
    const lim = c.limiting_constraint != null ? String(c.limiting_constraint) : '';
    const gridLoad = Number(c.load_value);
    const yHover =
      yAxis === 'load_value'
        ? `${yTitle}=${Y.toFixed(2)}`
        : `${yTitle}=${Y.toFixed(2)} · grid load=${Number.isFinite(gridLoad) ? gridLoad.toFixed(2) : '—'}`;
    if (state.coloured && v != null) {
      scatterPts.push({
        x: N,
        y: Y,
        z: v * scale,
        coloured: true,
        hover: `N=${N.toFixed(0)} rpm<br>${yHover}<br>${qtyTitle}=${(v * scale).toPrecision(4)}<br>${state.label}`,
      });
    } else {
      const why = lim ? `${state.label} · limit=${lim}` : state.label;
      scatterPts.push({
        x: N,
        y: Y,
        z: NaN,
        coloured: false,
        hover: `N=${N.toFixed(0)} rpm<br>${yHover}<br>Grey: ${why}`,
      });
    }
  }

  if (mapYNeedsResample(cells, yAxis)) {
    const feasible = scatterPts.filter((p) => p.coloured && Number.isFinite(p.z));
    const mesh = idwResampleToGrid(feasible);
    const valueBase =
      plotStyle === 'contour'
        ? {
            x: mesh.xs,
            y: mesh.ys,
            z: mesh.z,
            type: 'contour' as const,
            connectgaps: false,
            colorbar: { title: { text: qtyTitle } },
            hovertemplate: `N=%{x:.0f}<br>${yTitle}=%{y:.3g}<br>${qtyTitle}=%{z:.4g}<extra></extra>`,
            name: 'Feasible (hull resample)',
          }
        : {
            x: mesh.xs,
            y: mesh.ys,
            z: mesh.z,
            type: 'heatmap' as const,
            colorbar: { title: { text: qtyTitle } },
            hovertemplate: `N=%{x:.0f}<br>${yTitle}=%{y:.3g}<br>${qtyTitle}=%{z:.4g}<extra></extra>`,
            name: 'Feasible (hull resample)',
          };
    const valueTrace = styleContourTrace(valueBase as unknown as Data, qtyTitle);
    const ok = scatterPts.filter((p) => p.coloured);
    const bad = scatterPts.filter((p) => !p.coloured);
    const data: Data[] = [valueTrace];
    if (ok.length) {
      data.push({
        x: ok.map((p) => p.x),
        y: ok.map((p) => p.y),
        mode: 'markers',
        type: 'scatter',
        marker: { color: '#fff', size: 7, line: { color: '#333', width: 1 } },
        text: ok.map((p) => p.hover),
        hovertemplate: '%{text}<extra></extra>',
        name: 'Run points (feasible)',
      });
    }
    if (bad.length) {
      data.push({
        x: bad.map((p) => p.x),
        y: bad.map((p) => p.y),
        mode: 'markers',
        type: 'scatter',
        marker: { color: GREY, size: 6, line: { color: '#555', width: 1 }, symbol: 'x' },
        text: bad.map((p) => p.hover),
        hovertemplate: '%{text}<extra></extra>',
        name: 'Infeasible / unavailable',
      });
    }
    return {
      data,
      layout: {
        title: {
          text: `${qtyTitle} (${kindLabel}; Y remapped — linear hull resample)`,
          font: { size: 13 },
        },
        xaxis: { title: { text: 'Engine speed [rpm]' } },
        yaxis: { title: { text: yTitle } },
        margin: { t: 44, r: 48, b: 120, l: 56 },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: PUB_COLORS.plot ?? '#fff',
        legend: { orientation: 'h', y: -0.42 },
        annotations: [
          {
            text: 'Y-axis is a measured KPI — filled only inside the run-point hull (no extrapolation)',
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

  const speeds = [...new Set(scatterPts.map((p) => p.x))].sort((a, b) => a - b);
  const loads = [...new Set(scatterPts.map((p) => p.y))].sort((a, b) => a - b);
  const byNY = new Map<string, ScatterMapPoint>();
  for (const p of scatterPts) byNY.set(`${p.x}|${p.y}`, p);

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
      const p = byNY.get(`${N}|${L}`);
      if (p?.coloured) {
        gRow.push(null);
        vRow.push(p.z);
        ghRow.push('');
        vhRow.push(p.hover);
      } else {
        gRow.push(1);
        vRow.push(null);
        ghRow.push(p?.hover ?? `N=${N.toFixed(0)} rpm<br>${yTitle}=${L.toFixed(2)}<br>Grey: missing`);
        vhRow.push('');
      }
    }
    greyZ.push(gRow);
    valueZ.push(vRow);
    greyHover.push(ghRow);
    valueHover.push(vhRow);
  }

  const greyTrace = {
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
  } as unknown as Data;

  const valueBase =
    plotStyle === 'contour'
      ? {
          x: speeds,
          y: loads,
          z: valueZ,
          type: 'contour' as const,
          connectgaps: false,
          colorbar: { title: { text: qtyTitle } },
          hoverinfo: 'text' as const,
          text: valueHover,
          hovertemplate: '%{text}<extra></extra>',
          name: 'Feasible',
        }
      : {
          x: speeds,
          y: loads,
          z: valueZ,
          type: 'heatmap' as const,
          colorbar: { title: { text: qtyTitle } },
          hoverinfo: 'text' as const,
          text: valueHover,
          hovertemplate: '%{text}<extra></extra>',
          name: 'Feasible',
        };

  const valueTrace = styleContourTrace(valueBase as unknown as Data, qtyTitle);

  return {
    data: [greyTrace, valueTrace],
    layout: {
      title: {
        text: `${qtyTitle} (${kindLabel}; grey = infeasible / unavailable)`,
        font: { size: 13 },
      },
      xaxis: { title: { text: 'Engine speed [rpm]' } },
      yaxis: { title: { text: yTitle } },
      margin: { t: 44, r: 48, b: 120, l: 56 },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: PUB_COLORS.plot ?? '#fff',
      legend: { orientation: 'h', y: -0.42 },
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
  opts?: { yAxis?: MapYAxisId; studyLoadMetric?: string | null },
): { data: Data[]; layout: Partial<Layout>; categories: string[] } {
  const yAxis = opts?.yAxis ?? 'load_value';
  const yTitle = mapYAxisTitle(yAxis, opts?.studyLoadMetric);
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
  const loads = [...new Set(cells.map((c) => cellMapY(c, yAxis)))]
    .filter(Number.isFinite)
    .sort((a, b) => a - b);

  const byNY = new Map<string, Record<string, unknown>>();
  for (const c of cells) {
    const N = Number(c.speed_rpm);
    const Y = cellMapY(c, yAxis);
    if (!Number.isFinite(N) || !Number.isFinite(Y)) continue;
    byNY.set(`${N}|${Y}`, c);
  }

  const greyZ: (number | null)[][] = [];
  const catZ: (number | null)[][] = [];
  for (const L of loads) {
    const gRow: (number | null)[] = [];
    const cRow: (number | null)[] = [];
    for (const N of speeds) {
      const cell = byNY.get(`${N}|${L}`);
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
    hovertemplate: `N=%{x:.0f}<br>${yTitle}=%{y:.2f}<br>Grey: infeasible<extra></extra>`,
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
    hovertemplate: `N=%{x:.0f}<br>${yTitle}=%{y:.2f}<br>cat=%{z}<extra></extra>`,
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
      yaxis: { title: { text: yTitle } },
      margin: { t: 40, r: 120, b: 48, l: 56 },
    },
  };
}
