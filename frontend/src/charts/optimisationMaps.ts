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

/** Continuous heatmap; infeasible / untested cells shown as null (no interpolate). */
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
  const speeds = [...new Set(cells.map((c) => Number(c.speed_rpm)))].filter(Number.isFinite).sort((a, b) => a - b);
  const loads = [...new Set(cells.map((c) => Number(c.load_value)))].filter(Number.isFinite).sort((a, b) => a - b);
  const z: (number | null)[][] = loads.map((L) =>
    speeds.map((N) => {
      const cell = cells.find(
        (c) => Number(c.speed_rpm) === N && Number(c.load_value) === L,
      );
      if (!cell) return null;
      const status = String(cell.status ?? '');
      if (
        status.includes('failure') ||
        status.includes('invalid') ||
        status === 'incomplete_result'
      ) {
        return null;
      }
      const v = cellValue(cell, quantity, from, field);
      return v == null ? null : v * scale;
    }),
  );

  const trace = styleContourTrace({
    x: speeds,
    y: loads,
    z,
    type: 'heatmap',
    colorscale: 'Viridis',
    colorbar: { title: { text: opts?.title ?? quantity } },
    hovertemplate: 'N=%{x:.0f} rpm<br>Load=%{y:.2f}<br>z=%{z:.4g}<extra></extra>',
  } as Data);

  return {
    data: [trace],
    layout: {
      title: { text: opts?.title ?? quantity, font: { size: 13 } },
      xaxis: { title: { text: 'Engine speed [rpm]' } },
      yaxis: { title: { text: 'Load [O₂ g/s]' } },
      margin: { t: 40, r: 80, b: 48, l: 56 },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: PUB_COLORS.plotBg ?? '#fff',
    },
  };
}

/** Categorical map for limiting constraint. */
export function limitingConstraintMap(
  cells: Record<string, unknown>[],
): { data: Data[]; layout: Partial<Layout>; categories: string[] } {
  const cats = [
    ...new Set(
      cells.map((c) => String(c.limiting_constraint || (c.confirmed ? 'none' : 'unconfirmed'))),
    ),
  ].sort();
  const catIndex = Object.fromEntries(cats.map((c, i) => [c, i]));
  const speeds = [...new Set(cells.map((c) => Number(c.speed_rpm)))].filter(Number.isFinite).sort((a, b) => a - b);
  const loads = [...new Set(cells.map((c) => Number(c.load_value)))].filter(Number.isFinite).sort((a, b) => a - b);
  const z = loads.map((L) =>
    speeds.map((N) => {
      const cell = cells.find(
        (c) => Number(c.speed_rpm) === N && Number(c.load_value) === L,
      );
      if (!cell) return null;
      const lab = String(cell.limiting_constraint || (cell.confirmed ? 'none' : 'unconfirmed'));
      return catIndex[lab];
    }),
  );
  const trace: Data = {
    x: speeds,
    y: loads,
    z,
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
    data: [trace],
    categories: cats,
    layout: {
      title: { text: 'Limiting constraint (categorical)', font: { size: 13 } },
      xaxis: { title: { text: 'Engine speed [rpm]' } },
      yaxis: { title: { text: 'Load [O₂ g/s]' } },
      margin: { t: 40, r: 120, b: 48, l: 56 },
    },
  };
}
