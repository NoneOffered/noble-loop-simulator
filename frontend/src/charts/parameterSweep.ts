/** Axis catalog + multi-line traces for the unified parameter sweep. */

import type { Data } from 'plotly.js';
import { PUB_COLORS } from './publicationStyle';
import { xTitleFor } from './sweepCharts';

export type SweepAxisId =
  | 'speed_rpm'
  | 'm_o2_g_cycle'
  | 'spark_timing_deg_aTDC'
  | 'compression_ratio'
  | 'system_pressure_bar'
  | 'valve';

export interface SweepAxisDef {
  id: SweepAxisId;
  label: string;
  unit: string;
  /** CSV / row column used on the plot x-axis */
  column: string;
  defaultMin: number;
  defaultMax: number;
  defaultPoints: number;
  step: number;
}

export const SWEEP_AXIS_DEFS: SweepAxisDef[] = [
  {
    id: 'speed_rpm',
    label: 'Engine speed',
    unit: 'rpm',
    column: 'speed_rpm',
    defaultMin: 1000,
    defaultMax: 4000,
    defaultPoints: 7,
    step: 100,
  },
  {
    id: 'm_o2_g_cycle',
    label: 'O₂ dose',
    unit: 'g/cycle',
    column: 'm_o2_g_cycle',
    defaultMin: 0.39,
    defaultMax: 0.78,
    defaultPoints: 4,
    step: 0.05,
  },
  {
    id: 'spark_timing_deg_aTDC',
    label: 'Spark timing',
    unit: 'deg aTDC',
    column: 'spark_timing_deg_aTDC',
    defaultMin: -20,
    defaultMax: 5,
    defaultPoints: 6,
    step: 1,
  },
  {
    id: 'compression_ratio',
    label: 'Compression ratio',
    unit: '–',
    column: 'compression_ratio',
    defaultMin: 8,
    defaultMax: 14,
    defaultPoints: 7,
    step: 0.5,
  },
  {
    id: 'system_pressure_bar',
    label: 'Loop fill pressure',
    unit: 'bar abs',
    column: 'system_pressure_bar',
    defaultMin: 0.5,
    defaultMax: 2.0,
    defaultPoints: 5,
    step: 0.05,
  },
  {
    id: 'valve',
    label: 'Valve event angle',
    unit: 'deg CA',
    column: 'sweep_deg',
    defaultMin: 100,
    defaultMax: 180,
    defaultPoints: 5,
    step: 5,
  },
];

export function axisDef(id: SweepAxisId): SweepAxisDef {
  return SWEEP_AXIS_DEFS.find((d) => d.id === id) ?? SWEEP_AXIS_DEFS[0];
}

export function axisColumn(id: SweepAxisId): string {
  return axisDef(id).column;
}

export function axisTitle(id: SweepAxisId): string {
  const d = axisDef(id);
  return xTitleFor(d.column) || `${d.label} [${d.unit}]`;
}

/** Parse a finite number from a sweep/API cell. ``null`` must not become 0. */
export function finiteNumber(raw: unknown): number | null {
  if (raw == null || raw === '') return null;
  const v = typeof raw === 'number' ? raw : Number(raw);
  return Number.isFinite(v) ? v : null;
}

export function sweepRowConverged(row: Record<string, unknown>): boolean {
  const v = row.converged;
  if (v === true || v === 1) return true;
  if (typeof v === 'string') return v.toLowerCase() === 'true';
  return false;
}

/** Cycles executed for one sweep point (with optional max limit). */
export function sweepCyclesLabel(row: Record<string, unknown>): string {
  const run = finiteNumber(row.cycles_run);
  const max = finiteNumber(row.max_cycles_limit);
  if (run == null) return '—';
  const n = Math.round(run);
  if (sweepRowConverged(row)) return `${n}`;
  if (max != null) return `${n} / ${Math.round(max)}`;
  return `${n}`;
}

export interface SweepSummaryStats {
  total: number;
  converged: number;
  failed: number;
  minCycles: number | null;
  maxCycles: number | null;
  medianCycles: number | null;
}

export function sweepSummaryStats(rows: Record<string, unknown>[]): SweepSummaryStats {
  const convergedRows = rows.filter((r) => sweepRowConverged(r));
  const cycles = convergedRows
    .map((r) => finiteNumber(r.cycles_run))
    .filter((n): n is number => n != null)
    .sort((a, b) => a - b);
  const median =
    cycles.length === 0
      ? null
      : cycles.length % 2 === 1
        ? cycles[(cycles.length - 1) / 2]
        : (cycles[cycles.length / 2 - 1] + cycles[cycles.length / 2]) / 2;
  return {
    total: rows.length,
    converged: convergedRows.length,
    failed: rows.length - convergedRows.length,
    minCycles: cycles.length ? cycles[0] : null,
    maxCycles: cycles.length ? cycles[cycles.length - 1] : null,
    medianCycles: median,
  };
}

export function formatAxisValue(id: SweepAxisId, raw: unknown): string {
  const n = finiteNumber(raw);
  if (n == null) return '—';
  const step = axisDef(id).step;
  const decimals = step >= 1 ? 0 : step >= 0.1 ? 1 : 2;
  return n.toFixed(decimals);
}

/** Best spark timing and brake torque from a spark-timing sweep table. */
export function sparkMbtFromRows(
  rows: Record<string, unknown>[],
): { spark_deg: number; torque_Nm: number } | null {
  let best: { spark: number; torque: number } | null = null;
  for (const r of rows) {
    const err = String(r.error ?? '').trim();
    if (err) continue;
    const spark = finiteNumber(r.spark_timing_deg_aTDC) ?? finiteNumber(r.x_value);
    let torque = finiteNumber(r.brake_torque_Nm);
    if (torque == null) {
      const pKw = finiteNumber(r.brake_power_est_kW);
      const rpm = finiteNumber(r.speed_rpm);
      if (pKw != null && rpm != null && rpm > 0) {
        torque = (pKw * 1000 * 60) / (2 * Math.PI * rpm);
      }
    }
    if (spark == null || torque == null) continue;
    if (!best || torque > best.torque) best = { spark, torque };
  }
  return best ? { spark_deg: best.spark, torque_Nm: best.torque } : null;
}

function num(row: Record<string, unknown>, key: string): number | null {
  return finiteNumber(row[key]);
}

/** One KPI vs x-axis, with optional overlay lines for discrete series_value. */
export function multiSeriesKpiTraces(
  rows: Record<string, unknown>[],
  xColumn: string,
  yKey: string,
  scale = 1,
  seriesLabel?: string,
): Data[] {
  const hasSeries = rows.some((r) => finiteNumber(r.series_value) != null);
  if (!hasSeries) {
    const sorted = [...rows].sort(
      (a, b) => (num(a, xColumn) ?? 0) - (num(b, xColumn) ?? 0),
    );
    const xs: number[] = [];
    const ys: (number | null)[] = [];
    for (const r of sorted) {
      const x = num(r, xColumn);
      if (x == null) continue;
      const y = num(r, yKey);
      xs.push(x);
      ys.push(y == null ? null : y * scale);
    }
    if (!xs.length || ys.every((y) => y == null)) return [];
    const color = PUB_COLORS.series[0];
    return [
      {
        x: xs,
        y: ys,
        type: 'scatter',
        mode: 'lines+markers',
        name: seriesLabel ?? 'run',
        connectgaps: false,
        line: { width: 1.8, color },
        marker: { size: 7, color, line: { width: 0.5, color: '#ffffff' } },
      },
    ];
  }

  const groups = new Map<number, Record<string, unknown>[]>();
  for (const r of rows) {
    const s = num(r, 'series_value');
    if (s == null) continue;
    const list = groups.get(s) ?? [];
    list.push(r);
    groups.set(s, list);
  }
  const seriesAxis = String(rows.find((r) => r.series_axis)?.series_axis ?? 'series');
  const traces: Data[] = [];
  let i = 0;
  for (const sVal of [...groups.keys()].sort((a, b) => a - b)) {
    const group = [...(groups.get(sVal) ?? [])].sort(
      (a, b) => (num(a, xColumn) ?? 0) - (num(b, xColumn) ?? 0),
    );
    const xs: number[] = [];
    const ys: (number | null)[] = [];
    for (const r of group) {
      const x = num(r, xColumn);
      if (x == null) continue;
      const y = num(r, yKey);
      xs.push(x);
      ys.push(y == null ? null : y * scale);
    }
    if (!xs.length || ys.every((y) => y == null)) continue;
    const color = PUB_COLORS.series[i % PUB_COLORS.series.length];
    const name =
      seriesAxis === 'valve'
        ? `${sVal.toFixed(1)}°`
        : `${seriesAxis}=${Number.isInteger(sVal) ? String(sVal) : sVal.toPrecision(4)}`;
    traces.push({
      x: xs,
      y: ys,
      type: 'scatter',
      mode: 'lines+markers',
      name,
      connectgaps: false,
      line: { width: 1.8, color },
      marker: { size: 7, color, line: { width: 0.5, color: '#ffffff' } },
    });
    i += 1;
  }
  return traces;
}

/** One KPI vs x-axis, grouping by a string series column (e.g. case_label). */
export function stringSeriesKpiTraces(
  rows: Record<string, unknown>[],
  xColumn: string,
  yKey: string,
  scale = 1,
  seriesKey = 'case_label',
): Data[] {
  const groups = new Map<string, Record<string, unknown>[]>();
  for (const r of rows) {
    const label = String(r[seriesKey] ?? '').trim() || 'case';
    const list = groups.get(label) ?? [];
    list.push(r);
    groups.set(label, list);
  }
  const traces: Data[] = [];
  let i = 0;
  for (const label of [...groups.keys()].sort()) {
    const group = [...(groups.get(label) ?? [])].sort(
      (a, b) => (num(a, xColumn) ?? 0) - (num(b, xColumn) ?? 0),
    );
    const xs: number[] = [];
    const ys: (number | null)[] = [];
    for (const r of group) {
      const x = num(r, xColumn);
      if (x == null) continue;
      const y = num(r, yKey);
      xs.push(x);
      ys.push(y == null ? null : y * scale);
    }
    if (!xs.length || ys.every((y) => y == null)) continue;
    const color = PUB_COLORS.series[i % PUB_COLORS.series.length];
    traces.push({
      x: xs,
      y: ys,
      type: 'scatter',
      mode: 'lines+markers',
      name: label,
      connectgaps: false,
      line: { width: 1.8, color },
      marker: { size: 7, color, line: { width: 0.5, color: '#ffffff' } },
    });
    i += 1;
  }
  return traces;
}
