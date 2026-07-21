import type { Data } from 'plotly.js';
import { PUB_COLORS, styleContourTrace } from './publicationStyle';

export type SweepKind =
  | 'full_load'
  | 'speed_load_map'
  | 'spark_timing'
  | 'valve_timing'
  | 'compression_ratio';

export function parseNumberList(text: string): number[] {
  return text
    .split(/[,;\s]+/)
    .map((s) => s.trim())
    .filter(Boolean)
    .map(Number)
    .filter((n) => Number.isFinite(n));
}

/** Inclusive linear grid: ``n`` points from ``min`` to ``max`` (n ≥ 1). */
export function linspaceRange(min: number, max: number, n: number): number[] {
  const lo = Number(min);
  const hi = Number(max);
  const count = Math.max(1, Math.floor(Number(n)));
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
    throw new Error('Range min/max must be finite numbers');
  }
  if (count === 1) return [lo];
  const out: number[] = [];
  for (let i = 0; i < count; i++) {
    out.push(lo + ((hi - lo) * i) / (count - 1));
  }
  return out;
}

function num(row: Record<string, unknown>, key: string): number | null {
  const raw = row[key];
  // Number(null) === 0 — treat null/undefined/'' as missing, not zero
  if (raw == null || raw === '') return null;
  const v = typeof raw === 'number' ? raw : Number(raw);
  return Number.isFinite(v) ? v : null;
}

function series(
  rows: Record<string, unknown>[],
  xKey: string,
  yKey: string,
  name: string,
  opts?: { scale?: number; mode?: 'lines+markers' | 'markers'; colorIndex?: number },
): Data | null {
  const scale = opts?.scale ?? 1;
  const xs: number[] = [];
  const ys: (number | null)[] = [];
  for (const r of rows) {
    const x = num(r, xKey);
    if (x == null) continue;
    const y = num(r, yKey);
    xs.push(x);
    // null y → Plotly gap (no marker); avoids connecting across missing autoignition points
    ys.push(y == null ? null : y * scale);
  }
  if (!xs.length || ys.every((y) => y == null)) return null;
  const color = PUB_COLORS.series[(opts?.colorIndex ?? 0) % PUB_COLORS.series.length];
  return {
    x: xs,
    y: ys,
    type: 'scatter',
    mode: opts?.mode ?? 'lines+markers',
    name,
    connectgaps: false,
    line: { width: 1.8, color },
    marker: { size: 7, color, line: { width: 0.5, color: '#ffffff' } },
  };
}

function sortRows(rows: Record<string, unknown>[], xKey: string): Record<string, unknown>[] {
  return [...rows].sort((a, b) => (num(a, xKey) ?? 0) - (num(b, xKey) ?? 0));
}

/** 2×2 KPI curves shared by full-load / spark / valve sweeps (legacy grouped view). */
export function curvePanelTraces(
  rows: Record<string, unknown>[],
  xKey: string,
): { power: Data[]; mep: Data[]; eta: Data[]; peak: Data[]; xTitle: string } {
  const d = sortRows(rows, xKey);
  const power = [
    series(d, xKey, 'indicated_power_kW', 'Indicated', { colorIndex: 0 }),
    series(d, xKey, 'brake_power_est_kW', 'Brake', { colorIndex: 1 }),
    series(d, xKey, 'electric_power_est_kW', 'Electric', { colorIndex: 2 }),
  ].filter(Boolean) as Data[];

  const mep = [
    series(d, xKey, 'IMEP_bar_mean', 'IMEP', { colorIndex: 0 }),
    series(d, xKey, 'BMEP_bar_mean', 'BMEP', { colorIndex: 1 }),
    series(d, xKey, 'PMEP_bar_mean', 'PMEP', { colorIndex: 2 }),
    series(d, xKey, 'combustion_duration_deg', 'Δθ_b', { colorIndex: 3 }),
    series(d, xKey, 'volumetric_efficiency_mean', 'VE %', { scale: 100, colorIndex: 4 }),
  ].filter(Boolean) as Data[];

  const eta = [
    series(d, xKey, 'eta_indicated_thermal', 'ηᵢ', { scale: 100, colorIndex: 0 }),
    series(d, xKey, 'eta_brake_thermal', 'η_b', { scale: 100, colorIndex: 1 }),
  ].filter(Boolean) as Data[];

  const peak = [
    series(d, xKey, 'P_peak_bar', 'P_max', { colorIndex: 0 }),
    series(d, xKey, 'dP_dtheta_max_bar_per_deg', 'max dP/dθ', { colorIndex: 1 }),
  ].filter(Boolean) as Data[];

  return { power, mep, eta, peak, xTitle: xTitleFor(xKey) };
}

export function xTitleFor(xKey: string): string {
  const titles: Record<string, string> = {
    speed_rpm: 'Engine speed, N [rpm]',
    mdot_o2_g_s: 'O₂ injection rate [g/s]',
    spark_timing_deg_aTDC: 'Spark timing [deg aTDC]',
    compression_ratio: 'Compression ratio [-]',
    system_pressure_bar: 'Loop fill pressure [bar abs]',
    sweep_deg: 'Valve event angle [deg CA]',
  };
  return titles[xKey] ?? xKey;
}

/** Single KPI series vs sweep axis (one chart). */
export function kpiSeriesTrace(
  rows: Record<string, unknown>[],
  xKey: string,
  yKey: string,
  name: string,
  scale = 1,
): Data | null {
  return series(sortRows(rows, xKey), xKey, yKey, name, { scale, colorIndex: 0 });
}

const MAP_QTY: { key: string; label: string; scale?: number }[] = [
  { key: 'indicated_power_kW', label: 'Indicated power [kW]' },
  { key: 'brake_power_est_kW', label: 'Brake power [kW]' },
  { key: 'electric_power_est_kW', label: 'Electric power [kW]' },
  { key: 'IMEP_bar_mean', label: 'IMEP [bar]' },
  { key: 'BMEP_bar_mean', label: 'BMEP [bar]' },
  { key: 'PMEP_bar_mean', label: 'PMEP [bar]' },
  { key: 'CMEP_bar_mean', label: 'CMEP [bar]' },
  { key: 'eta_indicated_thermal', label: 'ηᵢ [%]', scale: 100 },
  { key: 'eta_brake_thermal', label: 'η_b [%]', scale: 100 },
  { key: 'P_peak_bar', label: 'P_max [bar]' },
  { key: 'dP_dtheta_max_bar_per_deg', label: 'max dP/dθ [bar/deg]' },
  { key: 'combustion_duration_deg', label: 'Burn duration [degCA]' },
  { key: 'tau_mean_ms', label: 'Mean autoignition τ [ms]' },
  { key: 'tau_min_ms', label: 'Min autoignition τ [ms]' },
  { key: 'I_max', label: 'Livengood–Wu I_max [–]' },
  { key: 'theta_autoignition_deg', label: 'Autoignition θ_AI [deg aTDC]' },
  { key: 'volumetric_efficiency_mean', label: 'VE [%]', scale: 100 },
  { key: 'ISFC_g_per_kWh', label: 'ISFC [g/kWh]' },
  { key: 'BSFC_g_per_kWh', label: 'BSFC [g/kWh]' },
  { key: 'system_total_mass_kg', label: 'System mass [kg]' },
  { key: 'P_cyl_mean_bar', label: 'Mean cyl P [bar]' },
  { key: 'T_cyl_mean_K', label: 'Mean cyl T [K]' },
  { key: 'P_im_mean_bar', label: 'Mean IM P [bar]' },
  { key: 'T_im_mean_K', label: 'Mean IM T [K]' },
  { key: 'P_em_mean_bar', label: 'Mean EM P [bar]' },
  { key: 'T_em_mean_K', label: 'Mean EM T [K]' },
  { key: 'P_cd_mean_bar', label: 'Mean CD P [bar]' },
  { key: 'T_cd_mean_K', label: 'Mean CD T [K]' },
];

export function mapQuantities(rows: Record<string, unknown>[]): typeof MAP_QTY {
  return MAP_QTY.filter((q) => rows.some((r) => num(r, q.key) != null));
}

export function contourTrace(
  rows: Record<string, unknown>[],
  quantity: string,
  scale = 1,
  colorbarTitle?: string,
): Data | null {
  const xs = [
    ...new Set(rows.map((r) => num(r, 'speed_rpm')).filter((v): v is number => v != null)),
  ].sort((a, b) => a - b);
  const ys = [
    ...new Set(rows.map((r) => num(r, 'mdot_o2_g_s')).filter((v): v is number => v != null)),
  ].sort((a, b) => a - b);
  if (!xs.length || !ys.length) return null;

  const lookup = new Map<string, number>();
  for (const r of rows) {
    const x = num(r, 'speed_rpm');
    const y = num(r, 'mdot_o2_g_s');
    const z = num(r, quantity);
    if (x == null || y == null || z == null) continue;
    lookup.set(`${x}|${y}`, z * scale);
  }
  const z = ys.map((y) => xs.map((x) => lookup.get(`${x}|${y}`) ?? null));
  const label =
    colorbarTitle ?? MAP_QTY.find((q) => q.key === quantity)?.label ?? quantity;
  return styleContourTrace(
    {
      x: xs,
      y: ys,
      z,
      type: 'contour',
      colorscale: 'Viridis',
      contours: { coloring: 'heatmap', showlines: true },
      colorbar: { title: { text: label } },
      name: label,
      line: { width: 0.4, color: 'rgba(0,0,0,0.25)' },
    },
    label,
  );
}

export function chartIdFor(kind: SweepKind): string {
  switch (kind) {
    case 'full_load':
      return 'NL-CH-16';
    case 'speed_load_map':
      return 'NL-CH-17';
    case 'spark_timing':
      return 'NL-CH-22';
    case 'valve_timing':
      return 'NL-CH-24';
    case 'compression_ratio':
      return 'NL-CH-28';
  }
}

export function titleFor(kind: SweepKind): string {
  switch (kind) {
    case 'full_load':
      return 'Full-load curve';
    case 'speed_load_map':
      return 'Speed–load map';
    case 'spark_timing':
      return 'Spark timing sweep';
    case 'valve_timing':
      return 'Valve timing sweep';
    case 'compression_ratio':
      return 'Compression ratio sweep';
  }
}

export function xKeyFor(kind: SweepKind): string {
  switch (kind) {
    case 'spark_timing':
      return 'spark_timing_deg_aTDC';
    case 'valve_timing':
      return 'sweep_deg';
    case 'compression_ratio':
      return 'compression_ratio';
    default:
      return 'speed_rpm';
  }
}
