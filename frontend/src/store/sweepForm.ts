/** Persisted sweep / single-case setup (survives tab switches and selection changes). */

import type { CyclePlotId } from '../charts/plotCatalog';
import {
  DEFAULT_CYCLE_PLOTS,
  DEFAULT_MAP_QTYS,
  DEFAULT_SWEEP_KPIS,
} from '../charts/plotCatalog';
import type { SweepAxisId } from '../charts/parameterSweep';
import { axisDef } from '../charts/parameterSweep';

export type ValveAxis = 'ivo' | 'ivc' | 'evo' | 'evc';

export interface SweepFormState {
  /** Primary sweep axis (x). */
  xAxis: SweepAxisId;
  xMin: number;
  xMax: number;
  xPoints: number;
  /** Optional overlay dimension → one line per value. */
  seriesEnabled: boolean;
  seriesAxis: SweepAxisId;
  seriesMin: number;
  seriesMax: number;
  seriesPoints: number;
  /** Valve event when x or series axis is ``valve``. */
  valveAxis: ValveAxis;
  /** Fixed operating point for axes that are not swept. */
  speedRpm: number;
  mdotO2: number;
  sparkDeg: number;
  compressionRatio: number;
  systemPressureBar: number;
  /** Legacy map fields (kept for older localStorage blobs). */
  mapQty: string;
  mapQtys: string[];
  kpiSeries: string[];
  cyclePlots: CyclePlotId[];
  singleMode: 'fired' | 'motored';
}

function gridDefaults(id: SweepAxisId) {
  const d = axisDef(id);
  return { min: d.defaultMin, max: d.defaultMax, points: d.defaultPoints };
}

const x0 = gridDefaults('compression_ratio');
const s0 = gridDefaults('mdot_o2_g_s');

export const DEFAULT_SWEEP_FORM: SweepFormState = {
  xAxis: 'compression_ratio',
  xMin: x0.min,
  xMax: x0.max,
  xPoints: x0.points,
  seriesEnabled: false,
  seriesAxis: 'mdot_o2_g_s',
  seriesMin: s0.min,
  seriesMax: s0.max,
  seriesPoints: s0.points,
  valveAxis: 'ivc',
  speedRpm: 2000,
  mdotO2: 13,
  sparkDeg: -10,
  compressionRatio: 10,
  systemPressureBar: 1.01325,
  mapQty: 'indicated_power_kW',
  mapQtys: [...DEFAULT_MAP_QTYS],
  kpiSeries: [...DEFAULT_SWEEP_KPIS],
  cyclePlots: [...DEFAULT_CYCLE_PLOTS],
  singleMode: 'fired',
};
