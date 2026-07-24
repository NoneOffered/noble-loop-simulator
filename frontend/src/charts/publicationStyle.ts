/**
 * Academic / journal-style Plotly defaults (SAE / Elsevier-like).
 * Applied centrally via PlotContainer so every figure has labelled axes,
 * readable type, and consistent sizing.
 */
import type { Layout, Data } from 'plotly.js';

/** Single-column journal figure height (px) — ~90 mm at 96 dpi. */
export const FIG_HEIGHT_SINGLE = 460;
/** Square / map panel height (extra room for horizontal stepped colour bar). */
export const FIG_HEIGHT_MAP = 560;
/** Tall crank-angle trace. */
export const FIG_HEIGHT_CYCLE = 500;
/** Sankey balance diagrams. */
export const FIG_HEIGHT_SANKEY = 540;

export const PUB_FONT =
  'Times New Roman, Times, Liberation Serif, Cambria, serif';

export const PUB_COLORS = {
  axis: '#111111',
  grid: '#d8d8d8',
  paper: '#ffffff',
  plot: '#ffffff',
  annotation: '#333333',
  /** Colour-blind–friendly, print-safe series (black + strong hues). */
  series: [
    '#111111',
    '#c0392b',
    '#1f4e79',
    '#1e8449',
    '#7d3c98',
    '#b9770e',
    '#117a65',
    '#922b21',
    '#1a5276',
    '#196f3d',
  ],
};

/** Axis title object with journal spacing. */
export function axisTitle(text: string): { text: string; font: object; standoff: number } {
  return {
    text,
    font: { size: 14, family: PUB_FONT, color: PUB_COLORS.axis },
    standoff: 14,
  };
}

export function baseAxis(titleText: string): Partial<NonNullable<Layout['xaxis']>> {
  return {
    title: axisTitle(titleText) as never,
    showline: true,
    mirror: true,
    linewidth: 1.35,
    linecolor: PUB_COLORS.axis,
    ticks: 'outside',
    ticklen: 6,
    tickwidth: 1.1,
    tickcolor: PUB_COLORS.axis,
    tickfont: { size: 12, family: PUB_FONT, color: PUB_COLORS.axis },
    showgrid: true,
    gridwidth: 0.55,
    gridcolor: PUB_COLORS.grid,
    zeroline: false,
    automargin: true,
    exponentformat: 'power',
    showexponent: 'last',
    separatethousands: true,
  };
}

/**
 * Tick spacing for crank-angle axes: prefer 180 / 90 / 45 / 30 / 15 deg
 * so labels stay on engineering-relevant CA marks (~8 major ticks).
 */
export function crankAngleDtick(periodDeg: number): number {
  const span = Math.max(Number(periodDeg) || 720, 1);
  const candidates = [180, 90, 45, 30, 15, 10];
  let best = 90;
  let bestScore = Infinity;
  for (const d of candidates) {
    const n = span / d;
    if (Math.abs(n - Math.round(n)) > 1e-9) continue;
    if (n < 4 || n > 16) continue;
    const score = Math.abs(n - 8);
    if (score < bestScore) {
      bestScore = score;
      best = d;
    }
  }
  if (bestScore < Infinity) return best;
  for (const d of candidates) {
    if (span % d === 0) return d;
  }
  return 90;
}

/** Full x-axis config for crank-angle (θ) plots. */
export function crankAngleAxis(
  periodDeg: number,
  titleText = 'Crank angle, θ [deg CA]',
): Partial<NonNullable<Layout['xaxis']>> {
  const period = Math.max(Number(periodDeg) || 720, 1);
  const dtick = crankAngleDtick(period);
  return {
    ...baseAxis(titleText),
    title: axisTitle(titleText) as never,
    range: [0, period],
    tickmode: 'linear',
    tick0: 0,
    dtick,
    nticks: undefined,
    tickformat: 'd',
    minor: {
      tickmode: 'linear',
      tick0: 0,
      dtick: dtick / 2,
      ticks: 'outside',
      ticklen: 3,
      showgrid: false,
    },
    zeroline: false,
  };
}

/** Legend + margin for multi-line KPI figures (sweep overlays). */
export function multiSeriesFigureLayout(nSeries: number): Partial<Layout> {
  if (nSeries <= 1) {
    return {
      showlegend: false,
      margin: { t: 40, r: 40, b: 72, l: 78 },
    };
  }
  if (nSeries <= 5) {
    return {
      showlegend: true,
      legend: {
        orientation: 'h',
        yanchor: 'bottom',
        y: 1.04,
        xanchor: 'left',
        x: 0,
        bgcolor: 'rgba(255,255,255,0.95)',
        bordercolor: '#c6c6c6',
        borderwidth: 0.6,
        font: { size: 11, family: PUB_FONT },
        itemsizing: 'constant',
        itemwidth: 36,
        traceorder: 'normal',
      },
      margin: { t: 72, r: 36, b: 72, l: 78 },
    };
  }
  return {
    showlegend: true,
    legend: {
      orientation: 'v',
      yanchor: 'top',
      y: 1,
      xanchor: 'left',
      x: 1.01,
      bgcolor: 'rgba(255,255,255,0.96)',
      bordercolor: '#c6c6c6',
      borderwidth: 0.6,
      font: { size: 10, family: PUB_FONT },
      itemsizing: 'constant',
      traceorder: 'normal',
    },
    margin: { t: 44, r: 210, b: 72, l: 78 },
  };
}

/** Bottom margin / colorbar layout for horizontal stepped colour bars. */
export function discreteMapLayoutExtras(): Partial<Layout> {
  return {
    margin: { t: 56, r: 40, b: 124, l: 72 },
  };
}

/** Shared layout extras for speed–load maps / filled contours. */
export function mapPublicationLayout(opts?: {
  xTitle?: string;
  yTitle?: string;
  note?: string;
}): Partial<Layout> {
  const note = opts?.note;
  return {
    ...discreteMapLayoutExtras(),
    hovermode: 'closest',
    dragmode: 'zoom',
    showlegend: true,
    legend: {
      orientation: 'h',
      yanchor: 'top',
      y: -0.38,
      x: 0,
      xanchor: 'left',
      bgcolor: 'rgba(255,255,255,0.95)',
      bordercolor: '#c6c6c6',
      borderwidth: 0.5,
      font: { size: 10, family: PUB_FONT },
    },
    xaxis: {
      ...baseAxis(opts?.xTitle ?? 'Engine speed [rpm]'),
      constrain: 'domain',
    },
    yaxis: {
      ...baseAxis(opts?.yTitle ?? 'Load'),
      constrain: 'domain',
    },
    annotations: note
      ? [
          {
            text: note,
            xref: 'paper',
            yref: 'paper',
            x: 0,
            y: 1.065,
            showarrow: false,
            font: { size: 10, family: PUB_FONT, color: '#525252' },
            xanchor: 'left',
          },
        ]
      : undefined,
  };
}

export function publicationLayout(
  overrides: Partial<Layout> = {},
  opts?: { height?: number; hasAnnotations?: boolean; isMap?: boolean },
): Partial<Layout> {
  const height = opts?.height ?? FIG_HEIGHT_SINGLE;
  const top = opts?.isMap ? 56 : opts?.hasAnnotations ? 76 : 48;
  const base: Partial<Layout> = {
    autosize: true,
    height,
    margin: opts?.isMap
      ? { t: top, r: 48, b: 118, l: 72 }
      : { t: top, r: 48, b: 72, l: 78 },
    paper_bgcolor: PUB_COLORS.paper,
    plot_bgcolor: PUB_COLORS.plot,
    font: { size: 12, family: PUB_FONT, color: PUB_COLORS.axis },
    title: undefined,
    hovermode: 'closest',
    dragmode: 'zoom',
    showlegend: true,
    legend: {
      orientation: 'h',
      yanchor: 'bottom',
      y: 1.02,
      xanchor: 'left',
      x: 0,
      bgcolor: 'rgba(255,255,255,0.94)',
      bordercolor: '#c6c6c6',
      borderwidth: 0.5,
      font: { size: 11, family: PUB_FONT },
      itemsizing: 'constant',
      traceorder: 'normal',
    },
    xaxis: baseAxis(''),
    yaxis: baseAxis(''),
    coloraxis: {
      colorbar: {
        thickness: 14,
        len: 0.82,
        outlinewidth: 0.8,
        outlinecolor: PUB_COLORS.axis,
        tickfont: { size: 10, family: PUB_FONT },
        title: {
          font: { size: 11, family: PUB_FONT },
          side: 'right',
        },
      },
    },
  };
  return deepMergeLayout(base, overrides);
}

/** Deep-merge layout so caller xaxis/yaxis titles don't wipe tick styling. */
export function deepMergeLayout(
  base: Partial<Layout>,
  over: Partial<Layout>,
): Partial<Layout> {
  const out: Record<string, unknown> = { ...base };
  for (const [k, v] of Object.entries(over)) {
    if (v == null) {
      out[k] = v;
      continue;
    }
    const prev = out[k];
    if (
      typeof v === 'object' &&
      !Array.isArray(v) &&
      prev &&
      typeof prev === 'object' &&
      !Array.isArray(prev)
    ) {
      out[k] = { ...(prev as object), ...(v as object) };
      const pTitle = (prev as { title?: unknown }).title;
      const vTitle = (v as { title?: unknown }).title;
      if (
        pTitle &&
        typeof pTitle === 'object' &&
        vTitle &&
        typeof vTitle === 'object'
      ) {
        (out[k] as { title: unknown }).title = {
          ...(pTitle as object),
          ...(vTitle as object),
        };
      }
    } else {
      out[k] = v;
    }
  }
  return out as Partial<Layout>;
}

/** Style scatter traces for print clarity (preserve caller colours). */
export function styleScatterTraces(data: Data[]): Data[] {
  return data.map((tr, i) => {
    const t = { ...tr } as Data & {
      type?: string;
      mode?: string;
      line?: Record<string, unknown>;
      marker?: Record<string, unknown>;
      hoverlabel?: Record<string, unknown>;
    };
    if (t.type === 'scatter' || t.type == null || !('z' in t)) {
      const color = PUB_COLORS.series[i % PUB_COLORS.series.length];
      const mode = t.mode ?? 'lines';
      const existingLine = { ...(t.line ?? {}) };
      const lineColor = (existingLine as { color?: string }).color ?? color;
      const lineWidth = Number((existingLine as { width?: number }).width ?? 2);
      t.line = { ...existingLine, width: lineWidth, shape: 'linear', color: lineColor };
      if (mode.includes('markers')) {
        const existingMarker = { ...(t.marker ?? {}) };
        t.marker = {
          size: 7,
          color: (existingMarker as { color?: string }).color ?? color,
          line: { width: 0.7, color: PUB_COLORS.paper },
          ...existingMarker,
        };
      }
      t.hoverlabel = {
        bgcolor: '#ffffff',
        bordercolor: '#525252',
        font: { family: PUB_FONT, size: 11, color: PUB_COLORS.axis },
        ...(t.hoverlabel ?? {}),
      };
    }
    return t as Data;
  });
}

/**
 * Jet-style rainbow keypoints: dark blue → cyan → green → yellow → orange → dark red.
 * Sampled (with interpolation) across bands so maps always span the full blue–red range.
 */
export const RAINBOW_JET_COLORS = [
  '#000083',
  '#0000ff',
  '#0080ff',
  '#00ffff',
  '#00ff80',
  '#80ff00',
  '#ffff00',
  '#ff8000',
  '#ff0000',
  '#800000',
] as const;

/** Default number of discrete colour bands on heatmaps / filled contours. */
export const MAP_COLOUR_BANDS = 12;

function hexToRgb(hex: string): [number, number, number] {
  const h = hex.replace('#', '');
  return [
    Number.parseInt(h.slice(0, 2), 16),
    Number.parseInt(h.slice(2, 4), 16),
    Number.parseInt(h.slice(4, 6), 16),
  ];
}

function rgbToHex(r: number, g: number, b: number): string {
  const c = (n: number) =>
    Math.max(0, Math.min(255, Math.round(n)))
      .toString(16)
      .padStart(2, '0');
  return `#${c(r)}${c(g)}${c(b)}`;
}

/** Sample the jet keypoint ramp at ``t`` ∈ [0, 1], interpolating between stops. */
export function sampleRainbowJet(t: number): string {
  const colors = RAINBOW_JET_COLORS;
  const x = Math.min(1, Math.max(0, t)) * (colors.length - 1);
  const i = Math.floor(x);
  const f = x - i;
  if (i >= colors.length - 1) return colors[colors.length - 1];
  const [r0, g0, b0] = hexToRgb(colors[i]);
  const [r1, g1, b1] = hexToRgb(colors[i + 1]);
  return rgbToHex(r0 + (r1 - r0) * f, g0 + (g1 - g0) * f, b0 + (b1 - b0) * f);
}

/**
 * Build a Plotly colourscale with flat plateaus so each band is one uniform colour
 * (no interpolation within a band).
 */
export function steppedRainbowColorscale(nBands: number): [number, string][] {
  const n = Math.max(2, Math.round(nBands));
  const out: [number, string][] = [];
  for (let i = 0; i < n; i++) {
    const t0 = i / n;
    const t1 = (i + 1) / n;
    const color = sampleRainbowJet((i + 0.5) / n);
    out.push([t0, color], [Math.min(1, t1), color]);
  }
  out[0] = [0, out[0][1]];
  out[out.length - 1] = [1, out[out.length - 1][1]];
  return out;
}

/** Nice round contour boundaries covering [zMin, zMax] (~targetBands intervals). */
export function niceContourLevels(
  zMin: number,
  zMax: number,
  targetBands = MAP_COLOUR_BANDS,
): number[] {
  let lo = zMin;
  let hi = zMax;
  if (!(Number.isFinite(lo) && Number.isFinite(hi))) return [0, 1];
  if (hi < lo) [lo, hi] = [hi, lo];
  if (hi === lo) {
    const eps = Math.abs(lo) * 0.05 || 0.1;
    lo -= eps;
    hi += eps;
  }
  const span = hi - lo;
  const rough = span / Math.max(targetBands, 2);
  const exp = Math.floor(Math.log10(rough));
  const mag = 10 ** exp;
  const norm = rough / mag;
  let step: number;
  if (norm <= 1) step = 1 * mag;
  else if (norm <= 2) step = 2 * mag;
  else if (norm <= 2.5) step = 2.5 * mag;
  else if (norm <= 5) step = 5 * mag;
  else step = 10 * mag;

  const start = Math.floor(lo / step) * step;
  const end = Math.ceil(hi / step) * step;
  const levels: number[] = [];
  const nMax = 64;
  for (let i = 0; i <= nMax; i++) {
    const v = Number((start + i * step).toPrecision(12));
    levels.push(v);
    if (v >= end - step * 1e-9) break;
  }
  if (levels.length < 2) {
    levels.push(Number((levels[0] + step).toPrecision(12)));
  }
  return levels;
}

function flattenZ(z: unknown): number[] {
  if (!Array.isArray(z)) return [];
  const out: number[] = [];
  for (const row of z) {
    if (Array.isArray(row)) {
      for (const v of row) {
        const n = Number(v);
        if (Number.isFinite(n)) out.push(n);
      }
    } else {
      const n = Number(row);
      if (Number.isFinite(n)) out.push(n);
    }
  }
  return out;
}

function levelLabelFormat(levels: number[]): string {
  if (levels.length < 2) return '.2g';
  const step = Math.abs(levels[1] - levels[0]);
  if (step >= 10) return '.0f';
  if (step >= 1) return '.1f';
  if (step >= 0.1) return '.2f';
  return '.3g';
}

/**
 * Style contour / heatmap traces with a discrete jet-style rainbow scale:
 * fixed level boundaries, uniform band colours, thin black isolines + labels
 * (contours), and a horizontal stepped colour bar.
 */
export function styleContourTrace(
  tr: Data,
  colorbarTitle: string,
  opts?: { targetBands?: number; showLabels?: boolean },
): Data {
  const t = { ...tr } as Data & {
    type?: string;
    z?: unknown;
    zmin?: number;
    zmax?: number;
    colorbar?: Record<string, unknown>;
    colorscale?: unknown;
    line?: Record<string, unknown>;
    contours?: Record<string, unknown>;
    autocontour?: boolean;
  };
  if (t.type !== 'contour' && t.type !== 'heatmap') return t as Data;

  const existingContours = (t.contours ?? {}) as Record<string, unknown>;
  if (t.type === 'contour' && existingContours.coloring === 'none') {
    return t as Data;
  }

  const vals = flattenZ(t.z);
  const zMin = vals.length ? Math.min(...vals) : 0;
  const zMax = vals.length ? Math.max(...vals) : 1;
  const levels = niceContourLevels(zMin, zMax, opts?.targetBands ?? MAP_COLOUR_BANDS);
  const nBands = Math.max(levels.length - 1, 2);
  const colorscale = steppedRainbowColorscale(nBands);
  const fmt = levelLabelFormat(levels);
  const start = levels[0];
  const end = levels[levels.length - 1];
  const size = levels.length >= 2 ? levels[1] - levels[0] : 1;

  const callerTitle = t.colorbar?.title;
  let titleText = colorbarTitle;
  if (typeof callerTitle === 'string') titleText = callerTitle;
  else if (callerTitle && typeof callerTitle === 'object') {
    titleText = (callerTitle as { text?: string }).text ?? colorbarTitle;
  }

  t.colorscale = colorscale;
  t.zmin = start;
  t.zmax = end;
  t.colorbar = {
    ...(t.colorbar ?? {}),
    orientation: 'h',
    x: 0.5,
    xanchor: 'center',
    y: -0.18,
    yanchor: 'top',
    len: 0.86,
    thickness: 18,
    outlinewidth: 0.9,
    outlinecolor: PUB_COLORS.axis,
    tickmode: 'array',
    tickvals: levels,
    tickfont: { size: 11, family: PUB_FONT, color: PUB_COLORS.axis },
    showticklabels: true,
    title: {
      text: titleText,
      side: 'bottom',
      font: { size: 12, family: PUB_FONT, color: PUB_COLORS.axis },
    },
  };

  if (t.type === 'contour') {
    t.autocontour = false;
    t.contours = {
      ...existingContours,
      coloring: 'fill',
      showlines: true,
      showlabels: opts?.showLabels !== false,
      labelfont: { size: 9, family: PUB_FONT, color: '#111111' },
      labelformat: fmt,
      start,
      end,
      size,
    };
    t.line = {
      ...(t.line ?? {}),
      width: 0.7,
      color: '#111111',
    };
  }

  return t as Data;
}

export const PLOTLY_CONFIG = {
  displayModeBar: true,
  displaylogo: false,
  responsive: true,
  toImageButtonOptions: {
    format: 'png' as const,
    filename: 'noble_loop_figure',
    height: 1000,
    width: 1400,
    scale: 3,
  },
  modeBarButtonsToRemove: ['lasso2d', 'select2d'] as string[],
};
