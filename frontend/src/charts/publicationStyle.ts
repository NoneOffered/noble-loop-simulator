/**
 * Academic / journal-style Plotly defaults (SAE / Elsevier-like).
 * Applied centrally via PlotContainer so every figure has labelled axes,
 * readable type, and consistent sizing.
 */
import type { Layout, Data } from 'plotly.js';

/** Single-column journal figure height (px) — ~90 mm at 96 dpi. */
export const FIG_HEIGHT_SINGLE = 440;
/** Square / map panel height. */
export const FIG_HEIGHT_MAP = 460;
/** Tall crank-angle trace. */
export const FIG_HEIGHT_CYCLE = 480;
/** Sankey balance diagrams. */
export const FIG_HEIGHT_SANKEY = 520;

export const PUB_FONT =
  'Times New Roman, Times, Liberation Serif, serif';

export const PUB_COLORS = {
  axis: '#111111',
  grid: '#d0d0d0',
  paper: '#ffffff',
  plot: '#ffffff',
  annotation: '#333333',
  series: [
    '#000000',
    '#c0392b',
    '#2471a3',
    '#1e8449',
    '#7d3c98',
    '#d68910',
    '#117a65',
  ],
};

/** Axis title object with journal spacing. */
export function axisTitle(text: string): { text: string; font: object; standoff: number } {
  return {
    text,
    font: { size: 13, family: PUB_FONT, color: PUB_COLORS.axis },
    standoff: 12,
  };
}

export function baseAxis(titleText: string): Partial<NonNullable<Layout['xaxis']>> {
  return {
    title: axisTitle(titleText) as never,
    showline: true,
    mirror: true,
    linewidth: 1.2,
    linecolor: PUB_COLORS.axis,
    ticks: 'outside',
    ticklen: 5,
    tickwidth: 1,
    tickcolor: PUB_COLORS.axis,
    tickfont: { size: 11, family: PUB_FONT, color: PUB_COLORS.axis },
    showgrid: true,
    gridwidth: 0.6,
    gridcolor: PUB_COLORS.grid,
    zeroline: false,
    automargin: true,
    exponentformat: 'power',
    showexponent: 'last',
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
    // Suppress Plotly auto-nudge that can invent non-degree ticks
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

export function publicationLayout(
  overrides: Partial<Layout> = {},
  opts?: { height?: number; hasAnnotations?: boolean },
): Partial<Layout> {
  const height = opts?.height ?? FIG_HEIGHT_SINGLE;
  const top = opts?.hasAnnotations ? 72 : 48;
  const base: Partial<Layout> = {
    autosize: true,
    height,
    margin: { t: top, r: 56, b: 68, l: 72 },
    paper_bgcolor: PUB_COLORS.paper,
    plot_bgcolor: PUB_COLORS.plot,
    font: { size: 12, family: PUB_FONT, color: PUB_COLORS.axis },
    title: undefined,
    showlegend: true,
    legend: {
      orientation: 'h',
      yanchor: 'bottom',
      y: 1.02,
      xanchor: 'left',
      x: 0,
      bgcolor: 'rgba(255,255,255,0.92)',
      bordercolor: '#bbbbbb',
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
      // nested title objects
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

/** Style scatter traces for print clarity. */
export function styleScatterTraces(data: Data[]): Data[] {
  return data.map((tr, i) => {
    const t = { ...tr } as Data & {
      type?: string;
      mode?: string;
      line?: Record<string, unknown>;
      marker?: Record<string, unknown>;
    };
    if (t.type === 'scatter' || t.type == null || !('z' in t)) {
      const color = PUB_COLORS.series[i % PUB_COLORS.series.length];
      const mode = t.mode ?? 'lines';
      t.line = {
        width: 1.8,
        color: (t.line as { color?: string } | undefined)?.color ?? color,
        ...(t.line ?? {}),
      };
      if (mode.includes('markers')) {
        t.marker = {
          size: 7,
          color: (t.marker as { color?: string } | undefined)?.color ?? color,
          line: { width: 0.6, color: PUB_COLORS.paper },
          ...(t.marker ?? {}),
        };
      }
    }
    return t as Data;
  });
}

/** Style contour / heatmap colorbars with units. */
export function styleContourTrace(
  tr: Data,
  colorbarTitle: string,
): Data {
  const t = { ...tr } as Data & {
    colorbar?: Record<string, unknown>;
    colorscale?: unknown;
    line?: Record<string, unknown>;
    contours?: Record<string, unknown>;
  };
  if (t.type === 'contour' || t.type === 'heatmap') {
    t.colorbar = {
      title: {
        text: colorbarTitle,
        side: 'right',
        font: { size: 11, family: PUB_FONT },
      },
      thickness: 14,
      len: 0.82,
      outlinewidth: 0.8,
      tickfont: { size: 10, family: PUB_FONT },
      ...(t.colorbar ?? {}),
    };
    // Ensure title text wins if caller passed a bare string earlier
    const cbTitle = t.colorbar.title;
    if (typeof cbTitle === 'string') {
      t.colorbar.title = {
        text: cbTitle,
        side: 'right',
        font: { size: 11, family: PUB_FONT },
      };
    } else if (cbTitle && typeof cbTitle === 'object') {
      t.colorbar.title = {
        font: { size: 11, family: PUB_FONT },
        side: 'right',
        ...(cbTitle as object),
        text: (cbTitle as { text?: string }).text ?? colorbarTitle,
      };
    }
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
    height: 900,
    width: 1200,
    scale: 2,
  },
  modeBarButtonsToRemove: ['lasso2d', 'select2d'] as string[],
};
