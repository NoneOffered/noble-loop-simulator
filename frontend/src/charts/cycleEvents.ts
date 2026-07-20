/** Shared Plotly shapes/annotations for crank-angle event markers. */
import type { Layout } from 'plotly.js';
import { PUB_FONT, crankAngleAxis } from './publicationStyle';

export type CycleEvent = {
  angle_deg: number;
  label: string;
  kind: string;
  color: string;
};

export function eventLayoutExtras(
  events: CycleEvent[],
  periodDeg: number,
  opts?: { showLabels?: boolean },
): Pick<Layout, 'shapes' | 'annotations' | 'xaxis'> {
  const showLabels = opts?.showLabels !== false;

  const grouped = new Map<number, CycleEvent[]>();
  for (const e of events) {
    const key = Math.round(e.angle_deg * 1000) / 1000;
    const list = grouped.get(key) ?? [];
    list.push(e);
    grouped.set(key, list);
  }

  const shapes: NonNullable<Layout['shapes']> = [];
  const annotations: NonNullable<Layout['annotations']> = [];

  for (const [ang, items] of grouped) {
    const labels = [...new Set(items.map((i) => i.label))];
    const color =
      items.find(
        (i) =>
          i.kind === 'autoignition' ||
          i.kind === 'spark' ||
          i.kind === 'valve' ||
          i.kind === 'combustion',
      )?.color ?? items[0].color;
    const onlyDc = items.every((i) => i.kind === 'dead_centre');
    const hasAi = items.some((i) => i.kind === 'autoignition');
    shapes.push({
      type: 'line',
      xref: 'x',
      yref: 'paper',
      x0: ang,
      x1: ang,
      y0: 0,
      y1: 1,
      line: {
        color,
        width: hasAi ? 1.8 : onlyDc ? 0.9 : 1.2,
        dash: onlyDc ? 'dash' : hasAi ? 'dashdot' : 'dot',
      },
      layer: 'below',
    });
    if (showLabels) {
      annotations.push({
        x: ang,
        y: 1,
        xref: 'x',
        yref: 'paper',
        text: labels.join('/'),
        showarrow: false,
        textangle: '-90',
        xanchor: 'right',
        yanchor: 'bottom',
        font: { size: 9, family: PUB_FONT, color: '#333333' },
      });
    }
  }

  return {
    shapes,
    annotations,
    xaxis: crankAngleAxis(periodDeg),
  };
}
