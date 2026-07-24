import Plot from 'react-plotly.js';
import type { Data, Layout } from 'plotly.js';
import {
  FIG_HEIGHT_SINGLE,
  PLOTLY_CONFIG,
  publicationLayout,
  styleScatterTraces,
} from '../charts/publicationStyle';

interface Props {
  title: string;
  chartId?: string;
  data: Data[];
  layout?: Partial<Layout>;
  height?: number;
  /** When false, skip scatter restyling (already styled). Default true. */
  styleTraces?: boolean;
  /** When false, do not force non-empty x/y axis titles (e.g. Sankey). Default true. */
  requireAxisTitles?: boolean;
  /** Plotly resize handler — disable for dense map grids to cut listener churn. */
  useResizeHandler?: boolean;
}

export function PlotContainer({
  title,
  chartId,
  data,
  layout,
  height = FIG_HEIGHT_SINGLE,
  styleTraces = true,
  requireAxisTitles = true,
  useResizeHandler = true,
}: Props) {
  const hasAnnotations = Boolean(layout?.annotations?.length);
  const merged = publicationLayout(
    {
      ...layout,
      // Prefer explicit axis titles from callers; base still supplies ticks/box
    },
    { height, hasAnnotations },
  );

  // Ensure both axes always have a non-empty title (fallback to dimensionless)
  if (requireAxisTitles) {
    const xTitle = (merged.xaxis as { title?: { text?: string } | string } | undefined)?.title;
    const yTitle = (merged.yaxis as { title?: { text?: string } | string } | undefined)?.title;
    const xText = typeof xTitle === 'string' ? xTitle : xTitle?.text;
    const yText = typeof yTitle === 'string' ? yTitle : yTitle?.text;
    if (!xText) {
      merged.xaxis = {
        ...(merged.xaxis as object),
        title: { text: 'x', font: { size: 13, family: 'Times New Roman, Times, serif' } },
      } as Layout['xaxis'];
    }
    if (!yText) {
      merged.yaxis = {
        ...(merged.yaxis as object),
        title: { text: 'y', font: { size: 13, family: 'Times New Roman, Times, serif' } },
      } as Layout['yaxis'];
    }
  }

  const styled = styleTraces ? styleScatterTraces(data) : data;

  return (
    <div className="npl-plot-wrap" aria-label={title}>
      <div className="npl-plot-caption">
        {chartId ? (
          <span className="npl-plot-id">
            Fig. {chartId}
            {' — '}
          </span>
        ) : null}
        {title}
      </div>
      <Plot
        data={styled}
        layout={merged}
        config={PLOTLY_CONFIG}
        style={{ width: '100%', height }}
        useResizeHandler={useResizeHandler}
      />
    </div>
  );
}
