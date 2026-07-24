import Plot from 'react-plotly.js';
import type { Data, Layout } from 'plotly.js';
import {
  FIG_HEIGHT_MAP,
  FIG_HEIGHT_SINGLE,
  PLOTLY_CONFIG,
  PUB_FONT,
  publicationLayout,
  styleScatterTraces,
} from '../charts/publicationStyle';

interface Props {
  title: string;
  chartId?: string;
  /** Optional one-line context under the figure caption. */
  subtitle?: string;
  data: Data[];
  layout?: Partial<Layout>;
  height?: number;
  /** When false, skip scatter restyling (already styled). Default true. */
  styleTraces?: boolean;
  /** When false, do not force non-empty x/y axis titles (e.g. Sankey). Default true. */
  requireAxisTitles?: boolean;
  /** Plotly resize handler — disable for dense map grids to cut listener churn. */
  useResizeHandler?: boolean;
  /** Force map chrome (taller frame + map margins). Auto-detected from traces. */
  isMap?: boolean;
}

function looksLikeMap(data: Data[]): boolean {
  return data.some((d) => {
    const t = (d as { type?: string }).type;
    return t === 'contour' || t === 'heatmap';
  });
}

export function PlotContainer({
  title,
  chartId,
  subtitle,
  data,
  layout,
  height,
  styleTraces = true,
  requireAxisTitles = true,
  useResizeHandler = true,
  isMap: isMapProp,
}: Props) {
  const isMap = isMapProp ?? looksLikeMap(data);
  const resolvedHeight = height ?? (isMap ? FIG_HEIGHT_MAP : FIG_HEIGHT_SINGLE);
  const hasAnnotations = Boolean(layout?.annotations?.length);
  const merged = publicationLayout(
    {
      ...layout,
    },
    { height: resolvedHeight, hasAnnotations, isMap },
  );

  if (requireAxisTitles) {
    const xTitle = (merged.xaxis as { title?: { text?: string } | string } | undefined)?.title;
    const yTitle = (merged.yaxis as { title?: { text?: string } | string } | undefined)?.title;
    const xText = typeof xTitle === 'string' ? xTitle : xTitle?.text;
    const yText = typeof yTitle === 'string' ? yTitle : yTitle?.text;
    if (!xText) {
      merged.xaxis = {
        ...(merged.xaxis as object),
        title: { text: 'x', font: { size: 14, family: PUB_FONT } },
      } as Layout['xaxis'];
    }
    if (!yText) {
      merged.yaxis = {
        ...(merged.yaxis as object),
        title: { text: 'y', font: { size: 14, family: PUB_FONT } },
      } as Layout['yaxis'];
    }
  }

  const styled = styleTraces ? styleScatterTraces(data) : data;
  const wrapClass = `npl-plot-wrap${isMap ? ' npl-plot-wrap--map' : ''}`;

  return (
    <figure className={wrapClass} aria-label={title}>
      <figcaption className="npl-plot-caption">
        <div className="npl-plot-caption__title">
          {chartId ? (
            <span className="npl-plot-id">
              Fig. {chartId}
              {' — '}
            </span>
          ) : null}
          {title}
        </div>
        {subtitle ? <div className="npl-plot-caption__sub">{subtitle}</div> : null}
      </figcaption>
      <Plot
        data={styled}
        layout={merged}
        config={PLOTLY_CONFIG}
        style={{ width: '100%', height: resolvedHeight }}
        useResizeHandler={useResizeHandler}
      />
    </figure>
  );
}
