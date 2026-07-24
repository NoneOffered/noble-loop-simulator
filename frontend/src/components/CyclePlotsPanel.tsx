import { useEffect, useState, type ReactNode } from 'react';
import { api } from '../api/client';
import { PlotContainer } from './PlotContainer';
import { CyclePlotPicker } from './PlotPicker';
import { CYCLE_PLOT_DEFS, type CyclePlotId } from '../charts/plotCatalog';
import { eventLayoutExtras, type CycleEvent } from '../charts/cycleEvents';
import {
  FIG_HEIGHT_CYCLE,
  axisTitle,
  baseAxis,
  crankAngleAxis,
} from '../charts/publicationStyle';
import { useAppStore } from '../store/appStore';

type CyclePlotPayload = {
  cylinder_id: number;
  period_deg: number;
  series: Record<string, { theta_deg: number[]; values: number[] }>;
  events: CycleEvent[];
};

const SERIES_NAMES: Record<string, string> = {
  P_cyl_bar: 'P cyl',
  P_im_bar: 'P IM',
  P_em_bar: 'P EM',
  P_cd_bar: 'P CD',
  T_cyl_K: 'T bulk',
  T_u_K: 'T unburned',
  T_b_K: 'T burned',
  V_cyl_m3: 'V cyl',
  m_cyl_kg: 'm cyl',
  mdot_int_kg_s: 'ṁ intake',
  mdot_exh_kg_s: 'ṁ exhaust',
  Y_O2: 'Y O₂',
  Y_H2: 'Y H₂',
  Y_H2O: 'Y H₂O',
  Y_AR: 'Y Ar',
  tau_s: 'τ ignition',
  I_knock: 'I knock',
  Q_wall_kW: 'Q̇ wall',
  Q_wall_cum_kJ: 'Q wall cum',
};

function renderPlot(
  def: (typeof CYCLE_PLOT_DEFS)[number],
  plot: CyclePlotPayload,
  opts: { title: string; key: string },
) {
  const { title, key } = opts;
  const extras = eventLayoutExtras(plot.events, plot.period_deg);
  const traces = def.series
    .map((seriesKey, i) => {
      const s = plot.series[seriesKey];
      if (!s?.theta_deg?.length) return null;
      return {
        x: s.theta_deg,
        y: s.values,
        type: 'scatter' as const,
        mode: 'lines' as const,
        line: { color: def.colors?.[i] ?? '#111111', width: 1.8 },
        name: SERIES_NAMES[seriesKey] ?? seriesKey,
      };
    })
    .filter(Boolean);

  if (!traces.length) {
    if (def.id === 'T_zones') {
      return (
        <p key={key} style={{ color: 'var(--npl-muted)', fontSize: '0.85rem' }}>
          Zone temperatures unavailable for {title} (missing <code>T_u_cyl*_K</code> /{' '}
          <code>T_b_cyl*_K</code>).
        </p>
      );
    }
    if (
      def.id === 'tau_ignition' ||
      def.id === 'I_knock' ||
      def.id === 'Q_wall' ||
      def.id === 'Q_wall_cum'
    ) {
      return (
        <p key={key} style={{ color: 'var(--npl-muted)', fontSize: '0.85rem' }}>
          {def.label} unavailable for {title}.
        </p>
      );
    }
    return null;
  }

  const yAxis =
    def.id === 'tau_ignition'
      ? { ...baseAxis(def.yTitle), type: 'log' as const, title: axisTitle(def.yTitle) as never }
      : def.id === 'I_knock'
        ? {
            ...baseAxis(def.yTitle),
            title: axisTitle(def.yTitle) as never,
            rangemode: 'tozero' as const,
            // Never pin ymax at 1 — Livengood–Wu I routinely exceeds the knock threshold.
            autorange: true as const,
          }
        : { ...baseAxis(def.yTitle), title: axisTitle(def.yTitle) as never };

  const knockShapes =
    def.id === 'I_knock'
      ? [
          {
            type: 'line' as const,
            xref: 'paper' as const,
            x0: 0,
            x1: 1,
            y0: 1,
            y1: 1,
            line: { color: '#6b7280', width: 1.2, dash: 'dash' as const },
          },
        ]
      : [];

  return (
    <PlotContainer
      key={key}
      chartId={def.chartId}
      title={title}
      height={FIG_HEIGHT_CYCLE}
      data={traces as never[]}
      layout={{
        ...extras,
        xaxis: {
          ...extras.xaxis,
          ...crankAngleAxis(plot.period_deg),
        },
        yaxis: yAxis,
        shapes: [...(extras.shapes ?? []), ...knockShapes],
        annotations: [
          ...(extras.annotations ?? []),
          ...(def.id === 'I_knock'
            ? [
                {
                  xref: 'paper' as const,
                  x: 1.01,
                  y: 1,
                  yref: 'y' as const,
                  text: 'I = 1',
                  showarrow: false,
                  font: { size: 10, color: '#6b7280' },
                  xanchor: 'left' as const,
                },
              ]
            : []),
        ],
        showlegend: traces.length > 1,
      }}
    />
  );
}

export function CyclePlotsPanel({
  outDir,
  reloadKey,
  caption,
}: {
  outDir?: string;
  /** Change to force a reload (e.g. summary object). */
  reloadKey?: unknown;
  caption?: ReactNode;
}) {
  const project = useAppStore((s) => s.project);
  const cyclePlots = useAppStore((s) => s.sweepForm.cyclePlots);
  const patch = useAppStore((s) => s.patchSweepForm);
  const [plotsByCyl, setPlotsByCyl] = useState<CyclePlotPayload[]>([]);
  const [err, setErr] = useState<string | null>(null);

  const nCyl = Math.max(
    1,
    Math.min(16, Number((project?.config?.engine as { n_cylinders?: number } | undefined)?.n_cylinders ?? 4)),
  );

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const results = await Promise.all(
          Array.from({ length: nCyl }, (_, i) =>
            api.cyclePlot(i + 1, outDir).catch(() => null),
          ),
        );
        if (cancelled) return;
        const ok = results.filter((r): r is NonNullable<typeof r> => r != null && Object.keys(r.series ?? {}).length > 0);
        if (!ok.length) {
          setErr('No cycle data');
          setPlotsByCyl([]);
          return;
        }
        setPlotsByCyl(
          ok.map((r) => ({
            cylinder_id: r.cylinder_id,
            period_deg: r.period_deg,
            series: r.series,
            events: r.events as CycleEvent[],
          })),
        );
        setErr(null);
      } catch (e) {
        if (!cancelled) {
          setErr(e instanceof Error ? e.message : String(e));
          setPlotsByCyl([]);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [outDir, reloadKey, nCyl]);

  if (err) {
    return (
      <p style={{ color: 'var(--npl-muted)' }}>
        No cycle data yet ({err}). Edit parameters in the right panel, then click{' '}
        <strong>Run Simulation</strong>.
      </p>
    );
  }
  if (!plotsByCyl.length) {
    return <p style={{ color: 'var(--npl-muted)' }}>Loading traces…</p>;
  }

  const available = [...new Set(plotsByCyl.flatMap((p) => Object.keys(p.series)))];
  const selected = CYCLE_PLOT_DEFS.filter((d) => cyclePlots.includes(d.id as CyclePlotId));

  return (
    <div style={{ display: 'grid', gap: '0.75rem' }}>
      {caption}
      <p style={{ color: 'var(--npl-muted)', fontSize: '0.85rem', margin: 0 }}>
        Cylinder-specific traces are shown on separate charts (Cyl 1–{plotsByCyl.length}).
        Manifold pressures are shared. Markers: TDC / BDC / IVO / IVC / EVO / EVC / Spark / SOC /
        AI (when autoignition detected).
      </p>
      <CyclePlotPicker
        selected={cyclePlots}
        availableSeries={available}
        onChange={(next) => patch({ cyclePlots: next })}
      />
      {selected.map((def) => {
        const perCyl = def.perCylinder !== false;
        if (!perCyl) {
          return renderPlot(def, plotsByCyl[0], {
            title: def.label,
            key: def.id,
          });
        }
        return (
          <div key={def.id} style={{ display: 'grid', gap: '0.65rem' }}>
            <h3 style={{ margin: '0.35rem 0 0', fontSize: '0.95rem' }}>{def.label}</h3>
            {plotsByCyl.map((plot) =>
              renderPlot(def, plot, {
                title: `${def.label} — Cyl ${plot.cylinder_id}`,
                key: `${def.id}-cyl${plot.cylinder_id}`,
              }),
            )}
          </div>
        );
      })}
    </div>
  );
}
