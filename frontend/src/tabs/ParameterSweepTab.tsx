import { useEffect, useMemo, useState, type CSSProperties } from 'react';
import { Button, NumberInput, Select, SelectItem, Toggle } from '@carbon/react';
import { api } from '../api/client';
import { PlotContainer } from '../components/PlotContainer';
import { SweepKpiPicker } from '../components/PlotPicker';
import { SweepSummaryTable } from '../components/SweepSummaryTable';
import { SWEEP_KPI_DEFS } from '../charts/plotCatalog';
import {
  FIG_HEIGHT_SINGLE,
  axisTitle,
  baseAxis,
  multiSeriesFigureLayout,
} from '../charts/publicationStyle';
import {
  SWEEP_AXIS_DEFS,
  axisColumn,
  axisDef,
  axisTitle as sweepAxisTitle,
  finiteNumber,
  multiSeriesKpiTraces,
  type SweepAxisId,
} from '../charts/parameterSweep';
import { linspaceRange } from '../charts/sweepCharts';
import { useAppStore } from '../store/appStore';

function RangeGridFields({
  idPrefix,
  label,
  unit,
  min,
  max,
  points,
  onMin,
  onMax,
  onPoints,
  step = 1,
}: {
  idPrefix: string;
  label: string;
  unit: string;
  min: number;
  max: number;
  points: number;
  onMin: (v: number) => void;
  onMax: (v: number) => void;
  onPoints: (v: number) => void;
  step?: number;
}) {
  let preview = '';
  try {
    const vals = linspaceRange(min, max, points);
    preview =
      vals.length <= 8
        ? vals.map((v) => (Number.isInteger(v) ? String(v) : v.toFixed(2))).join(', ')
        : `${vals[0].toFixed(2)} … ${vals[vals.length - 1].toFixed(2)} (${vals.length} pts)`;
  } catch {
    preview = '—';
  }
  return (
    <div
      style={{
        gridColumn: '1 / -1',
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fill, minmax(140px, 1fr))',
        gap: '0.65rem',
        alignItems: 'end',
      }}
    >
      <NumberInput
        id={`${idPrefix}-min`}
        label={`${label} min [${unit}]`}
        value={min}
        step={step}
        size="sm"
        disableWheel
        onChange={(_e, { value }) => {
          if (value !== '' && value != null) onMin(Number(value));
        }}
      />
      <NumberInput
        id={`${idPrefix}-max`}
        label={`${label} max [${unit}]`}
        value={max}
        step={step}
        size="sm"
        disableWheel
        onChange={(_e, { value }) => {
          if (value !== '' && value != null) onMax(Number(value));
        }}
      />
      <NumberInput
        id={`${idPrefix}-pts`}
        label="Points"
        value={points}
        min={1}
        step={1}
        size="sm"
        disableWheel
        onChange={(_e, { value }) => {
          if (value !== '' && value != null) onPoints(Math.max(1, Math.floor(Number(value))));
        }}
      />
      <p style={{ margin: 0, color: 'var(--npl-muted)', fontSize: '0.8rem' }}>{preview}</p>
    </div>
  );
}

function applyAxisDefaults(
  id: SweepAxisId,
  patch: (p: {
    min: number;
    max: number;
    points: number;
  }) => void,
) {
  const d = axisDef(id);
  patch({ min: d.defaultMin, max: d.defaultMax, points: d.defaultPoints });
}

/** Unified parameter sweep: pick x-axis grid + optional overlay series. */
export function ParameterSweepTab() {
  const [rows, setRows] = useState<Record<string, unknown>[]>([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const pollJob = useAppStore((s) => s.pollJob);
  const form = useAppStore((s) => s.sweepForm);
  const patch = useAppStore((s) => s.patchSweepForm);
  const seed = useAppStore((s) => s.seedSweepFormFromProject);
  const openTab = useAppStore((s) => s.openTab);

  const handleRowClick = (row: Record<string, unknown>) => {
    const pointDir = String(row.point_dir ?? '').trim();
    if (!pointDir) {
      setErr(
        'This sweep CSV has no saved crank-angle archives (point_dir). Re-run the parameter sweep once — each point is now written under results/sweeps/points/.',
      );
      return;
    }
    useAppStore.setState({ sweepPointDetail: { row, outDir: pointDir } });
    openTab('sweep_point');
  };

  useEffect(() => {
    seed();
  }, [seed]);

  const {
    xAxis,
    xMin,
    xMax,
    xPoints,
    seriesEnabled,
    seriesAxis,
    seriesMin,
    seriesMax,
    seriesPoints,
    valveAxis,
    speedRpm,
    mdotO2,
    sparkDeg,
    compressionRatio,
    systemPressureBar,
    kpiSeries,
  } = form;

  const load = async () => {
    try {
      const data = await api.sweep('parameter');
      setRows(data.rows);
      setErr(null);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
      setRows([]);
    }
  };

  useEffect(() => {
    void load();
  }, []);

  const run = async () => {
    setBusy(true);
    setErr(null);
    try {
      const x_values = linspaceRange(xMin, xMax, xPoints);
      const body: Record<string, unknown> = {
        kind: 'parameter',
        mode: 'fired',
        x_axis: xAxis,
        x_values,
        speed_rpm: speedRpm,
        m_o2_g_cycle: mdotO2,
        spark_timing_deg_aTDC: sparkDeg,
        compression_ratio: compressionRatio,
        system_pressure_Pa: systemPressureBar * 1e5,
        valve_event: valveAxis,
      };
      if (seriesEnabled && seriesAxis !== xAxis) {
        body.series_axis = seriesAxis;
        body.series_values = linspaceRange(seriesMin, seriesMax, seriesPoints);
      }
      body.n_workers = useAppStore.getState().nWorkers;
      const job = await api.runSweep(body);
      useAppStore.setState({
        activeJobId: job.id,
        job,
        simState: 'Running',
        messages: job.logs,
      });
      const timer = window.setInterval(() => {
        void pollJob().then(() => {
          const st = useAppStore.getState().simState;
          if (st !== 'Running') {
            window.clearInterval(timer);
            void load();
            setBusy(false);
          }
        });
      }, 1000);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  };

  const xCol = axisColumn(xAxis);
  const xTitle = sweepAxisTitle(xAxis);
  const availableKpis = useMemo(
    () =>
      SWEEP_KPI_DEFS.filter((d) => rows.some((r) => finiteNumber(r[d.key]) != null)),
    [rows],
  );

  const fieldStyle: CSSProperties = {
    display: 'grid',
    gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))',
    gap: '0.75rem',
    marginBottom: '0.85rem',
    alignItems: 'end',
  };

  const needsValve = xAxis === 'valve' || (seriesEnabled && seriesAxis === 'valve');
  const fixedAxes = SWEEP_AXIS_DEFS.filter((d) => {
    if (d.id === xAxis) return false;
    if (seriesEnabled && d.id === seriesAxis) return false;
    return true;
  });

  return (
    <div className="npl-analysis">
      <div className="npl-analysis__header">
        <div>
          <h2 className="npl-analysis__title">Parameter sweep</h2>
          <p className="npl-analysis__lede">
            Choose the x-axis and its range. Optionally add a second dimension — each value
            becomes another line on the charts. Fixed settings apply to axes that are not
            swept. Solver cycles / CA step: Model explorer → Solver settings.
          </p>
        </div>
        <div className="npl-analysis__actions">
          <Button size="sm" kind="tertiary" disabled={busy} onClick={() => void load()}>
            Reload results
          </Button>
          <Button
            size="sm"
            kind="primary"
            className="npl-run-btn"
            disabled={busy}
            onClick={() => void run()}
          >
            {busy ? 'Running…' : 'Run sweep'}
          </Button>
        </div>
      </div>

      <div className="npl-analysis__setup">
      <div style={fieldStyle}>
        <Select
          id="sw-xaxis"
          labelText="X-axis"
          size="sm"
          value={xAxis}
          onChange={(e) => {
            const id = e.target.value as SweepAxisId;
            const next: Partial<import('../store/sweepForm').SweepFormState> = { xAxis: id };
            applyAxisDefaults(id, ({ min, max, points }) => {
              next.xMin = min;
              next.xMax = max;
              next.xPoints = points;
            });
            if (seriesAxis === id) {
              const alt = SWEEP_AXIS_DEFS.find((d) => d.id !== id)?.id ?? 'm_o2_g_cycle';
              next.seriesAxis = alt;
              applyAxisDefaults(alt, ({ min, max, points }) => {
                next.seriesMin = min;
                next.seriesMax = max;
                next.seriesPoints = points;
              });
            }
            patch(next);
          }}
        >
          {SWEEP_AXIS_DEFS.map((d) => (
            <SelectItem key={d.id} value={d.id} text={`${d.label} [${d.unit}]`} />
          ))}
        </Select>
        <RangeGridFields
          idPrefix="x"
          label={axisDef(xAxis).label}
          unit={axisDef(xAxis).unit}
          min={xMin}
          max={xMax}
          points={xPoints}
          onMin={(v) => patch({ xMin: v })}
          onMax={(v) => patch({ xMax: v })}
          onPoints={(v) => patch({ xPoints: v })}
          step={axisDef(xAxis).step}
        />
      </div>

      <div style={{ marginBottom: '0.85rem' }}>
        <Toggle
          id="sw-series-on"
          labelText="Overlay lines (second dimension)"
          labelA="Off"
          labelB="On"
          toggled={seriesEnabled}
          onToggle={(on) => patch({ seriesEnabled: on })}
        />
      </div>

      {seriesEnabled && (
        <div style={fieldStyle}>
          <Select
            id="sw-series-axis"
            labelText="Series dimension"
            size="sm"
            value={seriesAxis}
            onChange={(e) => {
              const id = e.target.value as SweepAxisId;
              applyAxisDefaults(id, ({ min, max, points }) =>
                patch({
                  seriesAxis: id,
                  seriesMin: min,
                  seriesMax: max,
                  seriesPoints: points,
                }),
              );
            }}
          >
            {SWEEP_AXIS_DEFS.filter((d) => d.id !== xAxis).map((d) => (
              <SelectItem key={d.id} value={d.id} text={`${d.label} [${d.unit}]`} />
            ))}
          </Select>
          <RangeGridFields
            idPrefix="series"
            label={axisDef(seriesAxis).label}
            unit={axisDef(seriesAxis).unit}
            min={seriesMin}
            max={seriesMax}
            points={seriesPoints}
            onMin={(v) => patch({ seriesMin: v })}
            onMax={(v) => patch({ seriesMax: v })}
            onPoints={(v) => patch({ seriesPoints: v })}
            step={axisDef(seriesAxis).step}
          />
        </div>
      )}

      {needsValve && (
        <div style={{ ...fieldStyle, marginBottom: '0.85rem' }}>
          <Select
            id="sw-valve-event"
            labelText="Valve event"
            size="sm"
            value={valveAxis}
            onChange={(e) =>
              patch({ valveAxis: e.target.value as typeof valveAxis })
            }
          >
            <SelectItem value="ivo" text="IVO" />
            <SelectItem value="ivc" text="IVC" />
            <SelectItem value="evo" text="EVO" />
            <SelectItem value="evc" text="EVC" />
          </Select>
        </div>
      )}

      <h3 style={{ margin: '0.5rem 0 0.35rem', fontSize: '0.95rem' }}>Fixed operating point</h3>
      <div style={fieldStyle}>
        {fixedAxes.map((d) => {
          if (d.id === 'speed_rpm') {
            return (
              <NumberInput
                key={d.id}
                id="sw-fix-speed"
                label="Speed [rpm]"
                value={speedRpm}
                step={100}
                size="sm"
                disableWheel
                onChange={(_e, { value }) => {
                  if (value !== '' && value != null) patch({ speedRpm: Number(value) });
                }}
              />
            );
          }
          if (d.id === 'm_o2_g_cycle') {
            return (
              <NumberInput
                key={d.id}
                id="sw-fix-o2"
                label="O₂ dose [g/cycle]"
                value={mdotO2}
                step={0.05}
                size="sm"
                disableWheel
                onChange={(_e, { value }) => {
                  if (value !== '' && value != null) patch({ mdotO2: Number(value) });
                }}
              />
            );
          }
          if (d.id === 'spark_timing_deg_aTDC') {
            return (
              <NumberInput
                key={d.id}
                id="sw-fix-spark"
                label="Spark [deg aTDC]"
                value={sparkDeg}
                step={1}
                size="sm"
                disableWheel
                onChange={(_e, { value }) => {
                  if (value !== '' && value != null) patch({ sparkDeg: Number(value) });
                }}
              />
            );
          }
          if (d.id === 'compression_ratio') {
            return (
              <NumberInput
                key={d.id}
                id="sw-fix-cr"
                label="Compression ratio"
                value={compressionRatio}
                step={0.1}
                size="sm"
                disableWheel
                onChange={(_e, { value }) => {
                  if (value !== '' && value != null) {
                    patch({ compressionRatio: Number(value) });
                  }
                }}
              />
            );
          }
          if (d.id === 'system_pressure_bar') {
            return (
              <NumberInput
                key={d.id}
                id="sw-fix-p"
                label="Loop P [bar abs]"
                value={systemPressureBar}
                step={0.05}
                min={0.05}
                size="sm"
                disableWheel
                onChange={(_e, { value }) => {
                  if (value !== '' && value != null) {
                    patch({ systemPressureBar: Number(value) });
                  }
                }}
              />
            );
          }
          return null;
        })}
      </div>
      </div>

      {err && <p style={{ color: 'var(--npl-sev-error, #da1e28)' }}>{err}</p>}
      {!err && rows.length === 0 && (
        <p className="npl-analysis__meta" style={{ margin: 0 }}>
          No sweep CSV yet — configure above and run.
        </p>
      )}

      {rows.length > 0 && (
        <div className="npl-analysis__results">
          <SweepSummaryTable
            rows={rows}
            xAxis={xAxis}
            seriesEnabled={seriesEnabled}
            seriesAxis={seriesAxis}
            onRowClick={(row) => handleRowClick(row)}
          />
          <SweepKpiPicker
            rows={rows}
            selected={kpiSeries.filter((k) => availableKpis.some((d) => d.key === k))}
            onChange={(next) => patch({ kpiSeries: next })}
          />
          <div className="npl-figure-grid">
            {kpiSeries.map((key) => {
              const def = SWEEP_KPI_DEFS.find((d) => d.key === key);
              if (!def) return null;
              if (!rows.some((r) => finiteNumber(r[key]) != null)) return null;
              const traces = multiSeriesKpiTraces(
                rows,
                xCol,
                key,
                def.scale ?? 1,
                def.label,
              );
              if (!traces.length) return null;
              const seriesLayout = multiSeriesFigureLayout(traces.length);
              return (
                <PlotContainer
                  key={key}
                  chartId={`NL-SWEEP-${key}`}
                  title={def.label}
                  subtitle={`${xTitle}${seriesEnabled ? ` · overlay ${seriesAxis}` : ''}`}
                  data={traces}
                  layout={{
                    ...seriesLayout,
                    xaxis: {
                      ...baseAxis(xTitle),
                      title: axisTitle(xTitle) as never,
                    },
                    yaxis: {
                      ...baseAxis(def.yTitle),
                      title: axisTitle(def.yTitle) as never,
                    },
                  }}
                  height={FIG_HEIGHT_SINGLE}
                />
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
