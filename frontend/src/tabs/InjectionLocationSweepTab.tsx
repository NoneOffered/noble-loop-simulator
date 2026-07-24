import { useEffect, useMemo, useState } from 'react';
import { Button, NumberInput, Toggle } from '@carbon/react';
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
  finiteNumber,
  stringSeriesKpiTraces,
} from '../charts/parameterSweep';
import { linspaceRange } from '../charts/sweepCharts';
import { useAppStore } from '../store/appStore';

const LOCATIONS = [
  { id: 'intake_manifold', label: 'Intake manifold' },
  { id: 'intake_runner', label: 'Intake runner (port)' },
  { id: 'in_cylinder', label: 'In-cylinder (DI)' },
] as const;

type LocId = (typeof LOCATIONS)[number]['id'];

function toggleInList(list: LocId[], id: LocId, on: boolean): LocId[] {
  if (on) return list.includes(id) ? list : [...list, id];
  return list.filter((x) => x !== id);
}

/** Full-load speed curves comparing H₂ / O₂ / water injection locations. */
export function InjectionLocationSweepTab() {
  const [rows, setRows] = useState<Record<string, unknown>[]>([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const [speedMin, setSpeedMin] = useState(1000);
  const [speedMax, setSpeedMax] = useState(4000);
  const [speedPoints, setSpeedPoints] = useState(7);
  const [o2Dose, setO2Dose] = useState(0.78);
  const [h2Targets, setH2Targets] = useState<LocId[]>([
    'intake_manifold',
    'intake_runner',
    'in_cylinder',
  ]);
  const [o2Targets, setO2Targets] = useState<LocId[]>([
    'intake_manifold',
    'intake_runner',
    'in_cylinder',
  ]);
  const [matched, setMatched] = useState(true);
  const [waterOff, setWaterOff] = useState(true);
  const [waterOn, setWaterOn] = useState(false);
  const [waterPulseMg, setWaterPulseMg] = useState(5);

  const pollJob = useAppStore((s) => s.pollJob);
  const kpiSeries = useAppStore((s) => s.sweepForm.kpiSeries);
  const patch = useAppStore((s) => s.patchSweepForm);
  const seed = useAppStore((s) => s.seedSweepFormFromProject);

  useEffect(() => {
    seed();
  }, [seed]);

  const load = async () => {
    try {
      const data = await api.sweep('injection_location');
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

  const waterModes = useMemo(() => {
    const modes: boolean[] = [];
    if (waterOff) modes.push(false);
    if (waterOn) modes.push(true);
    return modes.length ? modes : [false];
  }, [waterOff, waterOn]);

  const nCases = useMemo(() => {
    if (!h2Targets.length || !o2Targets.length) return 0;
    const pairs = matched
      ? h2Targets.filter((t) => o2Targets.includes(t)).length
      : h2Targets.length * o2Targets.length;
    return pairs * waterModes.length;
  }, [h2Targets, o2Targets, matched, waterModes]);

  const speeds = useMemo(
    () => linspaceRange(speedMin, speedMax, speedPoints),
    [speedMin, speedMax, speedPoints],
  );

  const run = async () => {
    setBusy(true);
    setErr(null);
    try {
      if (!h2Targets.length || !o2Targets.length) {
        throw new Error('Select at least one H₂ and one O₂ location');
      }
      if (matched && !h2Targets.some((t) => o2Targets.includes(t))) {
        throw new Error('Matched mode needs at least one shared H₂/O₂ location');
      }
      const body: Record<string, unknown> = {
        kind: 'injection_location',
        mode: 'fired',
        speeds_rpm: speeds,
        m_o2_g_cycle: o2Dose,
        h2_targets: h2Targets,
        o2_targets: o2Targets,
        matched_h2_o2: matched,
        water_enabled_modes: waterModes,
        water_pulse_mass_kg: waterPulseMg * 1e-6,
        n_workers: useAppStore.getState().nWorkers,
      };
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
      }, 800);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  };

  const availableKpis = useMemo(
    () =>
      SWEEP_KPI_DEFS.filter((d) => rows.some((r) => finiteNumber(r[d.key]) != null)),
    [rows],
  );

  const caseCount = useMemo(() => {
    const labels = new Set(
      rows.map((r) => String(r.case_label ?? '').trim()).filter(Boolean),
    );
    return labels.size;
  }, [rows]);

  return (
    <div className="npl-analysis">
      <div className="npl-analysis__header">
        <div>
          <h2 className="npl-analysis__title">Injection-location full load</h2>
          <p className="npl-analysis__lede">
            Full-load O₂ dose versus engine speed, with one publication curve per H₂/O₂
            (/water) location case. Water is in-cylinder liquid only; H₂ ṁ follows O₂
            (stoich). Solver cycles and CA step come from Model explorer → Solver settings.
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
            disabled={busy || nCases < 1}
            onClick={() => void run()}
          >
            {busy ? 'Running…' : 'Run sweep'}
          </Button>
        </div>
      </div>

      <div className="npl-analysis__setup">
        <div className="npl-analysis__section">
          <h3 className="npl-analysis__section-title">Speed grid & load</h3>
          <div className="npl-analysis__fields">
            <NumberInput
              id="injloc-speed-min"
              label="Speed min [rpm]"
              value={speedMin}
              step={100}
              size="sm"
              disableWheel
              onChange={(_e, { value }) => {
                if (value !== '' && value != null) setSpeedMin(Number(value));
              }}
            />
            <NumberInput
              id="injloc-speed-max"
              label="Speed max [rpm]"
              value={speedMax}
              step={100}
              size="sm"
              disableWheel
              onChange={(_e, { value }) => {
                if (value !== '' && value != null) setSpeedMax(Number(value));
              }}
            />
            <NumberInput
              id="injloc-speed-pts"
              label="Points"
              value={speedPoints}
              min={1}
              step={1}
              size="sm"
              disableWheel
              onChange={(_e, { value }) => {
                if (value !== '' && value != null) {
                  setSpeedPoints(Math.max(1, Math.floor(Number(value))));
                }
              }}
            />
            <NumberInput
              id="injloc-o2"
              label="O₂ dose [g/cycle]"
              value={o2Dose}
              step={0.05}
              size="sm"
              disableWheel
              onChange={(_e, { value }) => {
                if (value !== '' && value != null) setO2Dose(Number(value));
              }}
            />
          </div>
          <p className="npl-analysis__meta">
            Speeds: {speeds.map((v) => Math.round(v)).join(', ')} · {nCases} location case
            {nCases === 1 ? '' : 's'} × {speeds.length} speed
            {speeds.length === 1 ? '' : 's'} ={' '}
            <strong>{nCases * speeds.length} points</strong>
          </p>
        </div>

        <div className="npl-analysis__section">
          <h3 className="npl-analysis__section-title">Location cases</h3>
          <div className="npl-analysis__toggles" style={{ marginBottom: '0.75rem' }}>
            <Toggle
              id="injloc-matched"
              labelText="Matched H₂ & O₂ location"
              labelA="Off — full H₂×O₂ grid"
              labelB="On — same location only"
              toggled={matched}
              onToggle={(checked) => setMatched(checked)}
            />
          </div>
          <p className="npl-analysis__section-title" style={{ marginTop: '0.25rem' }}>
            H₂ locations
          </p>
          <div className="npl-analysis__toggles">
            {LOCATIONS.map((loc) => (
              <Toggle
                key={`h2-${loc.id}`}
                id={`injloc-h2-${loc.id}`}
                labelText={loc.label}
                labelA="Off"
                labelB="On"
                toggled={h2Targets.includes(loc.id)}
                onToggle={(on) => setH2Targets((prev) => toggleInList(prev, loc.id, on))}
              />
            ))}
          </div>
          <p className="npl-analysis__section-title" style={{ marginTop: '0.85rem' }}>
            O₂ locations
          </p>
          <div className="npl-analysis__toggles">
            {LOCATIONS.map((loc) => (
              <Toggle
                key={`o2-${loc.id}`}
                id={`injloc-o2-${loc.id}`}
                labelText={loc.label}
                labelA="Off"
                labelB="On"
                toggled={o2Targets.includes(loc.id)}
                onToggle={(on) => setO2Targets((prev) => toggleInList(prev, loc.id, on))}
              />
            ))}
          </div>
        </div>

        <div className="npl-analysis__section">
          <h3 className="npl-analysis__section-title">Liquid water (in-cylinder)</h3>
          <div className="npl-analysis__toggles">
            <Toggle
              id="injloc-water-off"
              labelText="Include water off"
              labelA="No"
              labelB="Yes"
              toggled={waterOff}
              onToggle={setWaterOff}
            />
            <Toggle
              id="injloc-water-on"
              labelText="Include water on"
              labelA="No"
              labelB="Yes"
              toggled={waterOn}
              onToggle={setWaterOn}
            />
            <NumberInput
              id="injloc-water-mg"
              label="Water pulse [mg/cyl]"
              value={waterPulseMg}
              step={0.5}
              min={0}
              size="sm"
              disableWheel
              disabled={!waterOn}
              onChange={(_e, { value }) => {
                if (value !== '' && value != null) setWaterPulseMg(Number(value));
              }}
            />
          </div>
        </div>
      </div>

      {err && <p style={{ color: 'var(--npl-sev-error, #da1e28)', margin: 0 }}>{err}</p>}
      {!err && rows.length === 0 && (
        <p className="npl-analysis__meta" style={{ margin: 0 }}>
          No injection-location sweep yet — configure the setup panel and run.
        </p>
      )}

      {rows.length > 0 && (
        <div className="npl-analysis__results">
          <SweepSummaryTable
            rows={rows}
            xAxis="speed_rpm"
            seriesEnabled={false}
            seriesAxis="speed_rpm"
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
              const traces = stringSeriesKpiTraces(
                rows,
                'speed_rpm',
                key,
                def.scale ?? 1,
                'case_label',
              );
              if (!traces.length) return null;
              const seriesLayout = multiSeriesFigureLayout(traces.length);
              return (
                <PlotContainer
                  key={key}
                  chartId={`NL-INJ-${key}`}
                  title={def.label}
                  subtitle={`Full load · ${caseCount} location case${caseCount === 1 ? '' : 's'} · O₂ ${o2Dose} g/cycle`}
                  data={traces}
                  layout={{
                    ...seriesLayout,
                    xaxis: {
                      ...baseAxis('Engine speed [rpm]'),
                      title: axisTitle('Engine speed [rpm]') as never,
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
