import { useEffect, useState, type CSSProperties } from 'react';
import { Button, NumberInput, Select, SelectItem } from '@carbon/react';
import { api } from '../api/client';
import { PlotContainer } from '../components/PlotContainer';
import { CyclePlotsPanel } from '../components/CyclePlotsPanel';
import {
  FIG_HEIGHT_MAP,
  FIG_HEIGHT_SANKEY,
  axisTitle,
  baseAxis,
  styleContourTrace,
} from '../charts/publicationStyle';
import {
  formatEnergyJ,
  formatMassKg,
  sankeyTrace,
  type SankeyPayload,
} from '../charts/sankeyCharts';
import { useAppStore } from '../store/appStore';

export function DashboardTab() {
  const summary = useAppStore((s) => s.summary);
  const validationErrors = useAppStore((s) => s.validationErrors);
  const openTab = useAppStore((s) => s.openTab);
  const perf = (summary?.performance ?? {}) as Record<string, number>;
  const meta = (summary?.summary ?? {}) as Record<string, unknown>;

  const kpis: { label: string; value: number | undefined; unit: string; digits?: number }[] = [
    { label: 'Indicated power', value: perf.indicated_power_kW, unit: 'kW' },
    { label: 'Brake power', value: perf.brake_power_est_kW, unit: 'kW' },
    { label: 'MBT (brake torque)', value: perf.brake_torque_Nm, unit: 'N·m' },
    { label: 'Total system mass', value: perf.system_total_mass_kg, unit: 'kg', digits: 4 },
    { label: 'IMEP', value: perf.IMEP_bar_mean, unit: 'bar' },
    { label: 'BMEP', value: perf.BMEP_bar_mean, unit: 'bar' },
    { label: 'ηᵢ', value: perf.eta_indicated_thermal != null ? perf.eta_indicated_thermal * 100 : undefined, unit: '%' },
    { label: 'P_max', value: perf.P_peak_bar, unit: 'bar' },
  ];

  return (
    <div>
      <h2 style={{ marginTop: 0, fontSize: '1.1rem' }}>Simulation dashboard</h2>
      {validationErrors.length > 0 && (
        <p className="npl-sev-error">Fix validation errors in Properties before running.</p>
      )}
      {!summary?.exists && (
        <p style={{ color: 'var(--npl-muted)' }}>
          No results yet. Open <strong>Single-case run</strong> or click <strong>Run Simulation</strong>.
        </p>
      )}
      <div className="npl-kpi-grid" style={{ marginBottom: '1rem' }}>
        {kpis.map((k) => (
          <div className="npl-kpi" key={k.label}>
            <label>{k.label}</label>
            <strong>
              {k.value == null || Number.isNaN(k.value)
                ? '—'
                : Number(k.value).toFixed(k.digits ?? 2)}{' '}
              <span style={{ fontSize: '0.75rem', fontWeight: 400 }}>{k.unit}</span>
            </strong>
          </div>
        ))}
      </div>
      <p style={{ color: 'var(--npl-muted)', fontSize: '0.8rem' }}>
        Results dir: {String(summary?.out_dir ?? '—')} · Cycles:{' '}
        {String(meta.cycles_run ?? '—')} · Converged: {String(meta.converged ?? '—')}
      </p>
      <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
        <Button size="sm" kind="primary" className="npl-run-btn" onClick={() => openTab('single')}>
          Single-case run
        </Button>
        <Button size="sm" kind="tertiary" onClick={() => openTab('plots')}>
          Crank-angle plots
        </Button>
        <Button size="sm" kind="tertiary" onClick={() => openTab('balances')}>
          Mass & energy balances
        </Button>
        <Button size="sm" kind="tertiary" onClick={() => openTab('sweeps')}>
          Parameter sweeps
        </Button>
      </div>
    </div>
  );
}

export function SingleCaseTab() {
  const project = useAppStore((s) => s.project);
  const simState = useAppStore((s) => s.simState);
  const pollJob = useAppStore((s) => s.pollJob);
  const patchCaseField = useAppStore((s) => s.patchCaseField);
  const patchConfigPath = useAppStore((s) => s.patchConfigPath);
  const patchSweepForm = useAppStore((s) => s.patchSweepForm);
  const seed = useAppStore((s) => s.seedSweepFormFromProject);
  const form = useAppStore((s) => s.sweepForm);
  const validate = useAppStore((s) => s.validate);
  const openTab = useAppStore((s) => s.openTab);
  const summary = useAppStore((s) => s.summary);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    seed();
  }, [seed]);

  const caseObj = project?.cases.find((c) => c.id === project.active_case_id);
  const eng = project?.config?.engine as { speed_rpm?: number } | undefined;
  const speed = Number(caseObj?.speed_rpm ?? form.speedRpm ?? eng?.speed_rpm ?? 2000);
  const o2 = Number(caseObj?.mdot_o2_g_s ?? form.mdotO2 ?? 13);
  const mode = form.singleMode;
  const busy = simState === 'Running';

  const run = async () => {
    setErr(null);
    try {
      const ok = await validate();
      if (!ok) {
        setErr('Fix validation errors in Properties before running.');
        return;
      }
      const job = await api.runSingle({
        mode,
        speed_rpm: speed,
        mdot_o2_g_s: o2,
      });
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
            if (st === 'Complete' || st === 'Warning') openTab('plots');
          }
        });
      }, 1000);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  };

  const fieldStyle: CSSProperties = {
    display: 'grid',
    gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))',
    gap: '0.75rem',
    marginBottom: '0.85rem',
    alignItems: 'end',
  };

  const perf = (summary?.performance ?? {}) as Record<string, number>;

  return (
    <div>
      <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center', marginBottom: '0.5rem' }}>
        <h2 style={{ margin: 0, fontSize: '1.1rem', flex: 1 }}>Single-case run</h2>
        <Button
          size="sm"
          kind="primary"
          className="npl-run-btn"
          disabled={busy}
          onClick={() => void run()}
        >
          {busy ? 'Running…' : 'Run case'}
        </Button>
      </div>
      <p style={{ color: 'var(--npl-muted)', fontSize: '0.85rem', marginTop: 0 }}>
        One operating point (speed + O₂ load). Max cycles and CA step come from{' '}
        <strong>Model explorer → Solver settings</strong>. Results go to{' '}
        <code>results/ui_run/</code> and open in crank-angle plots when finished.
      </p>
      <div style={fieldStyle}>
        <Select
          id="single-mode"
          labelText="Mode"
          size="sm"
          value={mode}
          onChange={(e) =>
            patchSweepForm({ singleMode: e.target.value as 'fired' | 'motored' })
          }
        >
          <SelectItem value="fired" text="Fired" />
          <SelectItem value="motored" text="Motored" />
        </Select>
        <NumberInput
          id="single-speed"
          label="Speed [rpm]"
          value={speed}
          step={100}
          size="sm"
          disableWheel
          onChange={(_e, { value }) => {
            if (value !== '' && value != null) {
              const v = Number(value);
              void patchCaseField('speed_rpm', v);
              void patchConfigPath('engine.speed_rpm', v);
              patchSweepForm({ speedRpm: v });
            }
          }}
        />
        <NumberInput
          id="single-o2"
          label="O₂ rate [g/s]"
          value={o2}
          step={0.5}
          min={0.1}
          size="sm"
          disableWheel
          onChange={(_e, { value }) => {
            if (value !== '' && value != null) {
              const v = Number(value);
              void patchCaseField('mdot_o2_g_s', v);
              patchSweepForm({ mdotO2: v });
            }
          }}
        />
      </div>
      {err && <p style={{ color: 'var(--npl-sev-error, #da1e28)' }}>{err}</p>}
      {summary?.exists && (
        <div className="npl-kpi-grid" style={{ marginTop: '0.75rem' }}>
          {[
            { label: 'Indicated power', value: perf.indicated_power_kW, unit: 'kW' },
            { label: 'IMEP', value: perf.IMEP_bar_mean, unit: 'bar' },
            { label: 'ηᵢ', value: perf.eta_indicated_thermal != null ? perf.eta_indicated_thermal * 100 : undefined, unit: '%' },
            { label: 'P_max', value: perf.P_peak_bar, unit: 'bar' },
          ].map((k) => (
            <div className="npl-kpi" key={k.label}>
              <label>{k.label}</label>
              <strong>
                {k.value == null || Number.isNaN(k.value) ? '—' : Number(k.value).toFixed(2)}{' '}
                <span style={{ fontSize: '0.75rem', fontWeight: 400 }}>{k.unit}</span>
              </strong>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function SchematicTab() {
  const setSelection = useAppStore((s) => s.setSelection);
  const nodes = [
    { id: 'thermo', label: 'IM / fill', x: 8, y: 20 },
    { id: 'pipes', label: 'Manifolds', x: 28, y: 20 },
    { id: 'condenser', label: 'Condenser', x: 72, y: 20 },
    { id: 'cylinder_1', label: 'Cyl 1', x: 20, y: 55 },
    { id: 'cylinder_2', label: 'Cyl 2', x: 40, y: 55 },
    { id: 'cylinder_3', label: 'Cyl 3', x: 60, y: 55 },
    { id: 'cylinder_4', label: 'Cyl 4', x: 80, y: 55 },
    { id: 'combustion', label: 'Combustion', x: 40, y: 82 },
    { id: 'valves', label: 'Valves', x: 15, y: 82 },
    { id: 'numerics', label: 'Solver', x: 70, y: 82 },
  ];

  return (
    <div>
      <h2 style={{ marginTop: 0, fontSize: '1.1rem' }}>System schematic</h2>
      <p style={{ color: 'var(--npl-muted)', fontSize: '0.85rem' }}>
        Click a node to load its properties. (Static SVG — React Flow not required for this version.)
      </p>
      <svg viewBox="0 0 100 100" width="100%" style={{ maxHeight: 420, background: 'var(--npl-panel)', border: '1px solid var(--npl-border)' }}>
        <line x1="12" y1="24" x2="70" y2="24" stroke="#8a3ffc" strokeWidth="0.4" opacity="0.5" />
        <line x1="75" y1="24" x2="12" y2="24" stroke="#0f62fe" strokeWidth="0.35" strokeDasharray="1 1" opacity="0.6" />
        {nodes.map((n) => (
          <g key={n.id} style={{ cursor: 'pointer' }} onClick={() => void setSelection(n.id)}>
            <rect
              x={n.x - 6}
              y={n.y - 4}
              width="12"
              height="8"
              rx="0.5"
              fill="#fff"
              stroke="var(--durham-purple)"
              strokeWidth="0.35"
            />
            <text x={n.x} y={n.y + 1} textAnchor="middle" fontSize="2.2" fill="#161616">
              {n.label}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}

export function ModelSetupTab() {
  const project = useAppStore((s) => s.project);
  return (
    <div>
      <h2 style={{ marginTop: 0, fontSize: '1.1rem' }}>Model setup</h2>
      <p>Active case and configuration overview. Edit values in the Properties inspector.</p>
      <pre
        style={{
          fontSize: '0.75rem',
          background: 'var(--npl-panel)',
          border: '1px solid var(--npl-border)',
          padding: '0.75rem',
          overflow: 'auto',
          maxHeight: 480,
        }}
      >
        {JSON.stringify(
          {
            name: project?.name,
            active_case_id: project?.active_case_id,
            cases: project?.cases,
            engine: project?.config?.engine,
            geometry: project?.config?.geometry,
            numerics: project?.config?.numerics,
          },
          null,
          2,
        )}
      </pre>
    </div>
  );
}

export function PlotsTab() {
  const summary = useAppStore((s) => s.summary);
  return (
    <CyclePlotsPanel
      reloadKey={summary}
      caption={
        <p style={{ color: 'var(--npl-muted)', fontSize: '0.85rem', margin: 0 }}>
          Results: <code>{String(summary?.out_dir ?? '—')}</code>. Last cycle, ordered by crank
          angle.
        </p>
      }
    />
  );
}

export function BalancesTab() {
  const summary = useAppStore((s) => s.summary);
  const refreshSummary = useAppStore((s) => s.refreshSummary);
  const openTab = useAppStore((s) => s.openTab);
  const [kind, setKind] = useState<'energy' | 'mass'>('energy');
  const [data, setData] = useState<Awaited<ReturnType<typeof api.balances>> | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const apply = (bal: Awaited<ReturnType<typeof api.balances>>, outDir: string) => {
        if (cancelled) return;
        setData({ ...bal, out_dir: bal.out_dir || outDir, exists: bal.exists ?? true });
        setErr(null);
      };

      // Prefer balances already attached to summary (same refresh as KPIs)
      const embedded = (summary as { balances?: Awaited<ReturnType<typeof api.balances>> } | null)
        ?.balances;
      if (embedded?.energy || embedded?.mass) {
        apply(
          {
            out_dir: String(summary?.out_dir ?? 'results/ui_run'),
            exists: Boolean(summary?.exists),
            ...embedded,
          },
          String(summary?.out_dir ?? 'results/ui_run'),
        );
        return;
      }

      // Prefer relative results/… paths (absolute Windows paths are brittle in query strings)
      const rawOut = summary?.out_dir ? String(summary.out_dir) : '';
      const relMatch = rawOut.replace(/\\/g, '/').match(/(results\/[\w./-]+)$/);
      const candidates = [
        relMatch?.[1],
        'results/ui_run',
        undefined, // server default / last_results_dir
      ].filter((v, i, a) => a.indexOf(v) === i);

      let lastError: string | null = null;
      for (const outDir of candidates) {
        try {
          const bal = await api.balances(outDir);
          if (bal?.energy || bal?.mass) {
            apply(bal, outDir ?? 'results/ui_run');
            return;
          }
        } catch (e) {
          lastError = e instanceof Error ? e.message : String(e);
        }
      }

      if (!cancelled) {
        setErr(
          lastError === 'Not Found'
            ? 'Balances API route missing — restart the FastAPI server (python -m noble_loop.api.cli --port 8000).'
            : lastError,
        );
        setData(null);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [summary]);

  if (err) {
    return (
      <div style={{ display: 'grid', gap: '0.75rem' }}>
        <p style={{ color: 'var(--npl-muted)', margin: 0 }}>
          No balance data yet. Files live under <code>results/ui_run</code> after a fired export.
          If the error is <code>Not Found</code>, restart the API so{' '}
          <code>/api/results/balances</code> is registered.
        </p>
        <p style={{ color: 'var(--npl-muted)', fontSize: '0.8rem', margin: 0 }}>{err}</p>
        <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
          <Button
            size="sm"
            kind="tertiary"
            onClick={() => {
              void refreshSummary();
            }}
          >
            Refresh results
          </Button>
          <Button size="sm" kind="primary" className="npl-run-btn" onClick={() => openTab('single')}>
            Single-case run
          </Button>
        </div>
      </div>
    );
  }
  if (!data) {
    return <p style={{ color: 'var(--npl-muted)' }}>Loading mass &amp; energy balances…</p>;
  }

  const ledger = (data.energy?.ledger ?? {}) as Record<string, number>;
  const massLast = ((data.mass?.summary as { last_cycle?: Record<string, number> } | undefined)
    ?.last_cycle ?? {}) as Record<string, number>;
  const massSummary = (data.mass?.summary ?? {}) as Record<string, number>;
  const massFlow = (data.mass?.mass_flow ?? {}) as Record<string, number>;
  const hasEnergy = Boolean(data.energy?.sankey?.links?.length);
  const hasMass = Boolean(data.mass?.sankey?.links?.length);
  // Prefer a view that has links when the selected kind is empty
  const view: 'energy' | 'mass' =
    kind === 'energy' && !hasEnergy && hasMass
      ? 'mass'
      : kind === 'mass' && !hasMass && hasEnergy
        ? 'energy'
        : kind;
  const sankey: SankeyPayload | undefined =
    view === 'energy' ? data.energy?.sankey : data.mass?.sankey;

  const energyRows: { label: string; value: string }[] = [
    { label: 'Fuel chemical (LHV)', value: formatEnergyJ(ledger.Q_fuel_J) },
    { label: 'Heat released', value: formatEnergyJ(ledger.Q_released_J) },
    { label: 'Incomplete combustion', value: formatEnergyJ(ledger.Q_incomplete_J) },
    { label: 'Indicated work', value: formatEnergyJ(ledger.W_indicated_J) },
    { label: 'Cylinder wall heat', value: formatEnergyJ(ledger.Q_wall_loss_J) },
    {
      label: 'Condenser (latent est.)',
      value: formatEnergyJ(ledger.Q_condenser_latent_est_J),
    },
    { label: 'Inventory ΔU (allocated)', value: formatEnergyJ(ledger.dU_alloc_J) },
    { label: 'Other / bookkeeping', value: formatEnergyJ(ledger.Q_other_J) },
    { label: 'Unresolved total (sum)', value: formatEnergyJ(ledger.Q_unresolved_J) },
    { label: 'Closed-cycle work', value: formatEnergyJ(ledger.W_closed_J) },
    { label: 'Pumping work (signed)', value: formatEnergyJ(ledger.W_pumping_J) },
    { label: 'Friction', value: formatEnergyJ(ledger.W_friction_J) },
    { label: 'Brake work', value: formatEnergyJ(ledger.W_brake_J) },
    { label: 'Electric output', value: formatEnergyJ(ledger.W_electric_J) },
    { label: 'ΔU measured', value: formatEnergyJ(ledger.dU_J) },
    { label: 'H inject (absolute)', value: formatEnergyJ(ledger.H_inject_J) },
    { label: 'H condensate (absolute)', value: formatEnergyJ(ledger.H_condensate_J) },
    { label: 'Cycle energy residual', value: formatEnergyJ(ledger.energy_residual_J) },
    {
      label: 'ηᵢ',
      value:
        ledger.eta_indicated_thermal != null
          ? `${(Number(ledger.eta_indicated_thermal) * 100).toFixed(2)} %`
          : '—',
    },
    {
      label: 'η_b',
      value:
        ledger.eta_brake_thermal != null
          ? `${(Number(ledger.eta_brake_thermal) * 100).toFixed(2)} %`
          : '—',
    },
  ];

  const massRows: { label: string; value: string }[] = [
    {
      label: 'Total system mass',
      value: formatMassKg(massSummary.m_system_end_last_kg),
    },
    { label: 'System mass in', value: formatMassKg(massFlow.system_mass_in_kg ?? massLast.mass_in_kg) },
    { label: 'H₂ inject', value: formatMassKg(massLast.h2_in_kg) },
    { label: 'O₂ inject', value: formatMassKg(massLast.o2_in_kg) },
    {
      label: 'Condensate out',
      value: formatMassKg(massFlow.system_mass_out_kg ?? massLast.condensate_out_kg),
    },
    { label: 'Fuel burned', value: formatMassKg(massLast.fuel_burned_kg) },
    { label: 'H₂O from combustion', value: formatMassKg(massLast.h2o_from_combustion_kg) },
    { label: 'Inventory Δ', value: formatMassKg(massLast.inventory_delta_kg) },
    { label: 'Mass residual', value: formatMassKg(massLast.mass_residual_kg) },
    { label: 'H₂ balance', value: formatMassKg(massLast.h2_balance_kg) },
    { label: 'O₂ balance', value: formatMassKg(massLast.o2_balance_kg) },
    { label: 'H₂O balance', value: formatMassKg(massLast.h2o_balance_kg) },
    {
      label: 'Valve intake Σ',
      value: formatMassKg(massFlow.valve_intake_sum_kg),
    },
    {
      label: 'Valve exhaust Σ',
      value: formatMassKg(massFlow.valve_exhaust_sum_kg),
    },
  ];

  return (
    <div style={{ display: 'grid', gap: '0.85rem' }}>
      <p style={{ color: 'var(--npl-muted)', fontSize: '0.85rem', margin: 0 }}>
        Last-cycle mass and energy balances for <code>{String(data.out_dir)}</code>. Sankey
        widths are proportional to flow; hover a link for the numeric value. Heat released
        splits to indicated work, cylinder wall heat (Woschni), condenser latent estimate,
        inventory ΔU, and residual other.
      </p>
      <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', alignItems: 'center' }}>
        <Button
          size="sm"
          kind={kind === 'energy' ? 'primary' : 'tertiary'}
          disabled={!hasEnergy}
          onClick={() => setKind('energy')}
        >
          Energy Sankey
        </Button>
        <Button
          size="sm"
          kind={kind === 'mass' ? 'primary' : 'tertiary'}
          disabled={!hasMass}
          onClick={() => setKind('mass')}
        >
          Mass Sankey
        </Button>
      </div>

      {sankey?.links?.length ? (
        <PlotContainer
          chartId={sankey.chart_id}
          title={sankey.title ?? (view === 'energy' ? 'Energy balance' : 'Mass balance')}
          height={FIG_HEIGHT_SANKEY}
          styleTraces={false}
          requireAxisTitles={false}
          data={[sankeyTrace(sankey) as never]}
          layout={{
            font: { size: 12, family: 'Times New Roman, Times, serif' },
            margin: { l: 24, r: 24, t: 12, b: 24 },
            xaxis: { visible: false },
            yaxis: { visible: false },
            annotations: [
              {
                text: `Values in ${sankey.unit_display ?? sankey.unit ?? ''}`,
                xref: 'paper',
                yref: 'paper',
                x: 0,
                y: 1.08,
                showarrow: false,
                font: { size: 11, color: '#555555' },
              },
            ],
          }}
        />
      ) : (
        <p style={{ color: 'var(--npl-muted)' }}>No Sankey links for this view.</p>
      )}

      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))',
          gap: '0.5rem',
        }}
      >
        {(view === 'energy' ? energyRows : massRows).map((r) => (
          <div
            key={r.label}
            style={{
              border: '1px solid var(--npl-border)',
              padding: '0.45rem 0.6rem',
              borderRadius: 2,
            }}
          >
            <div style={{ fontSize: '0.72rem', color: 'var(--npl-muted)' }}>{r.label}</div>
            <div style={{ fontWeight: 600, fontSize: '0.95rem' }}>{r.value}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

export { ParameterSweepTab as SweepTab, ParameterSweepTab as SweepHubTab } from './ParameterSweepTab';

export function DurationMapTab() {
  const [err, setErr] = useState<string | null>(null);
  const [map, setMap] = useState<{
    X_O2_dry: number[];
    X_H2O_wet: number[];
    flame_speed_m_per_s: (number | null)[][];
    burn_duration_deg: (number | null)[][];
    SOC_deg_aTDC: number;
  } | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const data = await api.durationMap(-10);
        if (!cancelled) {
          setMap(data);
          setErr(null);
        }
      } catch (e) {
        if (!cancelled) setErr(e instanceof Error ? e.message : String(e));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  if (err) return <p style={{ color: 'var(--npl-muted)' }}>{err}</p>;
  if (!map) return <p style={{ color: 'var(--npl-muted)' }}>Loading duration map…</p>;

  return (
    <div style={{ display: 'grid', gap: '0.75rem' }}>
      <h2 style={{ marginTop: 0, fontSize: '1.1rem' }}>
        Wiebe burn duration on laminar flame-speed axes
      </h2>
      <p style={{ color: 'var(--npl-muted)', fontSize: '0.85rem' }}>
        Same mixture grid as the offline S_L table (dry X_O₂ × wet X_H₂O). Duration uses
        hydrogen-scaled Wiebe at SOC={map.SOC_deg_aTDC}° aTDC. White isolines on the left
        panel are Δθ_b [degCA].
      </p>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
        <PlotContainer
          chartId="NL-CH-23"
          title="Laminar flame speed with burn-duration isolines"
          styleTraces={false}
          data={[
            styleContourTrace(
              {
                x: map.X_O2_dry,
                y: map.X_H2O_wet,
                z: map.flame_speed_m_per_s,
                type: 'contour',
                colorscale: 'Viridis',
                colorbar: { title: { text: 'S_L [m/s]' } },
                contours: { showlines: true },
                name: 'S_L',
                line: { width: 0.4, color: 'rgba(0,0,0,0.25)' },
              },
              'S_L [m/s]',
            ),
            {
              x: map.X_O2_dry,
              y: map.X_H2O_wet,
              z: map.burn_duration_deg,
              type: 'contour',
              showscale: false,
              contours: { coloring: 'none', showlines: true },
              line: { color: 'white', width: 1.4 },
              name: 'Δθ_b',
            },
          ]}
          layout={{
            xaxis: {
              ...baseAxis('Dry mole fraction X_O₂ [–]'),
              title: axisTitle('Dry mole fraction X_O₂ [–]') as never,
            },
            yaxis: {
              ...baseAxis('Wet mole fraction X_H₂O [–]'),
              title: axisTitle('Wet mole fraction X_H₂O [–]') as never,
            },
            showlegend: true,
            margin: { t: 56, r: 88, b: 72, l: 80 },
          }}
          height={FIG_HEIGHT_MAP}
        />
        <PlotContainer
          chartId="NL-CH-23"
          title="Wiebe burn duration Δθ_b"
          styleTraces={false}
          data={[
            styleContourTrace(
              {
                x: map.X_O2_dry,
                y: map.X_H2O_wet,
                z: map.burn_duration_deg,
                type: 'contour',
                colorscale: 'Magma',
                colorbar: { title: { text: 'Δθ_b [degCA]' } },
                contours: { showlines: true },
                name: 'Δθ_b',
                line: { width: 0.4, color: 'rgba(0,0,0,0.25)' },
              },
              'Δθ_b [degCA]',
            ),
          ]}
          layout={{
            xaxis: {
              ...baseAxis('Dry mole fraction X_O₂ [–]'),
              title: axisTitle('Dry mole fraction X_O₂ [–]') as never,
            },
            yaxis: {
              ...baseAxis('Wet mole fraction X_H₂O [–]'),
              title: axisTitle('Wet mole fraction X_H₂O [–]') as never,
            },
            showlegend: false,
            margin: { t: 48, r: 88, b: 72, l: 80 },
          }}
          height={FIG_HEIGHT_MAP}
        />
      </div>
    </div>
  );
}

export function ComparisonTab() {
  return (
    <div>
      <h2 style={{ marginTop: 0, fontSize: '1.1rem' }}>Results comparison</h2>
      <p style={{ color: 'var(--npl-muted)' }}>
        Side-by-side case comparison is not implemented yet. Use Parameter sweeps and the map
        point <strong>CA plots</strong> buttons to inspect individual operating points.
      </p>
    </div>
  );
}

export function SweepPointDetailTab() {
  const detail = useAppStore((s) => s.sweepPointDetail);

  if (!detail) {
    return (
      <p style={{ color: 'var(--npl-muted)' }}>
        No sweep point selected. Click a row in the sweep summary table.
      </p>
    );
  }

  const row = detail.row;
  const speed = Number(row?.speed_rpm ?? 0);
  const o2 = Number(row?.mdot_o2_g_s ?? 0);
  const spark = row?.spark_timing_deg_aTDC != null ? Number(row.spark_timing_deg_aTDC) : null;

  return (
    <div style={{ display: 'grid', gap: '0.75rem' }}>
      <h2 style={{ marginTop: 0, fontSize: '1.1rem' }}>
        Sweep point detail — {speed} rpm, {o2.toFixed(1)} g/s O₂
        {spark != null ? `, spark ${spark.toFixed(1)}° aTDC` : ''}
      </h2>
      <CyclePlotsPanel
        outDir={detail.outDir}
        reloadKey={detail.outDir}
        caption={
          <p style={{ color: 'var(--npl-muted)', fontSize: '0.85rem', margin: 0 }}>
            Crank-angle resolved data for the selected sweep point. Results dir:{' '}
            <code>{detail.outDir}</code>
          </p>
        }
      />
    </div>
  );
}
