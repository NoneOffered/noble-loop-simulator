/** Modal: optimisation sample KPIs + on-demand crank-angle plots. */

import { useEffect, useState } from 'react';
import { Button, InlineNotification, Modal, Tag } from '@carbon/react';
import { api, type JobRecord } from '../api/client';
import { CyclePlotsPanel } from './CyclePlotsPanel';

function fmt(v: unknown, digits = 3): string {
  if (v == null || v === '') return '—';
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  return n.toFixed(digits);
}

function fmtPct(v: unknown): string {
  if (v == null) return '—';
  const n = Number(v);
  if (!Number.isFinite(n)) return '—';
  return `${(n * 100).toFixed(1)}%`;
}

type Props = {
  open: boolean;
  studyId: string;
  sample: Record<string, unknown> | null;
  decisionLabels?: Record<string, string>;
  onClose: () => void;
  waitJob: (job: JobRecord) => Promise<JobRecord>;
};

export function SampleCaseDetailModal({
  open,
  studyId,
  sample,
  decisionLabels = {},
  onClose,
  waitJob,
}: Props) {
  const [outDir, setOutDir] = useState<string | null>(null);
  const [available, setAvailable] = useState(false);
  const [fromCache, setFromCache] = useState(false);
  const [caBusy, setCaBusy] = useState(false);
  const [caMsg, setCaMsg] = useState<string | null>(null);
  const [caErr, setCaErr] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);

  const caseId = sample ? String(sample.case_id ?? '') : '';

  useEffect(() => {
    if (!open || !studyId || !caseId) return;
    let cancelled = false;
    setOutDir(null);
    setAvailable(false);
    setFromCache(false);
    setCaMsg(null);
    setCaErr(null);
    setCaBusy(true);
    void (async () => {
      try {
        const st = await api.optGetSample(studyId, caseId);
        if (cancelled) return;
        setOutDir(st.out_dir);
        setAvailable(st.available);
        setFromCache(st.from_cache);
        if (st.available) {
          setCaMsg('Cached crank-angle traces ready.');
          setReloadKey((k) => k + 1);
        } else {
          setCaMsg(
            'Sampling stores KPIs only. Load crank-angle traces to re-simulate this case once (cached afterward).',
          );
        }
      } catch (e) {
        if (!cancelled) setCaErr(e instanceof Error ? e.message : String(e));
      } finally {
        if (!cancelled) setCaBusy(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [open, studyId, caseId]);

  const loadTraces = async (force = false) => {
    if (!studyId || !caseId) return;
    setCaBusy(true);
    setCaErr(null);
    setCaMsg(force ? 'Re-simulating crank-angle traces…' : 'Loading crank-angle traces…');
    try {
      const res = await api.optSampleCycleTraces(studyId, caseId, { force });
      setOutDir(res.out_dir);
      if (res.job) {
        setCaMsg('Re-simulating this case for crank-angle traces…');
        const finished = await waitJob(res.job);
        const result = (finished.result ?? {}) as Record<string, unknown>;
        const dir = String(result.out_dir ?? res.out_dir);
        setOutDir(dir);
        setAvailable(Boolean(result.available ?? true));
        setFromCache(Boolean(result.from_cache));
        setCaMsg(String(result.message ?? res.message ?? 'Crank-angle traces ready.'));
        setReloadKey((k) => k + 1);
      } else {
        setAvailable(Boolean(res.available));
        setFromCache(Boolean(res.from_cache));
        setCaMsg(res.message ?? 'Crank-angle traces ready.');
        if (res.available) setReloadKey((k) => k + 1);
      }
    } catch (e) {
      setCaErr(e instanceof Error ? e.message : String(e));
    } finally {
      setCaBusy(false);
    }
  };

  if (!sample) return null;

  const decision = (sample.decision as Record<string, number> | undefined) ?? {};
  const outputs = (sample.outputs as Record<string, number> | undefined) ?? {};
  const margins = (sample.constraint_margins as Record<string, number> | undefined) ?? {};
  const cvals = (sample.constraint_values as Record<string, number> | undefined) ?? {};
  const status = String(sample.status ?? '—');
  const error = String(sample.error ?? '');

  return (
    <Modal
      open={open}
      onRequestClose={onClose}
      modalHeading={`Sample ${caseId.slice(0, 22)}${caseId.length > 22 ? '…' : ''}`}
      passiveModal
      size="lg"
      className="npl-opt__sample-modal"
    >
      <div className="npl-opt__sample-detail">
        <div className="npl-opt__sample-meta">
          <Tag type="blue" size="sm">
            {status}
          </Tag>
          <span>
            N = {fmt(sample.speed_rpm, 0)} rpm · load = {fmt(sample.load_value, 2)} g/cycle O₂
          </span>
          {sample.limiting_constraint ? (
            <span>Limiting: {String(sample.limiting_constraint)}</span>
          ) : null}
          {sample.cached ? (
            <Tag type="cool-gray" size="sm">
              KPI cached
            </Tag>
          ) : null}
        </div>

        {error ? (
          <InlineNotification kind="error" title="Case error" subtitle={error} lowContrast hideCloseButton />
        ) : null}
        {sample.status_reason ? (
          <p className="npl-opt__field-note">Reason: {String(sample.status_reason)}</p>
        ) : null}

        <h4 className="npl-opt__sample-h">Decision variables</h4>
        <div className="npl-opt__scroll">
          <table className="npl-data-table">
            <thead>
              <tr>
                <th>Variable</th>
                <th>Value</th>
              </tr>
            </thead>
            <tbody>
              {Object.keys(decision).length === 0 ? (
                <tr>
                  <td colSpan={2}>—</td>
                </tr>
              ) : (
                Object.entries(decision).map(([k, v]) => (
                  <tr key={k}>
                    <td>{decisionLabels[k] ?? k}</td>
                    <td>{fmt(v, k === 'system_pressure_bar' ? 2 : 1)}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        <h4 className="npl-opt__sample-h">KPIs</h4>
        <div className="npl-kpi-grid">
          <div className="npl-kpi">
            <label>η_brake</label>
            <strong>{fmtPct(outputs.eta_brake_thermal)}</strong>
          </div>
          <div className="npl-kpi">
            <label>P_peak [bar]</label>
            <strong>{fmt(outputs.P_peak_bar, 1)}</strong>
          </div>
          <div className="npl-kpi">
            <label>max dP/dθ</label>
            <strong>{fmt(outputs.dP_dtheta_max_bar_per_deg, 2)}</strong>
          </div>
          <div className="npl-kpi">
            <label>I_max</label>
            <strong>{fmt(outputs.I_max, 3)}</strong>
          </div>
          <div className="npl-kpi">
            <label>BSFC</label>
            <strong>{fmt(outputs.BSFC_g_per_kWh, 1)}</strong>
          </div>
          <div className="npl-kpi">
            <label>IMEP [bar]</label>
            <strong>{fmt(outputs.IMEP_bar_mean, 2)}</strong>
          </div>
        </div>
        {Object.keys(outputs).length > 0 ? (
          <details className="npl-opt__sample-all">
            <summary>All outputs</summary>
            <div className="npl-opt__scroll">
              <table className="npl-data-table">
                <thead>
                  <tr>
                    <th>Metric</th>
                    <th>Value</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(outputs)
                    .sort(([a], [b]) => a.localeCompare(b))
                    .map(([k, v]) => (
                      <tr key={k}>
                        <td>
                          <code>{k}</code>
                        </td>
                        <td>{fmt(v, 4)}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </details>
        ) : null}

        {(Object.keys(cvals).length > 0 || Object.keys(margins).length > 0) && (
          <>
            <h4 className="npl-opt__sample-h">Constraints</h4>
            <div className="npl-opt__scroll">
              <table className="npl-data-table">
                <thead>
                  <tr>
                    <th>Constraint</th>
                    <th>Value</th>
                    <th>Margin</th>
                  </tr>
                </thead>
                <tbody>
                  {[...new Set([...Object.keys(cvals), ...Object.keys(margins)])].map((k) => (
                    <tr key={k}>
                      <td>
                        <code>{k}</code>
                      </td>
                      <td>{fmt(cvals[k], 3)}</td>
                      <td>{fmt(margins[k], 3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}

        <h4 className="npl-opt__sample-h">Crank-angle results</h4>
        {caErr ? (
          <InlineNotification kind="error" title="CA traces" subtitle={caErr} lowContrast hideCloseButton />
        ) : null}
        {caMsg ? <p className="npl-opt__field-note">{caMsg}</p> : null}
        <div className="npl-opt__sample-ca-actions">
          <Button
            size="sm"
            kind="primary"
            disabled={caBusy || !caseId || available}
            onClick={() => void loadTraces(false)}
          >
            Load crank-angle traces
          </Button>
          <Button size="sm" kind="ghost" disabled={caBusy || !caseId} onClick={() => void loadTraces(true)}>
            Re-simulate CA
          </Button>
        </div>
        {caBusy ? (
          <p className="npl-opt__field-note">Working… this may take as long as one engine case.</p>
        ) : null}
        {available && outDir && !caBusy ? (
          <CyclePlotsPanel
            outDir={outDir}
            reloadKey={`${outDir}:${reloadKey}`}
            caption={
              <p className="npl-opt__field-note" style={{ margin: 0 }}>
                Results dir: <code>{outDir}</code>
                {fromCache ? ' (cached)' : ''}
              </p>
            }
          />
        ) : null}
      </div>
    </Modal>
  );
}
