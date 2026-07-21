import {
  axisColumn,
  axisTitle,
  finiteNumber,
  formatAxisValue,
  sweepCyclesLabel,
  sweepRowConverged,
  sweepSummaryStats,
  type SweepAxisId,
} from '../charts/parameterSweep';

function fmtNum(raw: unknown, digits = 2): string {
  const n = finiteNumber(raw);
  if (n == null) return '—';
  return n.toFixed(digits);
}

export function SweepSummaryTable({
  rows,
  xAxis,
  seriesEnabled,
  seriesAxis,
}: {
  rows: Record<string, unknown>[];
  xAxis: SweepAxisId;
  seriesEnabled: boolean;
  seriesAxis: SweepAxisId;
}) {
  const stats = sweepSummaryStats(rows);
  const xCol = axisColumn(xAxis);
  const xLabel = axisTitle(xAxis);
  const showSeries =
    seriesEnabled && rows.some((r) => finiteNumber(r.series_value) != null);
  const seriesLabel = showSeries ? axisTitle(seriesAxis) : null;
  const seriesCol = showSeries ? axisColumn(seriesAxis) : null;

  const sorted = [...rows].sort((a, b) => {
    const sx = finiteNumber(a[xCol]) ?? finiteNumber(a.x_value) ?? 0;
    const bx = finiteNumber(b[xCol]) ?? finiteNumber(b.x_value) ?? 0;
    if (sx !== bx) return sx - bx;
    if (!showSeries) return 0;
    return (finiteNumber(a.series_value) ?? 0) - (finiteNumber(b.series_value) ?? 0);
  });

  const cycleRange =
    stats.minCycles != null && stats.maxCycles != null
      ? stats.minCycles === stats.maxCycles
        ? `${Math.round(stats.minCycles)}`
        : `${Math.round(stats.minCycles)}–${Math.round(stats.maxCycles)}`
      : null;

  return (
    <div className="npl-sweep-summary">
      <div className="npl-sweep-summary__head">
        <h3 style={{ margin: 0, fontSize: '0.95rem' }}>Sweep summary</h3>
        <p style={{ margin: '0.25rem 0 0', color: 'var(--npl-muted)', fontSize: '0.8rem' }}>
          {stats.total} point{stats.total === 1 ? '' : 's'} · {stats.converged} converged
          {stats.failed > 0 ? ` · ${stats.failed} not converged` : ''}
          {cycleRange != null && stats.converged > 0
            ? ` · cycles to converge: ${cycleRange}`
            : ''}
          {stats.medianCycles != null && stats.converged > 1
            ? ` (median ${Math.round(stats.medianCycles)})`
            : ''}
        </p>
      </div>
      <div className="npl-sweep-summary__scroll">
        <table className="npl-data-table">
          <thead>
            <tr>
              <th>#</th>
              <th>{xLabel}</th>
              {showSeries && seriesLabel ? <th>{seriesLabel}</th> : null}
              <th>Converged</th>
              <th>Cycles</th>
              <th>P_ind [kW]</th>
              <th>IMEP [bar]</th>
              <th>Error</th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((row, i) => {
              const conv = sweepRowConverged(row);
              const err = String(row.error ?? '').trim();
              const xRaw = row[xCol] ?? row.x_value;
              const sRaw = showSeries && seriesCol ? row[seriesCol] ?? row.series_value : null;
              return (
                <tr key={i} className={conv ? '' : 'npl-sweep-summary__warn'}>
                  <td>{i + 1}</td>
                  <td>{formatAxisValue(xAxis, xRaw)}</td>
                  {showSeries && seriesLabel ? (
                    <td>
                      {sRaw != null ? formatAxisValue(seriesAxis, sRaw) : '—'}
                    </td>
                  ) : null}
                  <td className={conv ? 'npl-sweep-summary__ok' : 'npl-sev-warning'}>
                    {conv ? 'Yes' : 'No'}
                  </td>
                  <td title={conv ? 'Cycles until convergence' : 'Cycles run (did not converge)'}>
                    {sweepCyclesLabel(row)}
                  </td>
                  <td>{fmtNum(row.indicated_power_kW, 2)}</td>
                  <td>{fmtNum(row.IMEP_bar_mean, 3)}</td>
                  <td className={err ? 'npl-sev-error' : ''}>{err || '—'}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
