/** Paginated sample browser — keeps 20k-row tables off the main Optimisation page. */

import { useEffect, useMemo, useState } from 'react';
import { Button, Modal, Pagination, Search, Tag } from '@carbon/react';

const PAGE_SIZES = [50, 100, 250];

export type SampleStatusTag = {
  id: string;
  label: string;
  type: 'green' | 'red' | 'magenta' | 'purple' | 'warm-gray' | 'cool-gray' | 'blue' | 'cyan';
};

type DecisionCol = { key: string; label: string };

type Props = {
  open: boolean;
  onClose: () => void;
  samples: Record<string, unknown>[];
  decisionCols: DecisionCol[];
  loadMetricShort: string;
  statusTags: SampleStatusTag[];
  busy?: boolean;
  studyId: string;
  onOpenDetails: (sample: Record<string, unknown>) => void;
  onRerun: (caseId: string) => void;
  formatDecisionValue: (key: string, v: unknown) => string;
  num: (v: unknown, fallback?: number) => number;
};

export function SampleTableModal({
  open,
  onClose,
  samples,
  decisionCols,
  loadMetricShort,
  statusTags,
  busy = false,
  studyId,
  onOpenDetails,
  onRerun,
  formatDecisionValue,
  num,
}: Props) {
  const [search, setSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState<Set<string>>(() => new Set());
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(50);

  const statusCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const s of samples) {
      const st = String(s.status || 'pending');
      counts.set(st, (counts.get(st) ?? 0) + 1);
    }
    return counts;
  }, [samples]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return samples.filter((s) => {
      const st = String(s.status || '');
      if (statusFilter.size > 0 && !statusFilter.has(st)) return false;
      if (!q) return true;
      const outs = (s.outputs as Record<string, unknown> | undefined) ?? {};
      const dec = (s.decision as Record<string, unknown> | undefined) ?? {};
      const hay = [
        s.case_id,
        s.status,
        s.limiting_constraint,
        s.speed_rpm,
        s.load_value,
        s.error,
        s.status_reason,
        ...Object.entries(dec).flatMap(([k, v]) => [k, v]),
        ...Object.entries(outs).flatMap(([k, v]) => [k, v]),
      ]
        .map((x) => String(x ?? '').toLowerCase())
        .join(' ');
      return hay.includes(q);
    });
  }, [samples, search, statusFilter]);

  useEffect(() => {
    setPage(1);
  }, [search, statusFilter, pageSize, samples.length]);

  const pageCount = Math.max(1, Math.ceil(filtered.length / pageSize) || 1);
  const safePage = Math.min(page, pageCount);
  const pageRows = useMemo(() => {
    const start = (safePage - 1) * pageSize;
    return filtered.slice(start, start + pageSize);
  }, [filtered, safePage, pageSize]);

  const toggleStatus = (id: string) => {
    setStatusFilter((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  return (
    <Modal
      open={open}
      onRequestClose={onClose}
      modalHeading={`Samples (${samples.length.toLocaleString()})`}
      passiveModal
      size="lg"
      className="npl-opt__sample-table-modal"
    >
      <div className="npl-opt__sample-filters">
        <Search
          id="opt-sample-table-search"
          size="sm"
          labelText="Search samples"
          placeholder="Search case id, status, rpm, load, limiting constraint…"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          onClear={() => setSearch('')}
        />
        <div className="npl-opt__sample-filter-tags">
          {statusTags.map((tag) => {
            const count = statusCounts.get(tag.id) ?? 0;
            if (count === 0 && !statusFilter.has(tag.id)) return null;
            const active = statusFilter.size === 0 || statusFilter.has(tag.id);
            return (
              <Tag
                key={tag.id}
                type={tag.type}
                size="sm"
                filter={statusFilter.has(tag.id)}
                onClick={() => toggleStatus(tag.id)}
                onClose={() => toggleStatus(tag.id)}
                title={
                  statusFilter.has(tag.id)
                    ? `Remove ${tag.label} filter`
                    : `Filter to ${tag.label}`
                }
                style={{ opacity: active ? 1 : 0.45 }}
              >
                {tag.label} · {count}
              </Tag>
            );
          })}
          {statusFilter.size > 0 ? (
            <Button size="sm" kind="ghost" onClick={() => setStatusFilter(new Set())}>
              Clear status filters
            </Button>
          ) : null}
        </div>
        <div className="npl-opt__sample-filter-meta">
          Showing {filtered.length.toLocaleString()} of {samples.length.toLocaleString()} samples
          {statusFilter.size > 0 ? ` · status: ${[...statusFilter].join(', ')}` : ''}
          {search.trim() ? ` · text: “${search.trim()}”` : ''}
          {filtered.length > pageSize
            ? ` · page ${safePage}/${pageCount}`
            : ''}
        </div>
      </div>

      <div className="npl-opt__scroll npl-opt__scroll--modal">
        <table className="npl-data-table">
          <thead>
            <tr>
              <th>Case</th>
              <th>N [rpm]</th>
              <th>{loadMetricShort}</th>
              {decisionCols.map((col) => (
                <th key={col.key}>{col.label}</th>
              ))}
              <th>Status</th>
              <th>η_b</th>
              <th>P_peak</th>
              <th>Limiting</th>
              <th>Cached</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {pageRows.length === 0 ? (
              <tr>
                <td colSpan={8 + decisionCols.length}>
                  No samples match the current search / status tags.
                </td>
              </tr>
            ) : null}
            {pageRows.map((s) => {
              const outs = (s.outputs as Record<string, number> | undefined) ?? {};
              const dec = (s.decision as Record<string, number> | undefined) ?? {};
              const cid = String(s.case_id);
              return (
                <tr
                  key={cid}
                  className="npl-opt__sample-row"
                  onClick={() => onOpenDetails(s)}
                  title="View case details and crank-angle results"
                >
                  <td>
                    <code>{cid.slice(0, 18)}</code>
                  </td>
                  <td>{num(s.speed_rpm).toFixed(0)}</td>
                  <td>{num(s.load_value).toFixed(2)}</td>
                  {decisionCols.map((col) => (
                    <td key={col.key}>{formatDecisionValue(col.key, dec[col.key])}</td>
                  ))}
                  <td>{String(s.status)}</td>
                  <td>
                    {outs.eta_brake_thermal != null
                      ? `${(num(outs.eta_brake_thermal) * 100).toFixed(1)}%`
                      : '—'}
                  </td>
                  <td>{outs.P_peak_bar != null ? num(outs.P_peak_bar).toFixed(1) : '—'}</td>
                  <td>{String(s.limiting_constraint ?? '—')}</td>
                  <td>{s.cached ? 'yes' : ''}</td>
                  <td onClick={(e) => e.stopPropagation()}>
                    <Button
                      size="sm"
                      kind="ghost"
                      disabled={!studyId}
                      title="View KPIs and crank-angle plots"
                      onClick={() => onOpenDetails(s)}
                    >
                      Details
                    </Button>
                    <Button
                      size="sm"
                      kind="ghost"
                      disabled={busy || !studyId}
                      title="Cancel stuck Slurm task if running, reset, and re-run this case"
                      onClick={() => onRerun(cid)}
                    >
                      Re-run
                    </Button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {filtered.length > 0 ? (
        <Pagination
          className="npl-opt__sample-pagination"
          page={safePage}
          pageSize={pageSize}
          pageSizes={PAGE_SIZES}
          totalItems={filtered.length}
          onChange={({ page: nextPage, pageSize: nextSize }) => {
            setPage(nextPage);
            setPageSize(nextSize);
          }}
          size="sm"
        />
      ) : null}
    </Modal>
  );
}
