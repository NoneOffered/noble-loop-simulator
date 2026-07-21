/** Estimate remaining runtime from job progress / case counts. */

export function parseDoneTotal(text: string): { done: number; total: number } | null {
  const m = text.match(/\[(\d+)\s*\/\s*(\d+)\]/);
  if (!m) return null;
  const done = Number(m[1]);
  const total = Number(m[2]);
  if (!Number.isFinite(done) || !Number.isFinite(total) || total <= 0) return null;
  return { done, total };
}

export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '—';
  if (seconds < 90) return `~${Math.max(1, Math.round(seconds))} s`;
  if (seconds < 3600) {
    const m = Math.floor(seconds / 60);
    const s = Math.round(seconds % 60);
    return s >= 15 ? `~${m} min ${s} s` : `~${m} min`;
  }
  const h = Math.floor(seconds / 3600);
  const m = Math.round((seconds % 3600) / 60);
  return m > 0 ? `~${h} h ${m} min` : `~${h} h`;
}

export function estimateRemainingSeconds(opts: {
  progress: number;
  elapsed_s?: number | null;
  started_at?: string | null;
  done?: number | null;
  total?: number | null;
  /** Need this much elapsed before trusting the estimate. */
  minElapsed_s?: number;
}): number | null {
  const minElapsed = opts.minElapsed_s ?? 8;
  let elapsed = opts.elapsed_s ?? null;
  if ((elapsed == null || !Number.isFinite(elapsed)) && opts.started_at) {
    const t0 = Date.parse(opts.started_at);
    if (!Number.isNaN(t0)) elapsed = (Date.now() - t0) / 1000;
  }
  if (elapsed == null || !Number.isFinite(elapsed) || elapsed < minElapsed) return null;

  const done = opts.done;
  const total = opts.total;
  if (
    done != null &&
    total != null &&
    Number.isFinite(done) &&
    Number.isFinite(total) &&
    done > 0 &&
    total > done
  ) {
    return ((total - done) * elapsed) / done;
  }

  const p = Math.min(0.995, Math.max(0, Number(opts.progress) || 0));
  if (p < 0.05) return null;
  return elapsed * (1 / p - 1);
}

export function formatEta(remaining_s: number | null): string | null {
  if (remaining_s == null) return null;
  if (remaining_s < 5) return 'ETA < 5 s';
  return `ETA ${formatDuration(remaining_s)}`;
}

/** Short ETA label from job fields + optional latest `[done/total]` message. */
export function jobEtaLabel(
  job:
    | {
        state: string;
        progress: number;
        elapsed_s: number | null;
        started_at: string | null;
      }
    | null
    | undefined,
  latestMsg?: string | null,
): string | null {
  if (!job || job.state === 'complete' || job.state === 'failed' || job.state === 'cancelled') {
    return null;
  }
  const counts = latestMsg ? parseDoneTotal(latestMsg) : null;
  return formatEta(
    estimateRemainingSeconds({
      progress: job.progress ?? 0,
      elapsed_s: job.elapsed_s,
      started_at: job.started_at,
      done: counts?.done,
      total: counts?.total,
    }),
  );
}
