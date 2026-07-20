import { useAppStore } from '../store/appStore';

const VERSION = '0.2.0';

export function StatusBar() {
  const project = useAppStore((s) => s.project);
  const simState = useAppStore((s) => s.simState);
  const job = useAppStore((s) => s.job);

  const caseName =
    project?.cases.find((c) => c.id === project.active_case_id)?.name ?? '—';

  return (
    <footer className="area-status npl-status-bar" role="status">
      <span>Case: {caseName}</span>
      <span>Solver: {simState}</span>
      <span>
        Progress:{' '}
        {job && simState === 'Running' ? `${(job.progress * 100).toFixed(0)}%` : '—'}
      </span>
      <span>
        Elapsed:{' '}
        {job?.elapsed_s != null
          ? `${job.elapsed_s.toFixed(1)} s`
          : job?.started_at && simState === 'Running'
            ? '…'
            : '—'}
      </span>
      <span>Units: {project?.units ?? 'SI'}</span>
      <span style={{ marginLeft: 'auto' }}>v{VERSION}</span>
    </footer>
  );
}
