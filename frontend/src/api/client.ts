/** Typed API client for the Noble Power Loop FastAPI backend. */

const BASE = '';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail ?? JSON.stringify(body);
    } catch {
      /* ignore */
    }
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
  }
  return res.json() as Promise<T>;
}

export type SimState = 'Ready' | 'Running' | 'Complete' | 'Warning' | 'Failed' | 'Cancelled';

export interface ProjectDocument {
  format: string;
  format_version: number;
  name: string;
  description: string;
  units: string;
  config: Record<string, unknown>;
  cases: SimulationCase[];
  active_case_id: string | null;
  layout: LayoutState;
  last_results_dir: string | null;
  created_at: string;
  modified_at: string;
}

export interface SimulationCase {
  id: string;
  name: string;
  kind: string;
  mode: string;
  speed_rpm?: number | null;
  m_o2_g_cycle?: number | null;
  mdot_o2_g_s?: number | null;
  max_cycles?: number | null;
  ca_step_deg?: number | null;
}

export interface LayoutState {
  model_collapsed: boolean;
  properties_collapsed: boolean;
  diagnostics_collapsed: boolean;
  model_width_px: number;
  properties_width_px: number;
  diagnostics_height_px: number;
  theme: string;
  open_tabs: string[];
  active_tab: string;
}

export interface ProjectResponse {
  path: string | null;
  dirty: boolean;
  project: ProjectDocument;
}

export interface TreeNode {
  id: string;
  label: string;
  children?: TreeNode[];
}

export interface FieldDef {
  key: string;
  label: string;
  path: string;
  unit: string;
  type: string;
  options?: string[] | null;
  editable: boolean;
  advanced: boolean;
  description: string;
  min?: number | null;
  max?: number | null;
  step?: number | null;
  /** UI value = stored / scale; commit writes display × scale (e.g. 1e5 for bar↔Pa). */
  scale?: number | null;
}

export interface SectionDef {
  id: string;
  title: string;
  fields: FieldDef[];
}

export interface JobRecord {
  id: string;
  kind: string;
  state: string;
  progress: number;
  message: string;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  elapsed_s: number | null;
  result: Record<string, unknown> | null;
  error: string | null;
  logs: { time: string; severity: string; source: string; text: string }[];
}

export interface NtfyStatus {
  configured: boolean;
  enabled: boolean;
  disabled: boolean;
  source: string | null;
  url: string | null;
  topic: string | null;
  host: string | null;
  has_token: boolean;
  secrets_path: string;
  suggested_topic: string;
  suggested_url: string;
  secret_topic?: string;
  secret_url?: string;
  steps: { id: string; title: string; detail: string }[];
  app_links: { ios: string; android: string; web: string; docs: string };
}

export const api = {
  health: () => request<{ status: string; version: string }>('/api/health'),
  getProject: () => request<ProjectResponse>('/api/project/current'),
  getTree: () => request<TreeNode[]>('/api/project/tree'),
  patchProject: (body: Record<string, unknown>) =>
    request<ProjectResponse>('/api/project/current', {
      method: 'PATCH',
      body: JSON.stringify(body),
    }),
  saveProject: (path?: string | null) =>
    request<ProjectResponse>('/api/project/save', {
      method: 'POST',
      body: JSON.stringify({ path: path ?? null }),
    }),
  newProject: () =>
    request<ProjectResponse>('/api/project/new', {
      method: 'POST',
      body: JSON.stringify({ yaml_path: 'config/conventional_engine.yaml' }),
    }),
  openProject: (path: string) =>
    request<ProjectResponse>('/api/project/open', {
      method: 'POST',
      body: JSON.stringify({ path }),
    }),
  properties: (selectionId: string) =>
    request<{ selection_id: string; sections: SectionDef[]; hint?: string }>(
      `/api/model/properties/${encodeURIComponent(selectionId)}`,
    ),
  validate: (config_patch?: Record<string, unknown>) =>
    request<{ valid: boolean; errors: { path: string; message: string }[] }>(
      '/api/model/validate',
      { method: 'POST', body: JSON.stringify({ config_patch }) },
    ),
  status: () =>
    request<{
      state: SimState;
      any_running: boolean;
      latest: JobRecord | null;
      executor?: 'local' | 'hamilton';
    }>('/api/jobs/status'),
  getExecutor: () =>
    request<{
      executor: 'local' | 'hamilton';
      env_default: string;
      hint: string;
      max_workers?: number;
    }>('/api/jobs/executor'),
  setExecutor: (executor: 'local' | 'hamilton') =>
    request<{ executor: 'local' | 'hamilton' }>('/api/jobs/executor', {
      method: 'PUT',
      body: JSON.stringify({ executor }),
    }),
  ntfyStatus: () => request<NtfyStatus>('/api/notify/status'),
  ntfySave: (body: {
    url: string;
    token?: string | null;
    enable?: boolean;
    send_test?: boolean;
  }) =>
    request<{
      status: NtfyStatus;
      test: { ok: boolean; topic?: string; url?: string; error?: string | null } | null;
    }>('/api/notify/save', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  ntfySetEnabled: (enabled: boolean) =>
    request<NtfyStatus>('/api/notify/enabled', {
      method: 'PUT',
      body: JSON.stringify({ enabled }),
    }),
  ntfyTest: () =>
    request<{ ok: boolean; topic: string; url: string }>('/api/notify/test', {
      method: 'POST',
      body: '{}',
    }),
  ntfyClear: () => request<NtfyStatus>('/api/notify/config', { method: 'DELETE' }),
  cancelRunning: () =>
    request<JobRecord>('/api/jobs/cancel-running', { method: 'POST' }),
  cancelJob: (id: string) =>
    request<JobRecord>(`/api/jobs/${id}/cancel`, { method: 'POST' }),
  getJob: (id: string) => request<JobRecord>(`/api/jobs/${id}`),
  runSingle: (body: Record<string, unknown> = {}) =>
    request<JobRecord>('/api/jobs/run-single', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  runSweep: (body: Record<string, unknown>) =>
    request<JobRecord>('/api/jobs/run-sweep', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  summary: (out_dir?: string) =>
    request<Record<string, unknown>>(
      `/api/results/summary${out_dir ? `?out_dir=${encodeURIComponent(out_dir)}` : ''}`,
    ),
  cycleCsv: (out_dir?: string, columns?: string) => {
    const q = new URLSearchParams();
    if (out_dir) q.set('out_dir', out_dir);
    if (columns) q.set('columns', columns);
    const s = q.toString();
    return request<{ columns: string[]; n_rows: number; data: Record<string, unknown[]> }>(
      `/api/results/cycle.csv${s ? `?${s}` : ''}`,
    );
  },
  sweep: (kind: string) =>
    request<{ path: string; columns: string[]; n_rows: number; rows: Record<string, unknown>[] }>(
      `/api/results/sweep?kind=${encodeURIComponent(kind)}`,
    ),
  durationMap: (soc_deg = -10) =>
    request<{
      X_O2_dry: number[];
      X_H2O_wet: number[];
      flame_speed_m_per_s: (number | null)[][];
      burn_duration_deg: (number | null)[][];
      SOC_deg_aTDC: number;
      alpha: number;
    }>(`/api/results/duration-map?soc_deg=${soc_deg}`),
  cyclePlot: (cylinder_id = 1, out_dir?: string) => {
    const q = new URLSearchParams();
    q.set('cylinder_id', String(cylinder_id));
    if (out_dir) q.set('out_dir', out_dir);
    return request<{
      period_deg: number;
      cylinder_id: number;
      series: Record<string, { theta_deg: number[]; values: number[] }>;
      events: {
        angle_deg: number;
        label: string;
        kind: string;
        color: string;
      }[];
    }>(`/api/results/cycle-plot?${q.toString()}`);
  },
  balances: (out_dir?: string) =>
    request<{
      out_dir: string;
      exists: boolean;
      mass?: {
        summary?: Record<string, unknown>;
        mass_flow?: Record<string, unknown>;
        sankey?: {
          chart_id?: string;
          title?: string;
          unit?: string;
          unit_display?: string;
          scale?: number;
          nodes: { label: string; color?: string }[];
          links: {
            source: number;
            target: number;
            value: number;
            label?: string;
            color?: string;
          }[];
          totals?: Record<string, number | null>;
          notes?: Record<string, string>;
        };
      };
      energy?: {
        ledger?: Record<string, unknown>;
        sankey?: {
          chart_id?: string;
          title?: string;
          unit?: string;
          unit_display?: string;
          scale?: number;
          nodes: { label: string; color?: string }[];
          links: {
            source: number;
            target: number;
            value: number;
            label?: string;
            color?: string;
          }[];
          notes?: Record<string, string>;
        };
      };
    }>(`/api/results/balances${out_dir ? `?out_dir=${encodeURIComponent(out_dir)}` : ''}`),

  // --- Optimisation studies ---
  optCatalogue: () => request<Record<string, unknown>>('/api/optimisation/catalogue'),
  optListStudies: () =>
    request<{ studies: Record<string, unknown>[] }>('/api/optimisation/studies'),
  optCreateStudy: (body: { name?: string; description?: string; preset?: string } = {}) =>
    request<{ study: Record<string, unknown>; header: Record<string, unknown> }>(
      '/api/optimisation/studies',
      { method: 'POST', body: JSON.stringify(body) },
    ),
  optGetStudy: (id: string, opts: { view?: 'full' | 'lean' | 'maps' } = {}) => {
    const view = opts.view ?? 'lean';
    return request<{ study: Record<string, unknown>; header: Record<string, unknown> }>(
      `/api/optimisation/studies/${encodeURIComponent(id)}?view=${encodeURIComponent(view)}`,
    );
  },
  optDeleteStudy: (id: string) =>
    request<{ ok: boolean; study_id: string }>(
      `/api/optimisation/studies/${encodeURIComponent(id)}`,
      { method: 'DELETE' },
    ),
  optPatchStudy: (id: string, patch: Record<string, unknown>) =>
    request<{ study: Record<string, unknown>; header: Record<string, unknown> }>(
      `/api/optimisation/studies/${encodeURIComponent(id)}`,
      { method: 'PATCH', body: JSON.stringify({ patch }) },
    ),
  optPrepareSampling: (id: string) =>
    request<{
      study: Record<string, unknown>;
      header: Record<string, unknown>;
      plan: Record<string, unknown>;
    }>(`/api/optimisation/studies/${encodeURIComponent(id)}/prepare-sampling`, {
      method: 'POST',
      body: '{}',
    }),
  optClearCache: (id: string, opts: { resetSamples?: boolean; clearPlan?: boolean } = {}) =>
    request<{
      study: Record<string, unknown>;
      header: Record<string, unknown>;
      plan: Record<string, unknown>;
      cleared_files: number;
      samples_reset: number;
      samples_removed?: number;
      plan_cleared?: boolean;
      study_id: string;
    }>(`/api/optimisation/studies/${encodeURIComponent(id)}/clear-cache`, {
      method: 'POST',
      body: JSON.stringify({
        reset_samples: opts.resetSamples ?? true,
        clear_plan: opts.clearPlan ?? true,
      }),
    }),
  optRunSampling: (
    id: string,
    body: {
      use_mock?: boolean;
      max_cycles?: number | null;
      ca_step_deg?: number | null;
      n_workers?: number | null;
      case_ids?: string[] | null;
    } = {},
  ) =>
    request<JobRecord>(`/api/optimisation/studies/${encodeURIComponent(id)}/run-sampling`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  optHamiltonArray: (id: string) =>
    request<{
      study_id: string;
      active_array: Record<string, unknown> | null;
      can_reattach: boolean;
    }>(`/api/optimisation/studies/${encodeURIComponent(id)}/hamilton-array`),
  optReattachHamilton: (id: string) =>
    request<JobRecord>(
      `/api/optimisation/studies/${encodeURIComponent(id)}/reattach-hamilton`,
      { method: 'POST', body: '{}' },
    ),
  optResetSample: (id: string, caseId: string) =>
    request<{ study: Record<string, unknown>; header: Record<string, unknown> }>(
      `/api/optimisation/studies/${encodeURIComponent(id)}/samples/${encodeURIComponent(caseId)}/reset`,
      { method: 'POST', body: '{}' },
    ),
  optRerunSample: (
    id: string,
    caseId: string,
    body: {
      use_mock?: boolean;
      max_cycles?: number | null;
      ca_step_deg?: number | null;
      n_workers?: number | null;
      cancel_running_task?: boolean;
      run_now?: boolean;
    } = {},
  ) =>
    request<{
      study: Record<string, unknown>;
      header: Record<string, unknown>;
      job?: JobRecord | null;
      message?: string;
      cancelled_slurm_task?: string | null;
      case_id: string;
    }>(
      `/api/optimisation/studies/${encodeURIComponent(id)}/samples/${encodeURIComponent(caseId)}/rerun`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  optRerunByStatus: (
    id: string,
    body: {
      statuses?: string[];
      use_mock?: boolean;
      max_cycles?: number | null;
      ca_step_deg?: number | null;
      n_workers?: number | null;
      run_now?: boolean;
    } = {},
  ) =>
    request<{
      study: Record<string, unknown>;
      header: Record<string, unknown>;
      reset_case_ids: string[];
      job?: JobRecord | null;
      message?: string;
    }>(`/api/optimisation/studies/${encodeURIComponent(id)}/rerun-by-status`, {
      method: 'POST',
      body: JSON.stringify({
        statuses: body.statuses ?? ['incomplete_result'],
        use_mock: body.use_mock ?? false,
        n_workers: body.n_workers ?? null,
        max_cycles: body.max_cycles ?? null,
        ca_step_deg: body.ca_step_deg ?? null,
        run_now: body.run_now ?? true,
      }),
    }),
  optFitSurrogate: (id: string) =>
    request<{
      study: Record<string, unknown>;
      header: Record<string, unknown>;
      quality: Record<string, unknown>;
    }>(`/api/optimisation/studies/${encodeURIComponent(id)}/fit-surrogate`, {
      method: 'POST',
      body: '{}',
    }),
  optOptimise: (
    id: string,
    body: { use_mock?: boolean; confirm?: boolean; n_workers?: number } = {},
  ) =>
    request<JobRecord>(`/api/optimisation/studies/${encodeURIComponent(id)}/optimise`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  optExport: (id: string, draft = false) =>
    request<{ paths: Record<string, string>; disclaimer: string; draft: boolean }>(
      `/api/optimisation/studies/${encodeURIComponent(id)}/export`,
      { method: 'POST', body: JSON.stringify({ draft }) },
    ),
  optAdaptiveSample: (id: string, n_new = 8) =>
    request<{ study: Record<string, unknown>; header: Record<string, unknown> }>(
      `/api/optimisation/studies/${encodeURIComponent(id)}/adaptive-sample`,
      { method: 'POST', body: JSON.stringify({ n_new }) },
    ),
  optSmoothMaps: (
    id: string,
    body: { confirm_after?: boolean; use_mock?: boolean; n_workers?: number } = {},
  ) =>
    request<{
      job?: JobRecord;
      study: Record<string, unknown>;
      header?: Record<string, unknown>;
    }>(`/api/optimisation/studies/${encodeURIComponent(id)}/smooth-maps`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  optRobustness: (
    id: string,
    body: { use_mock?: boolean; n_samples?: number; n_workers?: number } = {},
  ) =>
    request<{
      study?: Record<string, unknown>;
      header?: Record<string, unknown>;
      robustness?: Record<string, unknown>;
      job?: JobRecord;
      executor?: string;
    }>(`/api/optimisation/studies/${encodeURIComponent(id)}/robustness`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  optGetSample: (id: string, caseId: string) =>
    request<{
      case: Record<string, unknown>;
      out_dir: string;
      available: boolean;
      from_cache: boolean;
    }>(
      `/api/optimisation/studies/${encodeURIComponent(id)}/samples/${encodeURIComponent(caseId)}`,
    ),
  optSampleCycleTraces: (
    id: string,
    caseId: string,
    body: { force?: boolean; max_cycles?: number | null; ca_step_deg?: number | null } = {},
  ) =>
    request<{
      case: Record<string, unknown>;
      out_dir: string;
      available: boolean;
      from_cache: boolean;
      job?: JobRecord | null;
      message?: string;
    }>(
      `/api/optimisation/studies/${encodeURIComponent(id)}/samples/${encodeURIComponent(caseId)}/cycle-traces`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
};
