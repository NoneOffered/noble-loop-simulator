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
    request<{ executor: 'local' | 'hamilton'; env_default: string; hint: string }>(
      '/api/jobs/executor',
    ),
  setExecutor: (executor: 'local' | 'hamilton') =>
    request<{ executor: 'local' | 'hamilton' }>('/api/jobs/executor', {
      method: 'PUT',
      body: JSON.stringify({ executor }),
    }),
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
  cyclePlot: (cylinder_id = 1) =>
    request<{
      period_deg: number;
      cylinder_id: number;
      series: Record<string, { theta_deg: number[]; values: number[] }>;
      events: {
        angle_deg: number;
        label: string;
        kind: string;
        color: string;
      }[];
    }>(`/api/results/cycle-plot?cylinder_id=${cylinder_id}`),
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
};
