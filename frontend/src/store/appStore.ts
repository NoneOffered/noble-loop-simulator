import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import {
  api,
  type JobRecord,
  type ProjectDocument,
  type SectionDef,
  type SimState,
  type TreeNode,
} from '../api/client';
import { DEFAULT_SWEEP_FORM, migrateO2Load, type SweepFormState } from './sweepForm';

export type { SweepFormState } from './sweepForm';
export { DEFAULT_SWEEP_FORM } from './sweepForm';

const TAB_LABELS: Record<string, string> = {
  dashboard: 'Simulation dashboard',
  schematic: 'System schematic',
  setup: 'Model setup',
  single: 'Single-case run',
  plots: 'Crank-angle plots',
  balances: 'Mass & energy balances',
  full_load: 'Parameter sweep',
  speed_load_map: 'Parameter sweep',
  spark_timing: 'Parameter sweep',
  compression_ratio: 'Parameter sweep',
  valve_timing: 'Parameter sweep',
  sweeps: 'Parameter sweep',
  inj_locations: 'Injection-location full load',
  comparison: 'Results comparison',
  duration_map: 'S_L / burn duration map',
  sweep_point: 'Sweep point CA',
  optimisation: 'Optimisation',
};

export function tabLabel(id: string): string {
  return TAB_LABELS[id] ?? id;
}

interface AppState {
  project: ProjectDocument | null;
  path: string | null;
  dirty: boolean;
  tree: TreeNode[];
  selectionId: string;
  sections: SectionDef[];
  hint: string;
  openTabs: string[];
  activeTab: string;
  modelCollapsed: boolean;
  propertiesCollapsed: boolean;
  diagnosticsCollapsed: boolean;
  diagnosticsHeightPx: number;
  theme: 'white' | 'g100';
  simState: SimState;
  executor: 'local' | 'hamilton';
  /** Parallel workers (1–maxWorkers). Local ProcessPool / Hamilton Slurm -c. */
  nWorkers: number;
  /** Soft cap from API (Hamilton node size). */
  maxWorkers: number;
  activeJobId: string | null;
  job: JobRecord | null;
  messages: JobRecord['logs'];
  summary: Record<string, unknown> | null;
  validationErrors: { path: string; message: string }[];
  bootError: string | null;
  loading: boolean;
  /** Sweep / single-case form — persisted so values survive navigation. */
  sweepForm: SweepFormState;
  sweepFormSeeded: boolean;
  /** Selected sweep point for CA detail view. */
  sweepPointDetail: { row: Record<string, unknown>; outDir: string } | null;

  bootstrap: () => Promise<void>;
  setSelection: (id: string) => Promise<void>;
  openTab: (id: string) => void;
  closeTab: (id: string) => void;
  setActiveTab: (id: string) => void;
  patchConfigPath: (dotted: string, value: unknown) => Promise<void>;
  patchCaseField: (key: string, value: unknown) => Promise<void>;
  patchSweepForm: (patch: Partial<SweepFormState>) => void;
  seedSweepFormFromProject: () => void;
  save: () => Promise<void>;
  newProject: () => Promise<void>;
  runSimulation: () => Promise<void>;
  cancelSimulation: () => Promise<void>;
  runMapPoint: (opts: {
    speed_rpm: number;
    m_o2_g_cycle?: number;
    mdot_o2_g_s?: number;
    out_dir?: string;
  }) => Promise<void>;
  pollJob: () => Promise<void>;
  /** Attach a background job so Diagnostics Messages/Progress update (opt/sweep/etc.). */
  adoptJob: (job: JobRecord) => void;
  /** Push the latest job record into Diagnostics without changing navigation. */
  syncAdoptedJob: (job: JobRecord) => void;
  refreshSummary: () => Promise<void>;
  validate: () => Promise<boolean>;
  toggleModel: () => void;
  toggleProperties: () => void;
  toggleDiagnostics: () => void;
  resetLayout: () => void;
  setTheme: (t: 'white' | 'g100') => void;
  setDiagnosticsHeight: (h: number) => void;
  setExecutor: (executor: 'local' | 'hamilton') => Promise<void>;
  setNWorkers: (n: number) => void;
}

export function getByPath(obj: Record<string, unknown>, path: string): unknown {
  return path.split('.').reduce<unknown>((acc, key) => {
    if (acc == null) return undefined;
    if (Array.isArray(acc) && /^\d+$/.test(key)) return acc[Number(key)];
    if (typeof acc === 'object') return (acc as Record<string, unknown>)[key];
    return undefined;
  }, obj);
}

function setByPath(obj: Record<string, unknown>, path: string, value: unknown): Record<string, unknown> {
  const parts = path.split('.');
  const root = structuredClone(obj);
  let cur: Record<string, unknown> = root;
  for (let i = 0; i < parts.length - 1; i++) {
    const k = parts[i];
    if (!cur[k] || typeof cur[k] !== 'object' || Array.isArray(cur[k])) cur[k] = {};
    cur = cur[k] as Record<string, unknown>;
  }
  cur[parts[parts.length - 1]] = value;
  return root;
}

/** Replace one field on config.injections[i] (list items are not deep-merged by the API). */
function patchInjectionList(
  injections: unknown,
  index: number,
  field: string,
  value: unknown,
): Record<string, unknown>[] {
  const list = Array.isArray(injections)
    ? (structuredClone(injections) as Record<string, unknown>[])
    : [];
  while (list.length <= index) list.push({});
  list[index] = { ...list[index], [field]: value };
  return list;
}

export const useAppStore = create<AppState>()(
  persist(
    (set, get) => ({
      project: null,
      path: null,
      dirty: false,
      tree: [],
      selectionId: 'operating_point',
      sections: [],
      hint: '',
      openTabs: ['dashboard', 'schematic', 'plots', 'balances'],
      activeTab: 'dashboard',
      modelCollapsed: false,
      propertiesCollapsed: false,
      diagnosticsCollapsed: false,
      diagnosticsHeightPx: 180,
      theme: 'white',
      simState: 'Ready',
      executor: 'local',
      nWorkers: 128,
      maxWorkers: 128,
      activeJobId: null,
      job: null,
      messages: [],
      summary: null,
      validationErrors: [],
      bootError: null,
      loading: false,
      sweepForm: { ...DEFAULT_SWEEP_FORM },
      sweepFormSeeded: false,
      sweepPointDetail: null,

      bootstrap: async () => {
        set({ loading: true, bootError: null });
        try {
          const [proj, tree, status, exec] = await Promise.all([
            api.getProject(),
            api.getTree(),
            api.status(),
            api.getExecutor().catch(() => ({
              executor: 'local' as const,
              max_workers: 128,
              local_workers: 8,
            })),
          ]);
          const maxWorkers = Math.max(
            1,
            Number((exec as { max_workers?: number }).max_workers) || 128,
          );
          const localWorkers = Math.max(
            1,
            Number((exec as { local_workers?: number }).local_workers) || maxWorkers,
          );
          // Prefer machine capacity as the practical local maximum when still at a stale low default.
          const prev = get().nWorkers;
          const nextWorkers =
            prev <= 8 ? Math.min(maxWorkers, Math.max(localWorkers, prev)) : Math.min(prev, maxWorkers);
          const preferredExecutor = get().executor;
          const latest = status.latest;
          const adoptRunning =
            Boolean(status.any_running) &&
            latest &&
            (latest.state === 'running' || latest.state === 'queued');
          set({
            project: proj.project,
            path: proj.path,
            dirty: proj.dirty,
            tree,
            simState: status.state,
            executor: exec.executor,
            maxWorkers,
            nWorkers: nextWorkers,
            loading: false,
            ...(adoptRunning
              ? {
                  activeJobId: latest.id,
                  job: latest,
                  messages: latest.logs ?? [],
                  diagnosticsCollapsed: false,
                }
              : {}),
          });
          if (adoptRunning && get().diagnosticsHeightPx < 160) {
            get().setDiagnosticsHeight(200);
          }
          // Re-assert UI preference if API restarted back to local default.
          if (
            preferredExecutor === 'hamilton' &&
            exec.executor === 'local' &&
            typeof get().setExecutor === 'function'
          ) {
            try {
              await get().setExecutor('hamilton');
            } catch {
              /* VPN / API may refuse; keep showing server value */
            }
          }
          get().seedSweepFormFromProject();
          await get().setSelection(get().selectionId);
          await get().refreshSummary();
          document.documentElement.setAttribute(
            'data-carbon-theme',
            get().theme === 'g100' ? 'g100' : 'white',
          );
        } catch (e) {
          set({
            loading: false,
            bootError: e instanceof Error ? e.message : String(e),
          });
        }
      },

      setSelection: async (id) => {
        set({ selectionId: id });
        try {
          const props = await api.properties(id);
          set({ sections: props.sections, hint: props.hint ?? '' });
        } catch {
          set({ sections: [], hint: '' });
        }
      },

      openTab: (id) => {
        const tabs = get().openTabs;
        if (!tabs.includes(id)) set({ openTabs: [...tabs, id] });
        set({ activeTab: id });
      },

      closeTab: (id) => {
        const tabs = get().openTabs.filter((t) => t !== id);
        const next = tabs.length ? tabs : ['dashboard'];
        const active = get().activeTab === id ? next[next.length - 1] : get().activeTab;
        set({ openTabs: next.includes('dashboard') ? next : ['dashboard', ...next], activeTab: active });
      },

      setActiveTab: (id) => set({ activeTab: id }),

      patchConfigPath: async (dotted, value) => {
        const proj = get().project;
        if (!proj) return;
        if (dotted.startsWith('case.')) {
          await get().patchCaseField(dotted.slice(5), value);
          return;
        }
        // List elements must be sent whole — API deep-merge replaces lists, does not patch items
        const injMatch = /^injections\.(\d+)\.([^.]+)$/.exec(dotted);
        let body: Record<string, unknown>;
        if (injMatch) {
          const idx = Number(injMatch[1]);
          const field = injMatch[2];
          const injections = patchInjectionList(
            (proj.config as Record<string, unknown>).injections,
            idx,
            field,
            value,
          );
          body = { config: { injections } };
        } else {
          const patch = setByPath({}, dotted, value);
          const top = dotted.split('.')[0];
          const section = getByPath(patch, top);
          body = { config: { [top]: section } };
        }
        // Keep active case speed in sync when engine speed is edited
        if (dotted === 'engine.speed_rpm') {
          const cases = proj.cases.map((c) =>
            c.id === proj.active_case_id ? { ...c, speed_rpm: Number(value) } : c,
          );
          body.cases = cases;
        }
        const res = await api.patchProject(body);
        set({ project: res.project, dirty: res.dirty, path: res.path });
      },

      patchCaseField: async (key, value) => {
        const proj = get().project;
        if (!proj) return;
        const cases = proj.cases.map((c) =>
          c.id === proj.active_case_id ? { ...c, [key]: value } : c,
        );
        const res = await api.patchProject({ cases });
        set({ project: res.project, dirty: res.dirty });
      },

      patchSweepForm: (patch) => {
        set({
          sweepForm: { ...get().sweepForm, ...patch },
          sweepFormSeeded: true,
        });
      },

      seedSweepFormFromProject: () => {
        if (get().sweepFormSeeded) return;
        const proj = get().project;
        if (!proj) return;
        const caseObj = proj.cases.find((c) => c.id === proj.active_case_id);
        const eng = proj.config?.engine as { speed_rpm?: number } | undefined;
        const thermo = proj.config?.thermo as
          | { intake_pressure_Pa?: number }
          | undefined;
        const geom = proj.config?.geometry as
          | { compression_ratio?: number }
          | undefined;
        const comb = proj.config?.combustion_placeholder as
          | { spark_timing_deg_aTDC?: number }
          | undefined;
        const o2Raw = Number(
          caseObj?.m_o2_g_cycle ?? caseObj?.mdot_o2_g_s ?? get().sweepForm.mdotO2,
        );
        const speed = Number(caseObj?.speed_rpm ?? eng?.speed_rpm ?? get().sweepForm.speedRpm);
        const o2 = o2Raw > 5 ? (o2Raw * 120) / Math.max(speed, 1e-9) : o2Raw;
        const P_Pa = Number(thermo?.intake_pressure_Pa);
        const patch: Partial<import('./sweepForm').SweepFormState> = {
          speedRpm: speed,
          mdotO2: o2,
        };
        if (Number.isFinite(P_Pa) && P_Pa > 0) {
          patch.systemPressureBar = P_Pa / 1e5;
        }
        if (geom?.compression_ratio != null) {
          patch.compressionRatio = Number(geom.compression_ratio);
        }
        if (comb?.spark_timing_deg_aTDC != null) {
          patch.sparkDeg = Number(comb.spark_timing_deg_aTDC);
        }
        set({
          sweepForm: {
            ...get().sweepForm,
            ...patch,
          },
          sweepFormSeeded: true,
        });
      },

      save: async () => {
        const res = await api.saveProject(get().path);
        set({ project: res.project, dirty: res.dirty, path: res.path });
      },

      newProject: async () => {
        if (get().dirty && !window.confirm('Discard unsaved changes and create a new project?')) {
          return;
        }
        const res = await api.newProject();
        set({ project: res.project, dirty: res.dirty, path: res.path });
        await get().setSelection('operating_point');
      },

      validate: async () => {
        const res = await api.validate();
        set({ validationErrors: res.errors });
        return res.valid;
      },

      runSimulation: async () => {
        const ok = await get().validate();
        if (!ok) {
          set({ simState: 'Warning' });
          get().openTab('dashboard');
          return;
        }
        if (get().simState === 'Running') return;
        const proj = get().project;
        const caseObj = proj?.cases.find((c) => c.id === proj.active_case_id);
        const eng = proj?.config?.engine as { speed_rpm?: number } | undefined;
        const mode = get().sweepForm.singleMode ?? 'fired';
        const job = await api.runSingle({
          mode,
          speed_rpm: caseObj?.speed_rpm ?? eng?.speed_rpm,
          m_o2_g_cycle: caseObj?.m_o2_g_cycle ?? undefined,
          mdot_o2_g_s:
            caseObj?.m_o2_g_cycle == null ? caseObj?.mdot_o2_g_s ?? undefined : undefined,
          out_dir: 'results/ui_run',
        });
        set({
          activeJobId: job.id,
          job,
          simState: 'Running',
          messages: job.logs,
        });
        get().openTab('dashboard');
      },

      cancelSimulation: async () => {
        if (get().simState !== 'Running') return;
        try {
          const id = get().activeJobId;
          const job = id ? await api.cancelJob(id) : await api.cancelRunning();
          set({ job, messages: job.logs });
        } catch (err) {
          console.error(err);
        }
      },

      /** Re-run one map operating point and open its crank-angle plots when done. */
      runMapPoint: async (opts) => {
        if (get().simState === 'Running') return;
        const rpm = opts.speed_rpm;
        const o2Cycle = opts.m_o2_g_cycle;
        const o2Rate = opts.mdot_o2_g_s;
        const loadTag = o2Cycle ?? o2Rate ?? 0;
        const tag = `map_${Math.round(rpm)}_${String(loadTag).replace('.', 'p')}`;
        const out_dir = opts.out_dir ?? `results/sweeps/map_points/${tag}`;
        const job = await api.runSingle({
          mode: 'fired',
          speed_rpm: rpm,
          m_o2_g_cycle: o2Cycle,
          mdot_o2_g_s: o2Cycle == null ? o2Rate : undefined,
          out_dir,
        });
        set({
          activeJobId: job.id,
          job,
          simState: 'Running',
          messages: job.logs,
        });
      },

      pollJob: async () => {
        let id = get().activeJobId;
        if (!id) {
          const status = await api.status();
          const latest = status.latest;
          if (
            status.any_running &&
            latest &&
            (latest.state === 'running' || latest.state === 'queued')
          ) {
            get().adoptJob(latest);
            id = latest.id;
          } else {
            set({ simState: status.state });
            return;
          }
        }
        const job = await api.getJob(id);
        set({ job, messages: job.logs });
        if (job.state === 'running' || job.state === 'queued') {
          set({ simState: 'Running' });
          return;
        }
        if (job.state === 'complete') set({ simState: 'Complete' });
        else if (job.state === 'warning') set({ simState: 'Warning' });
        else if (job.state === 'failed') set({ simState: 'Failed' });
        else if (job.state === 'cancelled') set({ simState: 'Cancelled' });
        set({ activeJobId: null });
        const isOpt = String(job.kind || '').startsWith('optimisation');
        if (!isOpt) {
          await get().refreshSummary();
        }
        if (!isOpt && (job.state === 'complete' || job.state === 'warning')) {
          get().openTab('plots');
        }
      },

      adoptJob: (job) => {
        set({
          activeJobId: job.id,
          job,
          simState: 'Running',
          messages: job.logs,
          diagnosticsCollapsed: false,
        });
        if (get().diagnosticsHeightPx < 160) {
          get().setDiagnosticsHeight(200);
        }
      },

      syncAdoptedJob: (job) => {
        set({ job, messages: job.logs });
        if (job.state === 'running' || job.state === 'queued') {
          set({ simState: 'Running' });
          return;
        }
        if (job.state === 'complete') set({ simState: 'Complete' });
        else if (job.state === 'warning') set({ simState: 'Warning' });
        else if (job.state === 'failed') set({ simState: 'Failed' });
        else if (job.state === 'cancelled') set({ simState: 'Cancelled' });
        if (get().activeJobId === job.id) {
          set({ activeJobId: null });
        }
      },

      refreshSummary: async () => {
        try {
          const s = await api.summary();
          set({ summary: s });
        } catch {
          set({ summary: null });
        }
      },

      toggleModel: () => set({ modelCollapsed: !get().modelCollapsed }),
      toggleProperties: () => set({ propertiesCollapsed: !get().propertiesCollapsed }),
      toggleDiagnostics: () => set({ diagnosticsCollapsed: !get().diagnosticsCollapsed }),

      resetLayout: () => {
        set({
          modelCollapsed: false,
          propertiesCollapsed: false,
          diagnosticsCollapsed: false,
          diagnosticsHeightPx: 180,
          openTabs: ['dashboard', 'schematic', 'plots', 'balances'],
          activeTab: 'dashboard',
        });
        document.documentElement.style.setProperty('--npl-diag-h', '180px');
        document.documentElement.style.setProperty('--npl-model-w', '260px');
        document.documentElement.style.setProperty('--npl-props-w', '320px');
      },

      setTheme: (t) => {
        set({ theme: t });
        document.documentElement.setAttribute('data-carbon-theme', t === 'g100' ? 'g100' : 'white');
      },

      setExecutor: async (executor) => {
        const res = await api.setExecutor(executor);
        set({ executor: res.executor });
      },

      setNWorkers: (n) => {
        const cap = get().maxWorkers || 128;
        const clamped = Math.max(1, Math.min(cap, Math.round(Number(n)) || 1));
        set({ nWorkers: clamped });
      },

      setDiagnosticsHeight: (h) => {
        const clamped = Math.max(28, Math.min(400, h));
        set({ diagnosticsHeightPx: clamped, diagnosticsCollapsed: clamped <= 32 });
        document.documentElement.style.setProperty(
          '--npl-diag-h',
          get().diagnosticsCollapsed ? '28px' : `${clamped}px`,
        );
      },
    }),
    {
      name: 'npl-shell-layout',
      partialize: (s) => ({
        modelCollapsed: s.modelCollapsed,
        propertiesCollapsed: s.propertiesCollapsed,
        diagnosticsCollapsed: s.diagnosticsCollapsed,
        diagnosticsHeightPx: s.diagnosticsHeightPx,
        theme: s.theme,
        executor: s.executor,
        nWorkers: s.nWorkers,
        maxWorkers: s.maxWorkers,
        openTabs: s.openTabs,
        activeTab: s.activeTab,
        selectionId: s.selectionId,
        sweepForm: s.sweepForm,
        sweepFormSeeded: s.sweepFormSeeded,
      }),
      merge: (persisted, current) => {
        const p = (persisted ?? {}) as Partial<AppState>;
        const sf = { ...DEFAULT_SWEEP_FORM, ...(p.sweepForm ?? {}) };
        // Backfill new plot-picker fields if an older localStorage blob is present
        if (!Array.isArray(sf.cyclePlots) || !sf.cyclePlots.length) {
          sf.cyclePlots = [...DEFAULT_SWEEP_FORM.cyclePlots];
        }
        if (!Array.isArray(sf.kpiSeries) || !sf.kpiSeries.length) {
          sf.kpiSeries = [...DEFAULT_SWEEP_FORM.kpiSeries];
        } else if (!sf.kpiSeries.includes('tau_mean_ms')) {
          // Backfill mean autoignition delay when upgrading from older UI state
          sf.kpiSeries = [...sf.kpiSeries, 'tau_mean_ms'];
        }
        if (!Array.isArray(sf.mapQtys) || !sf.mapQtys.length) {
          sf.mapQtys = [...DEFAULT_SWEEP_FORM.mapQtys];
        }
        // Drop legacy fields if present in old localStorage
        delete (sf as { sweepPanels?: unknown }).sweepPanels;
        delete (sf as { maxCycles?: unknown }).maxCycles;
        delete (sf as { caStep?: unknown }).caStep;
        // Migrate O₂ load from absolute g/s → g/cycle; rename legacy axis id.
        if (sf.seriesAxis === ('mdot_o2_g_s' as SweepFormState['seriesAxis'])) {
          sf.seriesAxis = 'm_o2_g_cycle';
          sf.seriesMin = DEFAULT_SWEEP_FORM.seriesMin;
          sf.seriesMax = DEFAULT_SWEEP_FORM.seriesMax;
        }
        if (sf.xAxis === ('mdot_o2_g_s' as SweepFormState['xAxis'])) {
          sf.xAxis = 'm_o2_g_cycle';
          sf.xMin = DEFAULT_SWEEP_FORM.seriesMin;
          sf.xMax = DEFAULT_SWEEP_FORM.seriesMax;
        }
        sf.mdotO2 = migrateO2Load(sf.mdotO2, sf.speedRpm);
        return {
          ...current,
          ...p,
          nWorkers: Math.max(
            1,
            Math.min(
              Number(p.maxWorkers) || current.maxWorkers || 128,
              Number(p.nWorkers) || current.nWorkers || 8,
            ),
          ),
          maxWorkers: Math.max(1, Number(p.maxWorkers) || current.maxWorkers || 128),
          sweepForm: sf,
        };
      },
    },
  ),
);
