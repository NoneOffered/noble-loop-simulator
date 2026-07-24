/** Optimisation study workflow tab (Phase 1). */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Button,
  InlineNotification,
  NumberInput,
  ProgressBar,
  Select,
  SelectItem,
  TextArea,
  TextInput,
  Toggle,
  Checkbox,
  Tag,
} from '@carbon/react';
import { api, type JobRecord } from '../api/client';
import { useAppStore } from '../store/appStore';
import { PlotContainer } from '../components/PlotContainer';
import { PlotPicker } from '../components/PlotPicker';
import { SampleCaseDetailModal } from '../components/SampleCaseDetailModal';
import { SampleTableModal } from '../components/SampleTableModal';
import { jobEtaLabel } from '../lib/jobEta';
import { FIG_HEIGHT_MAP } from '../charts/publicationStyle';
import {
  OPT_MAP_QUANTITIES,
  LOAD_METRIC_DEFS,
  MAP_Y_AXIS_OPTIONS,
  buildOptimisedMapQuantities,
  buildSamplingMapQuantities,
  limitingConstraintMap,
  loadMetricDef,
  optimisationHeatmap,
  samplesAsMapCells,
  type MapYAxisId,
} from '../charts/optimisationMaps';

const STAGES = [
  {
    id: 'setup',
    label: '1. Setup',
    title: 'Study setup',
    summary:
      'Define the study and which operating points you want calibrated. Speed and load are map axes — they are not decision variables.',
    doNext: 'Name the study, pick a mode (single point or full map), set the grid, then continue.',
    next: 'variables',
  },
  {
    id: 'variables',
    label: '2. Variables',
    title: 'Decision variables',
    summary:
      'These are the knobs the optimiser may change (spark, valve timings, loop pressure). Bounds and neighbour limits keep maps physically sensible.',
    doNext: 'Pick a preset or enable variables, edit bounds if needed, then continue.',
    next: 'objectives',
  },
  {
    id: 'objectives',
    label: '3. Objectives',
    title: 'Objectives',
    summary:
      'What “best” means — e.g. maximise brake efficiency or minimise BSFC. Constraints are never soft-weighted into the objective.',
    doNext: 'Choose single / weighted / Pareto mode, enable the metrics you care about, then continue.',
    next: 'constraints',
  },
  {
    id: 'constraints',
    label: '4. Constraints',
    title: 'Engineering constraints',
    summary:
      'Hard (and advisory) limits such as peak pressure and knock. Editing limits reclassifies completed samples immediately (no engine re-run). Non-convergence can optionally be kept in the surrogate fit. Use Clear run cache only if you need a fresh Prepare + Submit.',
    doNext: 'Adjust limits if needed, then continue — completed samples are not re-run.',
    next: 'sampling',
  },
  {
    id: 'sampling',
    label: '5. Sampling',
    title: 'Sampling & simulations',
    summary:
      'Build a set of decision samples and run the engine at each. With HPC=hamilton, each case is a 1-core Slurm array task (any free node; concurrency from partition idle / Workers). With Local, they use a process pool on this machine. Leave synthetic off for real physics.',
    doNext: 'Prepare the sample plan, then Submit simulations. When enough cases finish, continue to surrogates.',
    next: 'surrogate',
  },
  {
    id: 'surrogate',
    label: '6. Surrogates',
    title: 'Surrogate models',
    summary:
      'Fit response surfaces on completed samples (no new engine runs). Change objectives anytime, then re-fit — map search uses existing KPIs.',
    doNext: 'Choose a surrogate type and Fit. Check quality metrics, then continue to map search.',
    next: 'optimisation',
  },
  {
    id: 'optimisation',
    label: '7. Optimise',
    title: 'Map optimisation',
    summary:
      'Search each speed–load cell on the surrogates. Surrogate-only search does not re-run sampling. Optional full-model confirmation simulates the chosen candidate at each cell.',
    doNext: 'Run surrogate map search (cheap). Confirm with the full model only when you want verification.',
    next: 'map_review',
  },
  {
    id: 'map_review',
    label: '8. Maps',
    title: 'Map review',
    summary:
      'Inspect calibrated decision and performance maps. Optional smoothing reduces neighbour jumps, then re-confirms with the full model.',
    doNext: 'Inspect heatmaps and the cell table. Optionally smooth, then continue to export.',
    next: 'confirmation',
  },
  {
    id: 'confirmation',
    label: '9. Export',
    title: 'Confirmation & export',
    summary:
      'Check how many cells were confirmed by the full model, optionally run a robustness check (same parallel / Hamilton array model as map optimise), then export maps and a study report.',
    doNext: 'Export a draft anytime, or final export when all cells are confirmed. Robustness uses Workers / Hamilton like sampling; export is local file write only.',
    next: null,
  },
] as const;

type StageId = (typeof STAGES)[number]['id'];
type StudyView = 'full' | 'lean' | 'maps';

/** Lean keeps slim samples; maps drops samples (map review only needs map_cells). */
function studyViewForStage(s: StageId): StudyView {
  return s === 'map_review' || s === 'confirmation' ? 'maps' : 'lean';
}

function applyClientView(
  study: Record<string, unknown>,
  view: StudyView,
): Record<string, unknown> {
  if (view === 'maps') {
    return { ...study, samples: [], _view: 'maps' };
  }
  return study;
}

const DISCLAIMER =
  'These maps are numerically optimised predictions from the specified engine model — not an experimentally validated calibration.';

const SAMPLE_STATUS_TAGS: {
  id: string;
  label: string;
  type: 'green' | 'red' | 'magenta' | 'purple' | 'warm-gray' | 'cool-gray' | 'blue' | 'cyan';
}[] = [
  { id: 'feasible', label: 'Feasible', type: 'green' },
  { id: 'engineering_constraint_violation', label: 'Constraint', type: 'red' },
  { id: 'numerical_non_convergence', label: 'Non-conv.', type: 'magenta' },
  { id: 'incomplete_result', label: 'Incomplete', type: 'purple' },
  { id: 'pending', label: 'Pending', type: 'cool-gray' },
  { id: 'hpc_infrastructure_failure', label: 'HPC fail', type: 'warm-gray' },
  { id: 'invalid_input', label: 'Invalid', type: 'warm-gray' },
];

/** Statuses that can be reset + re-queued (pending is already handled by Submit). */
const RERUN_STATUS_OPTIONS = SAMPLE_STATUS_TAGS.filter((t) => t.id !== 'pending');

const DEFAULT_RERUN_STATUSES = new Set([
  'incomplete_result',
  'numerical_non_convergence',
]);

function num(v: unknown, fallback = 0): number {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

const DECISION_SHORT_LABELS: Record<string, string> = {
  spark_timing_deg_aTDC: 'Spark',
  ivo_deg: 'IVO',
  ivc_deg: 'IVC',
  evo_deg: 'EVO',
  evc_deg: 'EVC',
  system_pressure_bar: 'P_sys',
};

const VALVE_CLOSE_KEYS = new Set(['ivc_deg', 'evc_deg']);

function enabledDecisionColumns(variables: Record<string, unknown>[]) {
  return variables
    .filter((v) => Boolean(v.enabled) && !v.ui_hidden && !VALVE_CLOSE_KEYS.has(String(v.key)))
    .map((v) => {
      const key = String(v.key);
      return {
        key,
        label: DECISION_SHORT_LABELS[key] ?? String(v.label ?? key),
      };
    });
}

function formatDecisionValue(key: string, v: unknown): string {
  if (v == null || !Number.isFinite(Number(v))) return '—';
  const n = Number(v);
  if (key === 'system_pressure_bar') return n.toFixed(2);
  return n.toFixed(1);
}

function cellDecision(
  cell: Record<string, unknown>,
  field: 'decision_raw' | 'decision_smoothed' | 'decision_confirmed' = 'decision_raw',
): Record<string, number> {
  const d = (cell[field] ?? cell.decision_raw ?? {}) as Record<string, number>;
  return d && typeof d === 'object' ? d : {};
}

/** Carbon NumberInput onChange may be (e, { value }) or a single event. */
function carbonNum(_e: unknown, state?: unknown): number {
  if (state != null && typeof state === 'object' && 'value' in (state as object)) {
    return num((state as { value: unknown }).value);
  }
  const target = (_e as { target?: { value?: unknown } } | null)?.target;
  if (target && 'value' in target) return num(target.value);
  return num(_e);
}

function StageGuide({ stageId }: { stageId: StageId }) {
  const s = STAGES.find((x) => x.id === stageId)!;
  return (
    <div className="npl-opt__guide">
      <h3 className="npl-opt__guide-title">{s.title}</h3>
      <p className="npl-opt__guide-summary">{s.summary}</p>
      <p className="npl-opt__guide-next">
        <strong>What to do:</strong> {s.doNext}
      </p>
    </div>
  );
}

export function OptimisationTab() {
  const executor = useAppStore((s) => s.executor);
  const nWorkers = useAppStore((s) => s.nWorkers);
  const job = useAppStore((s) => s.job);
  const messages = useAppStore((s) => s.messages);
  const adoptJob = useAppStore((s) => s.adoptJob);
  const syncAdoptedJob = useAppStore((s) => s.syncAdoptedJob);
  const [catalogue, setCatalogue] = useState<Record<string, unknown> | null>(null);
  const [studies, setStudies] = useState<Record<string, unknown>[]>([]);
  const [study, setStudy] = useState<Record<string, unknown> | null>(null);
  const [header, setHeader] = useState<Record<string, unknown> | null>(null);
  const [stage, setStage] = useState<StageId>('setup');
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [canReattach, setCanReattach] = useState(false);
  const [plan, setPlan] = useState<Record<string, unknown> | null>(null);
  const [quality, setQuality] = useState<Record<string, unknown> | null>(null);
  const [useMock, setUseMock] = useState(false);
  const [exportPaths, setExportPaths] = useState<Record<string, string> | null>(null);
  const [mapQtys, setMapQtys] = useState<string[]>([
    'spark_timing_deg_aTDC',
    'eta_brake_thermal',
  ]);
  const [sampleMapQtys, setSampleMapQtys] = useState<string[]>([
    'feasible_fraction',
    'eta_brake_thermal',
  ]);
  const [decisionField, setDecisionField] = useState<
    'decision_raw' | 'decision_smoothed' | 'decision_confirmed'
  >('decision_raw');
  const [mapAsContour, setMapAsContour] = useState(false);
  const [mapYAxis, setMapYAxis] = useState<MapYAxisId>('load_value');
  const [selectedCell, setSelectedCell] = useState<Record<string, unknown> | null>(null);
  const [selectedSample, setSelectedSample] = useState<Record<string, unknown> | null>(null);
  const [sampleTableOpen, setSampleTableOpen] = useState(false);
  const [rerunStatuses, setRerunStatuses] = useState<Set<string>>(
    () => new Set(DEFAULT_RERUN_STATUSES),
  );

  const studyId = study ? String(study.study_id ?? '') : '';
  const studyIdRef = useRef(studyId);
  const stageRef = useRef<StageId>(stage);
  const studyViewRef = useRef<StudyView | null>(null);
  const latestStudyRef = useRef<Record<string, unknown> | null>(null);
  const dirtyKeysRef = useRef<Set<string>>(new Set());
  const patchTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const patchFlushChainRef = useRef<Promise<void>>(Promise.resolve());

  useEffect(() => {
    studyIdRef.current = studyId;
  }, [studyId]);

  useEffect(() => {
    stageRef.current = stage;
  }, [stage]);

  useEffect(() => {
    latestStudyRef.current = study;
  }, [study]);

  const refreshLists = useCallback(async () => {
    const [cat, list] = await Promise.all([api.optCatalogue(), api.optListStudies()]);
    setCatalogue(cat);
    setStudies(list.studies ?? []);
  }, []);

  useEffect(() => {
    void refreshLists().catch((e) => setErr(String(e)));
  }, [refreshLists]);

  useEffect(() => {
    return () => {
      if (patchTimerRef.current) clearTimeout(patchTimerRef.current);
    };
  }, []);

  const applyStudy = (res: {
    study: Record<string, unknown>;
    header: Record<string, unknown>;
  }) => {
    const st = String(res.header.stage || res.study.stage || 'setup') as StageId;
    const view = STAGES.some((s) => s.id === st)
      ? studyViewForStage(st)
      : studyViewForStage(stageRef.current);
    const slim = applyClientView(res.study, view);
    latestStudyRef.current = slim;
    dirtyKeysRef.current.clear();
    setStudy(slim);
    setHeader(res.header);
    if (STAGES.some((s) => s.id === st)) setStage(st);
  };

  const fetchStudy = useCallback(async (id: string, view?: StudyView) => {
    const v = view ?? studyViewForStage(stageRef.current);
    const res = await api.optGetStudy(id, { view: v });
    return {
      ...res,
      study: applyClientView(res.study, v),
    };
  }, []);

  const refreshHamiltonAttach = useCallback(async (id: string) => {
    if (!id || executor !== 'hamilton') {
      setCanReattach(false);
      return;
    }
    try {
      const info = await api.optHamiltonArray(id);
      setCanReattach(Boolean(info.can_reattach));
    } catch {
      setCanReattach(false);
    }
  }, [executor]);

  const loadStudy = async (id: string) => {
    if (!id) return;
    await flushPatchesNow();
    setBusy(true);
    setErr(null);
    setStatusMsg('Loading study…');
    try {
      const lean = await fetchStudy(id, 'lean');
      const st = String(lean.header.stage || lean.study.stage || 'setup') as StageId;
      const view =
        STAGES.some((s) => s.id === st) ? studyViewForStage(st) : ('lean' as StudyView);
      const res = view === 'lean' ? lean : await fetchStudy(id, view);
      studyViewRef.current = view;
      setSampleTableOpen(false);
      applyStudy(res);
      await refreshHamiltonAttach(id);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
      setStatusMsg(null);
    }
  };

  const createStudy = async () => {
    setBusy(true);
    setErr(null);
    setStatusMsg('Creating study…');
    try {
      const res = await api.optCreateStudy({
        name: 'New optimisation study',
        preset: 'spark_only',
      });
      applyStudy(res);
      setStage('setup');
      await refreshLists();
      setStatusMsg('Study created — configure setup, then open Sampling & HPC');
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const deleteStudy = async (id?: string) => {
    const sid = id || studyId;
    if (!sid) return;
    const label =
      studies.find((s) => String(s.study_id) === sid)?.name ??
      (study && String(study.study_id) === sid ? String(study.name) : sid);
    if (!window.confirm(`Delete optimisation study “${label}”? This cannot be undone.`)) {
      return;
    }
    setBusy(true);
    setErr(null);
    setStatusMsg('Deleting study…');
    try {
      await flushPatchesNow();
      await api.optDeleteStudy(sid);
      if (studyId === sid) {
        latestStudyRef.current = null;
        dirtyKeysRef.current.clear();
        setStudy(null);
        setHeader(null);
        setPlan(null);
        setQuality(null);
        setExportPaths(null);
        setSelectedCell(null);
        setSelectedSample(null);
        setSampleTableOpen(false);
        setStage('setup');
      }
      await refreshLists();
      setStatusMsg('Study deleted');
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
      setStatusMsg(null);
    } finally {
      setBusy(false);
    }
  };

  /**
   * Optimistic local edit + debounced/coalesced PATCH.
   * Avoids stale responses and lost updates when typing limits quickly.
   */
  const flushPatches = () => {
    patchFlushChainRef.current = patchFlushChainRef.current.then(async () => {
      const id = studyIdRef.current;
      if (!id || dirtyKeysRef.current.size === 0) return;
      const keys = [...dirtyKeysRef.current];
      dirtyKeysRef.current.clear();
      const cur = latestStudyRef.current;
      if (!cur) return;
      const payload: Record<string, unknown> = {};
      for (const k of keys) {
        if (k in cur) payload[k] = cur[k];
      }
      if (!Object.keys(payload).length) return;
      try {
        const res = await api.optPatchStudy(id, payload);
        if (studyIdRef.current !== id) return;
        const view = studyViewForStage(stageRef.current);
        if (dirtyKeysRef.current.size > 0) {
          // Newer local edits landed while the request was in flight — keep them.
          const merged = applyClientView({ ...res.study }, view);
          const latest = latestStudyRef.current;
          if (latest) {
            for (const k of dirtyKeysRef.current) {
              if (k in latest) merged[k] = latest[k];
            }
          }
          latestStudyRef.current = merged;
          setStudy(merged);
          setHeader(res.header);
          return;
        }
        const slim = applyClientView(res.study, view);
        latestStudyRef.current = slim;
        setStudy(slim);
        setHeader(res.header);
      } catch (e) {
        setErr(e instanceof Error ? e.message : String(e));
        try {
          const res = await fetchStudy(id);
          if (studyIdRef.current === id && dirtyKeysRef.current.size === 0) {
            applyStudy(res);
          }
        } catch {
          /* ignore */
        }
      }
    });
  };

  const flushPatchesNow = async () => {
    if (patchTimerRef.current) {
      clearTimeout(patchTimerRef.current);
      patchTimerRef.current = null;
    }
    flushPatches();
    await patchFlushChainRef.current;
  };

  const patch = (p: Record<string, unknown>) => {
    if (!studyIdRef.current) return;
    setErr(null);
    setStudy((prev) => {
      if (!prev) return prev;
      const next = { ...prev, ...p };
      latestStudyRef.current = next;
      return next;
    });
    for (const k of Object.keys(p)) dirtyKeysRef.current.add(k);
    if (patchTimerRef.current) clearTimeout(patchTimerRef.current);
    patchTimerRef.current = setTimeout(() => {
      patchTimerRef.current = null;
      flushPatches();
    }, 280);
  };

  const waitJob = async (job: JobRecord) => {
    adoptJob(job);
    let cur = job;
    let lastStudyPoll = 0;
    while (cur.state === 'queued' || cur.state === 'running') {
      await new Promise((r) => setTimeout(r, 400));
      cur = await api.getJob(cur.id);
      syncAdoptedJob(cur);
      // Refresh sampling table as Hamilton shards / local saves land.
      const sid = studyIdRef.current;
      if (sid && Date.now() - lastStudyPoll > 2000) {
        lastStudyPoll = Date.now();
        try {
          const fresh = await fetchStudy(sid, 'lean');
          setStudy(fresh.study);
          if (fresh.header) setHeader(fresh.header);
        } catch {
          /* keep waiting */
        }
      }
    }
    syncAdoptedJob(cur);
    if (cur.state === 'failed' || cur.state === 'cancelled') {
      throw new Error(cur.error || cur.state);
    }
    return cur;
  };

  const rerunSample = async (caseId: string) => {
    if (!studyId) return;
    setBusy(true);
    setErr(null);
    try {
      setStatusMsg(`Re-running ${caseId}…`);
      const res = await api.optRerunSample(studyId, caseId, {
        use_mock: useMock,
        n_workers: nWorkers,
        cancel_running_task: true,
        run_now: true,
      });
      setStudy(res.study);
      if (res.header) setHeader(res.header);
      if (res.message) setStatusMsg(res.message);
      if (res.job) {
        await waitJob(res.job);
        const fresh = await fetchStudy(studyId);
        setStudy(fresh.study);
        if (fresh.header) setHeader(fresh.header);
        setStatusMsg(`Finished re-run of ${caseId}`);
      }
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  /** Always create a fresh study and evaluate one real engine case (not mock). */
  const runEngineSmoke = async () => {
    setBusy(true);
    setErr(null);
    setUseMock(false);
    setPlan(null);
    setQuality(null);
    setExportPaths(null);
    setSelectedCell(null);
    try {
      setStatusMsg('Creating engine smoke study…');
      const created = await api.optCreateStudy({
        name: 'Engine smoke (1 case)',
        preset: 'spark_only',
      });
      applyStudy(created);
      const sid = String(created.study.study_id);
      setStatusMsg('Configuring single operating point…');
      const patched = await api.optPatchStudy(sid, {
        n_samples: 1,
        operating_mode: 'single_operating_point',
        sampling_method: 'latin_hypercube',
        map_axes: {
          speed_rpm_min: 2000,
          speed_rpm_max: 2000,
          speed_rpm_n: 1,
          load_min: 0.48,
          load_max: 0.48,
          load_n: 1,
          load_metric: 'm_o2_g_cycle',
          load_envelope: [],
        },
      });
      applyStudy(patched);
      setStatusMsg('Preparing sample plan…');
      const prep = await api.optPrepareSampling(sid);
      applyStudy(prep);
      setPlan(prep.plan);
      setStage('sampling');
      setStatusMsg('Running real engine case (short cycle limit)…');
      try {
        await api.cancelRunning();
      } catch {
        /* none running */
      }
      const job = await api.optRunSampling(sid, {
        use_mock: false,
        max_cycles: 3,
        n_workers: nWorkers,
      });
      await waitJob(job);
      const final = await fetchStudy(sid, 'lean');
      applyStudy(final);
      setStage('sampling');
      await refreshLists();
      const samplesOut = (final.study.samples as Record<string, unknown>[]) ?? [];
      const first = samplesOut[0];
      const outs = (first?.outputs as Record<string, number> | undefined) ?? {};
      const eta = outs.eta_brake_thermal;
      const status = String(first?.status ?? 'unknown');
      const etaTxt =
        eta != null && Number.isFinite(Number(eta))
          ? `η_b=${(Number(eta) * 100).toFixed(1)}%`
          : 'no η_b';
      setStatusMsg(
        `Engine smoke finished — 1 real case (${status}, ${etaTxt}). See Sampling & HPC table.`,
      );
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
      setStatusMsg(null);
    } finally {
      setBusy(false);
    }
  };

  /** Fresh study + synthetic evaluator only (no Cantera). Exercises full pipeline. */
  const runMockPipeline = async () => {
    setBusy(true);
    setErr(null);
    setUseMock(true);
    setPlan(null);
    setQuality(null);
    setExportPaths(null);
    setSelectedCell(null);
    try {
      setStatusMsg('Creating mock pipeline study…');
      const created = await api.optCreateStudy({
        name: 'Mock pipeline (no engine)',
        preset: 'spark_only',
      });
      applyStudy(created);
      const sid = String(created.study.study_id);
      setStatusMsg('Configuring tiny single-point study…');
      const patched = await api.optPatchStudy(sid, {
        n_samples: 12,
        operating_mode: 'single_operating_point',
        sampling_method: 'latin_hypercube',
        map_axes: {
          speed_rpm_min: 2000,
          speed_rpm_max: 2000,
          speed_rpm_n: 1,
          load_min: 0.48,
          load_max: 0.48,
          load_n: 1,
          load_metric: 'm_o2_g_cycle',
          load_envelope: [],
        },
      });
      applyStudy(patched);
      setStatusMsg('Preparing samples…');
      const prep = await api.optPrepareSampling(sid);
      applyStudy(prep);
      setPlan(prep.plan);
      setStage('sampling');
      setStatusMsg('Running mock (synthetic) evaluations…');
      try {
        await api.cancelRunning();
      } catch {
        /* none running */
      }
      const job = await api.optRunSampling(sid, { use_mock: true });
      await waitJob(job);
      setStatusMsg('Fitting surrogates…');
      const fit = await api.optFitSurrogate(sid);
      applyStudy(fit);
      setQuality(fit.quality);
      setStage('surrogate');
      setStatusMsg('Optimising + confirming (mock)…');
      const job2 = await api.optOptimise(sid, { use_mock: true, confirm: true });
      await waitJob(job2);
      const final = await fetchStudy(sid, 'maps');
      applyStudy(final);
      setStage('map_review');
      await refreshLists();
      setStatusMsg('Mock pipeline complete — synthetic only (no engine). See Map Review.');
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
      setStatusMsg(null);
    } finally {
      setBusy(false);
    }
  };

  const nMapPoints = useMemo(() => {
    if (!study) return 0;
    const axes = (study.map_axes ?? {}) as Record<string, number>;
    const mode = String(study.operating_mode ?? '');
    if (mode === 'single_operating_point') return 1;
    if (mode === 'selected_operating_points') {
      return Math.max(1, ((study.selected_points as unknown[]) ?? []).length);
    }
    return num(axes.speed_rpm_n, 5) * num(axes.load_n, 5);
  }, [study]);

  const samples = (study?.samples as Record<string, unknown>[]) ?? [];
  const mapCells = (study?.map_cells as Record<string, unknown>[]) ?? [];
  const variables = (study?.variables as Record<string, unknown>[]) ?? [];
  const objectives = (study?.objectives as Record<string, unknown>[]) ?? [];
  const constraints = (study?.constraints as Record<string, unknown>[]) ?? [];
  const surrogateMetrics = (study?.surrogate_metrics as Record<string, unknown>[]) ?? [];
  const decisionCols = enabledDecisionColumns(variables);
  const studyLoadMetric = String(
    ((study?.map_axes as Record<string, unknown> | undefined)?.load_metric as string) ??
      'm_o2_g_cycle',
  );
  const loadMetricMeta = loadMetricDef(studyLoadMetric);
  const mapYAxisSelectLabel = (id: MapYAxisId) => {
    if (id === 'load_value') return `Study load · ${loadMetricMeta.short}`;
    return MAP_Y_AXIS_OPTIONS.find((o) => o.id === id)?.label ?? id;
  };
  const sampleStatusCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const s of samples) {
      const st = String(s.status || 'pending');
      counts.set(st, (counts.get(st) ?? 0) + 1);
    }
    return counts;
  }, [samples]);
  const rerunSelectedCount = useMemo(() => {
    let n = 0;
    for (const s of samples) {
      if (s.excluded) continue;
      if (rerunStatuses.has(String(s.status || ''))) n += 1;
    }
    return n;
  }, [samples, rerunStatuses]);
  const selectAllRerunStatuses = () => {
    setRerunStatuses(new Set(RERUN_STATUS_OPTIONS.map((t) => t.id)));
  };
  const clearRerunStatuses = () => {
    setRerunStatuses(new Set());
  };
  const runSelectedStatuses = async () => {
    if (!studyId || rerunStatuses.size === 0 || rerunSelectedCount === 0) return;
    setBusy(true);
    setErr(null);
    try {
      const statuses = [...rerunStatuses];
      const res = await api.optRerunByStatus(studyId, {
        statuses,
        use_mock: useMock,
        n_workers: nWorkers,
        run_now: true,
      });
      setStudy(res.study);
      setHeader(res.header);
      if (res.message) setStatusMsg(res.message);
      if (res.job) {
        const finished = await waitJob(res.job);
        const fresh = await fetchStudy(studyId, 'lean');
        setStudy(fresh.study);
        setHeader(fresh.header);
        await refreshHamiltonAttach(studyId);
        if (
          finished.state === 'warning' &&
          Boolean(
            (finished.result as { detached?: boolean } | null | undefined)?.detached,
          )
        ) {
          setStatusMsg(
            'UI detached from Hamilton (VPN re-login). Slurm still running — re-login VPN, then Reattach.',
          );
        } else {
          setStatusMsg(
            `Overwrote and re-ran ${res.reset_case_ids.length} case(s) (${statuses.join(', ')}).`,
          );
        }
      } else {
        setStatusMsg(
          `Cleared ${res.reset_case_ids.length} case(s) to pending for overwrite (${statuses.join(', ')}).`,
        );
      }
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  const sampleMapCells = useMemo(
    () =>
      samplesAsMapCells(samples, {
        includeNonconverged: Boolean(study?.include_nonconverged_in_fit),
      }),
    [samples, study?.include_nonconverged_in_fit],
  );
  const sampleQtyDefs = useMemo(() => buildSamplingMapQuantities(variables), [variables]);
  const mapQtyDefs = useMemo(
    () => buildOptimisedMapQuantities(variables, objectives),
    [variables, objectives],
  );

  // Drop map selections that no longer exist (e.g. variable disabled).
  useEffect(() => {
    const keys = new Set(sampleQtyDefs.map((q) => q.key));
    setSampleMapQtys((prev) => {
      const kept = prev.filter((k) => keys.has(k));
      return kept.length ? kept : [sampleQtyDefs[0]?.key ?? 'feasible_fraction'];
    });
  }, [sampleQtyDefs]);

  useEffect(() => {
    const keys = new Set(mapQtyDefs.map((q) => q.key));
    setMapQtys((prev) => {
      const kept = prev.filter((k) => keys.has(k));
      return kept.length ? kept : [mapQtyDefs[0]?.key ?? OPT_MAP_QUANTITIES[0].key];
    });
  }, [mapQtyDefs]);

  const stageMeta = STAGES.find((s) => s.id === stage) ?? STAGES[0];
  const goNext = () => {
    if (stageMeta.next) setStage(stageMeta.next);
  };

  // Drop samples in map review / restore them when leaving (UI memory).
  useEffect(() => {
    if (!studyId) {
      studyViewRef.current = null;
      return;
    }
    const view = studyViewForStage(stage);
    const prev = studyViewRef.current;
    studyViewRef.current = view;
    if (prev == null || prev === view) return;
    let cancelled = false;
    void (async () => {
      try {
        await flushPatchesNow();
        if (cancelled) return;
        const res = await fetchStudy(studyId, view);
        if (cancelled || studyIdRef.current !== studyId) return;
        latestStudyRef.current = res.study;
        setStudy(res.study);
        if (res.header) setHeader(res.header);
      } catch {
        /* keep current */
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [stage, studyId, fetchStudy]);

  return (
    <div className="npl-opt">
      <div className="npl-opt__header">
        <div>
          <h2 style={{ margin: 0, fontSize: '1.1rem' }}>Optimisation</h2>
          <p className="npl-opt__lede">
            Build a constrained virtual calibration over a speed–load map: choose decisions and
            limits, run engine samples, fit surrogates, optimise each map cell, then confirm and
            export.
          </p>
          <p className="npl-opt__disclaimer">{DISCLAIMER}</p>
        </div>
        <div className="npl-opt__actions">
          <Button size="sm" kind="primary" disabled={busy} onClick={() => void createStudy()}>
            New study
          </Button>
          <Select
            id="opt-study-pick"
            labelText="Resume study"
            size="sm"
            value={studyId}
            onChange={(e) => {
              const id = e.target.value;
              if (id) void loadStudy(id);
            }}
          >
            <SelectItem value="" text="— select —" />
            {studies.map((s) => (
              <SelectItem
                key={String(s.study_id)}
                value={String(s.study_id)}
                text={`${String(s.name)} (${String(s.status)})`}
              />
            ))}
          </Select>
          <Button
            size="sm"
            kind="danger--tertiary"
            disabled={busy || !studyId}
            onClick={() => void deleteStudy()}
            title="Delete the currently loaded study from disk"
          >
            Delete study
          </Button>
        </div>
      </div>

      <details className="npl-opt__dev">
        <summary>Developer checks (optional)</summary>
        <p>
          Not part of normal use. <strong>One real case</strong> runs a short engine evaluation to
          verify the model path. <strong>Synthetic walkthrough</strong> exercises sample → fit →
          optimise with fake responses (no Cantera).
        </p>
        <div className="npl-opt__dev-actions">
          <Button
            size="sm"
            kind="ghost"
            disabled={busy}
            onClick={() => void runEngineSmoke()}
          >
            One real case
          </Button>
          <Button
            size="sm"
            kind="ghost"
            disabled={busy}
            onClick={() => void runMockPipeline()}
          >
            Synthetic walkthrough
          </Button>
        </div>
      </details>

      {statusMsg && !busy ? (
        <InlineNotification
          kind="info"
          title="Status"
          subtitle={statusMsg}
          lowContrast
          onClose={() => setStatusMsg(null)}
        />
      ) : null}

      {canReattach && executor === 'hamilton' && studyId ? (
        <InlineNotification
          kind="warning"
          title="Hamilton detached (expected)"
          subtitle="Access VPN re-login ~every 12h disconnects the UI from Hamilton. Slurm keeps running. After you re-login to VPN, click Reattach Hamilton job on the Sampling step."
          lowContrast
          hideCloseButton
        />
      ) : null}

      {header ? (
        <div className="npl-opt__status-bar">
          <span>
            <strong>{String(header.name)}</strong>
          </span>
          <Tag type="blue" size="sm">
            {String(header.status)}
          </Tag>
          <span>Model v{String(header.model_version || '—')}</span>
          <span>HPC: {executor}</span>
          <span>
            Sims: {String(header.completed_samples)}/{String(header.total_samples)}
          </span>
          <span>Feasible: {String(header.feasible_count)}</span>
          <span>Stage: {String(header.stage)}</span>
          <span style={{ color: 'var(--npl-muted)' }}>
            Updated {String(header.modified_at || '').slice(0, 19)}
          </span>
        </div>
      ) : (
        <div className="npl-opt__empty">
          <p>
            <strong>Start here:</strong> click <em>New study</em>, then work through steps 1–9 in
            the left nav. Each step explains what it is and what to do next.
          </p>
          <ol className="npl-opt__overview">
            {STAGES.map((s) => (
              <li key={s.id}>
                <strong>{s.title}</strong> — {s.summary}
              </li>
            ))}
          </ol>
        </div>
      )}

      {err ? (
        <InlineNotification
          kind="error"
          title="Optimisation"
          subtitle={err}
          lowContrast
          onClose={() => setErr(null)}
        />
      ) : null}

      {!study ? null : (
        <div className="npl-opt__layout">
          <nav className="npl-opt__nav" aria-label="Optimisation stages">
            {STAGES.map((s) => (
              <button
                key={s.id}
                type="button"
                title={s.summary}
                className={`npl-opt__nav-item ${stage === s.id ? 'active' : ''}`}
                onClick={() => setStage(s.id)}
              >
                <span className="npl-opt__nav-label">{s.label}</span>
                <span className="npl-opt__nav-hint">{s.title}</span>
              </button>
            ))}
          </nav>

          <div className="npl-opt__panel">
            {stage === 'setup' && (
              <section>
                <StageGuide stageId="setup" />
                <TextInput
                  id="opt-name"
                  labelText="Study name"
                  value={String(study.name ?? '')}
                  onChange={(e) => patch({ name: e.target.value })}
                />
                <TextArea
                  id="opt-desc"
                  labelText="Description"
                  value={String(study.description ?? '')}
                  onChange={(e) => patch({ description: e.target.value })}
                />
                <Select
                  id="opt-mode"
                  labelText="Optimisation mode"
                  helperText="Single point = one N/load. Complete map = rectangular speed × load grid."
                  value={String(study.operating_mode)}
                  onChange={(e) => patch({ operating_mode: e.target.value })}
                >
                  <SelectItem value="single_operating_point" text="Single operating point" />
                  <SelectItem value="selected_operating_points" text="Selected operating points" />
                  <SelectItem value="complete_speed_load_map" text="Complete speed–load map" />
                </Select>
                <div className="npl-opt__grid2">
                  <NumberInput
                    id="opt-nmin"
                    label="Speed min [rpm]"
                    value={num((study.map_axes as Record<string, number>)?.speed_rpm_min, 1000)}
                    onChange={(e, state) =>
                      patch({
                        map_axes: {
                          ...(study.map_axes as object),
                          speed_rpm_min: carbonNum(e, state),
                        },
                      })
                    }
                  />
                  <NumberInput
                    id="opt-nmax"
                    label="Speed max [rpm]"
                    value={num((study.map_axes as Record<string, number>)?.speed_rpm_max, 4000)}
                    onChange={(e, state) =>
                      patch({
                        map_axes: {
                          ...(study.map_axes as object),
                          speed_rpm_max: carbonNum(e, state),
                        },
                      })
                    }
                  />
                  <NumberInput
                    id="opt-nn"
                    label="Speed grid count"
                    helperText="Number of speed nodes on a full map"
                    value={num((study.map_axes as Record<string, number>)?.speed_rpm_n, 5)}
                    onChange={(e, state) =>
                      patch({
                        map_axes: {
                          ...(study.map_axes as object),
                          speed_rpm_n: carbonNum(e, state),
                        },
                      })
                    }
                  />
                  <Select
                    id="opt-load-metric"
                    labelText="Load / Y-axis metric"
                    helperText="Defines the map grid Y quantity (O₂ g/cycle, torque, BMEP, …)."
                    value={studyLoadMetric}
                    onChange={(e) => {
                      const next = e.target.value;
                      const def = loadMetricDef(next);
                      const axes = (study.map_axes as Record<string, unknown>) ?? {};
                      patch({
                        map_axes: {
                          ...axes,
                          load_metric: next,
                          // Sensible defaults when switching metric family.
                          load_min: def.defaultMin,
                          load_max: def.defaultMax,
                        },
                      });
                    }}
                  >
                    {LOAD_METRIC_DEFS.map((d) => (
                      <SelectItem key={d.id} value={d.id} text={d.label} />
                    ))}
                  </Select>
                  <NumberInput
                    id="opt-lmin"
                    label={`${loadMetricMeta.short} min`}
                    value={num((study.map_axes as Record<string, number>)?.load_min, loadMetricMeta.defaultMin)}
                    onChange={(e, state) =>
                      patch({
                        map_axes: {
                          ...(study.map_axes as object),
                          load_min: carbonNum(e, state),
                        },
                      })
                    }
                  />
                  <NumberInput
                    id="opt-lmax"
                    label={`${loadMetricMeta.short} max`}
                    value={num((study.map_axes as Record<string, number>)?.load_max, loadMetricMeta.defaultMax)}
                    onChange={(e, state) =>
                      patch({
                        map_axes: {
                          ...(study.map_axes as object),
                          load_max: carbonNum(e, state),
                        },
                      })
                    }
                  />
                  <NumberInput
                    id="opt-ln"
                    label="Load grid count"
                    helperText="Number of load nodes on a full map"
                    value={num((study.map_axes as Record<string, number>)?.load_n, 5)}
                    onChange={(e, state) =>
                      patch({
                        map_axes: {
                          ...(study.map_axes as object),
                          load_n: carbonNum(e, state),
                        },
                      })
                    }
                  />
                  <NumberInput
                    id="opt-seed"
                    label="Random seed"
                    helperText="Reproducible sampling"
                    value={num(study.random_seed, 42)}
                    onChange={(e, state) => patch({ random_seed: carbonNum(e, state) })}
                  />
                </div>
                <p>
                  Map cells to optimise later: <strong>{nMapPoints}</strong>
                </p>
                <Button size="sm" kind="primary" onClick={goNext}>
                  Continue to variables
                </Button>
              </section>
            )}

            {stage === 'variables' && (
              <section>
                <StageGuide stageId="variables" />
                <Select
                  id="opt-preset"
                  labelText="Preset"
                  helperText="Quickly enable a common subset of decision variables"
                  value={String(study.variable_preset ?? 'spark_only')}
                  onChange={(e) => {
                    const preset = e.target.value;
                    const presets = (catalogue?.presets as { id: string; keys: string[] }[]) ?? [];
                    const keys = new Set(presets.find((p) => p.id === preset)?.keys ?? []);
                    const next = variables.map((v) => ({
                      ...v,
                      enabled: keys.has(String(v.key)),
                    }));
                    patch({ variable_preset: preset, variables: next });
                  }}
                >
                  {((catalogue?.presets as { id: string; label: string }[]) ?? []).map((p) => (
                    <SelectItem key={p.id} value={p.id} text={p.label} />
                  ))}
                </Select>
                <p className="npl-opt__field-note">
                  {String(catalogue?.fixed_note ?? '')} Only valve openings (IVO/EVO) appear here;
                  closing angles use a fixed duration from the baseline engine config.
                </p>
                <table className="npl-data-table">
                  <thead>
                    <tr>
                      <th>On</th>
                      <th>Variable</th>
                      <th>Lower</th>
                      <th>Upper</th>
                      <th>Default</th>
                      <th>Max Δ neighbour</th>
                      <th>Units</th>
                    </tr>
                  </thead>
                  <tbody>
                    {variables
                      .map((v, i) => ({ v, i }))
                      .filter(
                        ({ v }) =>
                          !v.ui_hidden && !VALVE_CLOSE_KEYS.has(String(v.key)),
                      )
                      .map(({ v, i }) => {
                      const key = String(v.key);
                      const pairs =
                        (catalogue?.valve_phase_pairs as
                          | { open: string; close: string; duration_deg?: number }[]
                          | undefined) ?? [];
                      const pair = pairs.find((p) => p.open === key);
                      const durNote =
                        pair?.duration_deg != null
                          ? `Fixed ${pair.close.replace('_deg', '').toUpperCase()} = open + ${Number(pair.duration_deg).toFixed(1)}°`
                          : v.notes
                            ? String(v.notes)
                            : null;
                      return (
                      <tr key={key}>
                        <td>
                          <Toggle
                            id={`var-en-${i}`}
                            size="sm"
                            labelA=""
                            labelB=""
                            toggled={Boolean(v.enabled)}
                            onToggle={(checked) => {
                              const next = variables.map((x, j) =>
                                j === i ? { ...x, enabled: checked } : x,
                              );
                              void patch({ variables: next });
                            }}
                          />
                        </td>
                        <td>
                          {String(v.label)}
                          {durNote ? (
                            <div className="npl-opt__field-note">{durNote}</div>
                          ) : null}
                        </td>
                        <td>
                          <input
                            className="npl-opt__cell-input"
                            type="number"
                            step="any"
                            disabled={!v.enabled}
                            key={`${studyId}-${key}-lower`}
                            defaultValue={v.lower == null ? '' : num(v.lower)}
                            onBlur={(e) => {
                              const raw = e.target.value;
                              const val = raw === '' ? null : Number(raw);
                              if (raw !== '' && !Number.isFinite(val as number)) return;
                              if (val === (v.lower == null ? null : num(v.lower))) return;
                              const next = variables.map((x, j) =>
                                j === i ? { ...x, lower: val } : x,
                              );
                              patch({ variables: next });
                              void flushPatchesNow();
                            }}
                          />
                        </td>
                        <td>
                          <input
                            className="npl-opt__cell-input"
                            type="number"
                            step="any"
                            disabled={!v.enabled}
                            key={`${studyId}-${key}-upper`}
                            defaultValue={v.upper == null ? '' : num(v.upper)}
                            onBlur={(e) => {
                              const raw = e.target.value;
                              const val = raw === '' ? null : Number(raw);
                              if (raw !== '' && !Number.isFinite(val as number)) return;
                              if (val === (v.upper == null ? null : num(v.upper))) return;
                              const next = variables.map((x, j) =>
                                j === i ? { ...x, upper: val } : x,
                              );
                              patch({ variables: next });
                              void flushPatchesNow();
                            }}
                          />
                        </td>
                        <td>
                          <input
                            className="npl-opt__cell-input"
                            type="number"
                            step="any"
                            disabled={!v.enabled}
                            key={`${studyId}-${key}-default`}
                            defaultValue={v.default == null ? '' : num(v.default)}
                            onBlur={(e) => {
                              const raw = e.target.value;
                              const val = raw === '' ? null : Number(raw);
                              if (raw !== '' && !Number.isFinite(val as number)) return;
                              if (val === (v.default == null ? null : num(v.default))) return;
                              const next = variables.map((x, j) =>
                                j === i ? { ...x, default: val } : x,
                              );
                              patch({ variables: next });
                              void flushPatchesNow();
                            }}
                          />
                        </td>
                        <td>
                          <input
                            className="npl-opt__cell-input"
                            type="number"
                            step="any"
                            disabled={!v.enabled}
                            title="Max change between adjacent map cells"
                            key={`${studyId}-${key}-delta`}
                            defaultValue={
                              v.max_neighbour_delta == null ? '' : num(v.max_neighbour_delta)
                            }
                            onBlur={(e) => {
                              const raw = e.target.value;
                              const val = raw === '' ? null : Number(raw);
                              if (raw !== '' && !Number.isFinite(val as number)) return;
                              if (
                                val ===
                                (v.max_neighbour_delta == null
                                  ? null
                                  : num(v.max_neighbour_delta))
                              )
                                return;
                              const next = variables.map((x, j) =>
                                j === i ? { ...x, max_neighbour_delta: val } : x,
                              );
                              patch({ variables: next });
                              void flushPatchesNow();
                            }}
                          />
                        </td>
                        <td>{String(v.units)}</td>
                      </tr>
                      );
                    })}
                  </tbody>
                </table>
                <div className="npl-opt__footer-actions">
                  <Button size="sm" kind="primary" onClick={goNext}>
                    Continue to objectives
                  </Button>
                </div>
              </section>
            )}

            {stage === 'objectives' && (
              <section>
                <StageGuide stageId="objectives" />
                <Select
                  id="opt-mo"
                  labelText="Multi-objective mode"
                  helperText="Single = one primary metric. Weighted sum / Pareto need several objectives enabled."
                  value={String(study.multi_objective_mode ?? 'single')}
                  onChange={(e) => patch({ multi_objective_mode: e.target.value })}
                >
                  <SelectItem value="single" text="Single primary objective" />
                  <SelectItem value="weighted_sum" text="Weighted sum" />
                  <SelectItem value="pareto" text="Pareto (NSGA-II)" />
                </Select>
                <p className="npl-opt__field-note">
                  Constraint violations are never folded into a soft weighted objective — they stay
                  hard/advisory filters. Changing objectives does <strong>not</strong> re-run
                  sampling; clear stored maps, re-fit surrogates, then re-search maps.
                </p>
                <table className="npl-data-table">
                  <thead>
                    <tr>
                      <th>On</th>
                      <th>Primary</th>
                      <th>Objective</th>
                      <th>Sense</th>
                      <th>Weight</th>
                      <th>Metric</th>
                    </tr>
                  </thead>
                  <tbody>
                    {objectives.map((o, i) => (
                      <tr key={String(o.key)}>
                        <td>
                          <Toggle
                            id={`obj-en-${i}`}
                            size="sm"
                            labelA=""
                            labelB=""
                            toggled={Boolean(o.enabled)}
                            onToggle={(checked) => {
                              const next = objectives.map((x, j) =>
                                j === i ? { ...x, enabled: checked } : x,
                              );
                              void patch({ objectives: next });
                            }}
                          />
                        </td>
                        <td>{o.primary ? '●' : ''}</td>
                        <td>{String(o.label)}</td>
                        <td>{String(o.sense)}</td>
                        <td>
                          <input
                            className="npl-opt__cell-input"
                            type="number"
                            step="0.1"
                            min={0}
                            disabled={!o.enabled}
                            key={`${studyId}-${String(o.key)}-weight`}
                            defaultValue={num(o.weight, 1)}
                            onBlur={(e) => {
                              const val = Number(e.target.value);
                              if (!Number.isFinite(val) || val === num(o.weight, 1)) return;
                              const next = objectives.map((x, j) =>
                                j === i ? { ...x, weight: val } : x,
                              );
                              patch({ objectives: next });
                              void flushPatchesNow();
                            }}
                          />
                        </td>
                        <td>
                          <code>{String(o.metric)}</code>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <Button
                  size="sm"
                  kind="tertiary"
                  onClick={() => {
                    const cat = (catalogue?.objectives as Record<string, unknown>[]) ?? [];
                    if (!cat.length) return;
                    const next = cat.map((c, i) => ({
                      key: c.key,
                      label: c.label,
                      metric: c.metric,
                      sense: c.sense,
                      weight: 1,
                      primary: i === 0,
                      enabled: i < 2,
                      region: 'all',
                    }));
                    void patch({ objectives: next });
                  }}
                >
                  Load objective catalogue (enable first two)
                </Button>
                <div className="npl-opt__footer-actions">
                  <Button size="sm" kind="primary" onClick={goNext}>
                    Continue to constraints
                  </Button>
                </div>
              </section>
            )}

            {stage === 'constraints' && (
              <section>
                <StageGuide stageId="constraints" />
                <p className="npl-opt__field-note">
                  Edit limit and safety margin, then click outside the field to save. Hard =
                  must satisfy; advisory = reported but may not block. Edits reclassify completed
                  samples immediately — no engine re-run.
                </p>
                <Toggle
                  id="opt-include-nc"
                  labelText="Include numerical non-convergence in surrogate / map fit"
                  toggled={Boolean(study.include_nonconverged_in_fit)}
                  onToggle={(checked) => {
                    patch({ include_nonconverged_in_fit: checked });
                    void flushPatchesNow();
                  }}
                />
                <p className="npl-opt__field-note">
                  Off (default): only feasible samples train surrogates. On: keep NC cases that still
                  have KPIs (turns off the min_converged hard constraint).
                </p>                <table className="npl-data-table">
                  <thead>
                    <tr>
                      <th>On</th>
                      <th>Constraint</th>
                      <th>Op</th>
                      <th>Limit</th>
                      <th>Safety margin</th>
                      <th>Hard</th>
                    </tr>
                  </thead>
                  <tbody>
                    {constraints.map((c, i) => (
                      <tr key={String(c.key)}>
                        <td>
                          <Toggle
                            id={`con-en-${i}`}
                            size="sm"
                            labelA=""
                            labelB=""
                            toggled={Boolean(c.enabled)}
                            onToggle={(checked) => {
                              const next = constraints.map((x, j) =>
                                j === i ? { ...x, enabled: checked } : x,
                              );
                              patch({ constraints: next });
                            }}
                          />
                        </td>
                        <td>
                          {String(c.label)}
                          <div style={{ fontSize: '0.75rem', color: 'var(--npl-muted)' }}>
                            {String(c.metric)} [{String(c.units || '–')}]
                          </div>
                        </td>
                        <td>
                          <select
                            className="npl-opt__cell-input"
                            disabled={!c.enabled}
                            value={String(c.operator)}
                            onChange={(e) => {
                              const next = constraints.map((x, j) =>
                                j === i ? { ...x, operator: e.target.value } : x,
                              );
                              patch({ constraints: next });
                            }}
                          >
                            <option value="<=">≤</option>
                            <option value=">=">≥</option>
                            <option value="<">&lt;</option>
                            <option value=">">&gt;</option>
                            <option value="==">=</option>
                          </select>
                        </td>
                        <td>
                          <input
                            className="npl-opt__cell-input"
                            type="number"
                            step="any"
                            disabled={!c.enabled}
                            key={`${studyId}-${String(c.key)}-limit`}
                            defaultValue={num(c.limit)}
                            onBlur={(e) => {
                              const val = Number(e.target.value);
                              if (!Number.isFinite(val) || val === num(c.limit)) return;
                              const next = constraints.map((x, j) =>
                                j === i ? { ...x, limit: val } : x,
                              );
                              patch({ constraints: next });
                              void flushPatchesNow();
                            }}
                          />
                        </td>
                        <td>
                          <input
                            className="npl-opt__cell-input"
                            type="number"
                            step="any"
                            disabled={!c.enabled}
                            key={`${studyId}-${String(c.key)}-margin`}
                            defaultValue={num(c.safety_margin)}
                            onBlur={(e) => {
                              const val = Number(e.target.value);
                              if (!Number.isFinite(val) || val === num(c.safety_margin)) return;
                              const next = constraints.map((x, j) =>
                                j === i ? { ...x, safety_margin: val } : x,
                              );
                              patch({ constraints: next });
                              void flushPatchesNow();
                            }}
                          />
                        </td>
                        <td>
                          <Toggle
                            id={`con-hard-${i}`}
                            size="sm"
                            labelA="adv"
                            labelB="hard"
                            disabled={!c.enabled}
                            toggled={Boolean(c.hard)}
                            onToggle={(checked) => {
                              const next = constraints.map((x, j) =>
                                j === i ? { ...x, hard: checked } : x,
                              );
                              patch({ constraints: next });
                            }}
                          />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <div className="npl-opt__footer-actions">
                  <Button size="sm" kind="primary" onClick={goNext}>
                    Continue to sampling
                  </Button>
                </div>
              </section>
            )}

            {stage === 'sampling' && (
              <section>
                <StageGuide stageId="sampling" />
                <Select
                  id="opt-samp"
                  labelText="Sampling method"
                  helperText="How decision-space samples are placed before running the engine"
                  value={String(study.sampling_method)}
                  onChange={(e) => patch({ sampling_method: e.target.value })}
                >
                  <SelectItem value="latin_hypercube" text="Latin hypercube" />
                  <SelectItem value="sobol" text="Sobol sequence" />
                  <SelectItem value="full_factorial" text="Full factorial (small studies)" />
                  <SelectItem value="adaptive" text="Adaptive (initial LHS + infill)" />
                </Select>
                <NumberInput
                  id="opt-nsamp"
                  label="Number of samples / cases"
                  helperText="More samples → better surrogates, longer runtime"
                  value={num(study.n_samples, 32)}
                  onChange={(e, state) => patch({ n_samples: carbonNum(e, state) })}
                />
                <NumberInput
                  id="opt-cpj"
                  label="Cases per scheduler job"
                  value={num(study.cases_per_job, 16)}
                  onChange={(e, state) => patch({ cases_per_job: carbonNum(e, state) })}
                />
                <Toggle
                  id="opt-mock"
                  labelText="Synthetic responses (no engine) — for plumbing tests only"
                  toggled={useMock}
                  onToggle={setUseMock}
                />
                <ol className="npl-opt__steps-inline">
                  <li>Prepare sample plan — builds the case list (no sims yet).</li>
                  <li>
                    Submit simulations — runs pending cases
                    {executor === 'hamilton'
                      ? ' on Hamilton (1-core Slurm array; multi-day wall). Access VPN re-login ~every 12h disconnects the UI (expected) — Slurm keeps running; re-login VPN then Reattach Hamilton job.'
                      : ' in parallel on this machine (uses available CPUs up to the Workers maximum)'}
                    .
                  </li>
                  <li>
                    Overwrite &amp; re-run — tick Incomplete / Non-conv. (or Select all), then
                    Overwrite &amp; run selected. Those rows are cleared and re-simulated in place;
                    feasible and other unchecked cases stay put.
                  </li>
                  <li>Optional: add adaptive infill if coverage is thin.</li>
                  <li>
                    Clear run cache — wipe stored results <em>and</em> the sample case list so you
                    start fresh (Prepare sample plan again, then Submit).
                  </li>
                </ol>
                <div className="npl-opt__samp-actions">
                  <div className="npl-opt__samp-primary">
                    <Button
                      size="sm"
                      kind="tertiary"
                      disabled={busy}
                      onClick={() => {
                        void (async () => {
                          setBusy(true);
                          try {
                            const res = await api.optPrepareSampling(studyId);
                            setStudy(res.study);
                            setHeader(res.header);
                            setPlan(res.plan);
                          } catch (e) {
                            setErr(e instanceof Error ? e.message : String(e));
                          } finally {
                            setBusy(false);
                          }
                        })();
                      }}
                    >
                      1. Prepare sample plan
                    </Button>
                    <Button
                      size="sm"
                      kind="primary"
                      disabled={busy}
                      onClick={() => {
                        void (async () => {
                          setBusy(true);
                          try {
                            const submitted = await api.optRunSampling(studyId, {
                              use_mock: useMock,
                              n_workers: nWorkers,
                            });
                            const finished = await waitJob(submitted);
                            const res = await fetchStudy(studyId, 'lean');
                            setStudy(res.study);
                            setHeader(res.header);
                            await refreshHamiltonAttach(studyId);
                            if (
                              finished.state === 'warning' &&
                              Boolean(
                                (finished.result as { detached?: boolean } | null | undefined)
                                  ?.detached,
                              )
                            ) {
                              setStatusMsg(
                                'UI detached from Hamilton (VPN re-login). Slurm still running — re-login VPN, then Reattach.',
                              );
                            }
                          } catch (e) {
                            setErr(e instanceof Error ? e.message : String(e));
                          } finally {
                            setBusy(false);
                          }
                        })();
                      }}
                    >
                      2. Submit simulations
                    </Button>
                    {executor === 'hamilton' ? (
                      <Button
                        size="sm"
                        kind="tertiary"
                        disabled={busy}
                        title="Expected after Access VPN ~12h re-login: UI disconnects while Slurm keeps running. Re-login VPN, then click here to resume polling."
                        onClick={() => {
                          void (async () => {
                            setBusy(true);
                            try {
                              const submitted = await api.optReattachHamilton(studyId);
                              const finished = await waitJob(submitted);
                              const res = await fetchStudy(studyId, 'lean');
                              setStudy(res.study);
                              setHeader(res.header);
                              await refreshHamiltonAttach(studyId);
                              const detached = Boolean(
                                (finished.result as { detached?: boolean } | null | undefined)
                                  ?.detached,
                              );
                              if (finished.state === 'warning' && detached) {
                                setStatusMsg(
                                  'Still detached — re-login Access VPN, then Reattach again.',
                                );
                              } else {
                                setStatusMsg('Reattached and synced study from Hamilton');
                                setCanReattach(false);
                              }
                            } catch (e) {
                              setErr(e instanceof Error ? e.message : String(e));
                            } finally {
                              setBusy(false);
                            }
                          })();
                        }}
                      >
                        Reattach Hamilton job
                      </Button>
                    ) : null}
                    <Button
                      size="sm"
                      kind="tertiary"
                      disabled={busy}
                      onClick={() => {
                        void (async () => {
                          setBusy(true);
                          try {
                            const res = await api.optAdaptiveSample(studyId, 8);
                            setStudy(res.study);
                            setHeader(res.header);
                          } catch (e) {
                            setErr(e instanceof Error ? e.message : String(e));
                          } finally {
                            setBusy(false);
                          }
                        })();
                      }}
                    >
                      Add adaptive infill (8)
                    </Button>
                    <Button
                      size="sm"
                      kind="danger--tertiary"
                      disabled={busy || !studyId}
                      title="Delete cached results and discard the sample case list"
                      onClick={() => {
                        void (async () => {
                          if (
                            !window.confirm(
                              'Clear this study’s run cache and discard the sample case list?\n\n' +
                                'The table will be empty. Use “Prepare sample plan” to rebuild cases, then Submit.',
                            )
                          ) {
                            return;
                          }
                          setBusy(true);
                          try {
                            const res = await api.optClearCache(studyId, {
                              resetSamples: true,
                              clearPlan: true,
                            });
                            setStudy(res.study);
                            setHeader(res.header);
                            setPlan(res.plan);
                          } catch (e) {
                            setErr(e instanceof Error ? e.message : String(e));
                          } finally {
                            setBusy(false);
                          }
                        })();
                      }}
                    >
                      Clear run cache
                    </Button>
                  </div>
                  <aside className="npl-opt__rerun-panel" aria-label="Overwrite and re-run by status">
                    <div className="npl-opt__rerun-panel-head">
                      <span className="npl-opt__rerun-panel-title">Overwrite &amp; re-run</span>
                      <div className="npl-opt__rerun-panel-head-actions">
                        <Button
                          size="sm"
                          kind="ghost"
                          disabled={busy}
                          onClick={selectAllRerunStatuses}
                        >
                          Select all
                        </Button>
                        <Button
                          size="sm"
                          kind="ghost"
                          disabled={busy || rerunStatuses.size === 0}
                          onClick={clearRerunStatuses}
                        >
                          Clear
                        </Button>
                      </div>
                    </div>
                    <p className="npl-opt__rerun-panel-note">
                      Same case rows — clears cache/outputs, then re-simulates. Feasible and other
                      unchecked statuses are left alone.
                    </p>
                    <div className="npl-opt__rerun-checks">
                      {RERUN_STATUS_OPTIONS.map((tag) => {
                        const count = sampleStatusCounts.get(tag.id) ?? 0;
                        return (
                          <Checkbox
                            key={tag.id}
                            id={`opt-rerun-status-${tag.id}`}
                            labelText={`${tag.label} (${count})`}
                            checked={rerunStatuses.has(tag.id)}
                            disabled={busy || count === 0}
                            onChange={(_e, { checked }) => {
                              setRerunStatuses((prev) => {
                                const next = new Set(prev);
                                if (checked) next.add(tag.id);
                                else next.delete(tag.id);
                                return next;
                              });
                            }}
                          />
                        );
                      })}
                    </div>
                    <Button
                      size="sm"
                      kind="tertiary"
                      disabled={busy || rerunSelectedCount === 0}
                      title="Wipe prior results for the ticked statuses and re-run those cases in place"
                      onClick={() => void runSelectedStatuses()}
                    >
                      Overwrite &amp; run selected ({rerunSelectedCount})
                    </Button>
                  </aside>
                </div>
                {job &&
                job.kind.includes('optimisation_sampling') &&
                (busy || job.state === 'running') ? (
                  <div style={{ marginTop: '1rem', maxWidth: 480 }}>
                    <ProgressBar
                      label="Sampling progress"
                      helperText={(() => {
                        const latest =
                          [...messages]
                            .reverse()
                            .find(
                              (m) =>
                                m.source === 'optimisation' ||
                                m.source === 'hamilton' ||
                                /^worker-\d+$/.test(m.source),
                            )?.text ?? '';
                        const eta = jobEtaLabel(job, latest);
                        const base =
                          latest ||
                          job.message ||
                          `${job.kind} · ${(job.progress * 100).toFixed(0)}%`;
                        return eta ? `${base} · ${eta}` : base;
                      })()}
                      value={Math.round((job.progress ?? 0) * 100)}
                      max={100}
                    />
                  </div>
                ) : null}
                {plan ? (
                  <ul style={{ fontSize: '0.85rem' }}>
                    <li>Cases: {String(plan.n_cases)}</li>
                    <li>Pending: {String(plan.pending)}</li>
                    <li>Cached (skipped): {String(plan.cached)}</li>
                    <li>Invalid removed: {String(plan.invalid)}</li>
                    <li>Estimated jobs: {String(plan.estimated_jobs)}</li>
                  </ul>
                ) : null}
                {sampleMapCells.length > 0 ? (
                  <div style={{ marginTop: '0.75rem' }}>
                    <PlotPicker
                      title="Sampling map colour axes (max 2 — Plotly memory)"
                      options={sampleQtyDefs.map((q) => ({ id: q.key, label: q.label }))}
                      selected={sampleMapQtys}
                      onChange={setSampleMapQtys}
                      maxSelected={2}
                    />
                    <Checkbox
                      id="opt-sample-map-contour"
                      labelText="Show as contour plots"
                      checked={mapAsContour}
                      onChange={(_e, { checked }) => setMapAsContour(Boolean(checked))}
                    />
                    <Select
                      id="opt-sample-map-yaxis"
                      labelText="Map Y-axis"
                      helperText="Study load uses the grid metric. Torque / BMEP remap from sample KPIs; contours fill only inside the run-point hull."
                      value={mapYAxis}
                      onChange={(e) => setMapYAxis(e.target.value as MapYAxisId)}
                    >
                      {MAP_Y_AXIS_OPTIONS.map((o) => (
                        <SelectItem key={o.id} value={o.id} text={mapYAxisSelectLabel(o.id)} />
                      ))}
                    </Select>
                    <p className="npl-opt__field-note">
                      Each selected quantity is a separate speed–load map. Coloured if any sample
                      at that cell is feasible; grey otherwise. Enabled decisions (spark, IVC,
                      EVO, …) appear here so you can plot all of them.
                    </p>
                    <div className="npl-figure-grid npl-figure-grid--maps">
                    {sampleMapQtys.map((key) => {
                      const def =
                        sampleQtyDefs.find((q) => q.key === key) ?? sampleQtyDefs[0];
                      if (!def) return null;
                      const hm = optimisationHeatmap(sampleMapCells, def.key, def.from, {
                        scale: def.scale ?? 1,
                        decisionField: 'decision_raw',
                        title: def.label,
                        style: mapAsContour ? 'contour' : 'heatmap',
                        yAxis: mapYAxis,
                        studyLoadMetric,
                      });
                      return (
                        <PlotContainer
                          key={`sample-map-${key}`}
                          title={def.label}
                          subtitle={`${mapAsContour ? 'Contour' : 'Heatmap'} · speed–load · sample stage`}
                          chartId={`NL-OPT-SAMPLE-MAP-${key}`}
                          data={hm.data}
                          layout={hm.layout}
                          styleTraces={false}
                          useResizeHandler={false}
                          isMap
                          height={FIG_HEIGHT_MAP}
                        />
                      );
                    })}
                    </div>
                  </div>
                ) : null}
                <div className="npl-opt__sample-summary">
                  <div className="npl-opt__sample-filter-tags">
                    {SAMPLE_STATUS_TAGS.map((tag) => {
                      const count = sampleStatusCounts.get(tag.id) ?? 0;
                      if (count === 0) return null;
                      return (
                        <Tag key={tag.id} type={tag.type} size="sm">
                          {tag.label} · {count}
                        </Tag>
                      );
                    })}
                  </div>
                  <div className="npl-opt__sample-filter-meta">
                    {samples.length.toLocaleString()} samples in memory
                    {samples.length > 0
                      ? ' — open the table to search, filter, and inspect rows.'
                      : '.'}
                  </div>
                  <Button
                    size="sm"
                    kind="tertiary"
                    disabled={samples.length === 0}
                    onClick={() => setSampleTableOpen(true)}
                  >
                    Browse samples…
                  </Button>
                </div>
                <div className="npl-opt__footer-actions">
                  <Button
                    size="sm"
                    kind="primary"
                    disabled={!samples.some((s) => String(s.status) !== 'pending')}
                    title={
                      samples.some((s) => String(s.status) !== 'pending')
                        ? undefined
                        : 'Submit simulations first'
                    }
                    onClick={goNext}
                  >
                    Continue to surrogates
                  </Button>
                </div>
              </section>
            )}

            {stage === 'surrogate' && (
              <section>
                <StageGuide stageId="surrogate" />
                <Select
                  id="opt-surr"
                  labelText="Surrogate type"
                  helperText="RBF always works. GPR / random forest need scikit-learn."
                  value={String(study.surrogate_kind ?? 'rbf')}
                  onChange={(e) => patch({ surrogate_kind: e.target.value })}
                >
                  <SelectItem value="rbf" text="RBF (scipy, always available)" />
                  <SelectItem value="gpr" text="Gaussian process (needs scikit-learn)" />
                  <SelectItem value="random_forest" text="Random forest (needs scikit-learn)" />
                </Select>
                <p className="npl-opt__field-note">
                  Metrics use a validation split. Install optional deps with{' '}
                  <code>pip install noble-loop[optimisation]</code> for GPR/RF. Fitting uses existing
                  samples only — change objectives or the non-convergence toggle, then Fit again
                  (no new engine runs).
                </p>
                <Toggle
                  id="opt-include-nc-surr"
                  labelText="Include numerical non-convergence in fit"
                  toggled={Boolean(study.include_nonconverged_in_fit)}
                  onToggle={(checked) => {
                    patch({ include_nonconverged_in_fit: checked });
                    void flushPatchesNow();
                  }}
                />
                <Button
                  size="sm"
                  kind="primary"
                  disabled={busy}
                  onClick={() => {
                    void (async () => {
                      setBusy(true);
                      try {
                        await flushPatchesNow();
                        const res = await api.optFitSurrogate(studyId);
                        const slim = applyClientView(
                          res.study,
                          studyViewForStage(stageRef.current),
                        );
                        setStudy(slim);
                        setHeader(res.header);
                        setQuality(res.quality);
                      } catch (e) {
                        setErr(e instanceof Error ? e.message : String(e));
                      } finally {
                        setBusy(false);
                      }
                    })();
                  }}
                >
                  Fit surrogates
                </Button>
                {quality ? (
                  <InlineNotification
                    kind={quality.ok ? 'success' : 'warning'}
                    title="Data quality"
                    subtitle={
                      quality.additional_sampling_recommended
                        ? 'Additional sampling recommended'
                        : `Feasible ${(quality as { n_feasible?: number }).n_feasible ?? '—'}/${(quality as { n?: number }).n ?? '—'}`
                    }
                    lowContrast
                    hideCloseButton
                  />
                ) : null}
                <table className="npl-data-table">
                  <thead>
                    <tr>
                      <th>Metric</th>
                      <th>R²</th>
                      <th>RMSE</th>
                      <th>MAE</th>
                      <th>n_train</th>
                      <th>n_val</th>
                      <th>Warnings</th>
                    </tr>
                  </thead>
                  <tbody>
                    {surrogateMetrics.map((m) => (
                      <tr key={String(m.metric)}>
                        <td>{String(m.metric)}</td>
                        <td>{num(m.r2).toFixed(3)}</td>
                        <td>{num(m.rmse).toFixed(4)}</td>
                        <td>{num(m.mae).toFixed(4)}</td>
                        <td>{String(m.n_train)}</td>
                        <td>{String(m.n_val)}</td>
                        <td>{((m.warnings as string[]) ?? []).join('; ')}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <div className="npl-opt__footer-actions">
                  <Button size="sm" kind="primary" onClick={goNext}>
                    Continue to optimisation
                  </Button>
                </div>
              </section>
            )}

            {stage === 'optimisation' && (
              <section>
                <StageGuide stageId="optimisation" />
                <Toggle
                  id="opt-mock2"
                  labelText="Confirm with synthetic model (tests only — leave off for real engine)"
                  toggled={useMock}
                  onToggle={setUseMock}
                />
                <p className="npl-opt__hint" style={{ fontSize: '0.85rem', color: 'var(--npl-muted)' }}>
                  Surrogate search is cheap and does not re-run sampling. Full-model confirmation of
                  each map cell runs in parallel
                  {executor === 'hamilton'
                    ? ' on Hamilton (same 1-core job-array model as sampling — any free nodes).'
                    : ' locally (uses available CPUs up to the Workers maximum).'}{' '}
                  After changing objectives, re-fit surrogates first, then search maps again.
                </p>
                <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
                  <Button
                    size="sm"
                    kind="primary"
                    disabled={busy}
                    onClick={() => {
                      void (async () => {
                        setBusy(true);
                        try {
                          await flushPatchesNow();
                          const jobRec = await api.optOptimise(studyId, {
                            use_mock: useMock,
                            confirm: false,
                            n_workers: nWorkers,
                          });
                          await waitJob(jobRec);
                          const res = await fetchStudy(studyId, 'maps');
                          setStudy(res.study);
                          setHeader(res.header);
                          setStage('map_review');
                          setStatusMsg(
                            'Surrogate map search done — no full-model confirmation. Use “Search maps + full-model confirm” when you want engine verification.',
                          );
                        } catch (e) {
                          setErr(e instanceof Error ? e.message : String(e));
                        } finally {
                          setBusy(false);
                        }
                      })();
                    }}
                  >
                    Search maps (surrogate only)
                  </Button>
                  <Button
                    size="sm"
                    kind="tertiary"
                    disabled={busy}
                    onClick={() => {
                      void (async () => {
                        setBusy(true);
                        try {
                          await flushPatchesNow();
                          const jobRec = await api.optOptimise(studyId, {
                            use_mock: useMock,
                            confirm: true,
                            n_workers: nWorkers,
                          });
                          await waitJob(jobRec);
                          const res = await fetchStudy(studyId, 'maps');
                          setStudy(res.study);
                          setHeader(res.header);
                          setStage('map_review');
                        } catch (e) {
                          setErr(e instanceof Error ? e.message : String(e));
                        } finally {
                          setBusy(false);
                        }
                      })();
                    }}
                  >
                    Search maps + full-model confirm
                  </Button>
                </div>
                {busy ||
                (job &&
                  (job.kind.includes('optimisation_map') ||
                    job.kind.includes('optimisation_confirm')) &&
                  job.state === 'running') ? (
                  <div style={{ marginTop: '1rem', maxWidth: 480 }}>
                    <ProgressBar
                      label="Map optimisation progress"
                      helperText={(() => {
                        const latest =
                          [...messages]
                            .reverse()
                            .find(
                              (m) =>
                                m.source === 'optimisation' ||
                                m.source === 'hamilton' ||
                                /^worker-\d+$/.test(m.source),
                            )?.text ?? '';
                        const eta = job ? jobEtaLabel(job, latest) : null;
                        const base =
                          latest ||
                          job?.message ||
                          (job
                            ? `${job.kind} · ${(job.progress * 100).toFixed(0)}%`
                            : 'Starting…');
                        return eta ? `${base} · ${eta}` : base;
                      })()}
                      value={Math.round((job?.progress ?? 0) * 100)}
                      max={100}
                    />
                  </div>
                ) : null}
                {((study.pareto_front as unknown[]) ?? []).length > 0 ? (
                  <p>
                    Pareto candidates stored: {(study.pareto_front as unknown[]).length}
                  </p>
                ) : null}
              </section>
            )}

            {stage === 'map_review' && (
              <section>
                <StageGuide stageId="map_review" />
                <p className="npl-opt__disclaimer">{DISCLAIMER}</p>
                <div className="npl-opt__grid2">
                  <Select
                    id="opt-dec-field"
                    labelText="Decision layer"
                    helperText="Raw = independent cell optima. Smoothed = neighbour-regularised. Confirmed = full-model accepted."
                    value={decisionField}
                    onChange={(e) =>
                      setDecisionField(
                        e.target.value as
                          | 'decision_raw'
                          | 'decision_smoothed'
                          | 'decision_confirmed',
                      )
                    }
                  >
                    <SelectItem value="decision_raw" text="Raw independent optimum" />
                    <SelectItem value="decision_smoothed" text="Smoothed requested" />
                    <SelectItem value="decision_confirmed" text="Confirmed feasible" />
                  </Select>
                </div>
                <PlotPicker
                  title="Map colour axes (max 2 — Plotly memory)"
                  options={mapQtyDefs.map((q) => ({ id: q.key, label: q.label }))}
                  selected={mapQtys}
                  onChange={setMapQtys}
                  maxSelected={2}
                />
                <Checkbox
                  id="opt-map-contour"
                  labelText="Show as contour plots"
                  checked={mapAsContour}
                  onChange={(_e, { checked }) => setMapAsContour(Boolean(checked))}
                />
                <Select
                  id="opt-map-yaxis"
                  labelText="Map Y-axis"
                  helperText="Study load uses the optimisation grid. Torque / BMEP remap from cell KPIs; contours fill only inside the run-point hull."
                  value={mapYAxis}
                  onChange={(e) => setMapYAxis(e.target.value as MapYAxisId)}
                >
                  {MAP_Y_AXIS_OPTIONS.map((o) => (
                    <SelectItem key={o.id} value={o.id} text={mapYAxisSelectLabel(o.id)} />
                  ))}
                </Select>
                <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
                  <Button
                    size="sm"
                    kind="tertiary"
                    disabled={busy || !mapCells.length}
                    onClick={() => {
                      void (async () => {
                        setBusy(true);
                        try {
                          const res = await api.optSmoothMaps(studyId, {
                            confirm_after: false,
                            use_mock: useMock,
                            n_workers: nWorkers,
                          });
                          setStudy(
                            applyClientView(res.study, studyViewForStage(stageRef.current)),
                          );
                          if (res.header) setHeader(res.header);
                        } catch (e) {
                          setErr(e instanceof Error ? e.message : String(e));
                        } finally {
                          setBusy(false);
                        }
                      })();
                    }}
                  >
                    Smooth maps (no re-sim)
                  </Button>
                  <Button
                    size="sm"
                    kind="tertiary"
                    disabled={busy || !mapCells.length}
                    onClick={() => {
                      void (async () => {
                        setBusy(true);
                        try {
                          const res = await api.optSmoothMaps(studyId, {
                            confirm_after: true,
                            use_mock: useMock,
                            n_workers: nWorkers,
                          });
                          setStudy(
                            applyClientView(res.study, studyViewForStage(stageRef.current)),
                          );
                          if (res.job) await waitJob(res.job);
                          const fresh = await fetchStudy(studyId, 'maps');
                          setStudy(fresh.study);
                          setHeader(fresh.header);
                        } catch (e) {
                          setErr(e instanceof Error ? e.message : String(e));
                        } finally {
                          setBusy(false);
                        }
                      })();
                    }}
                  >
                    Smooth maps + re-confirm
                  </Button>
                </div>
                {mapCells.length > 0 ? (
                  <>
                    <div className="npl-figure-grid npl-figure-grid--maps">
                    {mapQtys.map((key) => {
                      const def = mapQtyDefs.find((q) => q.key === key) ?? mapQtyDefs[0];
                      if (!def) return null;
                      const hm = optimisationHeatmap(mapCells, def.key, def.from, {
                        scale: def.scale ?? 1,
                        decisionField,
                        title: def.label,
                        style: mapAsContour ? 'contour' : 'heatmap',
                        yAxis: mapYAxis,
                        studyLoadMetric,
                      });
                      return (
                        <PlotContainer
                          key={`opt-map-${key}`}
                          title={def.label}
                          subtitle={`${mapAsContour ? 'Contour' : 'Heatmap'} · ${decisionField.replace(/_/g, ' ')}`}
                          chartId={`NL-OPT-MAP-${key}`}
                          data={hm.data}
                          layout={hm.layout}
                          styleTraces={false}
                          useResizeHandler={false}
                          isMap
                          height={FIG_HEIGHT_MAP}
                        />
                      );
                    })}
                    </div>
                    <p className="npl-opt__field-note">
                      Full speed–load grid: coloured = feasible; grey = constraint
                      violation, non-convergence, failure, pending, or unconfirmed
                      (when viewing the confirmed decision layer).
                    </p>
                    {(() => {
                      const lim = limitingConstraintMap(mapCells, {
                        yAxis: mapYAxis,
                        studyLoadMetric,
                      });
                      return (
                        <PlotContainer
                          title="Limiting constraint"
                          subtitle="Binding constraint identity across the speed–load map"
                          chartId="NL-OPT-LIM"
                          data={lim.data}
                          layout={lim.layout}
                          styleTraces={false}
                          useResizeHandler={false}
                          isMap
                          height={FIG_HEIGHT_MAP}
                        />
                      );
                    })()}
                  </>
                ) : null}
                <div className="npl-opt__scroll">
                  <table className="npl-data-table">
                    <thead>
                      <tr>
                        <th>N [rpm]</th>
                        <th>{loadMetricMeta.short}</th>
                        {decisionCols.map((col) => (
                          <th key={col.key}>{col.label}</th>
                        ))}
                        <th>η_b</th>
                        <th>Status</th>
                        <th>Confirmed</th>
                        <th>Limiting</th>
                        <th>Conf. err</th>
                      </tr>
                    </thead>
                    <tbody>
                      {mapCells.map((c, i) => {
                        const raw = cellDecision(c, decisionField);
                        const objs = (c.objectives ?? {}) as Record<string, number>;
                        return (
                          <tr
                            key={i}
                            style={{ cursor: 'pointer' }}
                            onClick={() => setSelectedCell(c)}
                          >
                            <td>{num(c.speed_rpm).toFixed(0)}</td>
                            <td>{num(c.load_value).toFixed(2)}</td>
                            {decisionCols.map((col) => (
                              <td key={col.key}>{formatDecisionValue(col.key, raw[col.key])}</td>
                            ))}
                            <td>
                              {objs.eta_brake_thermal != null
                                ? (num(objs.eta_brake_thermal) * 100).toFixed(1) + '%'
                                : '—'}
                            </td>
                            <td>{String(c.status)}</td>
                            <td>{c.confirmed ? 'yes' : 'no'}</td>
                            <td>{String(c.limiting_constraint ?? '—')}</td>
                            <td>
                              {c.confirmation_error != null
                                ? num(c.confirmation_error).toFixed(3)
                                : '—'}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                {selectedCell ? (
                  <div
                    className="npl-opt__cell-summary"
                    style={{
                      fontSize: '0.85rem',
                      maxHeight: '12rem',
                      overflow: 'auto',
                      background: 'var(--npl-panel, #f4f4f4)',
                      padding: '0.75rem',
                      marginTop: '0.5rem',
                    }}
                  >
                    <strong>Selected cell</strong>
                    <ul style={{ margin: '0.35rem 0 0', paddingLeft: '1.2rem' }}>
                      <li>
                        N={num(selectedCell.speed_rpm).toFixed(0)} rpm, load=
                        {num(selectedCell.load_value).toFixed(2)} O₂ g/cycle
                      </li>
                      <li>Status: {String(selectedCell.status)}</li>
                      <li>
                        Confirmed: {selectedCell.confirmed ? 'yes' : 'no'}
                        {selectedCell.confirmation_error != null
                          ? ` (err ${num(selectedCell.confirmation_error).toFixed(3)})`
                          : ''}
                      </li>
                      <li>Limiting: {String(selectedCell.limiting_constraint ?? '—')}</li>
                      {(() => {
                        const objs = (selectedCell.objectives ?? {}) as Record<string, number>;
                        const raw = cellDecision(selectedCell, decisionField);
                        return (
                          <>
                            {decisionCols.map((col) => (
                              <li key={col.key}>
                                {col.label}: {formatDecisionValue(col.key, raw[col.key])}
                                {col.key === 'spark_timing_deg_aTDC' && raw[col.key] != null
                                  ? '° aTDC'
                                  : col.key.endsWith('_deg') && raw[col.key] != null
                                    ? '°CA'
                                    : ''}
                              </li>
                            ))}
                            <li>
                              η_brake:{' '}
                              {objs.eta_brake_thermal != null
                                ? `${(num(objs.eta_brake_thermal) * 100).toFixed(1)}%`
                                : '—'}
                            </li>
                            <li>
                              P_peak:{' '}
                              {objs.P_peak_bar != null
                                ? `${num(objs.P_peak_bar).toFixed(1)} bar`
                                : '—'}
                            </li>
                          </>
                        );
                      })()}
                    </ul>
                  </div>
                ) : (
                  <p className="npl-opt__field-note">Click a table row for a short cell summary.</p>
                )}
                <div className="npl-opt__footer-actions">
                  <Button size="sm" kind="primary" onClick={goNext}>
                    Continue to export
                  </Button>
                </div>
              </section>
            )}

            {stage === 'confirmation' && (
              <section>
                <StageGuide stageId="confirmation" />
                <p>
                  Confirmed cells:{' '}
                  <strong>
                    {mapCells.filter((c) => c.confirmed).length}/{mapCells.length}
                  </strong>{' '}
                  (full-model acceptance after surrogate search)
                </p>
                <p className="npl-opt__disclaimer">{DISCLAIMER}</p>
                <p className="npl-opt__field-note">
                  Robustness (optional) perturbs modelling assumptions around a confirmed point.
                  Engine evaluations use the same parallel path as map optimise (local process pool
                  or Hamilton 1-core job array). Export only writes files locally.
                </p>
                <Button
                  size="sm"
                  kind="tertiary"
                  disabled={busy || !mapCells.length}
                  onClick={() => {
                    void (async () => {
                      setBusy(true);
                      try {
                        const res = await api.optRobustness(studyId, {
                          use_mock: useMock,
                          n_samples: 24,
                          n_workers: nWorkers,
                        });
                        if (res.job) {
                          await waitJob(res.job);
                          const got = await fetchStudy(studyId, 'maps');
                          setStudy(got.study);
                          setHeader(got.header);
                        } else if (res.study) {
                          setStudy(
                            applyClientView(res.study, studyViewForStage(stageRef.current)),
                          );
                          if (res.header) setHeader(res.header);
                        }
                      } catch (e) {
                        setErr(e instanceof Error ? e.message : String(e));
                      } finally {
                        setBusy(false);
                      }
                    })();
                  }}
                >
                  Run robustness (model-assumption MC)
                </Button>
                {study.robustness_results &&
                Object.keys(study.robustness_results as object).length ? (
                  <ul style={{ fontSize: '0.85rem' }}>
                    <li>{String((study.robustness_results as Record<string, unknown>).label)}</li>
                    <li>
                      Objective range:{' '}
                      {String((study.robustness_results as Record<string, unknown>).objective_min)}{' '}
                      …{' '}
                      {String((study.robustness_results as Record<string, unknown>).objective_max)}
                    </li>
                    <li>
                      Violation fraction:{' '}
                      {String(
                        (study.robustness_results as Record<string, unknown>).violation_fraction,
                      )}
                    </li>
                  </ul>
                ) : null}
                <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
                  <Button
                    size="sm"
                    kind="primary"
                    disabled={busy || mapCells.some((c) => !c.confirmed)}
                    title={
                      mapCells.some((c) => !c.confirmed)
                        ? 'Final export requires all cells confirmed'
                        : 'Export verified maps'
                    }
                    onClick={() => {
                      void (async () => {
                        setBusy(true);
                        try {
                          const res = await api.optExport(studyId, false);
                          setExportPaths(res.paths);
                        } catch (e) {
                          setErr(e instanceof Error ? e.message : String(e));
                        } finally {
                          setBusy(false);
                        }
                      })();
                    }}
                  >
                    Final export
                  </Button>
                  <Button
                    size="sm"
                    kind="tertiary"
                    disabled={busy}
                    onClick={() => {
                      void (async () => {
                        setBusy(true);
                        try {
                          const res = await api.optExport(studyId, true);
                          setExportPaths(res.paths);
                        } catch (e) {
                          setErr(e instanceof Error ? e.message : String(e));
                        } finally {
                          setBusy(false);
                        }
                      })();
                    }}
                  >
                    Export draft (labelled)
                  </Button>
                </div>
                {exportPaths ? (
                  <ul style={{ fontSize: '0.85rem' }}>
                    {Object.entries(exportPaths).map(([k, v]) => (
                      <li key={k}>
                        <strong>{k}</strong>: <code>{v}</code>
                      </li>
                    ))}
                  </ul>
                ) : null}
              </section>
            )}
          </div>
        </div>
      )}
      <SampleTableModal
        open={sampleTableOpen}
        onClose={() => setSampleTableOpen(false)}
        samples={samples}
        decisionCols={decisionCols}
        loadMetricShort={loadMetricMeta.short}
        statusTags={SAMPLE_STATUS_TAGS}
        busy={busy}
        studyId={studyId}
        onOpenDetails={(s) => setSelectedSample(s)}
        onRerun={(cid) => void rerunSample(cid)}
        formatDecisionValue={formatDecisionValue}
        num={num}
      />
      <SampleCaseDetailModal
        open={selectedSample != null}
        studyId={studyId}
        sample={selectedSample}
        decisionLabels={Object.fromEntries(
          variables.map((v) => [String(v.key), String(v.label ?? v.key)]),
        )}
        onClose={() => setSelectedSample(null)}
        waitJob={waitJob}
      />
    </div>
  );
}
