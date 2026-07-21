import {
  Header,
  HeaderName,
  HeaderGlobalBar,
  HeaderGlobalAction,
  Button,
  Tag,
} from '@carbon/react';
import {
  Help,
  Save,
  DocumentAdd,
  FolderOpen,
  Reset,
  Asleep,
  Light,
  StopFilledAlt,
} from '@carbon/icons-react';
import { api } from '../api/client';
import { useAppStore } from '../store/appStore';

const STATE_KIND: Record<string, 'green' | 'blue' | 'red' | 'magenta' | 'gray'> = {
  Ready: 'gray',
  Running: 'blue',
  Complete: 'green',
  Warning: 'magenta',
  Failed: 'red',
  Cancelled: 'gray',
};

export function AppBar() {
  const project = useAppStore((s) => s.project);
  const dirty = useAppStore((s) => s.dirty);
  const simState = useAppStore((s) => s.simState);
  const save = useAppStore((s) => s.save);
  const newProject = useAppStore((s) => s.newProject);
  const runSimulation = useAppStore((s) => s.runSimulation);
  const cancelSimulation = useAppStore((s) => s.cancelSimulation);
  const resetLayout = useAppStore((s) => s.resetLayout);
  const setTheme = useAppStore((s) => s.setTheme);
  const theme = useAppStore((s) => s.theme);
  const executor = useAppStore((s) => s.executor);
  const setExecutor = useAppStore((s) => s.setExecutor);
  const nWorkers = useAppStore((s) => s.nWorkers);
  const maxWorkers = useAppStore((s) => s.maxWorkers);
  const setNWorkers = useAppStore((s) => s.setNWorkers);
  const openTab = useAppStore((s) => s.openTab);
  const validationErrors = useAppStore((s) => s.validationErrors);

  const invalid = validationErrors.length > 0;
  const running = simState === 'Running';

  return (
    <Header aria-label="Noble Power Loop Simulator" className="area-toolbar">
      <HeaderName prefix="">
        <span className="npl-brand-mark" aria-hidden />
        <span className="npl-brand">Noble Power Loop Simulator</span>
      </HeaderName>
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: '0.75rem',
          marginLeft: '1.5rem',
          color: '#c6c6c6',
          fontSize: '0.85rem',
        }}
      >
        <span>
          {project?.name ?? '—'}
          {dirty ? ' •' : ''}
        </span>
        <Button kind="ghost" size="sm" renderIcon={DocumentAdd} onClick={() => void newProject()}>
          New
        </Button>
        <Button
          kind="ghost"
          size="sm"
          renderIcon={FolderOpen}
          onClick={() => {
            const path = window.prompt('Project path (.npl.json)', 'projects/default.npl.json');
            if (path) void apiOpen(path);
          }}
        >
          Open
        </Button>
        <Button kind="ghost" size="sm" renderIcon={Save} onClick={() => void save()}>
          Save
        </Button>
        <Button kind="ghost" size="sm" onClick={() => openTab('single')}>
          Single case
        </Button>
        <Button kind="ghost" size="sm" onClick={() => openTab('sweeps')}>
          Sweeps
        </Button>
        <Button kind="ghost" size="sm" onClick={() => openTab('optimisation')}>
          Optimisation
        </Button>
        <Button
          className="npl-run-btn"
          kind="primary"
          size="sm"
          disabled={running || invalid}
          onClick={() => void runSimulation()}
        >
          Run Simulation
        </Button>
        {running ? (
          <Button
            kind="danger"
            size="sm"
            renderIcon={StopFilledAlt}
            onClick={() => void cancelSimulation()}
            title="Cancel the running local or Hamilton job"
          >
            Cancel
          </Button>
        ) : null}
        <Button
          kind={executor === 'hamilton' ? 'primary' : 'ghost'}
          size="sm"
          disabled={running}
          title="Run jobs on Durham Hamilton (keep Access VPN connected)"
          onClick={() =>
            void setExecutor(executor === 'hamilton' ? 'local' : 'hamilton')
          }
        >
          {executor === 'hamilton' ? 'Hamilton' : 'Local'}
        </Button>
        <div
          className="npl-workers-input"
          title={`Workers = maximum parallel width (1–${maxWorkers}). Local: use free machine CPUs up to this max. Hamilton: take available shared-node idle CPUs up to this max (values ≤32 still mean auto/full available).`}
        >
          <label htmlFor="npl-n-workers">Workers</label>
          <input
            id="npl-n-workers"
            type="number"
            min={1}
            max={maxWorkers}
            step={1}
            value={nWorkers}
            disabled={running}
            onChange={(e) => {
              const v = e.target.value;
              if (v === '') return;
              setNWorkers(Number(v));
            }}
            onBlur={(e) => {
              const v = Number(e.target.value);
              setNWorkers(Number.isFinite(v) ? v : 1);
            }}
          />
        </div>
        <Tag type={STATE_KIND[simState] ?? 'gray'} size="md">
          {simState}
        </Tag>
      </div>
      <HeaderGlobalBar>
        <HeaderGlobalAction
          aria-label="Reset layout"
          tooltipAlignment="end"
          onClick={() => resetLayout()}
        >
          <Reset size={20} />
        </HeaderGlobalAction>
        <HeaderGlobalAction
          aria-label={theme === 'white' ? 'Switch to dark theme' : 'Switch to light theme'}
          tooltipAlignment="end"
          onClick={() => setTheme(theme === 'white' ? 'g100' : 'white')}
        >
          {theme === 'white' ? <Asleep size={20} /> : <Light size={20} />}
        </HeaderGlobalAction>
        <HeaderGlobalAction
          aria-label="Help"
          tooltipAlignment="end"
          onClick={() =>
            window.alert(
              'Noble Power Loop Simulator\n\n' +
                '• Edit parameters in Model explorer → Properties\n' +
                '• Run Simulation for a single operating point\n' +
                '• Sweeps (toolbar or Model explorer → Parameter sweeps): full-load, speed–load map, spark, valve timing',
            )
          }
        >
          <Help size={20} />
        </HeaderGlobalAction>
      </HeaderGlobalBar>
    </Header>
  );
}

async function apiOpen(path: string) {
  const res = await api.openProject(path);
  useAppStore.setState({
    project: res.project,
    path: res.path,
    dirty: res.dirty,
  });
  await useAppStore.getState().setSelection(useAppStore.getState().selectionId);
  await useAppStore.getState().refreshSummary();
}
