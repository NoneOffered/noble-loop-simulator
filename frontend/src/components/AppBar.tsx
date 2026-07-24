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
  Notification,
} from '@carbon/icons-react';
import { useEffect, useState } from 'react';
import { api } from '../api/client';
import { useAppStore } from '../store/appStore';
import { NtfySetupModal } from './NtfySetupModal';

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
  const [ntfyOpen, setNtfyOpen] = useState(false);
  const [ntfyEnabled, setNtfyEnabled] = useState(false);

  const invalid = validationErrors.length > 0;
  const running = simState === 'Running';

  useEffect(() => {
    void api
      .ntfyStatus()
      .then((s) => setNtfyEnabled(Boolean(s.enabled)))
      .catch(() => setNtfyEnabled(false));
  }, [ntfyOpen]);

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
        <Button kind="ghost" size="sm" onClick={() => openTab('inj_locations')}>
          Inj. locations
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
          title="Run jobs on Durham Hamilton. Access VPN re-login (~every 12h) disconnects the UI; Slurm keeps running — use Reattach after VPN is back."
          onClick={() =>
            void setExecutor(executor === 'hamilton' ? 'local' : 'hamilton')
          }
        >
          {executor === 'hamilton' ? 'Hamilton' : 'Local'}
        </Button>
        <Button
          kind={ntfyEnabled ? 'tertiary' : 'ghost'}
          size="sm"
          renderIcon={Notification}
          title="Set up ntfy phone alerts for Hamilton progress"
          onClick={() => setNtfyOpen(true)}
        >
          {ntfyEnabled ? 'Phone on' : 'Phone'}
        </Button>
        <div
          className="npl-workers-input"
          title={`Workers = max concurrent tasks (1–${maxWorkers}). Local: process-pool width. Hamilton optimisation: max parallel 1-core Slurm array tasks across any free nodes. Sweeps: max cores on one allocation.`}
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
                '• Sweeps (toolbar or Model explorer → Parameter sweeps): pick X-axis grid, optional series overlay, fixed OP, KPIs, then Run sweep\n' +
                '• Inj. locations: full-load speed curves for H₂/O₂(/water) injection locations\n' +
                '• Click a sweep-table row for crank-angle detail of that point\n' +
                '• Phone (toolbar): set up ntfy alerts for Hamilton progress',
            )
          }
        >
          <Help size={20} />
        </HeaderGlobalAction>
      </HeaderGlobalBar>
      <NtfySetupModal open={ntfyOpen} onClose={() => setNtfyOpen(false)} />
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
