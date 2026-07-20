import { useEffect } from 'react';
import { Theme } from '@carbon/react';
import { AppBar } from './components/AppBar';
import { ModelExplorer } from './components/ModelExplorer';
import { Workspace } from './components/Workspace';
import { PropertiesInspector } from './components/PropertiesInspector';
import { DiagnosticsPanel } from './components/DiagnosticsPanel';
import { StatusBar } from './components/StatusBar';
import { useAppStore } from './store/appStore';

export default function App() {
  const bootstrap = useAppStore((s) => s.bootstrap);
  const pollJob = useAppStore((s) => s.pollJob);
  const bootError = useAppStore((s) => s.bootError);
  const loading = useAppStore((s) => s.loading);
  const modelCollapsed = useAppStore((s) => s.modelCollapsed);
  const propertiesCollapsed = useAppStore((s) => s.propertiesCollapsed);
  const diagnosticsCollapsed = useAppStore((s) => s.diagnosticsCollapsed);
  const diagnosticsHeightPx = useAppStore((s) => s.diagnosticsHeightPx);
  const theme = useAppStore((s) => s.theme);
  const simState = useAppStore((s) => s.simState);

  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);

  useEffect(() => {
    document.documentElement.style.setProperty(
      '--npl-diag-h',
      diagnosticsCollapsed ? '28px' : `${diagnosticsHeightPx}px`,
    );
    document.documentElement.style.setProperty(
      '--npl-model-w',
      modelCollapsed ? '0px' : '260px',
    );
    document.documentElement.style.setProperty(
      '--npl-props-w',
      propertiesCollapsed ? '0px' : '320px',
    );
  }, [modelCollapsed, propertiesCollapsed, diagnosticsCollapsed, diagnosticsHeightPx]);

  useEffect(() => {
    if (simState !== 'Running') return;
    const id = window.setInterval(() => void pollJob(), 800);
    return () => window.clearInterval(id);
  }, [simState, pollJob]);

  const shellClass = [
    'simulator',
    modelCollapsed ? 'model-collapsed' : '',
    propertiesCollapsed ? 'properties-collapsed' : '',
    diagnosticsCollapsed ? 'diagnostics-collapsed' : '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <Theme theme={theme === 'g100' ? 'g100' : 'white'}>
      <div className={shellClass}>
        <AppBar />
        {bootError ? (
          <div className="area-workspace npl-workspace-body">
            <h2>API unavailable</h2>
            <p>{bootError}</p>
            <p>
              Start the backend: <code>python -m noble_loop.api.cli</code> (port 8000), then refresh.
            </p>
          </div>
        ) : loading ? (
          <div className="area-workspace npl-workspace-body">Loading project…</div>
        ) : (
          <>
            <ModelExplorer />
            <Workspace />
            <PropertiesInspector />
          </>
        )}
        <DiagnosticsPanel />
        <StatusBar />
      </div>
    </Theme>
  );
}
