import { tabLabel, useAppStore } from '../store/appStore';
import {
  DashboardTab,
  DurationMapTab,
  ModelSetupTab,
  PlotsTab,
  BalancesTab,
  SchematicTab,
  SingleCaseTab,
  SweepPointDetailTab,
} from '../tabs/WorkspaceTabs';
import { ParameterSweepTab } from '../tabs/ParameterSweepTab';
import { InjectionLocationSweepTab } from '../tabs/InjectionLocationSweepTab';
import { OptimisationTab } from '../tabs/OptimisationTab';

export function Workspace() {
  const openTabs = useAppStore((s) => s.openTabs);
  const activeTab = useAppStore((s) => s.activeTab);
  const setActiveTab = useAppStore((s) => s.setActiveTab);
  const closeTab = useAppStore((s) => s.closeTab);
  const openTab = useAppStore((s) => s.openTab);

  const sweepTab =
    activeTab === 'sweeps' ||
    activeTab === 'full_load' ||
    activeTab === 'speed_load_map' ||
    activeTab === 'spark_timing' ||
    activeTab === 'compression_ratio' ||
    activeTab === 'valve_timing';

  return (
    <main className="area-workspace" aria-label="Workspace">
      <div className="npl-tab-strip" role="tablist">
        {openTabs.map((id) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={activeTab === id}
            className={`npl-tab ${activeTab === id ? 'active' : ''}`}
            onClick={() => setActiveTab(id)}
          >
            {tabLabel(id)}
            {id !== 'dashboard' && (
              <span
                className="npl-tab-close"
                role="button"
                tabIndex={0}
                aria-label={`Close ${tabLabel(id)}`}
                onClick={(e) => {
                  e.stopPropagation();
                  closeTab(id);
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.stopPropagation();
                    closeTab(id);
                  }
                }}
              >
                ×
              </span>
            )}
          </button>
        ))}
        <button
          type="button"
          className="npl-tab"
          onClick={() => openTab('setup')}
          title="Model setup (JSON)"
        >
          Setup
        </button>
      </div>
      <div className="npl-workspace-body">
        {activeTab === 'dashboard' && <DashboardTab />}
        {activeTab === 'schematic' && <SchematicTab />}
        {activeTab === 'setup' && <ModelSetupTab />}
        {activeTab === 'single' && <SingleCaseTab />}
        {activeTab === 'plots' && <PlotsTab />}
        {activeTab === 'balances' && <BalancesTab />}
        {sweepTab && <ParameterSweepTab />}
        {activeTab === 'inj_locations' && <InjectionLocationSweepTab />}
        {activeTab === 'duration_map' && <DurationMapTab />}
        {activeTab === 'optimisation' && <OptimisationTab />}
        {activeTab === 'sweep_point' && <SweepPointDetailTab />}
      </div>
    </main>
  );
}
