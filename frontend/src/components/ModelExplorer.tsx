import { Button } from '@carbon/react';
import { ChevronLeft, ChevronRight } from '@carbon/icons-react';
import { useAppStore } from '../store/appStore';
import type { TreeNode } from '../api/client';

function TreeItems({
  nodes,
  depth,
  selectionId,
  onSelect,
}: {
  nodes: TreeNode[];
  depth: number;
  selectionId: string;
  onSelect: (id: string) => void;
}) {
  return (
    <>
      {nodes.map((n) => (
        <div key={n.id}>
          <button
            type="button"
            className={`npl-tree-item ${depth ? 'npl-tree-child' : ''} ${
              selectionId === n.id ? 'npl-selected' : ''
            }`}
            style={depth > 1 ? { paddingLeft: `${0.75 + depth * 0.75}rem` } : undefined}
            onClick={() => onSelect(n.id)}
          >
            {n.label}
          </button>
          {n.children ? (
            <TreeItems
              nodes={n.children}
              depth={depth + 1}
              selectionId={selectionId}
              onSelect={onSelect}
            />
          ) : null}
        </div>
      ))}
    </>
  );
}

export function ModelExplorer() {
  const tree = useAppStore((s) => s.tree);
  const selectionId = useAppStore((s) => s.selectionId);
  const setSelection = useAppStore((s) => s.setSelection);
  const openTab = useAppStore((s) => s.openTab);
  const collapsed = useAppStore((s) => s.modelCollapsed);
  const toggleModel = useAppStore((s) => s.toggleModel);

  if (collapsed) {
    return (
      <div className="area-model" style={{ display: 'flex', alignItems: 'flex-start' }}>
        <Button
          kind="ghost"
          size="sm"
          hasIconOnly
          iconDescription="Expand model explorer"
          renderIcon={ChevronRight}
          onClick={toggleModel}
        />
      </div>
    );
  }

  return (
    <aside className="area-model" aria-label="Model explorer">
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          padding: '0.5rem 0.5rem 0.25rem',
          borderBottom: '1px solid var(--npl-border)',
        }}
      >
        <strong style={{ fontSize: '0.75rem', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
          Model explorer
        </strong>
        <Button
          kind="ghost"
          size="sm"
          hasIconOnly
          iconDescription="Collapse"
          renderIcon={ChevronLeft}
          onClick={toggleModel}
        />
      </div>
      <div className="npl-panel-scroll">
        <TreeItems
          nodes={tree}
          depth={0}
          selectionId={selectionId}
          onSelect={(id) => {
            void setSelection(id);
            if (id === 'results') openTab('dashboard');
            if (id === 'cases' || id === 'single_case') openTab('single');
            if (id === 'sweeps' || id === 'sweep_parameter') openTab('sweeps');
            if (id === 'sweep_inj_locations') openTab('inj_locations');
            if (id === 'balances' || id === 'mass_energy_balance') openTab('balances');
            if (
              id === 'sweep_full_load' ||
              id === 'sweep_speed_load_map' ||
              id === 'sweep_spark_timing' ||
              id === 'sweep_compression_ratio' ||
              id === 'sweep_valve_timing'
            ) {
              openTab('sweeps');
            }
            if (id === 'sweep_duration_map') openTab('duration_map');
            if (id === 'optimisation') openTab('optimisation');
          }}
        />
      </div>
    </aside>
  );
}
