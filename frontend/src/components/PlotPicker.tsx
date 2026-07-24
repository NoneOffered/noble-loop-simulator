import { Checkbox } from '@carbon/react';
import type { CyclePlotId } from '../charts/plotCatalog';
import { CYCLE_PLOT_DEFS, SWEEP_KPI_DEFS } from '../charts/plotCatalog';
import { finiteNumber } from '../charts/parameterSweep';
import { mapQuantities } from '../charts/sweepCharts';

export function PlotPicker({
  title,
  options,
  selected,
  onChange,
  maxSelected,
}: {
  title: string;
  options: { id: string; label: string; disabled?: boolean }[];
  selected: string[];
  onChange: (next: string[]) => void;
  /** Cap concurrent charts (Plotly memory). Omit for unlimited. */
  maxSelected?: number;
}) {
  const toggle = (id: string, checked: boolean) => {
    if (checked) {
      if (selected.includes(id)) return;
      if (maxSelected != null && selected.length >= maxSelected) {
        onChange([...selected.slice(1), id]);
        return;
      }
      onChange([...selected, id]);
    } else {
      if (selected.length <= 1) return;
      onChange(selected.filter((x) => x !== id));
    }
  };

  return (
    <div
      style={{
        padding: '0.5rem 0.65rem',
        border: '1px solid var(--npl-border)',
        borderRadius: 2,
        marginBottom: '0.75rem',
      }}
    >
      <strong style={{ display: 'block', fontSize: '0.8rem', marginBottom: '0.4rem', letterSpacing: '0.02em', textTransform: 'uppercase', color: 'var(--npl-muted)' }}>
        {title}
      </strong>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem 1rem' }}>
        {options.map((opt) => (
          <Checkbox
            key={opt.id}
            id={`plot-pick-${title.replace(/\s+/g, '-')}-${opt.id}`}
            labelText={opt.label}
            checked={selected.includes(opt.id)}
            disabled={opt.disabled || (selected.includes(opt.id) && selected.length === 1)}
            onChange={(_e, { checked }) => toggle(opt.id, Boolean(checked))}
          />
        ))}
      </div>
    </div>
  );
}

export function CyclePlotPicker({
  selected,
  availableSeries,
  onChange,
}: {
  selected: CyclePlotId[];
  availableSeries: string[];
  onChange: (next: CyclePlotId[]) => void;
}) {
  const options = CYCLE_PLOT_DEFS.map((d) => ({
    id: d.id,
    label: d.label,
    disabled: !d.series.some((s) => availableSeries.includes(s)),
  }));
  return (
    <PlotPicker
      title="Plots to show"
      options={options}
      selected={selected}
      onChange={(next) => onChange(next as CyclePlotId[])}
    />
  );
}

export function SweepKpiPicker({
  rows,
  selected,
  onChange,
}: {
  rows: Record<string, unknown>[];
  selected: string[];
  onChange: (next: string[]) => void;
}) {
  const options = SWEEP_KPI_DEFS.map((d) => ({
    id: d.key,
    label: d.label,
    disabled: !rows.some((r) => finiteNumber(r[d.key]) != null),
  }));
  return (
    <PlotPicker
      title="KPI plots (one chart each)"
      options={options}
      selected={selected}
      onChange={onChange}
    />
  );
}

export function MapQtyPicker({
  rows,
  selected,
  onChange,
}: {
  rows: Record<string, unknown>[];
  selected: string[];
  onChange: (next: string[]) => void;
}) {
  const qtys = mapQuantities(rows);
  return (
    <PlotPicker
      title="Map contours to show"
      options={qtys.map((q) => ({ id: q.key, label: q.label }))}
      selected={selected.filter((k) => qtys.some((q) => q.key === k))}
      onChange={onChange}
    />
  );
}
