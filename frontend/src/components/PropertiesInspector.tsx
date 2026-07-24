import {
  NumberInput,
  TextInput,
  Toggle,
  Accordion,
  AccordionItem,
  Button,
  Select,
  SelectItem,
} from '@carbon/react';
import { useAppStore, getByPath } from '../store/appStore';
import type { FieldDef } from '../api/client';

function FieldEditor({ field }: { field: FieldDef }) {
  const project = useAppStore((s) => s.project);
  const patchConfigPath = useAppStore((s) => s.patchConfigPath);

  if (!project) return null;

  let value: unknown;
  if (field.path.startsWith('case.')) {
    const caseObj = project.cases.find((c) => c.id === project.active_case_id);
    value = caseObj
      ? (caseObj as unknown as Record<string, unknown>)[field.path.slice(5)]
      : undefined;
  } else {
    value = getByPath(project.config as Record<string, unknown>, field.path);
  }

  const onCommit = (v: unknown) => {
    if (readonly) return;
    void patchConfigPath(field.path, v);
  };

  const scale = field.scale && field.scale !== 0 ? field.scale : 1;
  const unit = field.unit ? <span className="npl-field-unit">{field.unit}</span> : null;
  const readonly = !field.editable;
  const step = field.step ?? 1;

  if (field.type === 'bool') {
    return (
      <div className={`npl-field-row ${readonly ? 'npl-readonly' : ''}`}>
        <Toggle
          id={`fld-${field.key}`}
          labelText={field.label}
          labelA="Off"
          labelB="On"
          toggled={Boolean(value)}
          disabled={readonly}
          onToggle={(checked) => onCommit(checked)}
        />
        {unit}
      </div>
    );
  }

  if (field.type === 'select' && field.options?.length) {
    return (
      <div className={`npl-field-row ${readonly ? 'npl-readonly' : ''}`}>
        <Select
          id={`fld-${field.key}`}
          labelText={field.label}
          helperText={field.description || undefined}
          value={value == null ? field.options[0] : String(value)}
          disabled={readonly}
          size="sm"
          onChange={(e) => onCommit(e.target.value)}
        >
          {field.options.map((opt) => (
            <SelectItem key={opt} value={opt} text={opt} />
          ))}
        </Select>
        {unit}
      </div>
    );
  }

  if (field.type === 'text') {
    return (
      <div className={`npl-field-row ${readonly ? 'npl-readonly' : ''}`}>
        <TextInput
          id={`fld-${field.key}`}
          labelText={field.label}
          helperText={field.description || undefined}
          value={value == null ? '' : String(value)}
          readOnly={readonly}
          onBlur={(e) => onCommit(e.target.value)}
          size="sm"
        />
        {unit}
      </div>
    );
  }

  const stored = typeof value === 'number' ? value : value == null ? 0 : Number(value);
  const display = Number.isFinite(stored) ? stored / scale : 0;
  // Round for display so 1.01325 bar doesn't show as long float noise
  const displayRounded =
    scale !== 1 ? Math.round(display * 1e6) / 1e6 : display;

  return (
    <div className={`npl-field-row ${readonly ? 'npl-readonly' : ''}`}>
      <NumberInput
        id={`fld-${field.key}`}
        label={field.label}
        helperText={field.description || undefined}
        value={displayRounded}
        readOnly={readonly}
        disableWheel
        step={step}
        min={field.min ?? undefined}
        max={field.max ?? undefined}
        size="sm"
        onChange={(_e, { value: v }) => {
          if (v === '' || v === undefined) return;
          const ui = typeof v === 'number' ? v : Number(v);
          if (!Number.isFinite(ui)) return;
          onCommit(scale !== 1 ? ui * scale : ui);
        }}
      />
      {unit}
    </div>
  );
}

export function PropertiesInspector() {
  const sections = useAppStore((s) => s.sections);
  const hint = useAppStore((s) => s.hint);
  const selectionId = useAppStore((s) => s.selectionId);
  const collapsed = useAppStore((s) => s.propertiesCollapsed);
  const toggleProperties = useAppStore((s) => s.toggleProperties);
  const validationErrors = useAppStore((s) => s.validationErrors);
  const validate = useAppStore((s) => s.validate);
  const dirty = useAppStore((s) => s.dirty);

  if (collapsed) {
    return (
      <div className="area-properties">
        <button
          type="button"
          className="npl-tree-item"
          onClick={toggleProperties}
          style={{ writingMode: 'vertical-rl', height: '100%' }}
        >
          Properties
        </button>
      </div>
    );
  }

  const basic = sections.map((s) => ({
    ...s,
    fields: s.fields.filter((f) => !f.advanced),
  }));
  const advanced = sections.flatMap((s) => s.fields.filter((f) => f.advanced));

  return (
    <aside className="area-properties" aria-label="Properties inspector">
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          padding: '0.5rem',
          borderBottom: '1px solid var(--npl-border)',
        }}
      >
        <strong style={{ fontSize: '0.75rem', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
          Properties — {selectionId.replace(/_/g, ' ')}
          {dirty ? ' •' : ''}
        </strong>
        <button type="button" className="npl-tab-close" onClick={toggleProperties} aria-label="Collapse">
          ›
        </button>
      </div>
      <div className="npl-panel-scroll">
        <p style={{ color: 'var(--npl-muted)', fontSize: '0.75rem', marginTop: 0 }}>
          Edit values, then <strong>Run Simulation</strong> in the toolbar. Graphs refresh after the run.
        </p>
        <Button size="sm" kind="tertiary" style={{ marginBottom: '0.5rem' }} onClick={() => void validate()}>
          Validate model
        </Button>
        {validationErrors.length > 0 && (
          <div className="npl-sev-error" style={{ marginBottom: '0.75rem' }}>
            {validationErrors.map((e) => (
              <div key={e.path + e.message}>
                {e.path}: {e.message}
              </div>
            ))}
          </div>
        )}
        {hint && !sections.some((s) => s.fields.length) && (
          <p style={{ color: 'var(--npl-muted)' }}>{hint}</p>
        )}
        <Accordion align="start" size="sm">
          {basic.map((sec) => (
            <AccordionItem key={sec.id} title={sec.title} open>
              {sec.fields.map((f) => (
                <FieldEditor key={f.key} field={f} />
              ))}
            </AccordionItem>
          ))}
          {advanced.length > 0 && (
            <AccordionItem title="Advanced">
              {advanced.map((f) => (
                <FieldEditor key={f.key} field={f} />
              ))}
            </AccordionItem>
          )}
        </Accordion>
      </div>
    </aside>
  );
}
