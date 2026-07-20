import { Tabs, TabList, Tab, TabPanels, TabPanel, Button } from '@carbon/react';
import { ChevronDown, ChevronUp } from '@carbon/icons-react';
import { useAppStore } from '../store/appStore';

export function DiagnosticsPanel() {
  const messages = useAppStore((s) => s.messages);
  const job = useAppStore((s) => s.job);
  const collapsed = useAppStore((s) => s.diagnosticsCollapsed);
  const toggleDiagnostics = useAppStore((s) => s.toggleDiagnostics);
  const setDiagnosticsHeight = useAppStore((s) => s.setDiagnosticsHeight);
  const height = useAppStore((s) => s.diagnosticsHeightPx);

  const warnings = messages.filter((m) => m.severity === 'warning');
  const progressLogs = messages.filter((m) => m.source === 'engine' || m.source === 'sweep');

  return (
    <section className="area-console" aria-label="Diagnostics">
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: '0.5rem',
          padding: '0.15rem 0.5rem',
          borderBottom: collapsed ? 'none' : '1px solid var(--npl-border)',
          height: 28,
        }}
      >
        <strong style={{ fontSize: '0.7rem', textTransform: 'uppercase' }}>Diagnostics</strong>
        <span style={{ color: 'var(--npl-muted)', fontSize: '0.7rem' }}>
          {job ? `${job.kind} · ${(job.progress * 100).toFixed(0)}%` : 'idle'}
        </span>
        <div style={{ flex: 1 }} />
        {!collapsed && (
          <input
            type="range"
            min={80}
            max={360}
            value={height}
            aria-label="Diagnostics height"
            onChange={(e) => setDiagnosticsHeight(Number(e.target.value))}
            style={{ width: 100 }}
          />
        )}
        <Button
          kind="ghost"
          size="sm"
          hasIconOnly
          iconDescription={collapsed ? 'Expand' : 'Collapse'}
          renderIcon={collapsed ? ChevronUp : ChevronDown}
          onClick={toggleDiagnostics}
        />
      </div>
      {!collapsed && (
        <div style={{ height: 'calc(100% - 28px)', overflow: 'hidden' }}>
          <Tabs>
            <TabList aria-label="Diagnostics tabs">
              <Tab>Messages</Tab>
              <Tab>Solver Progress</Tab>
              <Tab>Warnings</Tab>
              <Tab>Console</Tab>
            </TabList>
            <TabPanels>
              <TabPanel>
                <MessageTable rows={messages} />
              </TabPanel>
              <TabPanel>
                <MessageTable rows={progressLogs} />
              </TabPanel>
              <TabPanel>
                <MessageTable rows={warnings} />
              </TabPanel>
              <TabPanel>
                <pre style={{ margin: 0, fontSize: '0.7rem', whiteSpace: 'pre-wrap' }}>
                  {messages
                    .filter((m) => m.source === 'console' || m.severity === 'error')
                    .map((m) => m.text)
                    .join('\n') || 'No console output.'}
                </pre>
              </TabPanel>
            </TabPanels>
          </Tabs>
        </div>
      )}
    </section>
  );
}

function MessageTable({
  rows,
}: {
  rows: { time: string; severity: string; source: string; text: string }[];
}) {
  return (
    <div style={{ maxHeight: 120, overflow: 'auto' }}>
      <table className="npl-msg-table">
        <thead>
          <tr>
            <th>Time</th>
            <th>Severity</th>
            <th>Source</th>
            <th>Message</th>
          </tr>
        </thead>
        <tbody>
          {rows.length === 0 ? (
            <tr>
              <td colSpan={4}>No messages.</td>
            </tr>
          ) : (
            rows
              .slice()
              .reverse()
              .map((m, i) => (
                <tr key={`${m.time}-${i}`}>
                  <td>{m.time.slice(11, 19)}</td>
                  <td className={m.severity === 'error' ? 'npl-sev-error' : m.severity === 'warning' ? 'npl-sev-warning' : ''}>
                    {m.severity}
                  </td>
                  <td>{m.source}</td>
                  <td>{m.text}</td>
                </tr>
              ))
          )}
        </tbody>
      </table>
    </div>
  );
}
