import { useMemo, useRef, type MouseEvent as ReactMouseEvent } from 'react';
import { Tabs, TabList, Tab, TabPanels, TabPanel, Button } from '@carbon/react';
import { ChevronDown, ChevronUp } from '@carbon/icons-react';
import { useAppStore } from '../store/appStore';
import { jobEtaLabel } from '../lib/jobEta';

const WORKER_RE = /^worker-\d+$/;

export function DiagnosticsPanel() {
  const messages = useAppStore((s) => s.messages);
  const job = useAppStore((s) => s.job);
  const collapsed = useAppStore((s) => s.diagnosticsCollapsed);
  const toggleDiagnostics = useAppStore((s) => s.toggleDiagnostics);
  const setDiagnosticsHeight = useAppStore((s) => s.setDiagnosticsHeight);
  const height = useAppStore((s) => s.diagnosticsHeightPx);
  const dragRef = useRef<{ startY: number; startH: number } | null>(null);

  const warnings = messages.filter((m) => m.severity === 'warning');
  const progressLogs = messages.filter(
    (m) =>
      m.source === 'engine' ||
      m.source === 'sweep' ||
      m.source === 'optimisation' ||
      m.source === 'hamilton' ||
      m.source === 'job' ||
      WORKER_RE.test(m.source),
  );
  const workerSources = useMemo(() => {
    const set = new Set<string>();
    for (const m of messages) {
      if (WORKER_RE.test(m.source)) set.add(m.source);
    }
    return [...set].sort((a, b) => {
      const na = Number(a.split('-')[1] || 0);
      const nb = Number(b.split('-')[1] || 0);
      return na - nb;
    });
  }, [messages]);

  const latestProgress = useMemo(
    () =>
      [...messages]
        .reverse()
        .find(
          (m) =>
            m.source === 'optimisation' ||
            m.source === 'hamilton' ||
            m.source === 'sweep' ||
            m.source === 'engine' ||
            WORKER_RE.test(m.source),
        )?.text,
    [messages],
  );
  const eta = jobEtaLabel(job, latestProgress);
  const onDragStart = (e: ReactMouseEvent) => {
    if (collapsed) return;
    e.preventDefault();
    dragRef.current = { startY: e.clientY, startH: height };
    const onMove = (ev: MouseEvent) => {
      const start = dragRef.current;
      if (!start) return;
      const next = start.startH + (start.startY - ev.clientY);
      setDiagnosticsHeight(next);
    };
    const onUp = () => {
      dragRef.current = null;
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
    };
    document.body.style.cursor = 'ns-resize';
    document.body.style.userSelect = 'none';
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  };

  const tableMaxH = Math.max(80, height - 100);

  return (
    <section className="area-console" aria-label="Diagnostics">
      {!collapsed && (
        <div
          className="npl-diag-resize"
          role="separator"
          aria-orientation="horizontal"
          aria-label="Resize diagnostics"
          onMouseDown={onDragStart}
        />
      )}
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
          {job
            ? `${job.kind} · ${(job.progress * 100).toFixed(0)}%${eta ? ` · ${eta}` : ''}`
            : 'idle'}
        </span>
        <div style={{ flex: 1 }} />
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
                {workerSources.length > 0 ? (
                  <Tabs>
                    <TabList aria-label="Worker message tabs">
                      <Tab>All</Tab>
                      {workerSources.map((src) => (
                        <Tab key={src}>{src}</Tab>
                      ))}
                    </TabList>
                    <TabPanels>
                      <TabPanel>
                        <MessageTable rows={messages} maxHeight={tableMaxH} />
                      </TabPanel>
                      {workerSources.map((src) => (
                        <TabPanel key={src}>
                          <MessageTable
                            rows={messages.filter((m) => m.source === src)}
                            maxHeight={tableMaxH}
                          />
                        </TabPanel>
                      ))}
                    </TabPanels>
                  </Tabs>
                ) : (
                  <MessageTable rows={messages} maxHeight={tableMaxH} />
                )}
              </TabPanel>
              <TabPanel>
                <MessageTable rows={progressLogs} maxHeight={tableMaxH} />
              </TabPanel>
              <TabPanel>
                <MessageTable rows={warnings} maxHeight={tableMaxH} />
              </TabPanel>
              <TabPanel>
                <pre
                  style={{
                    margin: 0,
                    fontSize: '0.7rem',
                    whiteSpace: 'pre-wrap',
                    maxHeight: tableMaxH,
                    overflow: 'auto',
                  }}
                >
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

function formatLogTime(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) {
    return iso.length >= 19 ? iso.slice(11, 19) : iso;
  }
  return d.toLocaleTimeString(undefined, {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  });
}

function MessageTable({
  rows,
  maxHeight = 220,
}: {
  rows: { time: string; severity: string; source: string; text: string }[];
  maxHeight?: number;
}) {
  return (
    <div style={{ maxHeight, overflow: 'auto' }}>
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
                  <td>{formatLogTime(m.time)}</td>
                  <td
                    className={
                      m.severity === 'error'
                        ? 'npl-sev-error'
                        : m.severity === 'warning'
                          ? 'npl-sev-warning'
                          : ''
                    }
                  >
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
