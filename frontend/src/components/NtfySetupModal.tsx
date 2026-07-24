import { useEffect, useState } from 'react';
import {
  Modal,
  TextInput,
  Toggle,
  Button,
  InlineNotification,
  Tag,
  OrderedList,
  ListItem,
  Link,
} from '@carbon/react';
import { api, type NtfyStatus } from '../api/client';

type Props = {
  open: boolean;
  onClose: () => void;
};

export function NtfySetupModal({ open, onClose }: Props) {
  const [status, setStatus] = useState<NtfyStatus | null>(null);
  const [topicOrUrl, setTopicOrUrl] = useState('');
  const [token, setToken] = useState('');
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const refresh = async () => {
    const s = await api.ntfyStatus();
    setStatus(s);
    if (s.url) setTopicOrUrl(s.url);
    else if (s.suggested_url && !topicOrUrl) setTopicOrUrl(s.suggested_url);
  };

  useEffect(() => {
    if (!open) return;
    setMsg(null);
    setErr(null);
    void refresh().catch((e) => setErr(e instanceof Error ? e.message : String(e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps -- load once per open
  }, [open]);

  const save = async (opts: { sendTest?: boolean; enable?: boolean } = {}) => {
    setBusy(true);
    setErr(null);
    setMsg(null);
    try {
      const res = await api.ntfySave({
        url: topicOrUrl.trim(),
        token: token.trim() || null,
        enable: opts.enable ?? true,
        send_test: opts.sendTest ?? false,
      });
      setStatus(res.status);
      if (res.status.url) setTopicOrUrl(res.status.url);
      if (res.test?.ok) {
        setMsg(`Saved. Test sent to topic “${res.test.topic}” — check your phone.`);
      } else if (res.test && !res.test.ok) {
        setErr(res.test.error || 'Saved, but test notification failed');
      } else {
        setMsg(
          res.status.enabled
            ? `Enabled — topic “${res.status.topic}”. Hamilton jobs will notify your phone.`
            : 'Saved (alerts disabled).',
        );
      }
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const toggleEnabled = async (enabled: boolean) => {
    setBusy(true);
    setErr(null);
    try {
      const s = await api.ntfySetEnabled(enabled);
      setStatus(s);
      setMsg(enabled ? 'Phone alerts enabled' : 'Phone alerts paused');
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const sendTest = async () => {
    setBusy(true);
    setErr(null);
    try {
      const res = await api.ntfyTest();
      setMsg(`Test sent to “${res.topic}” — check your phone.`);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const useSuggested = () => {
    const url = status?.secret_url || status?.suggested_url;
    const topic = status?.secret_topic || status?.suggested_topic;
    if (!url) return;
    setTopicOrUrl(url);
    setMsg(
      `Generated secret topic “${topic}”. Subscribe to that exact name in ntfy, then Save & enable.`,
    );
  };

  return (
    <Modal
      open={open}
      modalHeading="Phone alerts (ntfy)"
      modalLabel="Hamilton progress on your phone"
      primaryButtonText="Save & enable"
      secondaryButtonText="Close"
      primaryButtonDisabled={busy || !topicOrUrl.trim()}
      onRequestSubmit={() => void save({ sendTest: true, enable: true })}
      onRequestClose={onClose}
      size="md"
    >
      <p style={{ marginBottom: '0.75rem' }}>
        Progress milestones (10%…100%), VPN detach, and job finish are pushed to the{' '}
        <strong>ntfy</strong> app — including while the UI is disconnected from Hamilton.
        {status?.enabled && status.topic ? (
          <>
            {' '}
            Currently enabled for topic <strong>{status.topic}</strong>.
          </>
        ) : (
          <>
            {' '}
            Default topic name: <strong>noble-loop</strong> (must match your phone subscription).
          </>
        )}
      </p>

      {status ? (
        <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center', marginBottom: '0.75rem' }}>
          <Tag type={status.enabled ? 'green' : status.configured ? 'magenta' : 'gray'} size="md">
            {status.enabled ? 'Enabled' : status.configured ? 'Configured (paused)' : 'Not set up'}
          </Tag>
          {status.topic ? <span style={{ fontSize: '0.875rem' }}>Topic: {status.topic}</span> : null}
        </div>
      ) : null}

      {err ? (
        <InlineNotification
          kind="error"
          title="ntfy"
          subtitle={err}
          lowContrast
          onClose={() => setErr(null)}
          style={{ marginBottom: '0.75rem' }}
        />
      ) : null}
      {msg ? (
        <InlineNotification
          kind="success"
          title="ntfy"
          subtitle={msg}
          lowContrast
          onClose={() => setMsg(null)}
          style={{ marginBottom: '0.75rem' }}
        />
      ) : null}

      <OrderedList nested={false} style={{ marginBottom: '1rem' }}>
        {(status?.steps ?? []).map((step) => (
          <ListItem key={step.id}>
            <strong>{step.title}</strong> — {step.detail}
          </ListItem>
        ))}
      </OrderedList>

      {status?.app_links ? (
        <p style={{ marginBottom: '1rem', fontSize: '0.875rem' }}>
          App:{' '}
          <Link href={status.app_links.ios} target="_blank" rel="noreferrer">
            iOS
          </Link>
          {' · '}
          <Link href={status.app_links.android} target="_blank" rel="noreferrer">
            Android
          </Link>
          {' · '}
          <Link href={status.app_links.web} target="_blank" rel="noreferrer">
            Web
          </Link>
          {' · '}
          <Link href={status.app_links.docs} target="_blank" rel="noreferrer">
            Docs
          </Link>
        </p>
      ) : null}

      <div style={{ display: 'flex', gap: '0.5rem', marginBottom: '0.75rem', flexWrap: 'wrap' }}>
        <Button size="sm" kind="tertiary" disabled={busy} onClick={useSuggested}>
          Generate secret topic
        </Button>
        <Button
          size="sm"
          kind="tertiary"
          disabled={busy || !status?.configured}
          onClick={() => void sendTest()}
        >
          Send test only
        </Button>
      </div>

      <TextInput
        id="ntfy-url"
        labelText="Topic name or full URL"
        helperText="Example: noble-loop-a1b2c3d4e5 or https://ntfy.sh/noble-loop-a1b2c3d4e5"
        value={topicOrUrl}
        onChange={(e) => setTopicOrUrl(e.target.value)}
        disabled={busy}
      />
      <div style={{ height: '0.75rem' }} />
      <TextInput
        id="ntfy-token"
        labelText="Access token (optional)"
        helperText="Only if your topic is reserved / protected"
        type="password"
        value={token}
        onChange={(e) => setToken(e.target.value)}
        disabled={busy}
      />

      {status?.configured ? (
        <div style={{ marginTop: '1rem' }}>
          <Toggle
            id="ntfy-enabled"
            labelText="Enable phone alerts"
            labelA="Off"
            labelB="On"
            toggled={Boolean(status.enabled)}
            disabled={busy}
            onToggle={(checked) => void toggleEnabled(checked)}
          />
          <p style={{ fontSize: '0.75rem', color: 'var(--cds-text-secondary)', marginTop: '0.5rem' }}>
            Saved to {status.secrets_path} (outside the git repo).
          </p>
        </div>
      ) : null}
    </Modal>
  );
}
