"""Push progress to the ntfy phone app (https://ntfy.sh or self-hosted).

Config (first match wins):
  - Env ``NPL_NTFY_URL`` (topic URL, e.g. ``https://ntfy.sh/my-secret-topic``)
  - Optional ``NPL_NTFY_TOKEN`` (Bearer token for reserved/protected topics)
  - Or ``%USERPROFILE%\\npl-ntfy.txt``: line1=URL, optional line2=token

Hamilton jobs embed a copy of this config in ``job.json`` so workers can notify
even when the laptop VPN is down.
"""

from __future__ import annotations

import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MILESTONES = (0.1, 0.25, 0.5, 0.75, 1.0)
SECRETS_FILE = Path.home() / "npl-ntfy.txt"
DISABLED_FLAG = Path.home() / "npl-ntfy.disabled"


@dataclass(frozen=True)
class NtfyConfig:
    url: str
    token: str | None = None
    milestones: tuple[float, ...] = DEFAULT_MILESTONES

    def to_payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {"url": self.url, "milestones": list(self.milestones)}
        if self.token:
            out["token"] = self.token
        return out

    @property
    def topic(self) -> str:
        return _topic_from_url(self.url)

    @property
    def host(self) -> str:
        try:
            from urllib.parse import urlparse

            return urlparse(self.url).netloc or ""
        except Exception:  # noqa: BLE001
            return ""

    @classmethod
    def from_mapping(cls, data: dict[str, Any] | None) -> NtfyConfig | None:
        if not data:
            return None
        url = normalize_topic_url(str(data.get("url") or data.get("topic") or ""))
        if not url:
            return None
        token = str(data.get("token") or "").strip() or None
        raw_ms = data.get("milestones")
        milestones = DEFAULT_MILESTONES
        if isinstance(raw_ms, (list, tuple)) and raw_ms:
            try:
                milestones = tuple(sorted(float(x) for x in raw_ms if float(x) > 0))
            except (TypeError, ValueError):
                milestones = DEFAULT_MILESTONES
        return cls(url=url, token=token, milestones=milestones)


def _topic_from_url(url: str) -> str:
    try:
        from urllib.parse import urlparse

        path = (urlparse(url).path or "").strip("/")
        return path.split("/")[-1] if path else ""
    except Exception:  # noqa: BLE001
        return ""


def normalize_topic_url(raw: str, *, default_host: str = "https://ntfy.sh") -> str:
    """Accept full URL or bare topic name → ``https://ntfy.sh/<topic>``."""
    text = (raw or "").strip()
    if not text:
        return ""
    if "://" not in text:
        topic = "".join(ch for ch in text if ch.isalnum() or ch in "-_")
        if not topic:
            return ""
        return f"{default_host.rstrip('/')}/{topic}"
    return text.rstrip("/")


def suggest_topic(prefix: str = "noble-loop") -> str:
    """Prefer a stable default; Generate in the UI can still mint a secret suffix."""
    return str(prefix or "noble-loop")


def suggest_secret_topic(prefix: str = "noble-loop") -> str:
    import secrets
    import string

    alphabet = string.ascii_lowercase + string.digits
    suffix = "".join(secrets.choice(alphabet) for _ in range(10))
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in prefix) or "noble-loop"
    return f"{safe}-{suffix}"


def ntfy_enabled() -> bool:
    if (os.environ.get("NPL_NTFY_ENABLED") or "").strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }:
        return False
    if DISABLED_FLAG.is_file():
        return False
    return load_ntfy_config(ignore_disabled=True) is not None


def load_ntfy_config(*, ignore_disabled: bool = False) -> NtfyConfig | None:
    if not ignore_disabled and DISABLED_FLAG.is_file():
        return None
    if not ignore_disabled and (os.environ.get("NPL_NTFY_ENABLED") or "").strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }:
        return None
    url = (os.environ.get("NPL_NTFY_URL") or "").strip()
    token = (os.environ.get("NPL_NTFY_TOKEN") or "").strip() or None
    source = "env" if url else None
    if not url and SECRETS_FILE.is_file():
        lines = [
            ln.strip()
            for ln in SECRETS_FILE.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if lines:
            url = lines[0]
            if len(lines) > 1:
                token = lines[1]
            source = "file"
    url = normalize_topic_url(url)
    if not url:
        return None
    del source  # retained for status() via separate probe
    return NtfyConfig(url=url, token=token)


def config_source() -> str | None:
    if (os.environ.get("NPL_NTFY_URL") or "").strip():
        return "env"
    if SECRETS_FILE.is_file():
        return "file"
    return None


def save_ntfy_config(
    url_or_topic: str,
    *,
    token: str | None = None,
    enable: bool = True,
) -> NtfyConfig:
    """Write ``npl-ntfy.txt`` and clear the disabled flag when ``enable``."""
    url = normalize_topic_url(url_or_topic)
    if not url:
        raise ValueError("Provide an ntfy topic URL or topic name")
    topic = _topic_from_url(url)
    if not topic:
        raise ValueError("URL must include a topic path, e.g. https://ntfy.sh/my-topic")
    lines = [url]
    tok = (token or "").strip()
    if tok:
        lines.append(tok)
    SECRETS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if enable and DISABLED_FLAG.is_file():
        try:
            DISABLED_FLAG.unlink()
        except OSError:
            pass
    if not enable:
        DISABLED_FLAG.write_text("disabled\n", encoding="utf-8")
    return NtfyConfig(url=url, token=tok or None)


def set_ntfy_enabled(enabled: bool) -> dict[str, Any]:
    if enabled:
        if DISABLED_FLAG.is_file():
            try:
                DISABLED_FLAG.unlink()
            except OSError as exc:
                raise RuntimeError(f"Could not enable ntfy: {exc}") from exc
        if load_ntfy_config(ignore_disabled=True) is None:
            raise RuntimeError(
                "No ntfy topic configured yet — save a topic URL first"
            )
    else:
        DISABLED_FLAG.write_text("disabled\n", encoding="utf-8")
    return ntfy_status()


def clear_ntfy_config() -> dict[str, Any]:
    for path in (SECRETS_FILE, DISABLED_FLAG):
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                pass
    return ntfy_status()


def ntfy_status() -> dict[str, Any]:
    cfg = load_ntfy_config(ignore_disabled=True)
    disabled = DISABLED_FLAG.is_file() or (
        (os.environ.get("NPL_NTFY_ENABLED") or "").strip().lower()
        in {"0", "false", "no", "off"}
    )
    enabled = bool(cfg) and not disabled
    default_topic = suggest_topic()
    secret = suggest_secret_topic()
    return {
        "configured": cfg is not None,
        "enabled": enabled,
        "disabled": disabled,
        "source": config_source() if cfg else None,
        "url": cfg.url if cfg else None,
        "topic": cfg.topic if cfg else None,
        "host": cfg.host if cfg else None,
        "has_token": bool(cfg.token) if cfg else False,
        "secrets_path": str(SECRETS_FILE),
        "suggested_topic": default_topic,
        "suggested_url": normalize_topic_url(default_topic),
        "secret_topic": secret,
        "secret_url": normalize_topic_url(secret),
        "steps": [
            {
                "id": "install",
                "title": "Install the ntfy app",
                "detail": "iOS App Store or Google Play — search for “ntfy”.",
            },
            {
                "id": "topic",
                "title": "Choose a secret topic",
                "detail": "Use the Generate button or pick your own hard-to-guess name.",
            },
            {
                "id": "subscribe",
                "title": "Subscribe on your phone",
                "detail": "In ntfy: + → enter the topic name → Subscribe. Allow notifications.",
            },
            {
                "id": "save",
                "title": "Save in this UI",
                "detail": "Paste the topic or full URL below and click Save & enable.",
            },
            {
                "id": "test",
                "title": "Send a test",
                "detail": "You should get a lock-screen notification within a second or two.",
            },
        ],
        "app_links": {
            "ios": "https://apps.apple.com/app/ntfy/id1625396343",
            "android": "https://play.google.com/store/apps/details?id=io.heckel.ntfy",
            "web": "https://ntfy.sh/app",
            "docs": "https://docs.ntfy.sh/",
        },
    }


def publish(
    message: str,
    *,
    title: str = "Noble Loop",
    priority: int = 3,
    tags: str | None = None,
    config: NtfyConfig | None = None,
    timeout_s: float = 8.0,
) -> bool:
    """POST a notification. Returns True if accepted; never raises."""
    cfg = config if config is not None else load_ntfy_config()
    if cfg is None:
        return False
    headers = {
        "Title": title[:250],
        "Priority": str(max(1, min(5, int(priority)))),
        "Content-Type": "text/plain; charset=utf-8",
    }
    if tags:
        headers["Tags"] = tags
    if cfg.token:
        headers["Authorization"] = f"Bearer {cfg.token}"
    body = (message or "").encode("utf-8")
    req = urllib.request.Request(cfg.url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return 200 <= int(resp.status) < 300
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
        return False


def send_test_notification(config: NtfyConfig | None = None) -> dict[str, Any]:
    cfg = config if config is not None else load_ntfy_config()
    if cfg is None:
        return {
            "ok": False,
            "error": "ntfy is not configured or is disabled",
        }
    ok = publish(
        "Test from Noble Power Loop Simulator — phone alerts are working.",
        title="Noble Loop · test",
        priority=4,
        tags="white_check_mark",
        config=cfg,
    )
    return {
        "ok": ok,
        "topic": cfg.topic,
        "url": cfg.url,
        "error": None if ok else "Publish failed — check topic URL, token, and network",
    }


def config_from_job_payload(payload: dict[str, Any] | None) -> NtfyConfig | None:
    if not payload:
        return None
    raw = payload.get("ntfy")
    if isinstance(raw, dict):
        return NtfyConfig.from_mapping(raw)
    return None


def count_completed_shards(job_dir: Path) -> int:
    shard_dir = Path(job_dir) / "shards"
    if not shard_dir.is_dir():
        return 0
    return sum(
        1
        for p in shard_dir.glob("*.json")
        if p.is_file() and not p.name.startswith("status_")
    )


def maybe_notify_array_milestone(
    job_dir: Path,
    *,
    n_tasks: int,
    kind: str,
    study_id: str = "",
    config: NtfyConfig | None = None,
) -> str | None:
    """If shard count crossed a new milestone, notify once (O_EXCL flag file).

    Returns the milestone label sent, or None.
    """
    cfg = config
    if cfg is None:
        return None
    n_tasks = max(1, int(n_tasks))
    done = count_completed_shards(job_dir)
    frac = done / n_tasks
    sent_dir = Path(job_dir) / "ntfy_sent"
    try:
        sent_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None

    for ms in cfg.milestones:
        if frac + 1e-12 < float(ms):
            continue
        key = f"m{int(round(float(ms) * 100)):03d}"
        flag = sent_dir / f"{key}.flag"
        try:
            fd = os.open(str(flag), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        except OSError:
            continue
        try:
            os.write(fd, f"done={done}/{n_tasks}\n".encode("utf-8"))
        finally:
            os.close(fd)
        pct = int(round(float(ms) * 100))
        label = f"{pct}%"
        study = f" study={study_id}" if study_id else ""
        ok = publish(
            f"{kind}{study}: {done}/{n_tasks} tasks done ({label})",
            title=f"Noble Loop · {label}",
            priority=3 if pct < 100 else 4,
            tags="chart_with_upwards_trend" if pct < 100 else "white_check_mark",
            config=cfg,
        )
        return label if ok else label
    return None


def notify_event(
    message: str,
    *,
    title: str,
    priority: int = 3,
    tags: str | None = None,
    config: NtfyConfig | None = None,
    payload: dict[str, Any] | None = None,
) -> bool:
    cfg = config or config_from_job_payload(payload) or load_ntfy_config()
    return publish(message, title=title, priority=priority, tags=tags, config=cfg)
