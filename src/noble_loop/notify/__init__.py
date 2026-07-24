"""Optional push notifications (ntfy)."""

from noble_loop.notify.ntfy import (
    NtfyConfig,
    clear_ntfy_config,
    config_from_job_payload,
    load_ntfy_config,
    maybe_notify_array_milestone,
    normalize_topic_url,
    notify_event,
    ntfy_status,
    publish,
    save_ntfy_config,
    send_test_notification,
    set_ntfy_enabled,
    suggest_topic,
)

__all__ = [
    "NtfyConfig",
    "clear_ntfy_config",
    "config_from_job_payload",
    "load_ntfy_config",
    "maybe_notify_array_milestone",
    "normalize_topic_url",
    "notify_event",
    "ntfy_status",
    "publish",
    "save_ntfy_config",
    "send_test_notification",
    "set_ntfy_enabled",
    "suggest_topic",
]
