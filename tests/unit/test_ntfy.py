"""Tests for ntfy phone notifications."""

from __future__ import annotations

from pathlib import Path

import pytest

from noble_loop.notify.ntfy import (
    NtfyConfig,
    count_completed_shards,
    load_ntfy_config,
    maybe_notify_array_milestone,
    publish,
)


def test_load_ntfy_config_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("NPL_NTFY_URL", "https://ntfy.sh/test-topic-xyz")
    monkeypatch.setenv("NPL_NTFY_TOKEN", "tk_test")
    monkeypatch.delenv("NPL_NTFY_ENABLED", raising=False)
    monkeypatch.setattr("noble_loop.notify.ntfy.SECRETS_FILE", tmp_path / "missing.txt")
    monkeypatch.setattr("noble_loop.notify.ntfy.DISABLED_FLAG", tmp_path / "disabled")
    cfg = load_ntfy_config()
    assert cfg is not None
    assert cfg.url.endswith("test-topic-xyz")
    assert cfg.token == "tk_test"
    assert cfg.to_payload()["url"].endswith("test-topic-xyz")


def test_load_ntfy_config_from_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("NPL_NTFY_URL", raising=False)
    monkeypatch.delenv("NPL_NTFY_TOKEN", raising=False)
    monkeypatch.delenv("NPL_NTFY_ENABLED", raising=False)
    secrets = tmp_path / "npl-ntfy.txt"
    secrets.write_text("https://ntfy.sh/file-topic\n# comment\ntk_file\n", encoding="utf-8")
    monkeypatch.setattr("noble_loop.notify.ntfy.SECRETS_FILE", secrets)
    monkeypatch.setattr("noble_loop.notify.ntfy.DISABLED_FLAG", tmp_path / "disabled")
    cfg = load_ntfy_config()
    assert cfg is not None
    assert cfg.url.endswith("file-topic")
    assert cfg.token == "tk_file"


def test_publish_posts(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = NtfyConfig(url="https://ntfy.sh/unit-test", token="tk_abc")
    captured: dict = {}

    class FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=0):  # noqa: ANN001
        captured["url"] = req.full_url
        captured["headers"] = {k: v for k, v in req.header_items()}
        captured["data"] = req.data
        return FakeResp()

    monkeypatch.setattr("noble_loop.notify.ntfy.urllib.request.urlopen", fake_urlopen)
    assert publish("hello", title="T", config=cfg) is True
    assert captured["url"] == "https://ntfy.sh/unit-test"
    assert b"hello" in captured["data"]
    assert captured["headers"].get("Title") == "T"
    assert "Bearer tk_abc" in captured["headers"].get("Authorization", "")


def test_milestone_notifies_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job_dir = tmp_path / "job"
    shards = job_dir / "shards"
    shards.mkdir(parents=True)
    for i in range(5):
        (shards / f"{i:05d}.json").write_text("{}", encoding="utf-8")
    assert count_completed_shards(job_dir) == 5

    published: list[str] = []

    def fake_publish(message: str, **kwargs):  # noqa: ANN003
        published.append(message)
        return True

    monkeypatch.setattr("noble_loop.notify.ntfy.publish", fake_publish)
    cfg = NtfyConfig(url="https://ntfy.sh/x", milestones=(0.5, 1.0))
    # 5/10 = 50%
    label = maybe_notify_array_milestone(
        job_dir, n_tasks=10, kind="optimisation_sampling", study_id="s1", config=cfg
    )
    assert label == "50%"
    assert len(published) == 1
    # second call should not re-notify 50%
    label2 = maybe_notify_array_milestone(
        job_dir, n_tasks=10, kind="optimisation_sampling", study_id="s1", config=cfg
    )
    assert label2 is None
    assert len(published) == 1

    for i in range(5, 10):
        (shards / f"{i:05d}.json").write_text("{}", encoding="utf-8")
    label3 = maybe_notify_array_milestone(
        job_dir, n_tasks=10, kind="optimisation_sampling", study_id="s1", config=cfg
    )
    assert label3 == "100%"
    assert len(published) == 2


def test_normalize_and_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("noble_loop.notify.ntfy.SECRETS_FILE", tmp_path / "npl-ntfy.txt")
    monkeypatch.setattr("noble_loop.notify.ntfy.DISABLED_FLAG", tmp_path / "npl-ntfy.disabled")
    monkeypatch.delenv("NPL_NTFY_URL", raising=False)
    monkeypatch.delenv("NPL_NTFY_TOKEN", raising=False)
    monkeypatch.delenv("NPL_NTFY_ENABLED", raising=False)

    from noble_loop.notify.ntfy import (
        normalize_topic_url,
        ntfy_status,
        save_ntfy_config,
        set_ntfy_enabled,
        suggest_topic,
    )

    assert suggest_topic() == "noble-loop"
    assert normalize_topic_url("my-topic").endswith("/my-topic")
    cfg = save_ntfy_config("my-topic", token=None, enable=True)
    assert cfg.topic == "my-topic"
    st = ntfy_status()
    assert st["enabled"] is True
    assert st["configured"] is True
    assert st["suggested_topic"] == "noble-loop"
    set_ntfy_enabled(False)
    assert ntfy_status()["enabled"] is False
    set_ntfy_enabled(True)
    assert ntfy_status()["enabled"] is True
