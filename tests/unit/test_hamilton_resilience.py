"""Unit tests for multi-day Hamilton SSH reconnect / active_array metadata."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from noble_loop.api.executor import clamp_slurm_array_tasks, hamilton_defaults_for_kind
from noble_loop.api.hamilton_client import (
    REMOTE_ROOT,
    SshSession,
    _is_transient_ssh_error,
    cleanup_remote_hamilton_job,
    load_active_array_meta,
    write_active_array_meta,
)


def test_clamp_slurm_array_tasks_under_limit() -> None:
    n, note = clamp_slurm_array_tasks(500, max_array_size=1001)
    assert n == 500 and note is None


def test_clamp_slurm_array_tasks_caps_large_studies() -> None:
    n, note = clamp_slurm_array_tasks(20000, max_array_size=1001)
    assert n == 1001
    assert note is not None and "20000" in note and "1001" in note
    n2, note2 = clamp_slurm_array_tasks(20000, max_array_size=None)
    assert n2 == 1000 and note2 is not None


def test_transient_ssh_error_classification() -> None:
    assert _is_transient_ssh_error(OSError("SSH session not active"))
    assert _is_transient_ssh_error(ConnectionResetError())
    assert _is_transient_ssh_error(TimeoutError("timed out"))
    assert _is_transient_ssh_error(BrokenPipeError())

    class SSHException(Exception):
        pass

    assert _is_transient_ssh_error(SSHException("Socket is closed"))
    assert not _is_transient_ssh_error(SSHException("Authentication failed."))

    class AuthenticationException(Exception):
        pass

    assert not _is_transient_ssh_error(AuthenticationException("bad password"))
    assert not _is_transient_ssh_error(ValueError("not an ssh problem"))


def test_active_array_meta_roundtrip(tmp_path: Path) -> None:
    study_id = "study_abc"
    path = write_active_array_meta(
        tmp_path,
        study_id,
        {
            "hamilton_slurm_id": "999001",
            "remote_job_dir": "/nobackup/x/results/hamilton_jobs/tok",
            "job_token": "tok",
            "n_array_tasks": 12,
            "array_case_ids": ["c0", "c1"],
            "status": "polling",
        },
    )
    assert path is not None
    assert path.is_file()
    meta = load_active_array_meta(tmp_path, study_id)
    assert meta is not None
    assert meta["hamilton_slurm_id"] == "999001"
    assert meta["remote_job_dir"].endswith("/tok")
    assert meta["n_array_tasks"] == 12
    assert meta["updated_at"]

    write_active_array_meta(tmp_path, study_id, {"status": "completed"})
    meta2 = load_active_array_meta(tmp_path, study_id)
    assert meta2 is not None
    assert meta2["status"] == "completed"
    assert meta2["hamilton_slurm_id"] == "999001"


def test_ssh_session_call_reconnects(monkeypatch: pytest.MonkeyPatch) -> None:
    alive = {"n": 0}
    connects = {"n": 0}

    def fake_connect() -> MagicMock:
        connects["n"] += 1
        client = MagicMock(name=f"ssh{connects['n']}")
        return client

    def fake_alive(client: MagicMock | None) -> bool:
        return client is not None and alive["n"] > 0

    monkeypatch.setattr("noble_loop.api.hamilton_client.connect", fake_connect)
    monkeypatch.setattr("noble_loop.api.hamilton_client._ssh_alive", fake_alive)
    monkeypatch.setattr("noble_loop.api.hamilton_client.time.sleep", lambda _s: None)

    session = SshSession(client=None)
    # First ensure() will connect because fake_alive is False initially.
    alive["n"] = 1
    calls = {"n": 0}

    def flaky(client: MagicMock) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            alive["n"] = 0
            raise OSError("SSH session not active")
        return f"ok:{client._mock_name}"

    logs: list[str] = []
    out = session.call(flaky, log=logs.append, attempts=4)
    assert out.startswith("ok:")
    assert calls["n"] == 2
    assert connects["n"] >= 2
    assert any("blip" in m.lower() or "reconnect" in m.lower() for m in logs)
    session.close()


def test_ssh_session_waits_for_vpn_relogin(monkeypatch: pytest.MonkeyPatch) -> None:
    """VPN drop: brief retries then HamiltonDetached (UI disconnect is expected)."""
    from noble_loop.api.hamilton_client import (
        HamiltonDetached,
        _is_vpn_waitable_error,
    )

    assert _is_vpn_waitable_error(
        RuntimeError("Hamilton requires MFA. Connect Durham Access VPN")
    )
    assert _is_vpn_waitable_error(OSError("Network is unreachable"))

    connects = {"n": 0}
    clock = {"t": 1000.0}

    def fake_connect() -> MagicMock:
        connects["n"] += 1
        raise OSError("Network is unreachable")

    monkeypatch.setattr("noble_loop.api.hamilton_client.connect", fake_connect)
    monkeypatch.setattr(
        "noble_loop.api.hamilton_client._ssh_alive", lambda _c: False
    )
    monkeypatch.setattr(
        "noble_loop.api.hamilton_client.time.time", lambda: clock["t"]
    )

    def fake_sleep(s: float) -> None:
        clock["t"] += float(s)

    monkeypatch.setattr("noble_loop.api.hamilton_client.time.sleep", fake_sleep)
    monkeypatch.setattr(
        "noble_loop.api.hamilton_client.SSH_VPN_LOG_EVERY_S", 0.0
    )

    session = SshSession.__new__(SshSession)
    session.client = None  # type: ignore[assignment]
    logs: list[str] = []

    with pytest.raises(HamiltonDetached) as ei:
        session.call(
            lambda client: "should_not_run",
            log=logs.append,
            wait_for_vpn=True,
            vpn_wait_s=90.0,
            vpn_retry_s=30.0,
        )
    assert "12h" in str(ei.value) or "Reattach" in str(ei.value)
    assert connects["n"] >= 2
    assert any("detach" in m.lower() or "12h" in m for m in logs)
    session.close()


def test_array_progress_expands_compressed_pending() -> None:
    from noble_loop.api.hamilton_client import _array_progress

    client = MagicMock()

    def _fake_exec(_client, cmd, timeout=30):  # noqa: ARG001
        if "squeue" in cmd:
            return 0, "17978511_[0-9999%128] PENDING\n", ""
        if "sacct" in cmd:
            return 0, "", ""
        return 0, "", ""

    import noble_loop.api.hamilton_client as hc

    monkey = pytest.MonkeyPatch()
    monkey.setattr(hc, "_exec", _fake_exec)
    try:
        state, detail, frac = _array_progress(client, "17978511", 10000)
    finally:
        monkey.undo()
    assert state == "PENDING"
    assert "pending=10000" in detail
    assert frac == 0.0


def test_opt_time_limits_are_multi_day(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NPL_HAMILTON_OPT_TIME_LIMIT", raising=False)
    samp = hamilton_defaults_for_kind("optimisation_sampling", 100)
    assert samp["time_limit"] == "3-0:0"
    conf = hamilton_defaults_for_kind("optimisation_confirm", 20)
    assert conf["time_limit"] == "2-0:0"
    monkeypatch.setenv("NPL_HAMILTON_OPT_TIME_LIMIT", "2-12:0:0")
    override = hamilton_defaults_for_kind("optimisation_sampling", 100)
    assert override["time_limit"] == "2-12:0:0"


def test_cleanup_remote_hamilton_job_removes_job_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def _fake_exec(_client, cmd: str, timeout: int = 60):  # noqa: ARG001
        calls.append(cmd)
        return 0, "", ""

    monkeypatch.setattr("noble_loop.api.hamilton_client._exec", _fake_exec)
    logs: list[str] = []
    job_dir = f"{REMOTE_ROOT}/results/hamilton_jobs/abcd1234_deadbeef"
    cleanup_remote_hamilton_job(
        MagicMock(),
        remote_job_dir=job_dir,
        slurm_id="17996864",
        log=logs.append,
    )
    assert len(calls) == 1
    assert "rm -rf --" in calls[0]
    assert job_dir in calls[0]
    assert "npl-ui-17996864" in calls[0]
    assert any("Deleted remote Hamilton" in m for m in logs)


def test_cleanup_remote_hamilton_job_skips_outside_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        "noble_loop.api.hamilton_client._exec",
        lambda *a, **k: calls.append(a[1]) or (0, "", ""),
    )
    logs: list[str] = []
    cleanup_remote_hamilton_job(
        MagicMock(),
        remote_job_dir="/tmp/evil",
        slurm_id="1",
        log=logs.append,
    )
    assert calls == []
    assert any("Skip remote cleanup" in m for m in logs)


def test_cleanup_remote_hamilton_job_keep_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setenv("NPL_HAMILTON_KEEP_REMOTE", "1")
    monkeypatch.setattr(
        "noble_loop.api.hamilton_client._exec",
        lambda *a, **k: calls.append("x") or (0, "", ""),
    )
    cleanup_remote_hamilton_job(
        MagicMock(),
        remote_job_dir=f"{REMOTE_ROOT}/results/hamilton_jobs/tok",
        slurm_id="1",
        log=lambda m: None,
    )
    assert calls == []
