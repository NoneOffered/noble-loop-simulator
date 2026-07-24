"""Push CAE UI jobs to Durham Hamilton and pull results back."""

from __future__ import annotations

import json
import posixpath
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import paramiko

from noble_loop.api.jobs import JobRecord

HOST = "hamilton8.dur.ac.uk"
REMOTE_ROOT = "/nobackup/mptj56/noble-loop-simulator"
SECRETS = Path.home() / "pw-durham-local.txt"

LogFn = Callable[[str], None]


def scancel_job(slurm_id: str) -> None:
    """Cancel a Slurm job or array task on Hamilton (e.g. ``123`` or ``123_45``)."""
    client = connect()
    try:
        code, out, err = _exec(client, f"scancel {slurm_id}", timeout=30)
        if code != 0:
            raise RuntimeError(f"scancel {slurm_id} failed: {err or out}")
    finally:
        client.close()


def scancel_array_task(array_job_id: str, task_id: int) -> str:
    """Cancel one array task. Returns the scancel target id."""
    target = f"{array_job_id}_{int(task_id)}"
    scancel_job(target)
    return target


def cleanup_remote_hamilton_job(
    client: paramiko.SSHClient,
    *,
    remote_job_dir: str,
    slurm_id: str,
    log: LogFn | None = None,
) -> None:
    """Delete remote job working dir + Slurm stdio after results are local.

    Keeps the shared remote checkout (``src/``, study trees used for the next
    submit). Override with ``NPL_HAMILTON_KEEP_REMOTE=1`` to skip.
    """
    import os
    import shlex

    if (os.environ.get("NPL_HAMILTON_KEEP_REMOTE") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        if log:
            log("Keeping remote Hamilton job dir (NPL_HAMILTON_KEEP_REMOTE)")
        return

    job_dir = str(remote_job_dir or "").strip().rstrip("/")
    sid = str(slurm_id or "").strip()
    if not job_dir or "hamilton_jobs" not in job_dir:
        if log:
            log(f"Skip remote cleanup — unexpected job dir: {job_dir!r}")
        return

    # Only remove under the known jobs prefix (refuse path traversal / typos).
    jobs_root = posixpath.join(REMOTE_ROOT, "results", "hamilton_jobs")
    if not (job_dir == jobs_root or job_dir.startswith(jobs_root + "/")):
        if log:
            log(f"Skip remote cleanup — dir outside hamilton_jobs: {job_dir}")
        return

    cmds = [f"rm -rf -- {shlex.quote(job_dir)}"]
    if sid and re.fullmatch(r"[0-9]+", sid):
        # Array tasks: npl-ui-<id>_*.out/err ; non-array: npl-ui-<id>.out/err
        cmds.append(
            f"rm -f -- {shlex.quote(REMOTE_ROOT)}/npl-ui-{sid}.out "
            f"{shlex.quote(REMOTE_ROOT)}/npl-ui-{sid}.err "
            f"{shlex.quote(REMOTE_ROOT)}/npl-ui-{sid}_*.out "
            f"{shlex.quote(REMOTE_ROOT)}/npl-ui-{sid}_*.err"
        )
    script = " && ".join(cmds)
    code, out, err = _exec(client, script, timeout=180)
    if log:
        if code == 0:
            log(f"Deleted remote Hamilton job dir + Slurm logs for {sid or job_dir}")
        else:
            log(f"Remote cleanup warning ({code}): {err or out}")


def load_secrets() -> tuple[str, str]:
    if not SECRETS.is_file():
        raise RuntimeError(
            f"Missing Hamilton secrets file: {SECRETS} "
            "(line1=CIS username, line2=password). Keep it outside the git repo."
        )
    lines = [ln.strip() for ln in SECRETS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) < 2:
        raise RuntimeError(f"{SECRETS} needs username on line 1 and password on line 2")
    return lines[0], lines[1]


# TCP keepalive interval (seconds). Matches deploy/hamilton/ssh_config.snippet
# ServerAliveInterval — needed so split-tunnel VPN / NAT do not drop idle polls.
SSH_KEEPALIVE_S = 30
# Fast reconnect for brief blips (submit / short ops).
SSH_RECONNECT_ATTEMPTS = 8
SSH_RECONNECT_BASE_S = 2.0
SSH_RECONNECT_MAX_S = 60.0
# Access VPN re-login (~every 12h) is expected: the UI disconnects on purpose.
# Brief retries cover network blips; then we detach cleanly and the user
# reattaches after signing back into VPN. Slurm keeps running either way.
SSH_VPN_WAIT_S = 180.0  # ~3 min of retries, then detach
SSH_VPN_RETRY_S = 30.0
SSH_VPN_LOG_EVERY_S = 60.0


class HamiltonDetached(Exception):
    """UI lost the Hamilton SSH link; Slurm may still be running.

    Expected when Durham Access VPN drops for its ~12h re-login. Recover with
    Reattach Hamilton job after VPN is up again.
    """

    def __init__(
        self,
        message: str,
        *,
        slurm_id: str = "",
        study_id: str = "",
    ) -> None:
        super().__init__(message)
        self.slurm_id = slurm_id
        self.study_id = study_id


DETACH_MESSAGE = (
    "UI disconnected from Hamilton — Access VPN re-login is expected ~every 12h. "
    "Slurm keeps running on the cluster. Re-login to Durham Access VPN, then click "
    "Reattach Hamilton job."
)


def connect(*, allow_mfa: bool = False) -> paramiko.SSHClient:
    """Connect using stored password. With Access VPN, MFA is usually skipped."""
    del allow_mfa  # reserved; API path never prompts
    user, password = load_secrets()

    def kbd_handler(_title: str, _instructions: str, prompt_list: list) -> list[str]:
        out: list[str] = []
        for prompt, _echo in prompt_list:
            p = (prompt or "").lower()
            if "password" in p and "verification" not in p and "code" not in p:
                out.append(password)
            else:
                raise RuntimeError(
                    "Hamilton requires MFA. Connect Durham Access VPN "
                    "(access.durham.ac.uk), then retry — VPN usually skips MFA."
                )
        return out

    transport = paramiko.Transport((HOST, 22))
    transport.connect()
    transport.auth_interactive(user, kbd_handler)
    # Keep the session alive across multi-hour / multi-day poll loops.
    transport.set_keepalive(SSH_KEEPALIVE_S)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client._transport = transport  # noqa: SLF001
    return client


def _ssh_alive(client: paramiko.SSHClient | None) -> bool:
    if client is None:
        return False
    transport = client.get_transport()
    return bool(transport is not None and transport.is_active())


def _safe_close(client: paramiko.SSHClient | None) -> None:
    if client is None:
        return
    try:
        client.close()
    except Exception:  # noqa: BLE001
        pass


def _is_transient_ssh_error(exc: BaseException) -> bool:
    """True for VPN blips / dropped sockets that warrant reconnect."""
    if isinstance(
        exc,
        (
            TimeoutError,
            BrokenPipeError,
            ConnectionError,
            ConnectionResetError,
            OSError,
            EOFError,
        ),
    ):
        return True
    # Paramiko raises SSHException / socket errors wrapped variously.
    name = type(exc).__name__
    if name == "AuthenticationException":
        return False
    if name in {"SSHException", "ChannelException"}:
        msg = str(exc).lower()
        if "authentication" in msg and "failed" in msg:
            return False
        return True
    msg = str(exc).lower()
    needles = (
        "socket is closed",
        "not active",
        "connection reset",
        "broken pipe",
        "timed out",
        "timeout",
        "ssh session not active",
        "no existing session",
        "server connection dropped",
        "errno 10054",
        "errno 104",
        "no route to host",
        "network is unreachable",
        "name or service not known",
        "getaddrinfo failed",
        "winerror 10051",
        "winerror 10060",
        "winerror 10061",
    )
    return any(n in msg for n in needles)


def _is_vpn_waitable_error(exc: BaseException) -> bool:
    """Errors that mean 'wait for Access VPN re-login', not permanent failure."""
    if _is_transient_ssh_error(exc):
        return True
    msg = str(exc).lower()
    return (
        "requires mfa" in msg
        or "access vpn" in msg
        or "durham access vpn" in msg
        or "verification" in msg
    )


class SshSession:
    """Long-lived SSH with reconnect for multi-day Hamilton poll loops."""

    def __init__(self, client: paramiko.SSHClient | None = None) -> None:
        self.client = client if client is not None else connect()

    def close(self) -> None:
        _safe_close(self.client)
        self.client = None  # type: ignore[assignment]

    def ensure(self, log: LogFn | None = None) -> paramiko.SSHClient:
        if _ssh_alive(self.client):
            return self.client
        if log:
            log("SSH session inactive — reconnecting to Hamilton...")
        _safe_close(self.client)
        self.client = connect()
        if log:
            log("SSH reconnected (VPN must be up; MFA usually skipped on Access VPN)")
        return self.client

    def call(
        self,
        fn: Callable[[paramiko.SSHClient], Any],
        *,
        log: LogFn | None = None,
        attempts: int = SSH_RECONNECT_ATTEMPTS,
        wait_for_vpn: bool = False,
        cancel_check: Callable[[], bool] | None = None,
        vpn_wait_s: float | None = None,
        vpn_retry_s: float | None = None,
    ) -> Any:
        """Run ``fn(client)``, reconnecting on SSH/VPN drops.

        ``wait_for_vpn=True`` (poll / fetch): retry briefly for network blips,
        then raise ``HamiltonDetached``. Access VPN re-login (~every 12h) is
        expected — the UI disconnects; Slurm keeps running; use Reattach after
        VPN is back.

        ``wait_for_vpn=False`` (submit): fail after a few short retries.
        """
        last: BaseException | None = None
        deadline: float | None = None
        if wait_for_vpn:
            deadline = time.time() + float(
                SSH_VPN_WAIT_S if vpn_wait_s is None else vpn_wait_s
            )
        retry_pause = float(SSH_VPN_RETRY_S if vpn_retry_s is None else vpn_retry_s)
        attempt = 0
        last_vpn_log = 0.0
        vpn_mode = False

        while True:
            if cancel_check is not None and cancel_check():
                from noble_loop.api.jobs import JobCancelled

                raise JobCancelled("Cancelled while waiting for Hamilton/VPN")
            try:
                client = self.ensure(log)
                return fn(client)
            except Exception as exc:  # noqa: BLE001
                last = exc
                waitable = (
                    _is_vpn_waitable_error(exc)
                    if wait_for_vpn
                    else _is_transient_ssh_error(exc)
                )
                if not waitable:
                    raise

                attempt += 1
                _safe_close(self.client)
                self.client = None  # type: ignore[assignment]

                if wait_for_vpn and deadline is not None:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        break
                    vpn_mode = True
                    wait_s = min(retry_pause, max(5.0, remaining))
                    now = time.time()
                    if log and (now - last_vpn_log) >= SSH_VPN_LOG_EVERY_S:
                        log(
                            "Hamilton link lost (Access VPN re-login ~every 12h is "
                            "expected). Retrying briefly, then UI will detach — "
                            "Slurm keeps running. Reattach after VPN is back. "
                            f"Last error: {type(exc).__name__}: {exc}"
                        )
                        last_vpn_log = now
                    elif log and attempt <= 3:
                        log(
                            f"SSH/VPN drop ({type(exc).__name__}: {exc}); "
                            f"retry in {wait_s:.0f}s before detach"
                        )
                else:
                    if attempt >= max(1, int(attempts)):
                        break
                    wait_s = min(
                        SSH_RECONNECT_MAX_S,
                        SSH_RECONNECT_BASE_S * (2 ** (attempt - 1)),
                    )
                    if log:
                        log(
                            f"SSH/VPN blip ({type(exc).__name__}: {exc}); "
                            f"reconnect {attempt}/{attempts} in {wait_s:.0f}s"
                        )

                # Sleep in short slices so Cancel stays responsive during VPN wait.
                end_sleep = time.time() + wait_s
                while time.time() < end_sleep:
                    if cancel_check is not None and cancel_check():
                        from noble_loop.api.jobs import JobCancelled

                        raise JobCancelled("Cancelled while waiting for Hamilton/VPN")
                    time.sleep(min(5.0, end_sleep - time.time()))

        assert last is not None
        if vpn_mode:
            if log:
                log(DETACH_MESSAGE)
            raise HamiltonDetached(DETACH_MESSAGE) from last
        raise last


def _exec(
    client: paramiko.SSHClient,
    command: str,
    *,
    timeout: int = 120,
) -> tuple[int, str, str]:
    if not _ssh_alive(client):
        raise OSError("SSH session not active")
    _stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    code = int(stdout.channel.recv_exit_status())
    return code, out, err


def write_active_array_meta(
    repo_root: Path,
    study_id: str,
    meta: dict[str, Any],
) -> Path | None:
    """Persist Slurm ↔ study mapping for cancel / reattach after API restart."""
    if not study_id:
        return None
    try:
        meta_path = repo_root / "results" / "opt_studies" / study_id / "active_array.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        prev: dict[str, Any] = {}
        if meta_path.is_file():
            try:
                prev = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                prev = {}
        prev.update(meta)
        prev["study_id"] = study_id
        prev["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        meta_path.write_text(json.dumps(prev, indent=2), encoding="utf-8")
        return meta_path
    except OSError:
        return None


def load_active_array_meta(repo_root: Path, study_id: str) -> dict[str, Any] | None:
    path = repo_root / "results" / "opt_studies" / study_id / "active_array.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _sftp_mkdirs(sftp: paramiko.SFTPClient, remote_dir: str) -> None:
    parts = remote_dir.strip("/").split("/")
    cur = ""
    for part in parts:
        cur = f"{cur}/{part}"
        try:
            sftp.stat(cur)
        except OSError:
            sftp.mkdir(cur)


def _put_text(sftp: paramiko.SFTPClient, remote_path: str, text: str) -> None:
    _sftp_mkdirs(sftp, posixpath.dirname(remote_path))
    with sftp.file(remote_path, "w") as fh:
        # Force Unix newlines for shell/Slurm scripts
        fh.write(text.replace("\r\n", "\n").replace("\r", "\n"))


def _put_file(sftp: paramiko.SFTPClient, local: Path, remote: str) -> None:
    _sftp_mkdirs(sftp, posixpath.dirname(remote))
    sftp.put(str(local), remote)


def _upload_tree(
    sftp: paramiko.SFTPClient,
    local_dir: Path,
    remote_dir: str,
    *,
    log: LogFn | None = None,
    skip_names: set[str] | None = None,
) -> int:
    """Upload a local directory tree to ``remote_dir``. Returns file count.

    Skips bulky regenerable dirs (``cache``, ``__pycache__``, …) by default —
    study.json + hot-start bank are enough for Hamilton sampling arrays.
    """
    local_dir = Path(local_dir)
    if not local_dir.is_dir():
        return 0
    _sftp_mkdirs(sftp, remote_dir)
    n = 0
    skip = {
        ".git",
        "__pycache__",
        ".pytest_cache",
        "node_modules",
        "cache",
    }
    if skip_names:
        skip |= set(skip_names)
    t0 = time.time()
    for path in local_dir.rglob("*"):
        if any(p.name in skip for p in path.parents) or path.name in skip:
            continue
        rel = path.relative_to(local_dir).as_posix()
        remote = posixpath.join(remote_dir, rel)
        if path.is_dir():
            _sftp_mkdirs(sftp, remote)
        else:
            _put_file(sftp, path, remote)
            n += 1
            if log and n % 50 == 0:
                log(f"Uploading study tree… {n} files ({time.time() - t0:.0f}s)")
    return n


def _sync_dirs(
    client: paramiko.SSHClient,
    repo_root: Path,
    dirs: tuple[str, ...],
    log: LogFn,
) -> None:
    sftp = client.open_sftp()
    uploaded = 0
    skip_names = {
        ".git",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".venv",
        "results",
    }
    try:
        for d in dirs:
            local_root = repo_root / d
            if not local_root.exists():
                continue
            for path in local_root.rglob("*"):
                if any(p.name in skip_names for p in path.parents) or path.name in skip_names:
                    continue
                rel = path.relative_to(repo_root).as_posix()
                remote = posixpath.join(REMOTE_ROOT, rel)
                if path.is_dir():
                    _sftp_mkdirs(sftp, remote)
                else:
                    _put_file(sftp, path, remote)
                    uploaded += 1
                    if uploaded % 80 == 0:
                        log(f"Synced {uploaded} files...")
        for name in ("pyproject.toml", "README.md"):
            local = repo_root / name
            if local.is_file():
                _put_file(sftp, local, posixpath.join(REMOTE_ROOT, name))
                uploaded += 1
    finally:
        sftp.close()
    log(f"Code sync complete ({uploaded} files)")


def ensure_remote_code(client: paramiko.SSHClient, repo_root: Path, log: LogFn) -> None:
    """Upload runner scripts; keep remote src/ui current; full-sync if missing."""
    sftp = client.open_sftp()
    try:
        marker = posixpath.join(REMOTE_ROOT, "src/noble_loop/__init__.py")
        try:
            sftp.stat(marker)
            have_code = True
        except OSError:
            have_code = False

        for rel in (
            "deploy/hamilton/run_ui_job.py",
            "deploy/hamilton/merge_opt_shards.py",
            "deploy/hamilton/ui_job.sbatch",
            "deploy/hamilton/smoke.sbatch",
        ):
            local = repo_root / rel
            if local.is_file():
                _put_file(sftp, local, posixpath.join(REMOTE_ROOT, rel.replace("\\", "/")))
        # Always refresh core packages — marker-only sync leaves stale imports
        # (e.g. missing export_sweep_point_ca in diagnostics.py).
        for rel_dir in ("src/noble_loop", "ui"):
            local_dir = repo_root / rel_dir
            if local_dir.is_dir():
                n = _upload_tree(
                    sftp,
                    local_dir,
                    posixpath.join(REMOTE_ROOT, rel_dir.replace("\\", "/")),
                )
                if n:
                    log(f"Refreshed {rel_dir}/ ({n} files)")
    finally:
        sftp.close()

    if not have_code:
        log("Remote tree missing — syncing src/ui/config/data/mechanisms...")
        _sync_dirs(
            client,
            repo_root,
            ("src", "ui", "config", "data", "mechanisms", "examples", "deploy"),
            log,
        )


def _download_tree(
    sftp: paramiko.SFTPClient,
    remote_dir: str,
    local_dir: Path,
) -> int:
    local_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    try:
        entries = sftp.listdir_attr(remote_dir)
    except OSError:
        return 0
    for attr in entries:
        name = attr.filename
        if name in {".", ".."}:
            continue
        rpath = posixpath.join(remote_dir, name)
        lpath = local_dir / name
        if stat_is_dir(attr):
            n += _download_tree(sftp, rpath, lpath)
        else:
            lpath.parent.mkdir(parents=True, exist_ok=True)
            sftp.get(rpath, str(lpath))
            n += 1
    return n


def stat_is_dir(attr: Any) -> bool:
    import stat as statmod

    return statmod.S_ISDIR(attr.st_mode)


def probe_max_array_size(client: paramiko.SSHClient) -> int | None:
    """Read Slurm ``MaxArraySize`` (max task count for ``--array=0-(N-1)``)."""
    code, out, _err = _exec(
        client,
        "scontrol show config 2>/dev/null | grep -i '^MaxArraySize'",
        timeout=20,
    )
    if code != 0 or not (out or "").strip():
        return None
    # e.g. "MaxArraySize             = 1001"
    for line in out.splitlines():
        if "=" not in line:
            continue
        raw = line.split("=", 1)[1].strip().split()[0]
        try:
            return int(raw)
        except ValueError:
            continue
    return None


def probe_partition_idle_cpus(client: paramiko.SSHClient, partition: str = "shared") -> int | None:
    """Sum of idle CPUs across responding nodes in ``partition``.

    Used to throttle 1-core job arrays (tasks may land on any node). For a
    single multi-core ``sbatch -c N`` allocation, callers should also consider
    per-node idle via ``probe_best_node_idle_cpus``.
    """
    code, out, _err = _exec(
        client,
        f"sinfo -p {partition} -N --responding -h -o '%C' 2>/dev/null || "
        f"sinfo -p {partition} -N -h -o '%C' 2>/dev/null",
        timeout=30,
    )
    if code != 0 or not (out or "").strip():
        return None
    total = 0
    saw = False
    for line in out.splitlines():
        line = line.strip()
        if not line or "/" not in line:
            continue
        parts = line.split("/")
        if len(parts) < 2:
            continue
        try:
            idle = int(parts[1])
            total += max(0, idle)
            saw = True
        except ValueError:
            continue
    return total if saw else None


def probe_best_node_idle_cpus(client: paramiko.SSHClient, partition: str = "shared") -> int | None:
    """Largest idle CPU count on any single responding node (for ``-c N``)."""
    code, out, _err = _exec(
        client,
        f"sinfo -p {partition} -N --responding -h -o '%C' 2>/dev/null || "
        f"sinfo -p {partition} -N -h -o '%C' 2>/dev/null",
        timeout=30,
    )
    if code != 0 or not (out or "").strip():
        return None
    best = 0
    saw = False
    for line in out.splitlines():
        line = line.strip()
        if not line or "/" not in line:
            continue
        parts = line.split("/")
        if len(parts) < 2:
            continue
        try:
            idle = int(parts[1])
            best = max(best, idle)
            saw = True
        except ValueError:
            continue
    return best if saw else None


_OPT_ARRAY_KINDS = frozenset(
    {
        "optimisation_sampling",
        "optimisation_batch",
        "optimisation_map",
        "optimisation_confirm",
        "optimisation_smooth_confirm",
        "optimisation_robustness",
    }
)


def run_job_on_hamilton(
    job: JobRecord,
    *,
    repo_root: Path,
    payload: dict[str, Any],
    local_artifacts: list[Path],
    upload_artifacts: list[Path] | None = None,
    cpus: int = 1,
    mem: str = "8G",
    time_limit: str = "2:0:0",
    partition: str = "shared",
    poll_s: float = 15.0,
    n_points: int | None = None,
) -> dict[str, Any]:
    """Submit one UI job to Slurm, wait, pull artifacts into local_artifacts paths.

    ``upload_artifacts`` (optional) are uploaded under ``REMOTE_ROOT`` with the same
    relative paths before ``sbatch`` — used for optimisation study dirs that live
    under ``results/`` (skipped by the normal code sync).

    Optimisation sampling/map kinds submit a **1-core job array** (cases sharded
    across tasks; array width capped by Slurm MaxArraySize). Other kinds keep a
    single multi-core allocation.
    """
    from noble_loop.api.executor import (
        MAX_SWEEP_WORKERS,
        clamp_slurm_array_tasks,
        hamilton_mem_for_cpus,
        resolve_array_throttle,
        resolve_flexible_cpus,
    )

    log = lambda msg: job.log(msg, source="hamilton")  # noqa: E731
    kind = str(payload.get("kind") or job.kind or "")
    use_array = kind in _OPT_ARRAY_KINDS

    log("Connecting to Hamilton...")
    session = SshSession()
    try:
        def _bootstrap(client: paramiko.SSHClient) -> tuple[int, int, str, int]:
            ensure_remote_code(client, repo_root, log)

            pts = n_points
            if pts is None and payload.get("n_points") is not None:
                try:
                    pts = int(payload["n_points"])
                except (TypeError, ValueError):
                    pts = None
            if pts is None:
                for key in ("n_cases",):
                    if payload.get(key) is not None:
                        try:
                            pts = int(payload[key])
                            break
                        except (TypeError, ValueError):
                            pass
            user_max = None
            for key in ("n_workers_max", "n_workers"):
                if payload.get(key) is not None:
                    try:
                        user_max = int(payload[key])
                        break
                    except (TypeError, ValueError):
                        continue

            n_work = max(1, int(pts or cpus or 1))
            n_tasks_local = n_work
            array_throttle_local = 1
            mem_local = mem
            cpus_local = cpus
            if use_array:
                max_arr = probe_max_array_size(client)
                n_tasks_local, cap_msg = clamp_slurm_array_tasks(
                    n_work, max_array_size=max_arr
                )
                if cap_msg:
                    log(cap_msg)
                elif max_arr is not None:
                    log(f"Slurm MaxArraySize={max_arr}")
                idle_sum = probe_partition_idle_cpus(client, partition)
                array_throttle_local, flex_msg = resolve_array_throttle(
                    n_tasks_local,
                    idle_cpus=idle_sum,
                    user_max=user_max,
                )
                cpus_local = 1
                mem_local = "8G"
                log(flex_msg)
                if idle_sum is not None:
                    log(f"Partition {partition} idle CPUs (sum across nodes) ~ {idle_sum}")
                log(
                    f"Job array: {n_tasks_local} × 1-core tasks"
                    + (f" for {n_work} work items" if n_tasks_local < n_work else "")
                    + f", max {array_throttle_local} concurrent (any node)"
                )
            else:
                requested = max(1, int(cpus))
                aspirational = min(MAX_SWEEP_WORKERS, max(1, int(pts or requested)))
                idle = probe_best_node_idle_cpus(client, partition)
                cpus_local, flex_msg = resolve_flexible_cpus(
                    aspirational,
                    n_points=pts,
                    idle_cpus=idle,
                    user_max=user_max,
                )
                mem_local = hamilton_mem_for_cpus(
                    cpus_local, floor_gb=16 if cpus_local < 8 else 32, per_cpu_gb=2
                )
                if cpus_local >= 8:
                    mem_gb = min(64, max(16, cpus_local * 2))
                    mem_local = f"{mem_gb}G"
                log(flex_msg)
                if idle is not None:
                    log(f"Partition {partition} idle CPUs on best node (sinfo) ~ {idle}")
                if pts is not None:
                    log(
                        f"Work items ≈ {pts} "
                        f"(pool width {cpus_local}; remainder queues in-process)"
                    )
            return n_tasks_local, array_throttle_local, mem_local, cpus_local

        n_tasks, array_throttle, mem, cpus = session.call(_bootstrap, log=log)

        job_token = f"{job.id[:8]}_{uuid.uuid4().hex[:6]}"
        remote_job_dir = posixpath.join(REMOTE_ROOT, "results", "hamilton_jobs", job_token)

        def _upload_and_submit(client: paramiko.SSHClient) -> str:
            sftp = client.open_sftp()
            try:
                _sftp_mkdirs(sftp, remote_job_dir)

                remote_payload = dict(payload)
                remote_payload["job_id"] = job.id
                remote_payload["n_workers"] = 1 if use_array else int(cpus)
                remote_payload["n_array_tasks"] = n_tasks if use_array else 1
                try:
                    from noble_loop.notify.ntfy import load_ntfy_config

                    ntfy_cfg = load_ntfy_config()
                    if ntfy_cfg is not None:
                        remote_payload["ntfy"] = ntfy_cfg.to_payload()
                        log("ntfy phone alerts enabled for this Hamilton job")
                except Exception:  # noqa: BLE001
                    pass
                _put_text(
                    sftp,
                    posixpath.join(remote_job_dir, "job.json"),
                    json.dumps(remote_payload, indent=2, default=str),
                )

                sbatch_local = repo_root / "deploy" / "hamilton" / "ui_job.sbatch"
                if sbatch_local.is_file():
                    text = sbatch_local.read_text(encoding="utf-8")
                    _put_text(
                        sftp,
                        posixpath.join(REMOTE_ROOT, "deploy/hamilton/ui_job.sbatch"),
                        text,
                    )
                merge_local = repo_root / "deploy" / "hamilton" / "merge_opt_shards.py"
                if merge_local.is_file():
                    _put_file(
                        sftp,
                        merge_local,
                        posixpath.join(REMOTE_ROOT, "deploy/hamilton/merge_opt_shards.py"),
                    )

                for local_path in upload_artifacts or []:
                    local_path = Path(local_path)
                    if not local_path.exists():
                        log(f"Skip missing upload artifact: {local_path}")
                        continue
                    try:
                        rel = local_path.relative_to(repo_root)
                    except ValueError:
                        rel = local_path.name
                    remote_path = posixpath.join(REMOTE_ROOT, Path(rel).as_posix())
                    if local_path.is_dir():
                        n = _upload_tree(sftp, local_path, remote_path, log=log)
                        log(f"Uploaded study/artifact tree ({n} files) -> {remote_path}")
                    else:
                        _put_file(sftp, local_path, remote_path)
                        log(f"Uploaded {rel.as_posix()}")
            finally:
                sftp.close()

            if use_array:
                array_spec = f"0-{n_tasks - 1}%{array_throttle}"
                submit_cmd = (
                    f"cd {REMOTE_ROOT} && "
                    f"sbatch -p {partition} -c 1 --mem={mem} -t {time_limit} "
                    f"--array={array_spec} "
                    f"-o npl-ui-%A_%a.out -e npl-ui-%A_%a.err "
                    f"--export=ALL,NPL_JOB_DIR={remote_job_dir} "
                    f"deploy/hamilton/ui_job.sbatch"
                )
                log(
                    f"Submitting Slurm array ({array_spec}, 1 core/task, "
                    f"{partition}, mem={mem}/task, wall={time_limit})..."
                )
            else:
                submit_cmd = (
                    f"cd {REMOTE_ROOT} && "
                    f"sbatch -p {partition} -c {cpus} --mem={mem} -t {time_limit} "
                    f"--export=ALL,NPL_JOB_DIR={remote_job_dir} "
                    f"deploy/hamilton/ui_job.sbatch"
                )
                log(
                    f"Submitting Slurm job ({cpus} cores, {partition}, "
                    f"mem={mem}, wall={time_limit})..."
                )

            code, out, err = _exec(client, submit_cmd, timeout=60)
            if code != 0:
                raise RuntimeError(f"sbatch failed ({code}): {err or out}")
            m = re.search(r"Submitted batch job (\d+)", out)
            if not m:
                raise RuntimeError(f"Could not parse job id from: {out!r}")
            return m.group(1)

        slurm_id = session.call(_upload_and_submit, log=log)
        job.hamilton_slurm_id = slurm_id
        study_id_disk = str(payload.get("study_id") or "")
        array_case_ids_list = [str(x) for x in (payload.get("array_case_ids") or [])]
        job.result = {
            **(job.result or {}),
            "study_id": study_id_disk,
            "array_case_ids": array_case_ids_list,
            "hamilton_slurm_id": slurm_id,
            "n_array_tasks": n_tasks if use_array else 1,
            "hamilton_job_dir": remote_job_dir,
            "job_token": job_token,
        }
        if study_id_disk and use_array:
            write_active_array_meta(
                repo_root,
                study_id_disk,
                {
                    "hamilton_slurm_id": slurm_id,
                    "array_case_ids": array_case_ids_list
                    or (job.result.get("array_case_ids") or []),
                    "n_array_tasks": n_tasks,
                    "remote_job_dir": remote_job_dir,
                    "job_token": job_token,
                    "kind": kind,
                    "time_limit": time_limit,
                    "partition": partition,
                    "ui_job_id": job.id,
                    "status": "polling",
                },
            )
        log(f"Queued on Hamilton as Slurm job {slurm_id}" + (" (array)" if use_array else ""))
        job.progress = 0.05

        return _poll_and_fetch_hamilton(
            session,
            job,
            repo_root=repo_root,
            payload=payload,
            local_artifacts=local_artifacts,
            slurm_id=slurm_id,
            remote_job_dir=remote_job_dir,
            job_token=job_token,
            n_tasks=n_tasks if use_array else 1,
            array_throttle=array_throttle if use_array else 1,
            use_array=use_array,
            poll_s=poll_s,
            log=log,
        )
    finally:
        session.close()


def reattach_job_on_hamilton(
    job: JobRecord,
    *,
    repo_root: Path,
    study_id: str,
    local_artifacts: list[Path] | None = None,
    poll_s: float = 15.0,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resume polling an already-submitted optimisation array (e.g. after API restart).

    Reads ``active_array.json`` for Slurm id / remote job dir, then live-merges
    shards and fetches the study when the array finishes. Does not re-submit.
    """
    log = lambda msg: job.log(msg, source="hamilton")  # noqa: E731
    info = meta if meta is not None else load_active_array_meta(repo_root, study_id)
    if not info:
        raise RuntimeError(
            f"No active_array.json for study {study_id} — nothing to reattach"
        )
    slurm_id = str(info.get("hamilton_slurm_id") or "").strip()
    remote_job_dir = str(info.get("remote_job_dir") or "").strip()
    job_token = str(info.get("job_token") or "").strip()
    if not slurm_id or not remote_job_dir:
        raise RuntimeError(
            "active_array.json is missing hamilton_slurm_id or remote_job_dir; "
            "cannot reattach. Re-submit pending cases instead."
        )
    if not job_token:
        job_token = posixpath.basename(remote_job_dir.rstrip("/"))
    n_tasks = max(1, int(info.get("n_array_tasks") or len(info.get("array_case_ids") or []) or 1))
    study_json = repo_root / "results" / "opt_studies" / study_id / "study.json"
    artifacts = list(local_artifacts) if local_artifacts else [study_json]
    array_case_ids = [str(x) for x in (info.get("array_case_ids") or [])]

    job.hamilton_slurm_id = slurm_id
    job.result = {
        **(job.result or {}),
        "study_id": study_id,
        "array_case_ids": array_case_ids,
        "hamilton_slurm_id": slurm_id,
        "n_array_tasks": n_tasks,
        "hamilton_job_dir": remote_job_dir,
        "job_token": job_token,
        "reattached": True,
    }
    write_active_array_meta(
        repo_root,
        study_id,
        {
            "status": "reattached",
            "ui_job_id": job.id,
            "hamilton_slurm_id": slurm_id,
            "remote_job_dir": remote_job_dir,
            "job_token": job_token,
            "n_array_tasks": n_tasks,
            "array_case_ids": array_case_ids,
        },
    )
    log(
        f"Reattaching to Slurm {slurm_id} (study={study_id}, "
        f"tasks={n_tasks}, dir={remote_job_dir})"
    )
    try:
        from noble_loop.notify.ntfy import notify_event

        notify_event(
            f"Reattached to Slurm {slurm_id} study={study_id} ({n_tasks} tasks)",
            title="Noble Loop · reattached",
            priority=3,
            tags="link",
        )
    except Exception:  # noqa: BLE001
        pass
    job.progress = 0.1

    session = SshSession()
    try:
        return _poll_and_fetch_hamilton(
            session,
            job,
            repo_root=repo_root,
            payload={"study_id": study_id, "array_case_ids": array_case_ids},
            local_artifacts=artifacts,
            slurm_id=slurm_id,
            remote_job_dir=remote_job_dir,
            job_token=job_token,
            n_tasks=n_tasks,
            array_throttle=int(info.get("array_throttle") or 1),
            use_array=True,
            poll_s=poll_s,
            log=log,
        )
    finally:
        session.close()


def _poll_and_fetch_hamilton(
    session: SshSession,
    job: JobRecord,
    *,
    repo_root: Path,
    payload: dict[str, Any],
    local_artifacts: list[Path],
    slurm_id: str,
    remote_job_dir: str,
    job_token: str,
    n_tasks: int,
    array_throttle: int,
    use_array: bool,
    poll_s: float,
    log: LogFn,
) -> dict[str, Any]:
    """Poll Slurm with SSH reconnect, live-merge opt shards, then fetch artifacts."""
    from noble_loop.api.jobs import JobCancelled

    terminal = {
        "COMPLETED",
        "FAILED",
        "CANCELLED",
        "TIMEOUT",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "BOOT_FAIL",
        "DEADLINE",
        "PREEMPTED",
    }
    last_state = ""
    seen_lines: set[str] = set()
    merged_shard_names: set[str] = set()
    last_merge_t = 0.0
    study_id_for_merge = str(payload.get("study_id") or "")
    array_case_ids = payload.get("array_case_ids")
    if isinstance(array_case_ids, list) and array_case_ids:
        job.result = {
            **(job.result or {}),
            "study_id": study_id_for_merge,
            "array_case_ids": [str(x) for x in array_case_ids],
        }

    def emit_new(text: str, *, source: str = "hamilton") -> None:
        line = text.rstrip()
        if not line or line in seen_lines:
            return
        seen_lines.add(line)
        if len(seen_lines) > 400:
            seen_lines.clear()
        if source == "hamilton":
            log(line)
        else:
            job.log(line, source=source)

    state = "UNKNOWN"
    try:
        while True:
            if job.is_cancel_requested():
                log(f"Cancel requested — scancel {slurm_id}")

                def _scancel(client: paramiko.SSHClient) -> None:
                    _exec(client, f"scancel {slurm_id}", timeout=30)

                try:
                    session.call(_scancel, log=log, attempts=3)
                except Exception as exc:  # noqa: BLE001
                    log(f"scancel during cancel failed: {exc}")
                raise JobCancelled(f"Cancelled Hamilton job {slurm_id}")

            def _poll_once(client: paramiko.SSHClient) -> tuple[str, str, float | None]:
                if use_array:
                    return _array_progress(client, slurm_id, n_tasks)
                st, detail = _single_job_state(client, slurm_id)
                return st, detail, None

            state, detail, done_frac = session.call(
                _poll_once,
                log=log,
                wait_for_vpn=True,
                cancel_check=job.is_cancel_requested,
            )

            state_msg = f"Slurm {slurm_id}: {state}" + (f" ({detail})" if detail else "")
            if state_msg != last_state:
                emit_new(state_msg)
                last_state = state_msg
            elif "RUNNING" in state or state == "MIXED":
                emit_new(
                    f"Slurm {slurm_id}: still active" + (f" ({detail})" if detail else "")
                )

            if state in {"PENDING", "CONFIGURING"}:
                job.progress = min(0.15, job.progress + 0.01)
            elif state not in terminal:
                job.progress = max(job.progress, 0.2)

                def _progress_tick(client: paramiko.SSHClient) -> None:
                    nonlocal last_merge_t
                    _stream_remote_progress(
                        client,
                        remote_job_dir,
                        slurm_id,
                        job,
                        emit_new,
                        use_array=use_array,
                    )
                    if (
                        use_array
                        and study_id_for_merge
                        and (time.time() - last_merge_t) >= max(20.0, float(poll_s))
                    ):
                        try:
                            n_new = _incremental_merge_shards(
                                client,
                                remote_job_dir=remote_job_dir,
                                repo_root=repo_root,
                                study_id=study_id_for_merge,
                                job_token=job_token,
                                seen_names=merged_shard_names,
                                log=log,
                            )
                            if n_new:
                                emit_new(
                                    f"Live-merged {n_new} new shard file(s) into study "
                                    f"{study_id_for_merge}"
                                )
                        except Exception as exc:  # noqa: BLE001
                            if _is_transient_ssh_error(exc):
                                raise
                            emit_new(f"Live shard merge skipped: {exc}")
                        last_merge_t = time.time()

                session.call(
                    _progress_tick,
                    log=log,
                    wait_for_vpn=True,
                    cancel_check=job.is_cancel_requested,
                )
                if done_frac is not None:
                    job.progress = max(job.progress, min(0.95, 0.15 + 0.8 * done_frac))
                else:
                    job.progress = min(0.85, job.progress + 0.02)

            if state in terminal:
                break
            time.sleep(poll_s)
    except HamiltonDetached:
        if study_id_for_merge:
            write_active_array_meta(
                repo_root,
                study_id_for_merge,
                {
                    "status": "detached_vpn",
                    "hamilton_slurm_id": slurm_id,
                    "remote_job_dir": remote_job_dir,
                    "job_token": job_token,
                    "n_array_tasks": n_tasks,
                    "array_case_ids": [
                        str(x) for x in (array_case_ids or [])
                    ],
                },
            )
        log(DETACH_MESSAGE)
        try:
            from noble_loop.notify.ntfy import notify_event

            notify_event(
                f"UI detached from Hamilton job {slurm_id}"
                + (f" (study {study_id_for_merge})" if study_id_for_merge else "")
                + ". Slurm keeps running — re-login VPN, then Reattach.",
                title="Noble Loop · VPN detach",
                priority=4,
                tags="warning",
                payload=payload if isinstance(payload, dict) else None,
            )
        except Exception:  # noqa: BLE001
            pass
        return {
            "warnings": [DETACH_MESSAGE],
            "detached": True,
            "reattach_needed": True,
            "hamilton_slurm_id": slurm_id,
            "hamilton_job_dir": remote_job_dir,
            "job_token": job_token,
            "study_id": study_id_for_merge,
            "array_case_ids": [str(x) for x in (array_case_ids or [])],
            "array_tasks": n_tasks if use_array else 1,
            "hamilton_state": "DETACHED_VPN",
        }

    if state in {"CANCELLED", "PREEMPTED"} or job.is_cancel_requested():
        if study_id_for_merge:
            write_active_array_meta(
                repo_root, study_id_for_merge, {"status": f"ended_{state.lower()}"}
            )
        raise JobCancelled(f"Hamilton job {slurm_id} {state}")

    partial = state != "COMPLETED"

    def _finalize(client: paramiko.SSHClient) -> dict[str, Any]:
        if use_array:
            log("Merging array shards on Hamilton...")
            code, mout, merr = _exec(
                client,
                f"cd {REMOTE_ROOT} && module load python/3.12.6 >/dev/null 2>&1; "
                f"export PYTHONPATH={REMOTE_ROOT}/src:${{PYTHONPATH:-}}; "
                f"python deploy/hamilton/merge_opt_shards.py {remote_job_dir}",
                timeout=300,
            )
            if code != 0:
                # Still try to pull whatever shards / study we can.
                log(f"merge_opt_shards warning ({code}): {merr or mout}")
                try:
                    _incremental_merge_shards(
                        client,
                        remote_job_dir=remote_job_dir,
                        repo_root=repo_root,
                        study_id=study_id_for_merge,
                        job_token=job_token,
                        seen_names=merged_shard_names,
                        log=log,
                    )
                except Exception as exc:  # noqa: BLE001
                    log(f"Fallback live merge failed: {exc}")
                if not partial:
                    _pull_job_logs(client, remote_job_dir, slurm_id, repo_root, log)
                    raise RuntimeError(f"merge_opt_shards failed ({code}): {merr or mout}")
            else:
                emit_new((mout or "").strip()[-500:] or "merge complete")

        log("Fetching results from Hamilton...")
        sftp = client.open_sftp()
        fetched = 0
        result: dict[str, Any] = {}
        try:
            remote_result = posixpath.join(remote_job_dir, "result.json")
            local_job_dir = repo_root / "results" / "hamilton_jobs" / job_token
            local_job_dir.mkdir(parents=True, exist_ok=True)
            try:
                sftp.get(remote_result, str(local_job_dir / "result.json"))
                result = json.loads(
                    (local_job_dir / "result.json").read_text(encoding="utf-8")
                )
            except OSError as exc:
                if not partial and not use_array:
                    raise RuntimeError(
                        f"Job finished but result.json missing on Hamilton: {exc}"
                    ) from exc
                log(f"result.json missing ({exc}); continuing with study pull / shards")
                result = {"warnings": [f"result.json missing: {exc}"]}

            for local_path in local_artifacts:
                local_path = Path(local_path)
                rel = local_path
                try:
                    rel = local_path.relative_to(repo_root)
                except ValueError:
                    pass
                remote_path = posixpath.join(REMOTE_ROOT, Path(rel).as_posix())
                try:
                    attr = sftp.stat(remote_path)
                except OSError:
                    log(f"Missing remote artifact: {remote_path}")
                    continue
                if stat_is_dir(attr):
                    # Opt study dirs include huge per-case cache/ — never tree-sync them.
                    if "opt_studies" in Path(rel).as_posix().replace("\\", "/").split("/"):
                        remote_json = posixpath.join(remote_path, "study.json")
                        dest = local_path / "study.json"
                        try:
                            sftp.stat(remote_json)
                        except OSError:
                            log(f"Missing remote study.json: {remote_json}")
                            continue
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        log(
                            "Fetching study.json only "
                            f"(skipping cache tree under {remote_path})"
                        )
                        sftp.get(remote_json, str(dest))
                        fetched += 1
                    else:
                        fetched += _download_tree(sftp, remote_path, local_path)
                else:
                    local_path.parent.mkdir(parents=True, exist_ok=True)
                    sftp.get(remote_path, str(local_path))
                    fetched += 1
            log(f"Fetched {fetched} artifact file(s)")
        finally:
            sftp.close()

        _pull_job_logs(client, remote_job_dir, slurm_id, repo_root, log)
        # Results are on the local machine — free Hamilton disk for this job.
        try:
            cleanup_remote_hamilton_job(
                client,
                remote_job_dir=remote_job_dir,
                slurm_id=slurm_id,
                log=log,
            )
        except Exception as exc:  # noqa: BLE001
            log(f"Remote cleanup failed (local results kept): {exc}")
        return result

    try:
        result = session.call(
            _finalize,
            log=log,
            wait_for_vpn=True,
            cancel_check=job.is_cancel_requested,
        )
    except HamiltonDetached:
        if study_id_for_merge:
            write_active_array_meta(
                repo_root,
                study_id_for_merge,
                {
                    "status": "detached_vpn",
                    "hamilton_slurm_id": slurm_id,
                    "remote_job_dir": remote_job_dir,
                    "job_token": job_token,
                    "n_array_tasks": n_tasks,
                },
            )
        log(DETACH_MESSAGE)
        return {
            "warnings": [DETACH_MESSAGE],
            "detached": True,
            "reattach_needed": True,
            "hamilton_slurm_id": slurm_id,
            "hamilton_job_dir": remote_job_dir,
            "job_token": job_token,
            "study_id": study_id_for_merge,
            "hamilton_state": "DETACHED_VPN",
            "array_tasks": n_tasks if use_array else 1,
        }
    job.progress = 0.98
    result["hamilton_slurm_id"] = slurm_id
    result["hamilton_job_dir"] = remote_job_dir
    result["job_token"] = job_token
    if use_array:
        result["array_tasks"] = n_tasks
        result["array_throttle"] = array_throttle
    if partial:
        warn = list(result.get("warnings") or [])
        warn.append(
            f"Slurm ended with {state}; merged available shards. "
            "Re-submit pending cases to continue the study."
        )
        result["warnings"] = warn
        result["partial"] = True
        result["hamilton_state"] = state
        log(
            f"Hamilton job {slurm_id} ended with {state} — "
            "kept completed cases; re-submit pending to continue"
        )
        if study_id_for_merge:
            write_active_array_meta(
                repo_root,
                study_id_for_merge,
                {"status": f"partial_{state.lower()}"},
            )
    elif study_id_for_merge:
        write_active_array_meta(repo_root, study_id_for_merge, {"status": "completed"})
    return result


def _incremental_merge_shards(
    client: paramiko.SSHClient,
    *,
    remote_job_dir: str,
    repo_root: Path,
    study_id: str,
    job_token: str,
    seen_names: set[str],
    log: LogFn,
) -> int:
    """Download new shard JSON files and merge into the local study."""
    from noble_loop.optimisation import service as opt_service

    remote_shards = posixpath.join(remote_job_dir, "shards")
    local_shards = repo_root / "results" / "hamilton_jobs" / job_token / "shards"
    local_shards.mkdir(parents=True, exist_ok=True)

    code, listing, _err = _exec(
        client,
        f"ls -1 {remote_shards}/*.json 2>/dev/null || true",
        timeout=60,
    )
    del code
    names: list[str] = []
    for line in (listing or "").splitlines():
        name = posixpath.basename(line.strip())
        if not name or name.startswith("status_") or not name.endswith(".json"):
            continue
        if name in seen_names:
            continue
        names.append(name)
    if not names:
        return 0

    sftp = client.open_sftp()
    downloaded = 0
    try:
        for name in names:
            remote = posixpath.join(remote_shards, name)
            local = local_shards / name
            try:
                sftp.get(remote, str(local))
                downloaded += 1
            except OSError:
                continue
    finally:
        sftp.close()

    if downloaded == 0:
        return 0
    out = opt_service.merge_local_shard_dir(
        study_id,
        local_shards,
        repo_root=repo_root,
        seen_names=seen_names,
    )
    n_files = int(out.get("new_files") or 0)
    if n_files:
        log(
            f"Live study update: +{n_files} shard(s), "
            f"completed={out.get('completed')}/{out.get('total')} "
            f"feasible={out.get('feasible')}"
        )
    return n_files


def _single_job_state(client: paramiko.SSHClient, slurm_id: str) -> tuple[str, str]:
    code, out, err = _exec(
        client,
        f"sacct -j {slurm_id} -n -X -o State --parsable2 | head -1",
        timeout=30,
    )
    del code, err
    state = (out or "").strip().split()[0] if out.strip() else ""
    detail = ""
    if not state or state in {"PENDING", "CONFIGURING", "RUNNING"}:
        _c, qout, _ = _exec(
            client,
            f"squeue -j {slurm_id} -h -o '%T|%R|%N|%M|%C'",
            timeout=30,
        )
        if qout.strip():
            parts = qout.strip().split("|")
            state = parts[0] or state or "UNKNOWN"
            reason = parts[1] if len(parts) > 1 else ""
            node = parts[2] if len(parts) > 2 else ""
            elapsed = parts[3] if len(parts) > 3 else ""
            cores = parts[4] if len(parts) > 4 else ""
            bits = [
                p
                for p in (
                    reason,
                    f"node={node}" if node else "",
                    f"elapsed={elapsed}" if elapsed else "",
                    f"cpus={cores}" if cores else "",
                )
                if p
            ]
            detail = " · ".join(bits)
        elif not state:
            state = "UNKNOWN"
    return state, detail


def _array_progress(
    client: paramiko.SSHClient, slurm_id: str, n_tasks: int
) -> tuple[str, str, float | None]:
    """Aggregate array task states. Returns (state, detail, done_frac).

    When the whole array is still queued, Slurm often emits **one** ``squeue``
    line for ``JOBID_[0-N%throttle]`` rather than N PENDING rows — treat that
    as ``pending ≈ n_tasks`` so the UI does not look single-threaded.
    """
    _c, qout, _ = _exec(
        client,
        # %i shows array range; %T state. Avoid narrow columns that truncate %throttle.
        f"squeue -j {slurm_id} -h -o '%i %T' 2>/dev/null",
        timeout=30,
    )
    pending = running = 0
    pending_array_compressed = False
    if qout.strip():
        for line in qout.splitlines():
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            job_field, st = parts[0], parts[1].upper()
            # Compressed pending array: 12345_[0-9999%128]
            if "_[" in job_field and st in {"PENDING", "CONFIGURING"}:
                pending_array_compressed = True
                pending += 1
            elif st in {"PENDING", "CONFIGURING"}:
                pending += 1
            elif st in {"RUNNING", "COMPLETING"}:
                running += 1

    _c, aout, _ = _exec(
        client,
        f"sacct -j {slurm_id} -n -X -o State --parsable2 2>/dev/null | sort | uniq -c",
        timeout=30,
    )
    completed = failed = cancelled = 0
    for line in (aout or "").splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        try:
            cnt = int(parts[0])
        except ValueError:
            continue
        st = parts[1].upper().split("+")[0]
        if st == "COMPLETED":
            completed += cnt
        elif st in {"FAILED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL"}:
            failed += cnt
        elif st in {"CANCELLED", "PREEMPTED"}:
            cancelled += cnt

    # sacct may count the array job itself + tasks; clamp to n_tasks
    completed = min(completed, n_tasks)
    failed = min(failed, n_tasks)
    cancelled = min(cancelled, n_tasks)
    done = completed + failed + cancelled
    done_frac = done / max(1, n_tasks)

    # Expand compressed PENDING line to remaining task count for the UI.
    if pending_array_compressed and running == 0 and done == 0:
        pending = n_tasks
    elif pending_array_compressed and pending <= 1:
        pending = max(pending, max(0, n_tasks - done - running))

    detail = (
        f"done={completed}/{n_tasks} running={running} pending={pending}"
        + (f" failed={failed}" if failed else "")
        + (f" cancelled={cancelled}" if cancelled else "")
    )

    if cancelled and done >= n_tasks:
        return "CANCELLED", detail, done_frac
    if failed and done >= n_tasks:
        return "FAILED", detail, done_frac
    if completed >= n_tasks and running == 0 and pending == 0:
        return "COMPLETED", detail, 1.0
    if running or completed or failed:
        return "MIXED", detail, done_frac
    if pending:
        return "PENDING", detail, done_frac
    if done >= n_tasks:
        return "COMPLETED" if failed == 0 else "FAILED", detail, 1.0
    return "UNKNOWN", detail, done_frac


def _stream_remote_progress(
    client: paramiko.SSHClient,
    remote_job_dir: str,
    slurm_id: str,
    job: JobRecord,
    emit_new: Callable[..., None],
    *,
    use_array: bool,
) -> None:
    if use_array:
        cmd = (
            f"cd {REMOTE_ROOT} && "
            f"(tail -n 30 {remote_job_dir}/progress.log 2>/dev/null; "
            f"echo '---'; "
            f"ls {remote_job_dir}/shards/status_*.json 2>/dev/null | wc -l; "
            f"echo '---'; "
            f"tail -n 5 {remote_job_dir}/shards/status_*.json 2>/dev/null | head -c 4000)"
        )
    else:
        cmd = (
            f"cd {REMOTE_ROOT} && "
            f"(tail -n 40 npl-ui-{slurm_id}.out 2>/dev/null; "
            f"echo '---'; "
            f"tail -n 40 {remote_job_dir}/progress.log 2>/dev/null; "
            f"echo '---'; "
            f"cat {remote_job_dir}/status.json 2>/dev/null)"
        )
    _c, pout, _ = _exec(client, cmd, timeout=30)
    remote_frac: float | None = None
    for raw in (pout or "").splitlines():
        raw = raw.strip()
        if not raw or raw == "---":
            continue
        if raw.isdigit():
            emit_new(f"array shard status files: {raw}", source="hamilton")
            continue
        if raw.startswith("{") and "state" in raw:
            try:
                st = json.loads(raw)
            except json.JSONDecodeError:
                emit_new(f"remote status: {raw[:180]}", source="hamilton")
                continue
            if "progress" in st:
                try:
                    remote_frac = float(st["progress"])
                except (TypeError, ValueError):
                    pass
            msg = st.get("message")
            if msg:
                emit_new(str(msg), source=str(st.get("source") or "optimisation"))
            else:
                emit_new(f"remote status: {raw[:180]}", source="hamilton")
            continue
        parts = raw.split("\t", 2)
        if len(parts) == 3 and parts[0] in {"info", "warning", "error"}:
            _sev, src, text = parts
            emit_new(text, source=src or "slurm")
        else:
            emit_new(raw, source="slurm")
    if remote_frac is not None:
        job.progress = max(job.progress, min(0.99, remote_frac))


def _pull_job_logs(
    client: paramiko.SSHClient,
    remote_job_dir: str,
    slurm_id: str,
    repo_root: Path,
    log: LogFn,
) -> None:
    sftp = client.open_sftp()
    try:
        local = repo_root / "results" / "hamilton_logs"
        local.mkdir(parents=True, exist_ok=True)
        for name in (f"npl-ui-{slurm_id}.out", f"npl-ui-{slurm_id}.err", "error.txt", "status.json"):
            # Slurm writes cwd-relative; also check job dir
            for remote in (
                posixpath.join(REMOTE_ROOT, name),
                posixpath.join(remote_job_dir, name),
            ):
                try:
                    sftp.get(remote, str(local / f"{slurm_id}_{Path(name).name}"))
                    break
                except OSError:
                    continue
        # Append last lines of slurm out into job log if present
        out_local = local / f"{slurm_id}_npl-ui-{slurm_id}.out"
        if not out_local.is_file():
            out_local = local / f"{slurm_id}_npl-ui-{slurm_id}.out"
        candidates = list(local.glob(f"*{slurm_id}*.out"))
        if candidates:
            tail = candidates[0].read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
            for line in tail:
                log(line)
    finally:
        sftp.close()
