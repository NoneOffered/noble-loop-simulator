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
    """Cancel a Slurm job on Hamilton."""
    client = connect()
    try:
        code, out, err = _exec(client, f"scancel {slurm_id}", timeout=30)
        if code != 0:
            raise RuntimeError(f"scancel {slurm_id} failed: {err or out}")
    finally:
        client.close()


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
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client._transport = transport  # noqa: SLF001
    return client


def _exec(
    client: paramiko.SSHClient,
    command: str,
    *,
    timeout: int = 120,
) -> tuple[int, str, str]:
    _stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    code = int(stdout.channel.recv_exit_status())
    return code, out, err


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
    """Upload runner scripts; sync source tree if missing remotely."""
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
            "deploy/hamilton/ui_job.sbatch",
            "deploy/hamilton/smoke.sbatch",
        ):
            local = repo_root / rel
            if local.is_file():
                _put_file(sftp, local, posixpath.join(REMOTE_ROOT, rel.replace("\\", "/")))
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


def run_job_on_hamilton(
    job: JobRecord,
    *,
    repo_root: Path,
    payload: dict[str, Any],
    local_artifacts: list[Path],
    cpus: int = 1,
    mem: str = "8G",
    time_limit: str = "2:0:0",
    partition: str = "shared",
    poll_s: float = 15.0,
) -> dict[str, Any]:
    """Submit one UI job to Slurm, wait, pull artifacts into local_artifacts paths."""
    log = lambda msg: job.log(msg, source="hamilton")  # noqa: E731

    log("Connecting to Hamilton...")
    client = connect()
    try:
        ensure_remote_code(client, repo_root, log)

        job_token = f"{job.id[:8]}_{uuid.uuid4().hex[:6]}"
        remote_job_dir = posixpath.join(REMOTE_ROOT, "results", "hamilton_jobs", job_token)
        sftp = client.open_sftp()
        _sftp_mkdirs(sftp, remote_job_dir)

        remote_payload = dict(payload)
        remote_payload["job_id"] = job.id
        # Keep relative paths so Hamilton writes under REMOTE_ROOT
        _put_text(
            sftp,
            posixpath.join(remote_job_dir, "job.json"),
            json.dumps(remote_payload, indent=2, default=str),
        )

        # Ensure LF sbatch on remote
        sbatch_local = repo_root / "deploy" / "hamilton" / "ui_job.sbatch"
        if sbatch_local.is_file():
            text = sbatch_local.read_text(encoding="utf-8")
            _put_text(sftp, posixpath.join(REMOTE_ROOT, "deploy/hamilton/ui_job.sbatch"), text)

        sftp.close()

        cpus = max(1, int(cpus))
        submit_cmd = (
            f"cd {REMOTE_ROOT} && "
            f"sbatch -p {partition} -c {cpus} --mem={mem} -t {time_limit} "
            f"--export=ALL,NPL_JOB_DIR={remote_job_dir} "
            f"deploy/hamilton/ui_job.sbatch"
        )
        log(f"Submitting Slurm job ({cpus} cores, {partition})...")
        code, out, err = _exec(client, submit_cmd, timeout=60)
        if code != 0:
            raise RuntimeError(f"sbatch failed ({code}): {err or out}")
        m = re.search(r"Submitted batch job (\d+)", out)
        if not m:
            raise RuntimeError(f"Could not parse job id from: {out!r}")
        slurm_id = m.group(1)
        job.hamilton_slurm_id = slurm_id
        log(f"Queued on Hamilton as Slurm job {slurm_id}")
        job.progress = 0.05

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

        while True:
            if job.is_cancel_requested():
                log(f"Cancel requested — scancel {slurm_id}")
                _exec(client, f"scancel {slurm_id}", timeout=30)
                raise JobCancelled(f"Cancelled Hamilton job {slurm_id}")

            code, out, err = _exec(
                client,
                f"sacct -j {slurm_id} -n -X -o State --parsable2 | head -1",
                timeout=30,
            )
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
                    bits = [p for p in (reason, f"node={node}" if node else "", f"elapsed={elapsed}" if elapsed else "", f"cpus={cores}" if cores else "") if p]
                    detail = " · ".join(bits)
                elif not state:
                    state = "UNKNOWN"

            state_msg = f"Slurm {slurm_id}: {state}" + (f" ({detail})" if detail else "")
            if state_msg != last_state:
                emit_new(state_msg)
                last_state = state_msg
            elif state == "RUNNING":
                # Keep a heartbeat so the UI doesn't look frozen
                emit_new(f"Slurm {slurm_id}: still RUNNING" + (f" ({detail})" if detail else ""))

            if state in {"PENDING", "CONFIGURING"}:
                job.progress = min(0.15, job.progress + 0.01)
            elif state in {"RUNNING", "COMPLETING"}:
                job.progress = min(0.85, max(job.progress, 0.2) + 0.02)
                # Stream new remote stdout / progress lines into the UI diagnostics
                _c, pout, _ = _exec(
                    client,
                    f"cd {REMOTE_ROOT} && "
                    f"(tail -n 25 npl-ui-{slurm_id}.out 2>/dev/null; "
                    f"echo '---'; "
                    f"tail -n 25 {remote_job_dir}/progress.log 2>/dev/null; "
                    f"echo '---'; "
                    f"cat {remote_job_dir}/status.json 2>/dev/null)",
                    timeout=30,
                )
                for raw in (pout or "").splitlines():
                    raw = raw.strip()
                    if not raw or raw == "---":
                        continue
                    if raw.startswith("{") and "state" in raw:
                        emit_new(f"remote status: {raw[:180]}", source="hamilton")
                    else:
                        emit_new(raw, source="slurm")

            if state in terminal:
                break
            time.sleep(poll_s)

        if state in {"CANCELLED", "PREEMPTED"} or job.is_cancel_requested():
            raise JobCancelled(f"Hamilton job {slurm_id} {state}")
        if state != "COMPLETED":
            # Pull error logs if any
            _pull_job_logs(client, remote_job_dir, slurm_id, repo_root, log)
            raise RuntimeError(f"Hamilton job {slurm_id} ended with state {state}")

        log("Fetching results from Hamilton...")
        sftp = client.open_sftp()
        fetched = 0
        try:
            # Download result.json
            remote_result = posixpath.join(remote_job_dir, "result.json")
            local_job_dir = repo_root / "results" / "hamilton_jobs" / job_token
            local_job_dir.mkdir(parents=True, exist_ok=True)
            try:
                sftp.get(remote_result, str(local_job_dir / "result.json"))
            except OSError as exc:
                raise RuntimeError(
                    f"Job finished but result.json missing on Hamilton: {exc}"
                ) from exc

            result = json.loads((local_job_dir / "result.json").read_text(encoding="utf-8"))

            # Map remote artifact dirs/files back to requested local paths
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
                    fetched += _download_tree(sftp, remote_path, local_path)
                else:
                    local_path.parent.mkdir(parents=True, exist_ok=True)
                    sftp.get(remote_path, str(local_path))
                    fetched += 1
            log(f"Fetched {fetched} artifact file(s)")
        finally:
            sftp.close()

        _pull_job_logs(client, remote_job_dir, slurm_id, repo_root, log)
        job.progress = 0.98
        result["hamilton_slurm_id"] = slurm_id
        result["hamilton_job_dir"] = remote_job_dir
        return result
    finally:
        client.close()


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
