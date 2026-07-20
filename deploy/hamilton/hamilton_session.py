"""Hamilton helper: one MFA popup, then run commands and/or sync files via SFTP.

Secrets: %USERPROFILE%/pw-durham-local.txt (line1 user, line2 password)

Examples:
  python deploy/hamilton/hamilton_session.py exec "hostname; whoami"
  python deploy/hamilton/hamilton_session.py sync
  python deploy/hamilton/hamilton_session.py bootstrap
"""
from __future__ import annotations

import posixpath
import sys
import tkinter as tk
from pathlib import Path
from tkinter import simpledialog

import paramiko

HOST = "hamilton8.dur.ac.uk"
REMOTE_ROOT = "/nobackup/mptj56/noble-loop-simulator"
REPO = Path(__file__).resolve().parents[2]

SYNC_DIRS = (
    "src",
    "deploy",
    "examples",
    "config",
    "ui",
    "projects",
    "tests",
    "mechanisms",
    "data",
)
SYNC_FILES = ("pyproject.toml", "README.md")


def load_secrets() -> tuple[str, str]:
    path = Path.home() / "pw-durham-local.txt"
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return lines[0], lines[1]


def ask_mfa_code(prompt: str) -> str:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    code = simpledialog.askstring(
        "Hamilton MFA",
        f"{prompt}\n\nEnter Microsoft Authenticator code:",
        parent=root,
    )
    root.destroy()
    if not code:
        raise SystemExit("MFA cancelled")
    return code.strip()


def connect() -> paramiko.SSHClient:
    user, password = load_secrets()

    def kbd_handler(title: str, instructions: str, prompt_list: list) -> list[str]:
        print(f"[auth] {title!r} {instructions!r}", flush=True)
        out: list[str] = []
        for prompt, echo in prompt_list:
            print(f"[auth] prompt={prompt!r}", flush=True)
            p = (prompt or "").lower()
            if "password" in p and "verification" not in p:
                out.append(password)
            else:
                print("[auth] MFA popup...", flush=True)
                out.append(ask_mfa_code(prompt))
        return out

    print(f"[connect] {user}@{HOST}", flush=True)
    transport = paramiko.Transport((HOST, 22))
    transport.connect()
    transport.auth_interactive(user, kbd_handler)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client._transport = transport  # noqa: SLF001
    print("[connect] ok", flush=True)
    return client


def _safe_print(text: str, *, stream=None) -> None:
    stream = stream or sys.stdout
    data = text if text.endswith("\n") else text + "\n"
    try:
        stream.write(data)
    except UnicodeEncodeError:
        enc = getattr(stream, "encoding", None) or "utf-8"
        stream.buffer.write(data.encode(enc, errors="replace"))
        stream.buffer.write(b"" if data.endswith("\n") else b"\n")


def exec_cmd(client: paramiko.SSHClient, command: str, timeout: int = 600) -> int:
    print(f"[remote] {command[:200]}{'...' if len(command) > 200 else ''}", flush=True)
    _stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    code = stdout.channel.recv_exit_status()
    if out:
        _safe_print(out)
    if err:
        _safe_print(err, stream=sys.stderr)
    print(f"[exit] {code}", flush=True)
    return int(code)


def _sftp_mkdirs(sftp: paramiko.SFTPClient, remote_dir: str) -> None:
    parts = remote_dir.strip("/").split("/")
    cur = ""
    for p in parts:
        cur = f"{cur}/{p}"
        try:
            sftp.stat(cur)
        except OSError:
            sftp.mkdir(cur)


def _should_skip(path: Path) -> bool:
    name = path.name
    if name in {".git", "node_modules", "__pycache__", ".pytest_cache", ".venv", "results", "_restore_backup", "_tmp_recover"}:
        return True
    if name.endswith((".pyc", ".pyo")):
        return True
    return False


def sync_tree(client: paramiko.SSHClient) -> None:
    sftp = client.open_sftp()
    _sftp_mkdirs(sftp, REMOTE_ROOT)
    uploaded = 0
    for d in SYNC_DIRS:
        local = REPO / d
        if not local.exists():
            continue
        for path in local.rglob("*"):
            if _should_skip(path) or any(_should_skip(p) for p in path.parents):
                continue
            rel = path.relative_to(REPO).as_posix()
            remote = posixpath.join(REMOTE_ROOT, rel)
            if path.is_dir():
                _sftp_mkdirs(sftp, remote)
            else:
                _sftp_mkdirs(sftp, posixpath.dirname(remote))
                sftp.put(str(path), remote)
                uploaded += 1
                if uploaded % 50 == 0:
                    print(f"[sync] {uploaded} files...", flush=True)
    for f in SYNC_FILES:
        local = REPO / f
        if local.is_file():
            remote = posixpath.join(REMOTE_ROOT, f)
            sftp.put(str(local), remote)
            uploaded += 1
    sftp.close()
    print(f"[sync] done, {uploaded} files -> {REMOTE_ROOT}", flush=True)


def bootstrap(client: paramiko.SSHClient) -> int:
    script = f"""
set -euo pipefail
ROOT="{REMOTE_ROOT}"
mkdir -p "$ROOT"
cd "$ROOT"
echo "ROOT=$ROOT"
module load python/3.12.6
module load $PYTHON_BUILD_MODULES 2>/dev/null || true
python -V
python -m pip install --user -U pip
python -m pip install --user -e ".[dev]"
python -c "import noble_loop, numpy, scipy, cantera; print('imports ok', cantera.__version__)"
echo BOOTSTRAP_COMPLETE
"""
    # Upload script then run to avoid quoting issues
    sftp = client.open_sftp()
    _sftp_mkdirs(sftp, REMOTE_ROOT)
    remote_sh = posixpath.join(REMOTE_ROOT, "deploy/hamilton/_bootstrap_run.sh")
    _sftp_mkdirs(sftp, posixpath.dirname(remote_sh))
    with sftp.file(remote_sh, "w") as fh:
        fh.write(script)
    sftp.close()
    return exec_cmd(client, f"bash {remote_sh}", timeout=1800)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    cmd = sys.argv[1]
    client = connect()
    try:
        if cmd == "exec":
            return exec_cmd(client, " ".join(sys.argv[2:]))
        if cmd == "sync":
            sync_tree(client)
            return 0
        if cmd == "bootstrap":
            sync_tree(client)
            return bootstrap(client)
        if cmd == "smoke":
            sync_tree(client)
            return exec_cmd(
                client,
                f"cd {REMOTE_ROOT} && module load python/3.12.6 && sbatch deploy/hamilton/smoke.sbatch && squeue -u $USER",
            )
        print(f"Unknown command: {cmd}")
        return 2
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
