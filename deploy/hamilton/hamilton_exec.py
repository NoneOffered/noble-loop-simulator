"""Connect to Hamilton: password from local secrets file, MFA code via popup.

Secrets: %USERPROFILE%/pw-durham-local.txt  (line1 user, line2 password)
"""
from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from tkinter import simpledialog

import paramiko


def load_secrets() -> tuple[str, str]:
    path = Path.home() / "pw-durham-local.txt"
    if not path.is_file():
        raise SystemExit(f"Missing secrets file: {path}")
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) < 2:
        raise SystemExit("Need username line1 and password line2")
    return lines[0], lines[1]


def ask_mfa_code(prompt: str) -> str:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    code = simpledialog.askstring(
        "Hamilton MFA",
        f"{prompt}\n\nEnter the Microsoft Authenticator code:",
        parent=root,
    )
    root.destroy()
    if not code:
        raise SystemExit("MFA cancelled")
    return code.strip()


def main() -> int:
    user, password = load_secrets()
    host = "hamilton8.dur.ac.uk"
    command = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "hostname; whoami; echo OK"

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    def kbd_handler(title: str, instructions: str, prompt_list: list) -> list[str]:
        print(f"[auth] title={title!r} instructions={instructions!r}", flush=True)
        responses: list[str] = []
        for prompt, echo in prompt_list:
            p = (prompt or "").lower()
            print(f"[auth] prompt={prompt!r} echo={echo}", flush=True)
            if "password" in p and "verification" not in p:
                responses.append(password)
            elif "verification" in p or "token" in p or "code" in p or "mfa" in p:
                print("[auth] opening MFA code popup...", flush=True)
                responses.append(ask_mfa_code(prompt))
            else:
                responses.append(password if not responses else ask_mfa_code(prompt))
        return responses

    print(f"[connect] {user}@{host} ...", flush=True)
    try:
        transport = paramiko.Transport((host, 22))
        transport.connect()
        transport.auth_interactive(user, kbd_handler)
        client._transport = transport  # noqa: SLF001
        print("[connect] authenticated", flush=True)
        print(f"[remote] {command}", flush=True)
        _stdin, stdout, stderr = client.exec_command(command, timeout=180)
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        code = stdout.channel.recv_exit_status()
        if out:
            sys.stdout.write(out if out.endswith("\n") else out + "\n")
        if err:
            sys.stderr.write(err if err.endswith("\n") else err + "\n")
        print(f"[exit] {code}", flush=True)
        return int(code)
    except Exception as exc:  # noqa: BLE001
        print(f"[error] {type(exc).__name__}: {exc}", flush=True)
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
