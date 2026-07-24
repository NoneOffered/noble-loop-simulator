# Hamilton remote execution (Phase 0–1)

Run Noble Loop sims on Durham’s Hamilton8 while keeping the CAE UI on your laptop.

## UI → Hamilton (Phase 2)

With **Durham Access VPN** connected (skips MFA):

1. Start API + UI as usual.
2. In the toolbar, click **Local** so it toggles to **Hamilton**.
3. **Run Simulation** / sweeps / **optimisation sampling & confirmation** submit to Slurm, poll, and pull `results/` back automatically.

### Multi-day optimisation (split-tunnel VPN)

Optimisation arrays keep running on Slurm even when the laptop loses Hamilton.

**Expected every ~12h:** Durham Access VPN forces re-login → the UI **disconnects** from Hamilton (by design). Slurm is unaffected.

Recovery:

1. Re-login to Access VPN.
2. Click **Reattach Hamilton job** (Sampling step) — resumes polling / live-merge / fetch.
3. If the API itself restarted, Reattach still works from `active_array.json`.

Other details:

- SSH keepalives (30s) + short retries for brief blips, then a clean **detach** (job warning, not failure).
- Default Slurm walls: **3 days** sampling (``shared`` MaxTime), **2 days** map/confirm/robustness (`NPL_HAMILTON_OPT_TIME_LIMIT` to override; must be ≤3d on ``shared``).
- If a Slurm wall expires mid-array, completed shards are kept; **Submit simulations** again for pending cases.

### Phone progress (ntfy)

In the simulator toolbar click **Phone** / **Phone on** for a guided setup (generate topic, app links, save, test, enable/pause).

Or create `%USERPROFILE%\npl-ntfy.txt` manually:

```
https://ntfy.sh/YOUR-SECRET-TOPIC
```

Optional second line: Bearer token. Hamilton jobs embed the topic in remote `job.json` and push start / 10–100% milestones / detach / failures even while the UI is offline.

Optimisation with **HPC=hamilton** (synthetic/mock off):

| Step | Where it runs |
|------|----------------|
| Prepare plan / fit surrogates / DE search | Local (cheap) |
| Submit simulations (pending cases) | Hamilton Slurm (`optimisation_sampling`) |
| Map confirm / smooth-confirm / robustness | Hamilton Slurm |

Or set default forever:

```powershell
$env:NPL_EXECUTOR = "hamilton"
python -m noble_loop.api.cli
```

Requires `%USERPROFILE%\pw-durham-local.txt` (username + password) and a prior Hamilton bootstrap (`hamilton_session.py bootstrap`).

## What works today

- **Password** read from `%USERPROFILE%\pw-durham-local.txt` (outside the repo; gitignored).
- **MFA**: Microsoft Authenticator code via a popup each SSH connection (Windows OpenSSH ControlMaster is unreliable here).
- **Remote root**: `/nobackup/mptj56/noble-loop-simulator`
- **Python**: `module load python/3.12.6` + `pip install --user -e ".[dev]"` (Cantera 3.2.0 verified).
- **Smoke job**: `sbatch deploy/hamilton/smoke.sbatch` (use `-p test` for a faster queue when free).

### Agent / local helper (preferred on Windows)

```powershell
# Sync + install (rare)
python deploy/hamilton/hamilton_session.py bootstrap

# Sync code + submit smoke Slurm job
python deploy/hamilton/hamilton_session.py smoke

# One-off remote command
python deploy/hamilton/hamilton_session.py exec "squeue -u `$USER"
```

Each call opens one MFA popup, then runs.

### MFA once per day (recommended)

Connect **Durham Access VPN** in the morning. On VPN/campus, Hamilton often skips MFA, so the helper only needs the stored password.

## Prerequisites

1. Hamilton account ([CIS registration](https://www.durham.ac.uk/research/institutes-and-centres/advanced-research-computing/hamilton-supercomputer/)).
2. Local secrets file (never commit): `%USERPROFILE%\pw-durham-local.txt` — line1 username, line2 password.
3. `pip install paramiko` on the laptop (for `hamilton_session.py`).

## Later (Phase 2)

Wire `HamiltonBackend` into the local FastAPI `JobManager` so the UI Run button uses this helper.
