# Noble Loop Simulator — Four-Cylinder Gas-Exchange Reference

Working, tested simulation of a naturally aspirated inline-four, four-stroke
engine with full gas-exchange through intake/exhaust valves and a closed-cycle
handover interface (IVC→EVO) for a future Fortran model.

**Claim:** verified against analytical, conservation and numerical tests.
**Not experimentally validated.**

## Quick start

```bash
cd noble-loop-simulator
pip install -e ".[dev,ui]"

# Tests (unit + integration)
pytest -m "unit or integration" -v

# Motored / fired examples (writes results/*)
python examples/run_motored.py
python examples/run_fired.py

# CAE UI (FastAPI + Carbon React)
python -m noble_loop.api.cli          # API on http://127.0.0.1:8000
cd frontend && npm install && npm run dev   # UI on http://localhost:5173

# Desktop CAE — full web parity in a native window (no external browser)
pip install -e ".[desktop]"
cd frontend && npx vite build && cd ..
noble-loop-desktop
# matplotlib-only shell: noble-loop-desktop --native
```

Project files use the **`.npl.json`** format (`projects/default.npl.json`).
New / Open / Save in the CAE work on this JSON (embeds the full simulator config).
`noble-loop-desktop` serves the built React UI from `frontend/dist` inside Qt WebEngine
together with the local API (default http://127.0.0.1:8765).

## What works

| Feature | Status |
|---|---|
| Slider-crank geometry, 1-3-4-2 phasing | Ready |
| Cantera `ThermoBackend` (ρ,u,Y recovery) | Ready |
| Compressible bidirectional valve flow | Ready |
| 0-D manifolds + lumped runners | Ready |
| Motored closed-cycle adapter | Ready |
| Four-cylinder coupling + convergence | Ready |
| Wiebe / H₂-scaled combustion | Ready |
| Diagnostics CSV/JSON/plots | Ready |
| CAE UI (Carbon + FastAPI, multi-threaded jobs) | Ready |
| Native desktop UI (PySide6, no browser) | Ready |
| Desktop CAE shell (full web parity in Qt) | Ready |
| Fortran closed-cycle DLL | Schema stub (`NotImplementedError`) |

## Configuration

- YAML reference: `config/conventional_engine.yaml` — Mercedes-Benz M274 DE20 LA 2.0 L geometry (1991 cc, 83×92 mm), noble-loop H₂/O₂/Ar (Pydantic-validated, SI).
- Default CAE project: `projects/default.npl.json` (regenerated from that YAML).
- UI projects: `projects/*.npl.json` wrapping that config plus cases/layout.

## Project layout

```
src/noble_loop/     simulation core + API + desktop UI
ui/                 sweep_runner + legacy helpers (Streamlit removed)
frontend/           Carbon React CAE shell
projects/           .npl.json project documents
config/             YAML engine definitions
tests/              unit + integration
```
