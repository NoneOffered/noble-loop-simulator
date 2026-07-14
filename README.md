# Noble Loop Simulator — Four-Cylinder Gas-Exchange Reference

Working, tested simulation of a naturally aspirated inline-four, four-stroke
engine with full gas-exchange through intake/exhaust valves and a closed-cycle
handover interface (IVC→EVO) for a future Fortran model.

**Claim:** verified against analytical, conservation and numerical tests.
**Not experimentally validated.** Noble Loop condenser / argon loop are out of scope.

## Quick start

```bash
cd noble-loop-simulator
pip install -e ".[dev,ui]"

# Tests (unit + integration)
pytest -m "unit or integration" -v

# Motored / fired examples (writes results/*)
python examples/run_motored.py
python examples/run_fired.py

# Separate UI
streamlit run ui/app.py

# NASA nozzle benchmark
python validation/nasa_nozzle_benchmark.py
```

## What works

| Feature | Status |
|---|---|
| Slider-crank geometry, 1-3-4-2 phasing | Ready |
| Cantera `ThermoBackend` (ρ,u,Y recovery) | Ready |
| Compressible bidirectional valve flow | Ready |
| 0-D manifolds + lumped runners | Ready |
| Motored closed-cycle adapter | Ready |
| Four-cylinder coupling + convergence | Ready |
| Wiebe fired placeholder (coupling only) | Ready |
| Diagnostics CSV/JSON/plots | Ready |
| Streamlit UI | Ready |
| Fortran closed-cycle DLL | Schema stub (`NotImplementedError`) |

## Configuration

Edit `config/conventional_engine.yaml` (validated by Pydantic). SI units throughout.

## Project layout

See package under `src/noble_loop/`, tests under `tests/`, validation under
`validation/`, and equations in `docs/EQUATIONS.md`.
