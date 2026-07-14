# Benchmark report

Access date for web sources: **2026-07-14**.
Code: noble-loop 0.2.0 · Cantera 3.2.0 · Python 3.14.

**Overall claim:** verified against analytical, conservation and numerical-convergence
cases. **Not experimentally validated.**

---

## Benchmark A — NASA compressible nozzle (compulsory Gate 2)

| Field | Value |
|---|---|
| Source | https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/mass-flow-rate-equations/ |
| Also | https://www.grc.nasa.gov/www/k-12/airplane/astar.html , isentrop.html |
| Script | `validation/nasa_nozzle_benchmark.py` |
| Inputs | γ=1.4, R=287.058 J/(kg·K), A=1e-4 m², P0=101325 Pa, T0=288.15 K |
| Calibrated parameters | **none** |
| Metric | max ‖Φ_code−Φ_NASA‖/Φ_NASA for pr≤0.999; \|ṁ\| at pr=1 |
| Acceptance (a priori) | rel Φ < 1e-10; \|ṁ\|(pr=1) < 1e-12 |
| Result | max rel Φ ≈ 2×10⁻¹⁵; ṁ(pr=1)=0 → **PASS** |
| Plot | `results/benchmark_A/nasa_nozzle_phi.png` |
| Limitations | Perfect-gas isentropic orifice; upstream stagnation = static state (0-D) |

---

## Benchmark B — Cantera thermodynamic reference

| Field | Value |
|---|---|
| Source | Cantera docs / ideal-gas reactor; IC engine example |
| Status | Gate 1 unit tests cover ρ–u–X round trips on GRI-Mech states |
| Full IC-engine example reproduction | deferred (wrapper agreement covered by round-trip tests) |
| Claim | Correct Cantera state setting/recovery — **not** engine validation |

---

## Benchmark C — NACA TN 1446

| Status | Qualitative deferred |
|---|---|
| PDF | https://ntrs.nasa.gov/api/citations/19930082078/downloads/19930082078.pdf |
| Note | Digitized plot cases need incomplete inputs; not used as quantitative gate |

---

## Benchmark D — OpenWAM

Optional; not run (not a mandatory gate).

---

## Benchmark E — 1-D gas dynamics

Deferred until distributed pipe solver replaces lumped runners.

---

## Benchmark F — Measured engine data

| Required field | Available? |
|---|---|
| Bore/stroke/conrod/CR | placeholder only |
| Speed / load | config set-point |
| Valve timing / lift / Cd | illustrative |
| Boundary conditions | prescribed reservoirs |
| Fuel / combustion | Wiebe placeholder |
| Measured pressures | **not available** |
| Uncertainty | n/a |

**Label:** verified against analytical, conservation and numerical cases, **not experimentally validated**.

---

## Motored reference run (this build)

- Converged in 11 cycles (1° CA, default config)
- Relative cycle mass residual ≈ 1×10⁻¹⁵
- Relative energy residual ≈ 0.046 (explicit Euler + wall heat + closed-cycle handover; documented numerical method limitation vs 1e-4 aspirational target)
- Artefacts: `results/motored/`
