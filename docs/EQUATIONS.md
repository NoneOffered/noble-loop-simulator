# Equations and conventions (Gate 1)

All angles are in **degrees** in configuration and plotting; SI **radians**
are used inside analytical derivatives. Lengths in metres, pressures in Pa,
temperatures in K, masses in kg, energies in J.

## 1. Crank phasing

Global crank angle θ_g ∈ [0, 720). Firing TDC of cylinder 1 is θ_g = 0.

Local angle for cylinder i with firing phase φ_i:

```
θ_local = (θ_g − φ_i) mod 720
```

Default order 1-3-4-2:

| Cylinder | φ (° CA) |
|---:|---:|
| 1 | 0 |
| 3 | 180 |
| 4 | 360 |
| 2 | 540 |

Consecutive firing events are 180° apart. Crank-paired cylinders on a
four-throw flat crank (1 with 4, 2 with 3) share piston position up to a
360° global offset of the paired local kinematics when φ differs by 360°.

## 2. Slider-crank geometry

Half-stroke (crank radius) `R = stroke / 2`. Connecting-rod length `L`.
Ratio `λ = R / L`.

Piston displacement from TDC (Heywood / standard kinematics), θ in radians
measured from **firing TDC** (minimum volume):

```
s(θ) = R (1 − cos θ) + L (1 − √(1 − λ² sin² θ))
V(θ) = V_c + (π B² / 4) s(θ)
```

Clearance volume from compression ratio r and bore B, stroke S:

```
V_d = (π B² / 4) S          # per-cylinder swept volume
V_c = V_d / (r − 1)
V_TDC = V_c
V_BDC = V_c + V_d
```

Analytical derivative (chain rule, θ in radians):

```
ds/dθ = R sin θ + (R² sin θ cos θ) / √(L² − R² sin² θ)
dV/dθ = (π B² / 4) ds/dθ
```

When returning `dV/dθ_deg` for crank-angle-degree solvers:

```
dV/dθ_deg = dV/dθ_rad · (π / 180)
```

Volume is periodic with period 360° for the piston (one crank revolution),
and the four-stroke event schedule is periodic with 720°.

## 3. Valve open interval (wrap-aware)

Opening and closing angles θ_o, θ_c are specified on the **local** 0–720° cycle.
If θ_o < θ_c the valve is open on [θ_o, θ_c). If θ_c < θ_o the open interval
wraps across 720/0: open on [θ_o, 720) ∪ [0, θ_c). Exactly at closing angle
the valve is treated as closed (zero lift / zero area).

## 4. Overhead-cam valve lift (OHC)

Default model is a **cycloidal OHC lobe** over the design window
[θ_open, θ_close) on the local crank cycle (camshaft at half crank speed;
events remain in °CA):

```
s_open(φ) = h [ φ/β − sin(2π φ/β)/(2π) ]     opening flank
s          = h                                nose dwell
s_close    = h − s_open(φ_close)              closing flank
ℓ          = max(0, s_cam − δ_lash)           valve lift after clearance
A_curtain  = π D_v ℓ
A_geom     = min(A_curtain, π D_v² / 4)
A_eff      = C_d · A_geom
```

Flank/dwell split of the event window is configurable
(`open_ramp_fraction`, `dwell_fraction`). Half-sine and tabulated lifts remain
available. Compressible orifice flow uses `A_eff` (Gate 2).

## 6. Wiebe mass-fraction burned (combustion)

Prescribed single-Wiebe cumulative burned mass fraction (Heywood / Wiebe)::

```
x_b(θ) = 1 − exp[ −a ((θ − θ_SOC) / Δθ_b)^{m+1} ]   ,  θ_SOC ≤ θ ≤ θ_EOC
x_b    = 0                                          ,  θ < θ_SOC
x_b    = 1 − exp(−a)                                ,  θ ≥ θ_EOC
```

with θ measured from **firing TDC** (= 0). Burn duration Δθ_b = θ_EOC − θ_SOC.

Analytical burn rate::

```
dx_b/dθ = (a (m+1) / Δθ_b) · ξ^m · exp(−a ξ^{m+1})
        = (a (m+1) / Δθ_b) · ξ^m · (1 − x_b)
ξ = (θ − θ_SOC) / Δθ_b
```

### Two-zone closed cycle (default)

The closed-cycle integrator maintains **unburned** and **burned** zones at a
common pressure with ``V_u + V_b = V(θ)``. Wiebe ``x_b`` drives parcel mass
transfer from unburned → burned; each parcel is converted with global
stoichiometry. Chemical energy appears via Cantera ``u(Y)`` at fixed zone
internal energy (``Q_comb = η_c m_fuel LHV x_b`` is bookkeeping only).

Legacy one-zone mode remains available via ``combustion_zones: 1``.

### Wall heat (Woschni)

Cylinder wall heat uses either constant ``h`` or the Woschni correlation::

```
w = C1 · C_m + C2 · (V_d T_r)/(p_r V_r) · (p − p_m)
h = 3.26 · B^{-0.2} · p_kPa^{0.8} · T^{-0.55} · w^{0.8}
Q̇_w = h A_w (T_w − T)
```

with phase-dependent ``C1`` (gas exchange / compression / combustion) and
``C2 > 0`` only during the burn window. Instantaneous chamber area
``A_w = 2 A_p + π B · (V/A_p)``.

Default ``a = 5`` ⇒ ~99.3 % burned at EOC. Choose
``a = −ln(1 − x_end)`` for a prescribed end fraction. Typical SI form factor
``m ≈ 2–3``. See ``noble_loop.combustion.wiebe.WiebeLaw``.

## End-gas autoignition (optional Livengood–Wu overlay)

Autoignition is an **optional diagnostic overlay**. It does not replace Wiebe
combustion. When ``autoignition.enabled: false`` (default), the engine path is
unchanged.

### Composition parameterisation

Dilution coordinates are **wet mole fractions** of the unburned H₂/O₂/Ar/H₂O
mixture (not dry-basis argon, not mass fractions, not ratios relative to H₂/O₂)::

```
X_H2O , X_Ar  ≥ 0
r = 1 − X_H2O − X_Ar > 0
φ = (X_H2 / X_O2) / 2
X_H2 = r · (2 φ) / (1 + 2 φ)
X_O2 = r / (1 + 2 φ)
```

Combinations with ``X_H2O + X_Ar ≥ 1`` or negative dilutions are rejected.
Engine ``Y_u`` (mass fractions) are converted to mole fractions, projected onto
the H₂/O₂/Ar/H₂O quaternary (minor species dropped), then mapped to
``(φ, X_H2O, X_Ar)``.

### Ignition delay

**Lookup table** (preferred for H₂/O₂/Ar/H₂O)::

```
τ = f(T_u, p, φ, X_H2O, X_Ar)   [s]
```

with ``T_u`` [K], ``p`` [Pa] internally. Offline generation uses Cantera
``IdealGasReactor`` (adiabatic, constant volume) and the Wang–Slavinskaya–Haidn
mechanism (`mechanisms/wang_h2/wang_h2.yaml`). Primary ignition criterion: time
of maximum ``dT/dt``. No-ignition points (no significant temperature rise before
``max_time_s``) are stored as NaN.

Runtime interpolation is **multilinear in ``log₁₀(τ)``**. Any surrounding NaN
corner rejects the query (no silent interpolation through invalid nodes).
Out-of-range queries raise by default; ``out_of_range: clamp`` uses the boundary
cell explicitly (never extrapolates beyond the grid).

**Douaud–Eyzat** (gasoline comparison only)::

```
τ_ms = 17.68 · (ON/100)^3.402 · p_atm^(−1.7) · exp(3800 / T_u)
```

returned as seconds. Not calibrated for hydrogen mixtures.

### Livengood–Wu integral

```
I_{k+1} = I_k + Δt_k / τ_k
Δt [s] = Δθ [deg] / (6 N)     ,  N = rpm
```

Autoignition when ``I`` crosses 1; the crossing crank angle is linearly
interpolated within the straddling step. Default integral start / reset:
**intake-valve closure** (start of the closed-cycle trajectory). Alternative:
``integral_start: spark_timing``.

End-gas state: unburned temperature ``T_u`` and shared two-zone pressure ``P``
when ``combustion_zones: 2``. If only bulk ``T`` is available (one-zone /
motored), the overlay notes that limitation and does not invent a separate
end-gas temperature.

Knock accumulation freezes when unburned mass ``m_u → 0`` (normal flame
consumes the end gas before autoignition).

### Table generation

```
python generate_autoignition_delay_table.py --grid development --dry-run
python generate_autoignition_delay_table.py --grid development --workers 4
python generate_autoignition_delay_table.py --grid production --dry-run
```

Outputs NPZ + JSON metadata under ``data/autoignition/`` (grids, mechanism
hash, Cantera version, tolerances, ignition criterion, generation date).

### Limitations

Homogeneous constant-volume ignition delays applied to a time-varying engine
end gas omit residual gas stratification, flame-front compression of the end
gas beyond the two-zone equal-P model, turbulence, and cool-flame / NTC
chemistry details not captured by the tabulated criterion. The Livengood–Wu
integral is an engineering accumulation model, not a detailed knock CFD
prediction.
