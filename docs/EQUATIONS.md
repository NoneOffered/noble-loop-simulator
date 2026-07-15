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

Single-Wiebe cumulative burned mass fraction (Heywood / Wiebe)::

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

Heat release deposited into the closed-cycle energy balance::

```
Q_comb(θ) = η_c · m_fuel · LHV · x_b(θ)
dQ/dθ     = η_c · m_fuel · LHV · dx_b/dθ
```

Default ``a = 5`` ⇒ ~99.3 % burned at EOC. Choose
``a = −ln(1 − x_end)`` for a prescribed end fraction. Typical SI form factor
``m ≈ 2–3``. See ``noble_loop.combustion.wiebe.WiebeLaw``.
