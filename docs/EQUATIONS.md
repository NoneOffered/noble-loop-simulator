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

## 4. Analytical lift (Gate 1)

Default smooth half-sine lift between open and close (lift = 0 outside):

```
ℓ(θ) = ℓ_max · sin(π · frac)
frac = elapsed / duration   ∈ (0, 1) while open
```

Curtain area (single valve, diameter D_v, seat angle ignored in Gate 1
geometric limit):

```
A_curtain = π D_v ℓ
A_geom = min(A_curtain, π D_v² / 4)
A_eff = C_d · A_geom
```

Compressible orifice flow is **Gate 2** and is not implemented here.

## 5. Thermodynamic state (Cantera)

Production thermodynamics use Cantera exclusively via `ThermoBackend`.
State recovery from density ρ, specific internal energy u, and composition X
uses Cantera’s `UV` / density–energy setters. Gate 1 verifies that setting
`(T, P, X)` then reconstructing from `(ρ, u, X)` recovers T and P.
