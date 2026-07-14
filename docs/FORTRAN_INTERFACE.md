# Fortran closed-cycle IVC/EVO interface (Gate 6)

The gas-exchange Python solver talks to a future Fortran closed-cycle model
**only** through `ClosedCycleModel.integrate(IVCState) -> EVOState`.

## Calling convention

1. Compile the user's closed-cycle model **once** into a shared library
   (`lusie_closed.dll` / `.so`) with `ISO_C_BINDING` exports.
2. Load with Python `ctypes` (never compile during each simulation).
3. Map `IVCState` → flat C struct → Fortran; map returned struct → `EVOState`.

Proposed export:

```c
int32_t lusie_closed_cycle(const lusie_ivc_t* in, lusie_evo_t* out);
```

Error codes: `0` success; non-zero → raise in Python (do not invent states).

## Units

All SI: kg, m, m³, Pa, K, J, rpm, crank-angle degrees (local).

## Composition ordering

Mass fractions `Y[i]` follow the Cantera mechanism species list used by the
gas-exchange solver (`ThermoBackend.species_names`). The library and Python
side must agree on `n_species` and order at load time.

## Status

`FortranClosedCycleModel` raises `NotImplementedError` until a library is
supplied. Do not integrate the user's scientific Fortran until provided.
