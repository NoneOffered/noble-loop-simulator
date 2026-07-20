# Wang–Slavinskaya–Haidn H₂ mechanism (2022)

Source: H. Wang, N. Slavinskaya, O. Haidn, *A comprehensive kinetic modeling study of hydrogen combustion with uncertainty quantification*, Fuel **319** (2022) 123705.  
DOI: https://doi.org/10.1016/j.fuel.2022.123705

## Files

| File | Role |
|------|------|
| `chem.inp` | Chemkin kinetics |
| `thermo.dat` | NASA thermo |
| `transport.dat` | Transport data |
| `wang_h2.yaml` | Cantera YAML (converted with `ck2yaml`) |

11 species, 19 reactions: H₂, O₂, H₂O, H₂O₂, H, O, OH, HO₂, N₂, AR, HE.

## Use in noble-loop-simulator

Offline laminar flame-speed table generation defaults to this mechanism:

```text
mechanisms/wang_h2/wang_h2.yaml
```

## Licence note (from authors)

The supplementary mechanism states it is intended for **not-for-profit research only**. Commercial use or redistribution in commercial software requires written consent of the authors.
