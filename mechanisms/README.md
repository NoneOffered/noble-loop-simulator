# Mechanism / thermo files
#
# Engine thermo default: **Wang–Slavinskaya–Haidn 2022 H₂** (Cantera YAML).
#
#   thermo:
#     mechanism: wang_h2.yaml
#     mechanism_path: mechanisms/wang_h2/wang_h2.yaml
#     tracked_species: [O2, H2, H2O, HO2, N2, AR]
#
# Files in `wang_h2/`:
#   - wang_h2.yaml — Cantera YAML (ck2yaml from Chemkin)
#   - chem.inp / thermo.dat / transport.dat — Chemkin sources
#
# Citation: H. Wang, N. Slavinskaya, O. Haidn, Fuel 319 (2022) 123705.
# See `wang_h2/README.md` (not-for-profit research licence note).
#
# Species: H2, O2, H2O, H2O2, H, O, OH, HO2, N2, AR, HE
# There is no CH4 / CO2 — use H2 as fuel; AR is the noble-loop bath gas.
