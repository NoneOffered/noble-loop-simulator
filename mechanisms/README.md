# Mechanism / thermo files
#
# Engine thermo default: **Burke 2011 H₂** (Cantera YAML), with Argon (`AR`) included.
#
#   thermo:
#     mechanism: burke_h2_AR.yaml
#     mechanism_path: mechanisms/burke_h2/burke_h2_AR.yaml
#     tracked_species: [O2, AR, CO2, H2, H2O, HO2, N2]
#
# Files in `burke_h2/`:
#   - burke_h2_AR.yaml  — AR bath-gas rate set (recommended default; species include AR)
#   - burke_h2_N2.yaml  — N2 bath-gas rate set (also lists AR as species)
#   - burke_h2.yaml     — alias of the N2 set
#   - chem.inp / chem_AR.inp — Chemkin sources used to build the YAML
#
# Citation: Burke, Chaos, Ju, Dryer, Klippenstein, Combust. Flame (2011/12).
#
# Species (typical): H, H2, O, OH, H2O, O2, HO2, H2O2, N2, AR, HE, CO, CO2
# There is no CH4 — use H2 as fuel.
#
# Offline laminar flame-speed tables: **Wang–Slavinskaya–Haidn 2022** in `wang_h2/`.
# See `wang_h2/README.md`.
