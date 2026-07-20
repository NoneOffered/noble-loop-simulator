# Noble Loop model manuscript (LaTeX)

Publication-style write-up of the zero-dimensional closed-loop Ar–H₂–O₂ engine model.

## Files

| File | Role |
|---|---|
| `noble_loop_model.tex` | Main manuscript |
| `references.bib` | BibTeX bibliography |

## Compile

```bash
cd paper
pdflatex noble_loop_model
bibtex   noble_loop_model
pdflatex noble_loop_model
pdflatex noble_loop_model
```

Or with `latexmk`:

```bash
latexmk -pdf noble_loop_model.tex
```

Requires a standard TeX distribution (TeX Live / MiKTeX) with `natbib`, `tikz`, `booktabs`, and AMS packages.

## Before journal submission

1. Replace the placeholder author block and CRediT / acknowledgements sections.
2. Retarget the document class if required (e.g. `elsarticle` for Elsevier, `sn-jnl` for Springer Nature).
3. Insert simulation figures (PV diagrams, pressure traces, mass-balance tables) from `results/` as needed.
4. Align any numerical claims with the latest `validation/BENCHMARK_REPORT.md` run on your build.
