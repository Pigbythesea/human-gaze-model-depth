# Reproducing the published results

The code archive and numerical-data archive extract into the same directory. The numerical archive supplies `outputs/`, `publication/data/` and `source_data/`. These directories contain derived results, not the original dataset downloads. Run the following commands from the repository root after the installation in the README.

## Verify and reproduce the tables

```bat
.venv\Scripts\python.exe scripts\reproduce.py verify
.venv\Scripts\python.exe scripts\reproduce.py tables
```

The first command verifies the original frozen outputs, the two subsequent scientific additions, and the release file checksums. The second regenerates the 15 publication-data tables in `reproduced/publication_tables/` and compares them with the archived tables. Human-reference estimates use the corrected, independently calibrated estimator in `human_reference_v1`.

## Recompute statistical analyses

```bat
.venv\Scripts\python.exe scripts\reproduce.py statistics
.venv\Scripts\python.exe scripts\reproduce.py regional
.venv\Scripts\python.exe scripts\reproduce_supplement_checks.py
```

These commands use the original seeds, 10,000 joint bootstrap replicates, and the configured permutation/sign-flip procedures. They run on CPU and can take substantially longer than table generation. The cross-axis and task analyses run sequentially. The regional command uses the saved matched-image bootstrap draws and neural participant resamples. It requires a fresh regional output directory to avoid replacing a previous analysis.

The supplementary-check script recomputes the shared-depth diagnostics and alternative regional definitions from the archived numerical inputs. Adding `--algonauts-root data\raw\nsd_algonauts` also verifies the anatomical-overlap counts against the original ROI masks.

`reproduced/comparison.json` records every matched CSV, NPY and NPZ file. Numerical comparison uses relative tolerance `1e-10` and absolute tolerance `1e-12`; string arrays must match exactly. Run timestamps and manifests recording machine paths are not expected to be byte-identical. The original frozen manifests are never overwritten. A further comparison can be run with:

```bat
.venv\Scripts\python.exe scripts\reproduce.py compare
```

## Render the figures

```bat
.venv\Scripts\python.exe scripts\render_publication.py --part numeric
```

This renders Figures 1–3 and Supplementary Figures S1–S4, S6 and S7 from the archived inputs. Figure 1 reuses the supplied conceptual artwork. Figures 4, 5 and S5 additionally require five original COCO-Search18 image files; their relative paths and image identifiers are listed in `publication/data/render_inputs/examples.json`. After obtaining the images from the dataset provider:

```bat
.venv\Scripts\python.exe scripts\render_publication.py --part all --image-root data\raw\COCO-Search18
```

Outputs are written to `publication/figures/`. The manuscript's final figure PDFs remain in `paper/figures/`. The rendering package includes PT Serif fonts, layout geometry, model density maps, aggregate human density maps, cortical display arrays and surface geometry. It does not require the original feature cache or fitted readout files to reconstruct the published figures.

## Build the paper

`paper/main.tex` contains the complete article, Supplementary Information and bibliography. Use a TeX installation with `latexmk` and the packages listed in its preamble:

```bat
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

## Validation scope

The release was checked with Python 3.12. The saved-result analysis, full statistical resampling, publication tables, regional refinement and all twelve figure builds were exercised locally. The scientific tests cover readout fitting, preprocessing, representation identities, target masking, fixed-depth encoding and statistical procedures. The full fifteen-model feature extraction and fitting campaign is not rerun as part of release packaging; its outputs retain their original recorded identities. Model-specific upstream packages and checkpoints are required for those computations, as described in `pipeline.md`.
