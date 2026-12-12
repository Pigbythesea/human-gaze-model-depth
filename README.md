# Human Gaze Reveals Task-Dependent Alignment Between Vision Model Depth and Human Visual Cortex

Zihuan Zhang, Zehao Wen, Tianmin Shu, and Ernst Niebur — Johns Hopkins University.

Code, derived numerical data, and figure sources for the article and Supplementary Information. The repository includes the reported fixation and cortical prediction results, their statistical analyses, and the implementation used to extract representations and fit readouts. Original dataset downloads and pretrained model weights are obtained from their providers.

## Installation

Use Python 3.12. From the repository directory, run these commands in Windows CMD:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-reproduce.txt
.venv\Scripts\python.exe -m pip install -e .
```

On Linux, create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python` for the same Python commands.

## Reproduce the results

All derived numerical data are included in the Git repository. No additional archive is required.

```bat
.venv\Scripts\python.exe scripts\reproduce.py verify
.venv\Scripts\python.exe scripts\reproduce.py tables
.venv\Scripts\python.exe scripts\reproduce.py statistics
.venv\Scripts\python.exe scripts\reproduce.py regional
.venv\Scripts\python.exe scripts\reproduce.py supplement
```

`verify` checks the release files and numerical input hashes. `tables` regenerates the fifteen publication-data tables. `statistics` recomputes the cross-depth and behavioral-task analyses with the original resampling settings, including 10,000 bootstrap replicates. `regional` recomputes the individual-ROI task–depth analysis. `supplement` checks the shared-depth and regional-definition analyses. These commands use CPU and write to `reproduced/`; the statistical resampling takes longer than table generation. Use `--output` to select a fresh directory for another run.

The reproduction commands compare generated tables and replicate arrays with the supplied reference results, using relative tolerance `1e-10` and absolute tolerance `1e-12`. Numerical results retain their original model and representation identifiers; `a1`–`a4` correspond to the four increasing depths labelled in the paper. The data index is [`source_data/index.csv`](source_data/index.csv).

## Reproduce the figures

```bat
.venv\Scripts\python.exe scripts\render_publication.py --part numeric
```

This builds Figures 1–3 and Supplementary Figures S1–S4, S6 and S7. Figure 1 uses the supplied conceptual artwork. Figures 4, 5 and S5 also display five original COCO-Search18 images. Their IDs and relative paths are listed in `publication/data/render_inputs/examples.json`. After obtaining the original images:

```bat
.venv\Scripts\python.exe scripts\render_publication.py --part all --image-root data\raw\COCO-Search18
```

The final figure PDFs and PNGs are written to `publication/figures/`. The supplied inputs include the selected model and human density maps, cortical display arrays, surface geometry, layout settings and PT Serif fonts.

## Original data

| Dataset | Provider | Default local directory |
| --- | --- | --- |
| COCO-FreeView and COCO-Search18 | [Dataset project](https://sites.google.com/view/cocosearch/) | `data/raw/COCO-FreeView`, `data/raw/COCO-Search18` |
| CAT2000 | [MIT Saliency Benchmark](https://saliency.mit.edu/downloads.html) | `data/raw/CAT2000` |
| SALICON | [SALICON project](https://www.salicon.net/) | `data/raw/SALICON` |
| NSD / Algonauts 2023 | [Algonauts](https://algonautsproject.com/2023/challenge.html), [NSD data](https://registry.opendata.aws/nsd/) | `data/raw/nsd_algonauts`, `data/raw/nsd_full` |

Use the providers' access conditions for original images, fixation observations, brain responses, masks and noise-ceiling inputs. Paths can be changed in the configuration files. The released result tables are derived data; their terms are in `DATA_LICENSE.md`. Upstream code, model and font notices are in `THIRD_PARTY_NOTICES.md`.

## Recompute features and readouts

Install the model dependencies and the model-specific upstream environment needed for the selected backbone:

```bat
.venv\Scripts\python.exe -m pip install -e ".[models]"
```

`configs/representations.yaml` specifies the extraction sites and preprocessing for all study models. Checkpoint identities, revisions and environments are under `configs/external_models/`. `scripts/prepare_model.py --help` provides model setup options. Feature extraction uses the corresponding model environment.

Prepare the original observations and image manifests:

```bat
.venv\Scripts\python.exe scripts\prepare_gaze.py --verify-images
.venv\Scripts\python.exe scripts\prepare_dataset.py --dataset cat2000 --root data\raw\CAT2000 --output data\manifests\cat2000_manifest.csv
.venv\Scripts\python.exe scripts\prepare_dataset.py --dataset salicon --root data\raw\SALICON --output data\manifests\salicon_manifest.csv
.venv\Scripts\python.exe scripts\prepare_auxiliary_gaze.py
.venv\Scripts\python.exe scripts\prepare_cortical_regions.py
.venv\Scripts\python.exe scripts\fit_cells.py prepare-neural-images
.venv\Scripts\python.exe scripts\fit_cells.py plan-behavior
```

Run a selected export and its dependent fit by row index:

```bat
.venv\Scripts\python.exe scripts\fit_cells.py behavior-export --index 0
.venv\Scripts\python.exe scripts\fit_cells.py behavior-fit --index 0
.venv\Scripts\python.exe scripts\fit_cells.py neural-export --index 0
.venv\Scripts\python.exe scripts\fit_cells.py neural-fit --index 0
```

Each command processes one cell. Inspect the tables under `configs/cells/` to select the model, profile, participant and ROI. Behavioral fits identify their export with `export_index`; cortical fits and exports share `artifact_dir`. Equal row indices do not imply matching cells. Run the export before its dependent fits.

The cortical matrix uses 32 exact templates and cell-specific settings in `configs/neural_templates.json` and `configs/neural_cells.json`. The fitter expands its configuration automatically. `scripts/neural_config.py` can expand the full matrix into the ignored `configs/generated/` directory. These settings preserve the original 1,920 configurations, including split seeds, PCA and ridge grids, model depths, preprocessing and target masks.

The scientific implementation is in `src/hma/`. `fit_gaze.py` and `fit_cortical.py` expose the readouts; `aggregate_gaze.py`, `collect_cortical.py` and `aggregate_cortical.py` aggregate newly fitted results. `prepare_deepgaze.py`, `fit_deepgaze.py`, `aggregate_deepgaze.py` and `evaluate_deepgaze.py` implement the reported control evaluations. `human_reference.py` recalculates the observer benchmark from the original observations. These entrypoints accept `--help`; when recomputing a campaign, point the relevant input configuration at the new fitted outputs and use a fresh output directory.

The published results are under `results/analysis/`, `results/references/` and `results/publication_tables/`. The human reference and regional-depth results are integral parts of the final paper. `results/provenance.json` records their original analysis identity. The release does not include development tests, cluster submission scripts, model caches or unrelated experiments.

The saved-result statistical calculations and figure builds are checked for this release. The complete model extraction and fitting campaign is not rerun during packaging.
