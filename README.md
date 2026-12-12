# Human Gaze Reveals a Task-Dependent Link Between Vision Model Depth and Human Visual Cortex

Zihuan Zhang, Zehao Wen, Tianmin Shu, and Ernst Niebur. Johns Hopkins University.

This repository contains the implementation, configurations, and reproduction tools for the paper. The numerical-data archive supplies the frozen model results and the subsequent human-reference and regional-analysis refinements used in the article.

## Installation

Use Python 3.12 for the pinned reproduction environment. The following commands use Windows Command Prompt; the Python entrypoints also run on Linux.

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-reproduce.txt
.venv\Scripts\python.exe -m pip install -e ".[reproduce,test]"
```

Model feature extraction and readout fitting additionally require the `models` extra and the appropriate checkpoint-specific environment under `configs/external_models/`. The versioned numerical outputs can be analyzed without downloading or running all fifteen backbones.

## Reproduce the publication

Extract the numerical-data archive into this repository, preserving its directory structure. See `docs/reproduction.md` for verification, numerical reproduction, and figure generation, and `docs/data.md` for the source-data map and original dataset access.

```bat
.venv\Scripts\python.exe scripts\reproduce.py verify
.venv\Scripts\python.exe scripts\reproduce.py tables
.venv\Scripts\python.exe scripts\render_publication.py --part numeric
```

`source_data/index.csv` links every figure and supplementary table to its inputs. Full statistical reproduction uses the original resampling settings; `scripts/reproduce.py statistics` recomputes the cross-depth and task analyses and compares all tables and stored replicates with the archived results. See `docs/pipeline.md` for feature extraction and readout fitting from the original datasets.

## Scientific implementation

`src/hma/` contains feature adapters, preprocessing, fixation-density readouts, and cortical encoding. `scripts/` contains data preparation, fitting, analysis, and publication entrypoints. `configs/` contains the original scientific settings and checkpoint identities. `publication/` contains the final figure layout and rendering code. `paper/` contains the article and Supplementary Information in one `main.tex`.

The archival result identity is `c6ff4565906b3d15eb454daead97efeac54c2aa548b06817ad2dd031360abb75`. The publication uses this result together with the documented human-reference and regional task-analysis additions. Original manifests are retained for verification.
