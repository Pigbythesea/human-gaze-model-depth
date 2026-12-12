# Recomputing features and fitted readouts

The saved-result workflow in `reproduction.md` is sufficient to reproduce the published statistical results. This document identifies the original-data workflow and its exact scientific configuration files. Original datasets and model weights are obtained from their providers. The model-specific environment files and checkpoint locks are in `configs/external_models/`; some adapters require upstream source packages in addition to the common Python environment.

## Data preparation

Place the original downloads under `data/raw/COCO-FreeView`, `data/raw/COCO-Search18`, `data/raw/CAT2000`, `data/raw/SALICON`, `data/raw/nsd_algonauts`, and `data/raw/nsd_full`. The paths can be changed in the relevant configuration. The FreeView preparation script verifies the official annotation identity and creates matched image splits; the auxiliary script constructs the CAT2000 folds and SALICON observations.

```bat
.venv\Scripts\python.exe scripts\prepare_paper1_behavioral_v1_data.py --verify-images
.venv\Scripts\python.exe scripts\prepare_dataset.py --dataset cat2000 --root data\raw\CAT2000 --output data\manifests\cat2000_manifest.csv
.venv\Scripts\python.exe scripts\prepare_dataset.py --dataset salicon --root data\raw\SALICON --output data\manifests\salicon_manifest.csv
.venv\Scripts\python.exe scripts\prepare_paper1_behavioral_v1_auxiliary.py
.venv\Scripts\python.exe scripts\create_paper1_neural_roi_contract.py
.venv\Scripts\python.exe scripts\fit_cells.py prepare-neural-images
```

The neural preparation combines bilateral visual, stream and category ROI masks for participants 1–4, creates response manifests, and attaches NSD noise ceilings. It requires the Algonauts release and the NSD noise-ceiling inputs. `create_algonauts_manifest.py` and `create_nsd_noise_ceiling_manifest.py` also expose individual-subject/ROI entrypoints. The resulting response and observation records remain local.

## Model identities and environments

`configs/paper1_representation_contract.yaml` defines each extraction site, preprocessing profile, model implementation, checkpoint and representation identifier. The identifiers `a1`–`a4` in stored results refer to the four depths labelled with the corresponding ell symbols in the article. Historical identifiers remain unchanged so that every result joins to its original representation.

Install the fitting dependencies in a suitable model environment:

```bat
.venv\Scripts\python.exe -m pip install -e ".[models,test]"
```

The individual files under `configs/external_models/environments/` specify upstream environments for AdaptiveNN, ToMe, DynamicViT and other specialized backbones. `setup_external_model.py --help` exposes checkpoint and environment setup; `run_external_model.py --help` exposes feature extraction directly. Checkpoint downloads can require the provider's access agreement. Weights and cloned upstream repositories are not bundled.

## Behavioral readouts

```bat
.venv\Scripts\python.exe scripts\fit_cells.py plan-behavior
.venv\Scripts\python.exe scripts\fit_cells.py behavior-export --index 0
.venv\Scripts\python.exe scripts\fit_cells.py behavior-fit --index 0
```

The planner writes `configs/cells/behavior_exports.csv`, `behavior_analysis.csv` and `behavior_controls.csv`. Each analysis row identifies its required export through `export_index`. Select the desired row index after checking its model, dataset, profile and depth; run an export once, then all analyses that consume it. Execute a model's export from that model's configured Python environment. Each command processes one cell and does not submit a cluster job.

`run_paper1_behavioral_linear_fixation_v1.py` implements training-only channel PCA, validation-based prior/readout selection, fixation likelihood, information gain and per-image held-out scoring. Its configuration includes ranks 32, 64, 128, 256 and full, both preprocessing profiles, scanpath horizons, and control transforms. `evaluate_paper1_behavioral_v1_deepgaze_control.py` and the `prepare/run/reduce_paper1_deepgaze_native_v2.py` entrypoints provide the nonlinear/native benchmark controls. Corrected human-reference estimation is in `analyze_paper1_human_reference_v1.py`; it uses the prepared original observations and an unused output path in a copy of `configs/paper1_human_reference_v1.yaml`.

## Cortical encoding

```bat
.venv\Scripts\python.exe scripts\fit_cells.py neural-export --index 0
.venv\Scripts\python.exe scripts\fit_cells.py neural-fit --index 0
```

`configs/cells/neural_exports.csv` lists shared feature exports, and `neural_cells.csv` lists the dependent participant/ROI fits. A fit uses the export with the same `artifact_dir`; matching export and fit indices are not assumed. The complete fitting configurations are in `configs/neural_runs/`. They retain the original train/validation/test split seed, PCA-rank candidates, ridge grid, noise-ceiling mask, four representation identities and output locations. The core implementation is `hma.experiments.neural_alignment`; hyperparameters are chosen separately for each depth without selecting a different depth for the two prediction tasks.

## Aggregation and analysis

The original reducers and analysers are included: `reduce_paper1_behavioral_v2.py`, `normalize_paper1_neural_v2.py`, `analyze_paper1_cross_axis_v2.py`, `analyze_paper1_task_v2.py`, and `analyze_paper1_task_individual_roi_layer_v1.py`. Historical reduction configs record the input paths of the original campaign. For a newly fitted campaign, copy these configs, point their inputs to the new cell/aggregate outputs, and use a new output directory. Do not overwrite the archived result bundle. The public `reproduce.py` entrypoint already uses portable inputs for analysing the released numerical results.

GPU resource requirements depend on the model and exported image set. Each cell runner is serial; an external scheduler should allow no more than eight simultaneous GPU jobs across the complete workflow and preserve export-to-fit dependencies. The release imposes no CPU-job concurrency limit.
