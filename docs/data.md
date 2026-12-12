# Data and result provenance

The numerical archive contains the results needed for the published analyses, including per-image behavioral outcomes, model/depth scores, participant/ROI cortical scores, resampling arrays, corrected human-reference results, regional task analyses, and final figure inputs. `source_data/index.csv` maps the main and supplementary displays to those files. The article uses the frozen bundle with identity `c6ff4565906b3d15eb454daead97efeac54c2aa548b06817ad2dd031360abb75`, together with both additions under `outputs/paper1_scientific_adjustments_v1/`.

## Original datasets

| Dataset | Provider and access | Use |
|---|---|---|
| COCO-FreeView | https://sites.google.com/view/cocosearch/coco-freeview | Free-viewing fixations and matched-image comparison |
| COCO-Search18 | https://sites.google.com/view/cocosearch/ | Target-present/absent search and example images |
| CAT2000 | https://saliency.mit.edu/downloads.html | Independent free-viewing evaluation |
| SALICON | https://www.salicon.net/ | Additional behavioral generalization |
| Algonauts 2023 / Natural Scenes Dataset | https://algonautsproject.com/2023/challenge.html and https://registry.opendata.aws/nsd/ | Cortical responses, ROI masks and noise ceilings |
| FreeSurfer fsaverage | https://surfer.nmr.mgh.harvard.edu/fswiki/FsAverage | Cortical surface display geometry |

Original images, raw participant fixation records, raw fMRI responses and pretrained model weights are obtained from their providers under the respective access conditions. They are not redistributed as dataset downloads in this archive. Final paper figures contain the examples shown in the article. The standalone figure renderer retrieves those five images from a local COCO-Search18 installation and overlays the archived derived predictions and aggregate densities.

## Numerical files

| Directory | Contents |
|---|---|
| `outputs/paper1_analysis_v2/behavioral/` | Frozen behavioral aggregates, per-image outcomes and image-bootstrap arrays |
| `outputs/paper1_analysis_v2/neural/` | Participant/ROI, participant/composite, depth/composite and model/composite results; target-calibration summaries |
| `outputs/paper1_analysis_v2/cross_axis/` | Cross-axis estimates, null probabilities, FDR values, uncertainty, sensitivity/influence analyses and replicate arrays |
| `outputs/paper1_analysis_v2/task_analysis/` | Matched-image outcomes, model/depth task scores, interactions, uncertainty and replicate arrays |
| `outputs/paper1_analysis_v2/deepgaze_native_control/` | External benchmark per-image and pooled results |
| `outputs/paper1_scientific_adjustments_v1/human_reference_v1/` | Corrected leave-one-observer-out human reference, eligibility, calibration and resampling |
| `outputs/paper1_scientific_adjustments_v1/task_individual_roi_layer_v1/` | Fifteen-ROI task-depth localization and participant profiles |
| `outputs/paper1_publication_materials/c6ff4565906b3d15_amended_v2/` | Fifteen final publication-data tables |
| `outputs/paper1_supplement_v1/data/` | Supplementary figure and analysis inputs |
| `publication/data/` | Final display data, later anatomical-overlap checks and normalized cortical summaries |
| `publication/data/render_inputs/` | Compact figure-specific CSV/NPZ inputs and original-image identifiers |
| `source_data/displayed_tables/` | Cell-by-cell exports of the displayed manuscript tables; values retain the manuscript's rounding and LaTeX notation |

## Reading the fields

`model_id`, `representation_id`, `preprocessing_profile` and `layer` identify a model/depth condition. Stored `anchor` values `a1`–`a4` are the corresponding ordered depths; these identifiers are retained for exact joins. `subject_id` in neural results identifies an anonymized participant. `roi` identifies an individual region; `roi_composite` identifies the equally weighted regional composite. `image_id` identifies an evaluated image; search rows additionally identify target category, target status and scanpath horizon.

Behavioral information gain is in bits per fixation unless a column explicitly specifies equal-image weighting. Cortical `raw_pearson_r` measures held-out prediction correlation. Noise-normalized columns retain the convention described in the Methods and the original code; display percentages multiply the stored fraction by 100. Association `estimate` values are correlations or task contrasts, as specified by `analysis_level`, `statistic` and `result_type`. Bootstrap intervals and null-test probabilities are separate fields. `q_value` and `q_value_bh` are the corresponding multiplicity-adjusted values. Consult the configuration and figure caption for the analysis subset and weighting used in a display.

NPZ files preserve their original named arrays. They can be inspected with `numpy.load(path, allow_pickle=False)`. The original bundle includes historical human-reference fields for provenance; use the corrected human-reference addition and final publication tables for the article's human comparisons.

## Provenance and portability

Original frozen manifests and their checksums remain unchanged. `provenance/export_sources.json` identifies exported workspace sources; `provenance/transformations.json` records portability changes and final hashes. The release substitutes portable inputs for historical machine paths and consolidates figure dependencies. The original cross-axis source is retained under `provenance/frozen_code/` to preserve its binding to the original analysis; the public analysis is independently checked against all archived numerical outputs. Historical manifests can contain original execution paths as provenance; the saved-result reproduction entrypoints do not depend on those locations.

Original code is covered by `LICENSE`. Original derived numerical results are covered by `DATA_LICENSE.md`, subject to the third-party exclusions stated there. PT Serif and FreeSurfer-derived geometry retain their upstream licenses and attribution in `THIRD_PARTY_NOTICES.md`.
