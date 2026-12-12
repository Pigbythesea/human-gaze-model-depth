# Third-party materials

PT Serif font files under `publication/fonts/` are Copyright 2010 ParaType Ltd. They are included unmodified under the SIL Open Font License 1.1, reproduced in `publication/fonts/OFL.txt`.

The cortical display geometry in `publication/data/render_inputs/surface_geometry.npz` and `task_surface_geometry.npz` derives from FreeSurfer fsaverage, distributed by The General Hospital Corporation. The arrays are converted display assets, including projection/mapping information; they are not represented as original FreeSurfer files. All or portions of this licensed product (such portions are the "Software") have been obtained under license from The General Hospital Corporation and are subject to the terms and conditions in `licenses/FreeSurfer.txt`. Source: https://surfer.nmr.mgh.harvard.edu/fswiki/FsAverage . License: https://surfer.nmr.mgh.harvard.edu/fswiki/FreeSurferSoftwareLicense . The conversion code and original asset specification are included in the scripts and `configs/cortical_surface.yaml`.

Original images in the paper's examples are drawn from COCO and the datasets described in the article. Original photographs, raw fixation records, and fMRI response datasets are not supplied as reusable dataset downloads. Obtain them from the providers listed in `README.md`, with their original terms and attributions. Saved aggregate density maps and model predictions are derived scientific outputs.

The model adapters interface with upstream models listed in `configs/external_models/registry.yaml` and `configs/representations.yaml`. Upstream code and checkpoints are downloaded separately and retain their respective licenses. Checkpoint and source revisions are recorded in the configuration locks. Python dependencies retain their own licenses.
