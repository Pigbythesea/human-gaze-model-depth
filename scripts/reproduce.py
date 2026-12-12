"""Verify the release and reproduce publication statistics from saved results."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CANONICAL = ROOT / 'outputs/paper1_analysis_v2'
ADDITIONS = ROOT / 'outputs/paper1_scientific_adjustments_v1'
TABLES = ROOT / 'outputs/paper1_publication_materials/c6ff4565906b3d15_amended_v2'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify():
    manifest = json.loads((CANONICAL / 'freeze/manifest.json').read_text())
    checked = 0
    for component, record in manifest['canonical_components'].items():
        for item in record['files']:
            path = CANONICAL / component / item['path']
            if sha256(path) != item['sha256']:
                raise ValueError(f'Frozen checksum mismatch: {path}')
            checked += 1
    for folder in ADDITIONS.iterdir():
        manifest = json.loads((folder / 'manifest.json').read_text())
        for item in manifest['outputs']:
            if sha256(folder / item['path']) != item['sha256']:
                raise ValueError(f'Addition checksum mismatch: {folder / item["path"]}')
            checked += 1
    release_manifest = ROOT / 'provenance/release_files.json'
    if release_manifest.exists():
        for item in json.loads(release_manifest.read_text())['files']:
            if sha256(ROOT / item['path']) != item['sha256']:
                raise ValueError(f'Release checksum mismatch: {item["path"]}')
    print(f'PASS: {checked} frozen numerical files and release checksums verified.')


def compare(reference, actual):
    """Compare tables and complete stored replicate arrays, excluding run metadata."""
    records = []
    for expected in sorted(reference.rglob('*')):
        if expected.suffix not in {'.csv', '.npy', '.npz'}:
            continue
        relative = expected.relative_to(reference)
        observed = actual / relative
        if not observed.exists():
            raise FileNotFoundError(observed)
        if expected.suffix == '.csv':
            pd.testing.assert_frame_equal(
                pd.read_csv(expected, low_memory=False),
                pd.read_csv(observed, low_memory=False),
                check_exact=False, rtol=1e-10, atol=1e-12,
            )
        elif expected.suffix == '.npy':
            np.testing.assert_allclose(np.load(expected), np.load(observed), rtol=1e-10, atol=1e-12)
        else:
            with np.load(expected, allow_pickle=False) as left, np.load(observed, allow_pickle=False) as right:
                if set(left.files) != set(right.files):
                    raise AssertionError(f'Array keys differ: {relative}')
                for key in left.files:
                    if left[key].dtype.kind in 'biufc':
                        np.testing.assert_allclose(left[key], right[key], rtol=1e-10, atol=1e-12)
                    else:
                        np.testing.assert_array_equal(left[key], right[key])
        records.append(relative.as_posix())
    return records


def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / 'scripts' / script), *map(str, args)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['verify', 'tables', 'statistics', 'regional', 'compare'])
    parser.add_argument('--output', type=Path, default=ROOT / 'reproduced')
    args = parser.parse_args()
    output = args.output.resolve()
    if args.step == 'verify':
        verify()
        return
    output.mkdir(parents=True, exist_ok=True)
    if args.step == 'tables':
        run('generate_paper1_final_publication_materials.py', '--output-root', output / 'publication_tables')
    elif args.step == 'statistics':
        run('analyze_paper1_cross_axis_v2.py', '--output-root', output / 'cross_axis')
        run('analyze_paper1_task_v2.py', '--output-root', output / 'task_analysis')
    elif args.step == 'regional':
        config = yaml.safe_load((ROOT / 'configs/paper1_task_individual_roi_layer_v1.yaml').read_text())
        target = output / 'task_individual_roi_layer_v1'
        if target.exists():
            raise FileExistsError(f'Use a fresh output directory: {target}')
        config['output_root'] = str(target)
        temporary_config = output / 'regional_config.yaml'
        temporary_config.write_text(yaml.safe_dump(config, sort_keys=False))
        run('analyze_paper1_task_individual_roi_layer_v1.py', '--config', temporary_config)
    report = {}
    for name, reference in [('publication_tables', TABLES), ('cross_axis', CANONICAL / 'cross_axis'),
                            ('task_analysis', CANONICAL / 'task_analysis'),
                            ('task_individual_roi_layer_v1', ADDITIONS / 'task_individual_roi_layer_v1')]:
        if (output / name).is_dir():
            report[name] = compare(reference, output / name)
    if not report:
        raise FileNotFoundError(f'No reproduced analyses in {output}')
    (output / 'comparison.json').write_text(json.dumps({'status': 'pass', 'rtol': 1e-10, 'atol': 1e-12, 'matched_files': report}, indent=2) + '\n')
    print(f'PASS: {sum(map(len, report.values()))} tables/array files match the frozen numerical outputs.')


if __name__ == '__main__':
    main()
