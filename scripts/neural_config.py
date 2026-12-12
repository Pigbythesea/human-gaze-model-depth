"""Expand the exact cortical fitting settings for one cell or the full matrix."""
from pathlib import Path
import argparse
import copy
import json
import yaml

ROOT = Path(__file__).resolve().parents[1]


def expand(index=None):
    templates = json.loads((ROOT/'configs/neural_templates.json').read_text())
    cells = json.loads((ROOT/'configs/neural_cells.json').read_text())
    chosen = cells if index is None else [cells[index]]
    directory = ROOT/'configs/generated'
    directory.mkdir(exist_ok=True)
    paths = []
    for cell in chosen:
        config = copy.deepcopy(templates[cell['template']])
        for override in cell['overrides']:
            target = config
            for key in override['path'][:-1]:
                target = target[key]
            target[override['path'][-1]] = override['value']
        path = directory/cell['name']
        path.write_text(yaml.dump(config, Dumper=getattr(yaml, 'CSafeDumper', yaml.SafeDumper), sort_keys=False), encoding='utf-8')
        paths.append(path)
    return paths


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=int)
    args = parser.parse_args()
    paths = expand(args.index)
    print(f'Expanded {len(paths)} cortical fitting configurations into configs/generated/')
