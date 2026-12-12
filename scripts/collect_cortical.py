"""Combine cortical fitting cells while retaining their representation and ROI identities."""
from pathlib import Path
import argparse
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cells', type=Path, default=ROOT/'configs/cells/neural_cells.csv')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Choose a new aggregate output: {args.output}')
    cells = pd.read_csv(args.cells, keep_default_na=False)
    frames = []
    for cell in cells.to_dict('records'):
        path = ROOT/str(cell['output_dir'])/'encoding_scores.csv'
        if not path.is_file():
            raise FileNotFoundError(f'Missing fitted cell: {path}')
        frame = pd.read_csv(path, keep_default_na=False)
        for key in ['model_id', 'runtime_model_id', 'subject_id', 'roi', 'stream', 'roi_class',
                    'preprocessing_profile', 'source_digest', 'checkpoint_digest', 'stratum']:
            if key not in frame:
                frame[key] = cell[key]
        for key in ['model_id', 'subject_id', 'roi']:
            if not frame[key].eq(cell[key]).all():
                raise ValueError(f'{key} disagrees with cell identity: {path}')
        frame['source_cell_score'] = path.relative_to(ROOT).as_posix()
        frames.append(frame)
    if not frames:
        raise ValueError('No cortical fitting cells selected')
    result = pd.concat(frames, ignore_index=True)
    identity = ['representation_id', 'subject_id', 'roi', 'split_seed']
    if result.duplicated(identity).any():
        raise ValueError('Duplicate representation/participant/ROI/split cells')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f'Combined {len(frames)} fitted cells into {len(result)} representation rows: {args.output}')


if __name__ == '__main__':
    main()
