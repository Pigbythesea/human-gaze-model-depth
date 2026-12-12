from pathlib import Path

from hma.utils.config import load_yaml, merge_dicts, save_yaml
from hma.utils.paths import get_output_dir, resolve_path


def test_yaml_save_load_round_trip(tmp_path):
    path = tmp_path / "nested" / "config.yaml"
    expected = {
        "seed": 123,
        "dataset": {"name": "nsd_algonauts", "max_items": 8},
        "metrics": ["mae", "pearson"],
    }

    save_yaml(expected, path)

    assert load_yaml(path) == expected


def test_merge_dicts_preserves_nested_keys_and_replaces_values():
    base = {
        "dataset": {"name": "base_dataset", "root": "data/base", "max_items": None},
        "metrics": ["mae"],
        "device": "cpu",
    }
    override = {
        "dataset": {"max_items": 8},
        "metrics": ["pearson"],
    }

    merged = merge_dicts(base, override)

    assert merged == {
        "dataset": {"name": "base_dataset", "root": "data/base", "max_items": 8},
        "metrics": ["pearson"],
        "device": "cpu",
    }
    assert base["dataset"]["max_items"] is None


def test_output_dir_creation_and_relative_path_resolution(tmp_path):
    resolved = resolve_path("outputs/debug", base_dir=tmp_path)
    assert resolved == (tmp_path / "outputs" / "debug").resolve()

    output_dir = get_output_dir({"output": {"dir": tmp_path / "created_output"}})

    assert output_dir == (tmp_path / "created_output").resolve()
    assert output_dir.is_dir()
    assert isinstance(output_dir, Path)
