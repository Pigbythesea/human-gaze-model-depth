import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hma.external.adapters import _install_legacy_torch_six_compatibility
from hma.external.artifacts import (
    ExternalArtifactWriter,
    external_feature_memmap_bytes,
    load_external_features,
    load_external_features_to_memmaps,
)
from hma.external.certification import (
    SUPPORTED_INPUT_MODES,
    build_certification_records,
    load_publication_adapter_registry,
    write_certification_records,
)
from hma.utils.config import load_yaml
from scripts import setup_external_model


def test_setup_module_loads_without_numpy_or_pillow():
    code = """
import builtins
import runpy

original_import = builtins.__import__

def guarded_import(name, *args, **kwargs):
    if name == "numpy" or name.startswith("numpy.") or name == "PIL" or name.startswith("PIL."):
        raise ModuleNotFoundError(name)
    return original_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
namespace = runpy.run_path(
    "scripts/setup_external_model.py",
    run_name="hma_setup_bootstrap_probe",
)
report = namespace["build_installation_report"]("deit_small_static")
assert report["stages"]["adapter_ready"] is True
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_setup_bootstraps_pinned_micromamba_with_checksum(monkeypatch, tmp_path):
    payload = b"fake-micromamba"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(setup_external_model, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(setup_external_model.shutil, "which", lambda _value: None)
    monkeypatch.setattr(setup_external_model.platform, "system", lambda: "Linux")
    monkeypatch.setattr(setup_external_model.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        setup_external_model,
        "MICROMAMBA_ASSETS",
        {"x86_64": {"url": "https://example.invalid/micromamba", "sha256": digest}},
    )

    def fake_download(_url, target):
        target.write_bytes(payload)

    monkeypatch.setattr(setup_external_model.urllib.request, "urlretrieve", fake_download)

    executable = setup_external_model._resolve_micromamba("micromamba")

    path = tmp_path / "external/tools/micromamba/2.8.1-0/micromamba"
    assert executable == str(path)
    assert path.read_bytes() == payload


def test_setup_runtime_caches_are_project_local(monkeypatch, tmp_path):
    monkeypatch.setattr(setup_external_model, "PROJECT_ROOT", tmp_path)

    environment = setup_external_model._scratch_runtime_environment()

    for name in (
        "HOME",
        "MAMBA_ROOT_PREFIX",
        "CONDA_PKGS_DIRS",
        "PIP_CACHE_DIR",
        "XDG_CACHE_HOME",
        "TORCH_HOME",
        "HF_HOME",
        "HF_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "MPLCONFIGDIR",
        "CUDA_CACHE_PATH",
        "TRITON_CACHE_DIR",
        "NUMBA_CACHE_DIR",
        "IPYTHONDIR",
        "JUPYTER_CONFIG_DIR",
        "UV_CACHE_DIR",
        "PYTHONUSERBASE",
        "PYTHONPYCACHEPREFIX",
        "TMPDIR",
        "TMP",
        "TEMP",
    ):
        path = tmp_path / Path(environment[name]).relative_to(tmp_path)
        assert path.is_dir()
        assert str(path).startswith(str(tmp_path / "external"))
    assert environment["PYTHONNOUSERSITE"] == "1"


def test_external_environment_creation_uses_strict_channel_priority(
    monkeypatch,
    tmp_path,
):
    commands = []
    monkeypatch.setattr(setup_external_model, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(setup_external_model, "_resolve_micromamba", lambda value: value)
    monkeypatch.setattr(
        setup_external_model,
        "_run_environment_create",
        lambda command, *, environment_dir: commands.append(command),
    )
    monkeypatch.setattr(setup_external_model, "_run", lambda command: commands.append(command))
    monkeypatch.setattr(
        setup_external_model,
        "_post_install_commands",
        lambda _model_id: [],
    )
    monkeypatch.setattr(
        setup_external_model,
        "_write_environment_lock",
        lambda **_kwargs: tmp_path / "lock.txt",
    )
    monkeypatch.setattr(
        setup_external_model,
        "_environment_lock_path",
        lambda _model_id: tmp_path / "lock.txt",
    )

    setup_external_model._prepare_environment(
        model={"id": "dynamicvit_deit_small_keep_0_7"},
        source_dir=tmp_path / "source",
        environment_dir=tmp_path / "external/environments/dynamicvit",
        environment_manifest=tmp_path / "environment.yaml",
        micromamba="micromamba",
    )

    assert commands[0][1:4] == ["create", "--yes", "--channel-priority"]
    assert commands[0][4] == "strict"
    assert commands[1][-3:] == [
        "python",
        "-c",
        (
            "import torch; "
            "assert torch.version.cuda, 'PyTorch was installed without CUDA support'; "
            "print(f'torch={torch.__version__} cuda={torch.version.cuda}')"
        ),
    ]


def test_external_environment_creation_removes_stale_prefix(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(setup_external_model, "PROJECT_ROOT", tmp_path)
    environment = tmp_path / "external/environments/dynamicvit"
    environment.mkdir(parents=True)
    stale = environment / "stale.txt"
    stale.write_text("old", encoding="utf-8")
    commands = []
    monkeypatch.setattr(setup_external_model, "_resolve_micromamba", lambda value: value)
    monkeypatch.setattr(
        setup_external_model,
        "_run_environment_create",
        lambda command, *, environment_dir: commands.append(command),
    )
    monkeypatch.setattr(setup_external_model, "_run", lambda command: commands.append(command))
    monkeypatch.setattr(setup_external_model, "_post_install_commands", lambda _model_id: [])
    monkeypatch.setattr(
        setup_external_model,
        "_write_environment_lock",
        lambda **_kwargs: tmp_path / "lock.txt",
    )
    monkeypatch.setattr(
        setup_external_model,
        "_environment_lock_path",
        lambda _model_id: tmp_path / "lock.txt",
    )

    setup_external_model._prepare_environment(
        model={"id": "dynamicvit_deit_small_keep_0_7"},
        source_dir=tmp_path / "source",
        environment_dir=environment,
        environment_manifest=tmp_path / "environment.yaml",
        micromamba="micromamba",
    )

    assert not stale.exists()
    assert commands[0][0:2] == ["micromamba", "create"]


def test_legacy_torch_six_compatibility_restores_old_timm_symbols():
    class Legacy:
        pass

    class FakeTorch:
        _six = Legacy()

    _install_legacy_torch_six_compatibility(FakeTorch)

    assert FakeTorch._six.container_abcs.Mapping
    assert FakeTorch._six.string_classes == (str,)
    assert FakeTorch._six.inf == float("inf")


@pytest.mark.parametrize(
    "manifest_name",
    ["dynamicvit.yaml", "tome.yaml", "hat.yaml"],
)
def test_legacy_cuda_manifests_use_official_pytorch_builds(manifest_name):
    manifest = load_yaml(
        f"configs/external_models/environments/{manifest_name}"
    )

    channels = manifest["channels"]
    assert channels.index("defaults") < channels.index("conda-forge")
    dependencies = manifest["dependencies"]
    assert "pytorch::pytorch=1.13.1" in dependencies
    assert "pytorch::torchvision=0.14.1" in dependencies
    assert "pytorch::pytorch-cuda=11.7" in dependencies
    assert "defaults::mkl<2024.1" in dependencies


def _provenance():
    return {
        "model_id": "fake_external",
        "repository": "https://example.invalid/fake.git",
        "repository_commit": "a" * 40,
        "environment_hash": "b" * 64,
        "checkpoint_hash": "c" * 64,
        "seed": 123,
        "hardware": {"device_name": "test"},
        "preprocessing": {"input_size": [8, 8]},
    }


def test_external_artifact_round_trip_preserves_order_and_shape(tmp_path):
    writer = ExternalArtifactWriter(
        tmp_path / "artifact",
        model_id="fake_external",
        provenance=_provenance(),
        expected_mechanism_outputs=["prediction_masks"],
    )
    writer.write_batch(
        image_ids=["a", "b"],
        features={"blocks.0": np.arange(24, dtype=np.float32).reshape(2, 3, 4)},
        logits=np.ones((2, 5), dtype=np.float32),
        resource_allocation={
            "prediction_masks.stage_0": np.ones((2, 3), dtype=np.uint8)
        },
    )
    writer.write_batch(
        image_ids=["c"],
        features={"blocks.0": np.arange(12, dtype=np.float32).reshape(1, 3, 4)},
        logits=np.ones((1, 5), dtype=np.float32),
        resource_allocation={
            "prediction_masks.stage_0": np.ones((1, 3), dtype=np.uint8)
        },
    )
    writer.set_efficiency({"parameters": 10})
    writer.finalize()

    validation_receipt = json.loads(
        (tmp_path / "artifact" / "artifact_validation.json").read_text(
            encoding="utf-8"
        )
    )
    assert validation_receipt["source_hashes_verified"] is True
    assert external_feature_memmap_bytes(
        tmp_path / "artifact", layers=["blocks.0"]
    ) == 3 * 3 * 4 * np.dtype(np.float32).itemsize

    image_ids, features, manifest = load_external_features(tmp_path / "artifact")

    assert image_ids == ["a", "b", "c"]
    assert features["blocks.0"].shape == (3, 3, 4)
    assert manifest["provenance"]["checkpoint_hash"] == "c" * 64

    mapped_ids, mapped, _ = load_external_features_to_memmaps(
        tmp_path / "artifact",
        layers=["blocks.0"],
        storage_dir=tmp_path / "memmaps",
    )
    assert mapped_ids == image_ids
    assert isinstance(mapped["blocks.0"], np.memmap)
    assert mapped["blocks.0"].shape == (3, 3, 4)
    cached_ids, cached, _ = load_external_features_to_memmaps(
        tmp_path / "artifact",
        layers=["blocks.0"],
        storage_dir=tmp_path / "memmaps",
    )
    assert cached_ids == mapped_ids
    assert np.array_equal(cached["blocks.0"], mapped["blocks.0"])
    assert (tmp_path / "memmaps" / "memmap_index.json").is_file()
    cache_index = json.loads(
        (tmp_path / "memmaps" / "memmap_index.json").read_text(encoding="utf-8")
    )
    assert cache_index["schema_version"] == "hma.external.memmap_cache.v2"
    assert cache_index["source_hashes_verified"] is True


def test_external_artifact_rejects_missing_operational_output(tmp_path):
    writer = ExternalArtifactWriter(
        tmp_path / "artifact",
        model_id="fake_external",
        provenance=_provenance(),
        expected_mechanism_outputs=["token_source_assignments"],
    )
    writer.write_batch(
        image_ids=["a"],
        features={"blocks.0": np.ones((1, 2, 3), dtype=np.float32)},
    )
    with pytest.raises(ValueError, match="operational outputs"):
        writer.finalize()


def test_external_artifact_scanpath_and_sequential_resources_satisfy_schema(tmp_path):
    writer = ExternalArtifactWriter(
        tmp_path / "artifact",
        model_id="fake_external",
        provenance=_provenance(),
        expected_mechanism_outputs=["stochastic_scanpaths", "diffusion_steps"],
    )
    writer.write_batch(
        image_ids=["a"],
        features={"blocks.0": np.ones((1, 2, 3), dtype=np.float32)},
        resource_allocation={"diffusion_steps": np.asarray([25], dtype=np.int32)},
        scanpaths=[{"image_id": "a", "fixations": [[1, 2], [3, 4]], "seed": 7}],
    )
    manifest_path = writer.finalize()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    efficiency = json.loads(
        (tmp_path / "artifact" / "efficiency.json").read_text(encoding="utf-8")
    )
    assert manifest["scanpaths_file"] == "scanpaths.jsonl"
    assert efficiency["resource_summary"]["diffusion_steps"]["total"] == 25.0


def test_external_artifact_hat_mechanism_outputs_satisfy_schema(tmp_path):
    writer = ExternalArtifactWriter(
        tmp_path / "artifact",
        model_id="hat",
        provenance=_provenance(),
        expected_mechanism_outputs=[
            "scanpaths",
            "foveation_maps",
            "task_condition",
        ],
    )
    writer.write_batch(
        image_ids=["a", "b"],
        features={"dorsal_embeddings": np.ones((2, 3, 4), dtype=np.float32)},
        task_outputs={
            "foveation_maps": np.ones((2, 8, 8), dtype=np.float32),
        },
        resource_allocation={
            "task_condition": np.zeros(2, dtype=np.int32),
        },
        scanpaths=[
            {"image_id": "a", "fixations": [[1, 2]], "condition": "freeview"},
            {"image_id": "b", "fixations": [[3, 4]], "condition": "freeview"},
        ],
    )

    manifest_path = writer.finalize()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "foveation_maps" in manifest["outputs"]
    assert "task_condition" in manifest["resource_allocation"]
    assert manifest["scanpaths_file"] == "scanpaths.jsonl"


def test_resource_only_artifact_omits_features_but_preserves_routing(tmp_path):
    writer = ExternalArtifactWriter(
        tmp_path / "artifact",
        model_id="fake_external",
        provenance=_provenance(),
        expected_mechanism_outputs=["prediction_masks"],
        artifact_scope="resource_only",
    )
    writer.write_batch(
        image_ids=["a", "b"],
        features={},
        logits=np.ones((2, 5), dtype=np.float32),
        resource_allocation={
            "prediction_masks.stage_0": np.ones((2, 196), dtype=np.uint8)
        },
    )
    manifest_path = writer.finalize()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["artifact_scope"] == "resource_only"
    assert manifest["features"] == {}
    assert "prediction_masks.stage_0" in manifest["resource_allocation"]


def test_publication_adapter_registry_is_self_consistent(tmp_path):
    publication = load_publication_adapter_registry()
    registry_payload = load_yaml(publication.path)
    archival_ids = set(registry_payload.get("archival_exclusions", {}))
    records = build_certification_records()
    jsonl, summary = write_certification_records(
        records,
        jsonl_path=tmp_path / "records.jsonl",
        csv_path=tmp_path / "summary.csv",
    )

    assert archival_ids == {"deepgaze_msdb"}
    assert not archival_ids.intersection(publication.models)
    assert {record["model_id"] for record in records} == set(publication.models)
    assert {
        mode
        for record in records
        for mode in record["input_contract"]["modes"]
    } == SUPPORTED_INPUT_MODES
    assert all(
        record["setup"]["command"] or record["setup"]["kind"] == "builtin"
        for record in records
    )
    assert all(
        record["certification_status"] == "adapter_certified" or record["blockers"]
        for record in records
    )
    assert jsonl.is_file()
    assert summary.is_file()
