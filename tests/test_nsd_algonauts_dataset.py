import csv
from pathlib import Path

import numpy as np
from PIL import Image

from hma.datasets import NSDAlgonautsDataset


EXPECTED_ITEM_KEYS = {
    "image",
    "image_id",
    "image_path",
    "fixation_map",
    "fixation_points",
    "metadata",
}


def _write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(np.full((8, 12, 3), 128, dtype=np.uint8), mode="RGB")
    image.save(path)


def _make_manifest(tmp_path):
    root = tmp_path / "nsd"
    image_path = root / "images" / "image_001.png"
    response_path = root / "responses" / "image_001.npy"
    _write_image(image_path)
    response_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(response_path, np.array([0.1, 0.2, 0.3], dtype=np.float32))

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_id",
                "image_path",
                "split",
                "subject_id",
                "roi",
                "roi_response_path",
                "roi_responses",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_id": "image_001",
                "image_path": "images/image_001.png",
                "split": "train",
                "subject_id": "subj01",
                "roi": "V1",
                "roi_response_path": "responses/image_001.npy",
                "roi_responses": "",
            }
        )
    return root, manifest


def _make_multi_manifest(tmp_path):
    root = tmp_path / "nsd"
    rows = [
        ("image_001", "train", "subj01", "V1"),
        ("image_002", "train", "subj01", "V2"),
        ("image_003", "train", "subj02", "V1"),
        ("image_004", "val", "subj01", "V1"),
    ]
    manifest = tmp_path / "multi_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_id",
                "image_path",
                "split",
                "subject_id",
                "roi",
                "roi_response_path",
                "roi_responses",
            ],
        )
        writer.writeheader()
        for index, (image_id, split, subject_id, roi) in enumerate(rows):
            image_path = root / "images" / f"{image_id}.png"
            response_path = root / "responses" / f"{image_id}.npy"
            _write_image(image_path)
            response_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(response_path, np.array([index, index + 1], dtype=np.float32))
            writer.writerow(
                {
                    "image_id": image_id,
                    "image_path": f"images/{image_id}.png",
                    "split": split,
                    "subject_id": subject_id,
                    "roi": roi,
                    "roi_response_path": f"responses/{image_id}.npy",
                    "roi_responses": "",
                }
            )
    return root, manifest


def test_nsd_algonauts_dataset_loads_image_and_roi_responses(tmp_path):
    root, manifest = _make_manifest(tmp_path)

    dataset = NSDAlgonautsDataset(
        root=root,
        manifest_path=manifest,
        split="train",
        max_items=1,
        validate_files=True,
    )
    item = dataset[0]

    assert len(dataset) == 1
    assert set(item) == EXPECTED_ITEM_KEYS
    assert item["image"].mode == "RGB"
    assert item["image_id"] == "image_001"
    assert item["fixation_map"] is None
    assert item["fixation_points"] is None
    assert item["metadata"]["subject_id"] == "subj01"
    assert item["metadata"]["roi"] == "V1"
    assert np.allclose(item["metadata"]["roi_responses"], [0.1, 0.2, 0.3])


def test_nsd_algonauts_dataset_filters_subject_and_roi(tmp_path):
    root, manifest = _make_multi_manifest(tmp_path)

    dataset = NSDAlgonautsDataset(
        root=root,
        manifest_path=manifest,
        split="train",
        subject_id="subj01",
        roi="V1",
        validate_files=True,
    )

    assert len(dataset) == 1
    item = dataset[0]
    assert item["image_id"] == "image_001"
    assert item["metadata"]["subject_id"] == "subj01"
    assert item["metadata"]["roi"] == "V1"


def test_nsd_algonauts_dataset_loads_inline_noise_ceiling_values(tmp_path):
    root = tmp_path / "nsd"
    image_path = root / "images" / "image_001.png"
    response_path = root / "responses" / "image_001.npy"
    _write_image(image_path)
    response_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(response_path, np.array([0.1, 0.2, 0.3], dtype=np.float32))

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_id",
                "image_path",
                "split",
                "subject_id",
                "roi",
                "roi_response_path",
                "roi_responses",
                "noise_ceiling_path",
                "noise_ceiling_values",
                "noise_ceiling_source",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_id": "image_001",
                "image_path": "images/image_001.png",
                "split": "train",
                "subject_id": "subj01",
                "roi": "V1",
                "roi_response_path": "responses/image_001.npy",
                "roi_responses": "",
                "noise_ceiling_path": "",
                "noise_ceiling_values": "[0.5, 0.6, 0.7]",
                "noise_ceiling_source": "synthetic_inline",
            }
        )

    dataset = NSDAlgonautsDataset(root=root, manifest_path=manifest, split="train")
    item = dataset[0]

    assert np.allclose(item["metadata"]["noise_ceiling"], [0.5, 0.6, 0.7])
    assert item["metadata"]["noise_ceiling_path"] is None
    assert item["metadata"]["noise_ceiling_source"] == "synthetic_inline"


def test_nsd_algonauts_dataset_loads_noise_ceiling_sidecar(tmp_path):
    root = tmp_path / "nsd"
    image_path = root / "images" / "image_001.png"
    response_path = root / "responses" / "image_001.npy"
    ceiling_path = root / "ceilings" / "v1.npy"
    _write_image(image_path)
    response_path.parent.mkdir(parents=True, exist_ok=True)
    ceiling_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(response_path, np.array([0.1, 0.2], dtype=np.float32))
    np.save(ceiling_path, np.array([0.4, 0.8], dtype=np.float32))

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_id",
                "image_path",
                "split",
                "subject_id",
                "roi",
                "roi_response_path",
                "roi_responses",
                "noise_ceiling_path",
                "noise_ceiling_values",
                "noise_ceiling_source",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_id": "image_001",
                "image_path": "images/image_001.png",
                "split": "train",
                "subject_id": "subj01",
                "roi": "V1",
                "roi_response_path": "responses/image_001.npy",
                "roi_responses": "",
                "noise_ceiling_path": "ceilings/v1.npy",
                "noise_ceiling_values": "",
                "noise_ceiling_source": "",
            }
        )

    dataset = NSDAlgonautsDataset(
        root=root,
        manifest_path=manifest,
        split="train",
        validate_files=True,
    )
    item = dataset[0]

    assert np.allclose(item["metadata"]["noise_ceiling"], [0.4, 0.8])
    assert Path(item["metadata"]["noise_ceiling_path"]).name == "v1.npy"
    assert item["metadata"]["noise_ceiling_source"] == "manifest_noise_ceiling_path"


def test_nsd_algonauts_dataset_preserves_optional_roi_metadata(tmp_path):
    root = tmp_path / "nsd"
    image_path = root / "images" / "image_001.png"
    response_path = root / "responses" / "image_001.npy"
    _write_image(image_path)
    response_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(response_path, np.array([0.1, 0.2], dtype=np.float32))

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_id",
                "image_path",
                "split",
                "subject_id",
                "roi",
                "roi_class",
                "roi_family",
                "roi_labels",
                "roi_label_values",
                "response_dim",
                "roi_response_path",
                "roi_responses",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_id": "image_001",
                "image_path": "images/image_001.png",
                "split": "train",
                "subject_id": "subj01",
                "roi": "face",
                "roi_class": "floc-faces",
                "roi_family": "floc_category",
                "roi_labels": "OFA|FFA-1",
                "roi_label_values": "1|2",
                "response_dim": "2",
                "roi_response_path": "responses/image_001.npy",
                "roi_responses": "",
            }
        )

    dataset = NSDAlgonautsDataset(root=root, manifest_path=manifest, split="train")
    metadata = dataset[0]["metadata"]

    assert metadata["roi"] == "face"
    assert metadata["roi_class"] == "floc-faces"
    assert metadata["roi_family"] == "floc_category"
    assert metadata["roi_labels"] == "OFA|FFA-1"
    assert metadata["roi_label_values"] == "1|2"
    assert metadata["response_dim"] == "2"
