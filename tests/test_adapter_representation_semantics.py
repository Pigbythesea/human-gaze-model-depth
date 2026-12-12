from __future__ import annotations

from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch

from hma.external.adapters import (
    AdaptiveNNAdapter,
    DINOv3Adapter,
    ExternalIntegrationError,
    HATAdapter,
    ScanDiffAdapter,
    _concatenate_deepgaze_hidden,
    _hat_requested_probe_steps,
    _hat_decoder_activity_mask,
    _initial_center_history,
    _normalized_diffusion_anchor_indices,
    _reconstruct_tome_original_grid,
    _scatter_tokens_to_original_grid,
    _tokens_to_nchw,
)


class _FakeDINOv3Block(torch.nn.Module):
    def forward(self, tokens):
        return tokens + 1.0


class _FakeDINOv3ViTModel(torch.nn.Module):
    """Matches the direct ``DINOv3ViTModel.layer`` block layout."""

    def __init__(self):
        super().__init__()
        self.layer = torch.nn.ModuleList([_FakeDINOv3Block() for _ in range(12)])

    def forward(self, *, pixel_values):
        tokens = pixel_values
        for block in self.layer:
            tokens = block(tokens)
        return SimpleNamespace(last_hidden_state=tokens, pooler_output=None)


def test_dinov3_hooks_direct_model_layer_and_strips_cls_and_register_tokens():
    adapter = object.__new__(DINOv3Adapter)
    adapter.torch = torch
    adapter.model = _FakeDINOv3ViTModel()
    adapter.layers = ["blocks.2", "blocks.5", "blocks.8", "blocks.11"]
    adapter.adapter_config = {"special_token_count": 5}
    input_tokens = torch.tensor(
        [[[900.0], [901.0], [902.0], [903.0], [904.0], [10.0], [20.0], [30.0], [40.0]]]
    )
    adapter.preprocess = MethodType(lambda self, images: input_tokens, adapter)

    output = adapter.run_batch([object()], ["image"])

    assert set(output.features) == set(adapter.layers)
    for anchor_index, layer in zip((3, 6, 9, 12), adapter.layers, strict=True):
        feature = output.features[layer]
        assert feature.shape == (1, 1, 2, 2)
        assert feature.reshape(-1).tolist() == [
            10.0 + anchor_index,
            20.0 + anchor_index,
            30.0 + anchor_index,
            40.0 + anchor_index,
        ]
        assert not any(value >= 900.0 for value in feature.reshape(-1).tolist())
    assert all(not block._forward_hooks for block in adapter.model.layer)


def test_patch_tokens_strip_special_tokens_and_become_nchw():
    tokens = torch.arange(1 * 9 * 2, dtype=torch.float32).reshape(1, 9, 2)

    grid = _tokens_to_nchw(tokens, special_token_count=5)

    assert grid.shape == (1, 2, 2, 2)
    assert torch.equal(grid[:, :, 0, 0], tokens[:, 5, :])
    assert torch.equal(grid[:, :, 1, 1], tokens[:, 8, :])


def test_dynamicvit_scatter_restores_original_grid_and_appends_mask_channel():
    tokens = torch.tensor([[[-1.0], [10.0], [20.0]]])
    retained_original_indices = torch.tensor([[2, 0]])

    grid, mask = _scatter_tokens_to_original_grid(
        tokens,
        retained_original_indices,
        original_patch_count=4,
        special_token_count=1,
        append_mask_channel=True,
    )

    assert grid.shape == (1, 2, 2, 2)
    assert grid[0, 0].reshape(-1).tolist() == [20.0, 0.0, 10.0, 0.0]
    assert grid[0, 1].reshape(-1).tolist() == [1.0, 0.0, 1.0, 0.0]
    assert mask.dtype == torch.uint8
    assert mask.tolist() == [[1, 0, 1, 0]]


def test_tome_reconstruction_broadcasts_group_embedding_to_source_patches():
    tokens = torch.tensor([[[99.0], [10.0], [20.0]]])
    source = torch.zeros(1, 3, 5)
    source[0, 0, 0] = 1
    source[0, 1, [1, 3]] = 1
    source[0, 2, [2, 4]] = 1

    grid = _reconstruct_tome_original_grid(
        tokens,
        source,
        original_patch_count=4,
        special_token_count=1,
    )

    assert grid.shape == (1, 1, 2, 2)
    assert grid.reshape(-1).tolist() == [10.0, 20.0, 10.0, 20.0]


def test_deepgaze_initial_history_has_one_center_and_nan_padding():
    x_hist, y_hist = _initial_center_history(
        2,
        width=11,
        height=9,
        history_length=4,
        torch_module=torch,
        device="cpu",
    )

    assert torch.equal(x_hist[:, 0], torch.tensor([5.0, 5.0]))
    assert torch.equal(y_hist[:, 0], torch.tensor([4.0, 4.0]))
    assert torch.isnan(x_hist[:, 1:]).all()
    assert torch.isnan(y_hist[:, 1:]).all()


def test_deepgaze_ensemble_hidden_concatenation_has_stable_component_order():
    hidden = {
        (1, 0): torch.full((1, 2, 2, 2), 3.0),
        (0, 1): torch.full((1, 2, 2, 2), 2.0),
        (0, 0): torch.full((1, 2, 2, 2), 1.0),
    }
    expected = [(0, 0), (0, 1), (1, 0)]

    result = _concatenate_deepgaze_hidden(hidden, expected, label="test")

    assert result.shape == (1, 6, 2, 2)
    assert result[0, :, 0, 0].tolist() == [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]


class _FakeAdaptiveNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.policy_net_classifier_list = torch.nn.ModuleList(
            [torch.nn.Identity() for _ in range(4)]
        )

    def forward(self, tensor, *, seq_l, flag):
        assert flag == "forward_backbone"
        state = torch.zeros(tensor.shape[0], 4, 1)
        states = []
        for index in range(seq_l):
            states.append(state)
            state = state + 1
            self.policy_net_classifier_list[index](state)
        return {
            "states": states,
            "x_focus": [],
            "x_glance": [],
            "actions": [],
            "_state_values": [],
            "outputs_reg_focus_net": None,
        }


def test_adaptivenn_final_publication_state_is_after_fourth_update():
    adapter = object.__new__(AdaptiveNNAdapter)
    adapter.torch = torch
    adapter.model = _FakeAdaptiveNN()
    adapter.layers = [
        "state_after_0",
        "state_after_1",
        "state_after_2",
        "state_after_4",
    ]
    adapter.adapter_config = {"seq_l": 4, "focus_patch_size": 112}
    adapter.model_id = "adaptivenn_deit_small"
    adapter.preprocess = MethodType(
        lambda self, images: torch.zeros(len(images), 3, 2, 2),
        adapter,
    )

    output = adapter.run_batch([object()], ["image"])

    assert set(output.features) == set(adapter.layers)
    assert output.features["state_after_0"].unique().tolist() == [0.0]
    assert output.features["state_after_1"].unique().tolist() == [1.0]
    assert output.features["state_after_2"].unique().tolist() == [2.0]
    assert output.features["state_after_4"].unique().tolist() == [4.0]
    assert "stopping_behavior" not in output.resource_allocation
    assert "stopping_trace" not in output.task_outputs


def test_hat_only_recognizes_real_decoder_trajectory_features():
    steps = _hat_requested_probe_steps(
        [
            "dorsal_embeddings",
            "decoder_query.step_0",
            "visual_working_memory.step_6",
            "working_memory",
            "query_state",
        ]
    )

    assert steps == {0, 6}


def test_hat_fixed_horizon_states_are_flagged_after_predicted_termination():
    stop_trace = torch.tensor(
        [
            [0.1, 0.8, 0.2, 0.2, 0.2, 0.2],
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        ]
    )

    mask = _hat_decoder_activity_mask(
        stop_trace,
        [0, 2, 4, 6],
        threshold=0.75,
    )

    assert mask.tolist() == [
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
    ]
    assert mask.dtype == torch.uint8


def test_hat_probe_steps_and_activity_masks_are_batch_aligned_resources():
    adapter = object.__new__(HATAdapter)
    adapter.torch = torch
    adapter.device = "cpu"
    adapter.layers = ["decoder_query.step_0", "decoder_query.step_2"]
    adapter.adapter_config = {"terminate_threshold": 0.75}
    adapter.hparams = SimpleNamespace(
        Data=SimpleNamespace(
            terminate_threshold=0.75,
            im_h=4,
            im_w=4,
            IOR_radius=1,
        )
    )
    adapter.model = SimpleNamespace(
        encode=lambda tensor: (
            torch.zeros(3, 2, 1),
            None,
            None,
            [torch.zeros(2, 1, 2, 2)],
        )
    )
    adapter.preprocess = MethodType(
        lambda self, images: torch.zeros(len(images), 3, 4, 4),
        adapter,
    )
    adapter._decode_greedy = MethodType(
        lambda self, **kwargs: {
            "decoder_features": {
                "decoder_query.step_0": torch.zeros(2, 1, 1),
                "decoder_query.step_2": torch.zeros(2, 1, 1),
            },
            "first_fixation_map": torch.zeros(2, 4, 4),
            "normalized_fixations": torch.zeros(2, 4, 2),
            "stop_trace": torch.tensor([[0.8, 0.1], [0.1, 0.1]]),
        },
        adapter,
    )
    adapter._scanpaths = MethodType(lambda self, **kwargs: [], adapter)
    adapter._resource_allocation = MethodType(lambda self, **kwargs: {}, adapter)

    output = adapter.run_batch([object(), object()], ["one", "two"])

    assert output.resource_allocation["decoder_probe_steps"].tolist() == [
        [0, 2],
        [0, 2],
    ]
    assert output.resource_allocation["decoder_activity_mask"].tolist() == [
        [1, 0],
        [1, 1],
    ]


@pytest.mark.parametrize("threshold", [float("nan"), -0.1, 1.1])
def test_hat_activity_mask_rejects_invalid_thresholds(threshold):
    with pytest.raises(ExternalIntegrationError, match="threshold"):
        _hat_decoder_activity_mask(
            torch.zeros(1, 2),
            [0, 2],
            threshold=threshold,
        )


def test_scandiff_normalized_trajectory_anchors_cover_full_reverse_process():
    assert _normalized_diffusion_anchor_indices(1000) == (0, 330, 669, 999)
    with pytest.raises(ExternalIntegrationError, match="at least four"):
        _normalized_diffusion_anchor_indices(3)


def test_scandiff_visual_search_rejects_missing_or_unknown_target():
    adapter = object.__new__(ScanDiffAdapter)
    adapter.scandiff_variant = "visual_search"
    # A generic task label must never rescue a missing COCO-Search18 target.
    adapter._batch_rows = [{"target_category": "", "task": "car"}]
    adapter.task_embeddings = {
        "car": np.asarray([1.0, 2.0], dtype=np.float32),
    }
    adapter.torch = torch
    adapter.device = "cpu"

    with pytest.raises(ExternalIntegrationError, match="no target category"):
        adapter._task_embedding_batch(1)

    adapter._batch_rows = [{"target_category": "not-a-task"}]
    with pytest.raises(ExternalIntegrationError, match="missing for target"):
        adapter._task_embedding_batch(1)

    adapter._batch_rows = [{"target_category": "car"}]
    embedding, policies = adapter._task_embedding_batch(1)
    assert embedding.tolist() == [[1.0, 2.0]]
    assert policies == ["target_category:car"]
