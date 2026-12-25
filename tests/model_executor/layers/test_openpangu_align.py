# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OpenPangu prefix-cache state tests. No device or model weights required."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.mamba.mamba_utils import get_ring_copy_spec
from vllm.model_executor.models.openpangu_v2 import (
    MoMEMetadataBuilder,
    OpenPanguV2ForCausalLM,
    _mome_slots,
)


def test_live_table_and_prefill():
    table = torch.tensor([[0, 2, 3], [4, 5, 0], [6, 0, 0]], dtype=torch.int32)
    builder = object.__new__(MoMEMetadataBuilder)
    builder.align = True
    live = builder.build(0, SimpleNamespace(block_table_tensor=table))
    offsets = torch.tensor([0, 256, 257, 258], dtype=torch.int32)
    positions = torch.cat([torch.arange(256), torch.tensor([128, 127])])
    assert _mome_slots(live, positions, offsets, 128, 4).tolist() == [2, 5, 6]
    table[0, 1] = 9
    assert _mome_slots(live, positions, offsets, 128, 4).tolist() == [9, 5, 6]


@pytest.mark.parametrize("width", [1, 4])
def test_graph_replay_reorder_pad_and_last_page(width):
    table = torch.zeros(4, 1024, dtype=torch.int32)
    table[0, :2] = torch.tensor([1, 2])
    table[1, :2] = torch.tensor([3, 4])
    table[2, -1] = 5
    starts = torch.tensor([128 - width, 129 - width, 131072 - width, 0])
    pos = (starts[:, None] + torch.arange(width)).flatten()

    def replay(bt, p):
        return _mome_slots(bt, p, None, 128, width)

    graph = torch.jit.trace(replay, (table, pos))
    assert graph(table, pos).tolist() == [1, 4, 5, 0]
    table[[0, 1]] = table[[1, 0]]
    pos[:width] += 1
    pos[width : 2 * width] -= 1
    assert graph(table, pos).tolist() == [4, 1, 5, 0]


@pytest.mark.parametrize("accepted", [1, 2, 3, 4])
@pytest.mark.parametrize("dim", [512, 1024, 1536, 3072])
def test_copy_preserves_ring_and_fork(accepted, dim):
    assert (
        OpenPanguV2ForCausalLM.get_mamba_state_copy_func() == (get_ring_copy_spec,) * 3
    )
    storage = torch.full((5, 65536), -1, dtype=torch.bfloat16)
    pages = storage[:, 1024 : 1024 + 6 * dim].view(5, 6, dim)
    positions = torch.arange(124, 130)
    pages[3, positions % 6] = positions[:, None].expand(-1, dim).bfloat16()
    original = storage[3].clone()
    for child in [1, 4]:
        copy = get_ring_copy_spec(pages, [0, 3, child], 1, accepted)
        assert copy.start_addr == pages[3].data_ptr()
        assert copy.num_elements == 6 * dim
        pages[child].copy_(pages[3])
        first = 126 + accepted
        assert pages[child, (first - 2) % 6, 0] == first - 2
        assert pages[child, (first - 1) % 6, 0] == first - 1
        pages[child, first % 6].fill_(child)
    assert torch.equal(storage[3], original)
    assert not torch.equal(pages[1], pages[4])
    assert (storage[:, :1024] == -1).all()
    assert (storage[:, 1024 + 6 * dim :] == -1).all()


def test_ring_kernel_metadata():
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm.v1.worker.mamba_utils import MambaSpecDecodeGPUContext

    shapes = ((6, 16), (6, 32), (6, 64))
    spec = MambaSpec(
        block_size=128,
        shapes=shapes,
        dtypes=(torch.bfloat16,) * 3,
        mamba_cache_mode="align",
    )
    group = SimpleNamespace(kv_cache_spec=spec, layer_names=["mome"])
    config = SimpleNamespace(kv_cache_groups=[group])
    funcs = {spec.mamba_type: (get_ring_copy_spec,) * 3}
    ctx = MambaSpecDecodeGPUContext.create(
        2, config, funcs, torch.device("cpu"), lambda *a, **kw: None
    )
    pages = [
        torch.zeros(8, 1024, dtype=torch.bfloat16)[:, 32 : 32 + n * d].view(8, n, d)
        for n, d in shapes
    ]
    table = torch.tensor([[0, 3, 4], [0, 3, 7]], dtype=torch.int32)
    ctx._populate_metadata(
        config, {"mome": SimpleNamespace(kv_cache=pages)}, funcs, [table]
    )
    assert ctx.state_conv_widths.tolist() == [-1] * 3
    assert ctx.state_inner_sizes.tolist() == [96, 192, 384]
    assert ctx.state_block_strides.tolist() == [2048] * 3
    assert ctx.state_base_addrs.tolist() == [p.data_ptr() for p in pages]
    assert ctx.block_table_ptrs.tolist() == [table.data_ptr()]


def test_mode_validation():
    cfg = SimpleNamespace(cache_config=SimpleNamespace(block_size=128))
    spec = SimpleNamespace(
        mamba_cache_mode="align",
        block_size=128,
        num_speculative_blocks=0,
        num_prefill_checkpoint_blocks=0,
    )
    builder = MoMEMetadataBuilder(spec, ["mome"], cfg, torch.device("cpu"))
    assert builder.align
    for key, bad in (
        ("mamba_cache_mode", "unknown"),
        ("block_size", 256),
        ("num_speculative_blocks", 3),
        ("num_prefill_checkpoint_blocks", 1),
    ):
        invalid = SimpleNamespace(**{**vars(spec), key: bad})
        with pytest.raises(ValueError):
            MoMEMetadataBuilder(invalid, ["mome"], cfg, torch.device("cpu"))


def test_all_uses_live_table_and_six_rows():
    from vllm.model_executor.models.openpangu_v2 import _state_shapes

    spec = SimpleNamespace(
        mamba_cache_mode="all",
        block_size=128,
        num_speculative_blocks=0,
        num_prefill_checkpoint_blocks=0,
    )
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                q_lora_rank=1024,
                kv_lora_rank=512,
                num_attention_heads=48,
                v_head_dim=128,
            )
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=4),
        cache_config=spec,
    )
    assert _state_shapes(cfg) == ((6, 1024), (6, 512), (6, 1536))
    builder = MoMEMetadataBuilder(spec, [], cfg, "cpu")
    table = torch.tensor([[17, 5, 0], [17, 8, 9]], dtype=torch.int32)
    assert builder.build(0, SimpleNamespace(block_table_tensor=table)) is table
    spec.mamba_cache_mode = "align"
    assert _state_shapes(cfg)[0] == (2, 1024)


def test_live_admission_does_not_shorten_table_or_lose_warm_suffix():
    from dataclasses import replace

    from vllm.v1.kv_cache_interface import MambaSpec

    spec = MambaSpec(
        block_size=128,
        shapes=((6, 512),),
        dtypes=(torch.bfloat16,),
        mamba_cache_mode="all",
        active_checkpoint_blocks=34,
        page_size_padded=176 * 1024,
    )
    cfg = SimpleNamespace(
        cache_config=SimpleNamespace(mamba_cache_mode="all"),
        model_config=SimpleNamespace(max_model_len=131072),
    )
    assert spec.max_memory_usage_bytes(cfg) == 34 * spec.page_size_bytes
    assert spec.max_num_blocks_per_req(cfg, 131072) == 1024
    uncapped = replace(spec, active_checkpoint_blocks=None)
    assert uncapped.max_memory_usage_bytes(cfg) == 1024 * spec.page_size_bytes
    assert not spec.is_uniform_with_collection({"other": uncapped})
    for start in [0, 1, 127, 128, 129, 8192, 65535, 131070]:
        limit = spec.checkpoint_admission_end(start, 131072)
        assert limit >= min(131072, start + 4096 + 3)
        assert limit // 128 - max(0, start - 1) // 128 <= 34
        assert uncapped.checkpoint_admission_end(start, 131072) == 131072
