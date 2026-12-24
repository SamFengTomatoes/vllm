# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.openpangu_v2 import (
    OpenPanguIndexer,
    OpenPanguMHC,
    OpenPanguMoME,
    OpenPanguReferenceDecoderLayer,
    OpenPanguReferenceMLA,
    OpenPanguReferenceMoE,
)
from vllm.transformers_utils.configs.openpangu_v2 import OpenPanguV2Config


def _config():
    return OpenPanguV2Config(
        num_hidden_layers=2,
        dsa_layers=[0],
        swa_layers=[1],
        sliding_window_list=[4],
        first_k_dense_replace=1,
        intermediate_size=32,
        moe_intermediate_size=8,
        num_experts_per_tok=2,
        n_routed_experts=4,
        n_shared_experts=1,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        block_post_layernorm_idx=[0],
        hidden_size=16,
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=4,
        num_attention_heads=2,
        index_head_dim=8,
        index_n_heads=2,
        index_topk=3,
        param_sink_number=2,
        rope_theta=6400000.0,
        rope_interleave=False,
        rms_norm_eps=1e-5,
        mhc_num_stream=4,
        mhc_recur_norm=20,
        router_sliding_window=3,
    )


@torch.no_grad()
def test_mhc_mixing():
    cfg = _config()
    mhc = OpenPanguMHC(cfg)
    merge = OpenPanguMHC(cfg, merge=True)
    for module in (mhc, merge):
        for p in module.parameters():
            p.zero_()
    x = torch.randn(7, 4, 16)
    y, post, mix = mhc(x)
    torch.testing.assert_close(y, x.sum(1) * (0.5 + 1e-6))
    torch.testing.assert_close(merge(x), x.sum(1) * 0.5)
    torch.testing.assert_close(mix, torch.full_like(mix, 0.25))
    torch.testing.assert_close(post, torch.ones_like(post))
    # Non-symmetric mixing catches accidental transposition of the skip path.
    mix = torch.eye(4).roll(1, 1).expand(7, -1, -1)
    torch.testing.assert_close(mhc.expand(x, y, post, mix), x.roll(1, 1) + y[:, None])


@torch.no_grad()
def test_mome_matches_grouped_conv():
    op = OpenPanguMoME(5, 3)
    op.weight.normal_()
    x = torch.randn(9, 5)
    a, history = op(x[:1])
    b, tail = op(x[1:], history)
    ref = F.conv1d(F.pad(x.T[None], (2, 0)), op.weight, groups=5)
    torch.testing.assert_close(torch.cat((a, b)), x + ref[0].T)
    torch.testing.assert_close(tail, x[-2:])
    with pytest.raises(ValueError):
        op(x, tail[:1])


@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("interleaved", [False, True])
@torch.no_grad()
def test_attention_chunk_decode_parity(layer, interleaved):
    torch.manual_seed(1234)
    cfg = _config()
    cfg.rope_interleave = interleaved
    attn = OpenPanguReferenceMLA(cfg, layer)
    for p in attn.parameters():
        p.normal_(0, 0.2)
    x = torch.randn(13, 16)
    whole, final = attn(x)
    state = None
    outs = []
    for chunk in x.split([1, 4, 2, 5, 1]):
        out, state = attn(chunk, state)
        outs.append(out)
    torch.testing.assert_close(whole, torch.cat(outs))
    assert state.length == 13
    assert len(state.latent) == (13 if layer == 0 else 3)
    for key in ("q_tail", "kv_tail", "out_tail", "latent", "rotary_key", "index_key"):
        torch.testing.assert_close(getattr(final, key), getattr(state, key))
    # Changing later positions must not affect a shared prefix.
    other, _ = attn(torch.cat((x[:5], -x[5:])))
    torch.testing.assert_close(whole[:5], other[:5])


@torch.no_grad()
def test_tied_sparse_scores():
    cfg = _config()
    idx = OpenPanguIndexer(cfg)
    idx.weights_proj.weight.zero_()
    mask = torch.ones(7, 7, dtype=torch.bool).tril()
    _, selected = idx(
        torch.randn(7, 16), torch.randn(7, 8), torch.zeros(7, 1, 2), None, mask
    )
    mask[:, 3:] = False
    torch.testing.assert_close(selected, mask)


@torch.no_grad()
def test_router_bias_selects_but_does_not_weight():
    cfg = _config()
    moe = OpenPanguReferenceMoE(cfg)
    moe.gate.weight.zero_()
    moe.gate.weight[0, 0] = 1.0
    moe.e_score_correction_bias.copy_(torch.tensor([0.0, -1.0, 2.0, 3.0]))
    x = torch.ones(2, 16)
    ids, weights = moe.route(x)
    torch.testing.assert_close(ids, torch.tensor([[3, 2], [3, 2]]))
    torch.testing.assert_close(weights, torch.full((2, 2), 1.25))
    expected = moe.shared_experts(x) + 1.25 * (moe.experts[3](x) + moe.experts[2](x))
    torch.testing.assert_close(moe(x, x), expected)


@torch.no_grad()
def test_decoder_prefill_and_decode():
    torch.manual_seed(17)
    cfg = _config()
    layers = [OpenPanguReferenceDecoderLayer(cfg, i) for i in range(2)]
    for layer in layers:
        for p in layer.parameters():
            p.normal_(0, 0.2)
    x = torch.randn(11, 4, 16)
    x0, _ = layers[0](x)
    expected, _ = layers[1](x0)
    states = [None, None]
    outputs = []
    for part in x.split([6, 4, 1]):
        for i, layer in enumerate(layers):
            part, states[i] = layer(part, states[i])
        outputs.append(part)
    torch.testing.assert_close(torch.cat(outputs), expected)


@pytest.mark.parametrize("idx", [0, 1])
@pytest.mark.parametrize("align", [False, True])
@torch.no_grad()
def test_packed_pages_and_reorder(monkeypatch, idx, align):
    from types import SimpleNamespace

    import vllm.model_executor.models.openpangu_v2 as model

    class Projection(torch.nn.Linear):
        def __init__(self, in_dim, out_dim, **kwargs):
            super().__init__(in_dim, out_dim, bias=False)

        def forward(self, x):
            return super().forward(x), None

    monkeypatch.setattr(model, "ColumnParallelLinear", Projection)
    monkeypatch.setattr(model, "RowParallelLinear", Projection)
    monkeypatch.setattr(model, "get_attn_backend", lambda *args, **kwargs: Projection)
    cfg = _config()
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=cfg, dtype=torch.float32),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        quant_config=None,
        cache_config=SimpleNamespace(block_size=4),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    torch.manual_seed(7)
    ref = OpenPanguReferenceMLA(cfg, idx)
    for p in ref.parameters():
        p.normal_(0, 0.2)
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        attn = model.FlashMLA(config, idx, "attn")
    monkeypatch.delattr(model, "get_attn_backend")
    assert attn.get_attn_backend() is Projection
    attn.load_state_dict(ref.state_dict(), strict=True)
    attn.kv_cache = tuple(torch.zeros(9, 4, 1, attn.half) for _ in range(2))
    attn.mome.kv_cache = tuple(
        torch.full((4, *shape), 100.0) for shape in attn.mome.get_state_shape()
    )
    context = SimpleNamespace()
    monkeypatch.setattr(model, "get_forward_context", lambda: context)
    tables = torch.tensor([[4, 1, 7, 2], [8, 3, 5, 6]])
    past = [None, None]
    lengths = [0, 0]
    slots = [1, 2]
    state_table = torch.zeros(2, 4, dtype=torch.int32)
    for order, sizes in [([0, 1], [6, 4]), ([1, 0], [3, 2]), ([1, 0], [1, 1])]:
        x = torch.randn(sum(sizes), cfg.hidden_size)
        positions, outputs = [], []
        for i, chunk in zip(order, x.split(sizes)):
            positions.append(torch.arange(len(chunk)) + lengths[i])
            out, past[i] = ref(chunk, past[i])
            lengths[i] += len(chunk)
            outputs.append(out)
        offsets = torch.tensor([0, *sizes]).cumsum(0)
        if align:
            for i, size in zip(order, sizes):
                col = (lengths[i] - 1) // 4
                old = (lengths[i] - size - 1) // 4
                if old >= 0 and col != old:
                    new = 6 - sum(slots)
                    for cache in attn.mome.kv_cache:
                        cache[new].copy_(cache[slots[i]])
                    slots[i] = new
                state_table[i, col] = slots[i]
        context.attn_metadata = {
            "attn": SimpleNamespace(
                actual_seq_lengths_q=offsets[1:].tolist(),
                query_start_loc=offsets,
                seq_lens_list=[lengths[i] for i in order],
                block_tables=tables[order],
            ),
            "attn.mome": state_table[order] if align else torch.tensor(order) + 1,
        }
        actual = attn(x, torch.cat(positions))
        torch.testing.assert_close(actual, torch.cat(outputs))
        for branch, name in enumerate(("q_tail", "kv_tail", "out_tail")):
            for i in order:
                torch.testing.assert_close(
                    attn.mome.kv_cache[branch][slots[i]], getattr(past[i], name)
                )


def test_graph_keeps_live_slot_view():
    from types import SimpleNamespace

    from vllm.model_executor.models.openpangu_v2 import MoMEMetadataBuilder
    from vllm.v1.attention.backend import AttentionCGSupport

    cfg = SimpleNamespace(additional_config={})
    assert (
        MoMEMetadataBuilder.get_cudagraph_support(cfg, None) == AttentionCGSupport.NEVER
    )
    cfg.additional_config["openpangu_paged_mla"] = True
    assert (
        MoMEMetadataBuilder.get_cudagraph_support(cfg, None)
        == AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )
    table = torch.tensor([[2, 0], [4, 0], [0, 0]], dtype=torch.int32)
    builder = object.__new__(MoMEMetadataBuilder)
    slots = builder.build(0, SimpleNamespace(block_table_tensor=table))
    table[:, 0] = torch.tensor([4, 1, 5])
    assert slots.tolist() == [4, 1, 5]


def test_mtp_window():
    from types import SimpleNamespace

    from vllm.model_executor.models.openpangu_v2 import (
        MoMEMetadataBuilder,
        _state_shapes,
    )
    from vllm.v1.attention.backend import AttentionCGSupport

    cfg = SimpleNamespace(
        uniform_decode_query_len=4,
        additional_config={"openpangu_paged_mla": True},
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                q_lora_rank=1024,
                kv_lora_rank=512,
                num_attention_heads=48,
                v_head_dim=128,
            )
        ),
    )
    assert _state_shapes(cfg) == ((6, 1024), (6, 512), (6, 3072))
    assert (
        MoMEMetadataBuilder.get_cudagraph_support(cfg, None)
        == AttentionCGSupport.UNIFORM_BATCH
    )


def test_mtp_three_distinct_layers():
    from vllm.model_executor.models.openpangu_v2_mtp import FlashPredictor

    p = FlashPredictor.__new__(FlashPredictor)
    torch.nn.Module.__init__(p)
    p.mtp_start_layer_idx = 46
    p.num_mtp_layers = 3
    p.layers = torch.nn.ModuleDict({str(i): torch.nn.Identity() for i in range(46, 49)})
    assert [p.layer(i) for i in range(3)] == list(p.layers.values())
    weights = [(f"layers.{i}.enorm.weight", i) for i in range(50)]
    assert list(p._filter_spec_layers(iter(weights))) == weights[46:49]
